import copy
import math
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters, clip_grad_norm_
from torch import nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import numpy as np
from nngeometry.metrics import FIM
from nngeometry.object import PMatKFAC, PMatDiag, PVector
from nngeometry.layercollection import LayerCollection
from data_bdd100k import bdd100k_detection_collate_fn

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, dynamic_ncols=True, ascii=True, **kwargs)


class _ProgressDataLoader(DataLoader):
    def __init__(self, loader, **kwargs):
        self.loader = loader
        self.progress_kwargs = kwargs

    def __iter__(self):
        return iter(_progress(self.loader, **self.progress_kwargs))

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)


def _progress_loader(loader, **kwargs):
    if tqdm is None:
        return loader
    return _ProgressDataLoader(loader, **kwargs)


def _build_bdd100k_fisher_loader(dataset, args):
    from data_bdd100k import (
        bdd100k_detection_collate_fn, make_bdd100k_fisher_dataset)

    max_samples = args.get('bdd100k_fisher_max_samples', 256)
    fisher_dataset = make_bdd100k_fisher_dataset(
        dataset, max_samples=max_samples)
    workers = max(0, int(args.get('detection_num_workers', 0)))
    device = str(args.get('device', 'cpu'))
    batch_size = int(args.get('bdd100k_fisher_batch_size', 1))
    if batch_size != 1:
        raise ValueError(
            'BDD100K empirical Fisher requires '
            '--bdd100k_fisher_batch_size 1 so Diag is E[g_i^2].')
    print('[BDD100K Fisher loader] deterministic=True augment=False '
          f'samples={len(fisher_dataset)} batch_size={batch_size}')
    return DataLoader(
        fisher_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=bdd100k_detection_collate_fn,
        num_workers=workers, pin_memory=device.startswith('cuda'))




def _update_metric_sums(metric_sums, metric_counts, metrics, keys):
    for key in keys:
        if key in metrics:
            metric_sums[key] = metric_sums.get(key, 0.0) + float(metrics[key])
            metric_counts[key] = metric_counts.get(key, 0) + 1


def _format_metric_means(metric_sums, metric_counts, keys):
    parts = []
    for key in keys:
        count = metric_counts.get(key, 0)
        if count > 0:
            parts.append(f'{key}={metric_sums[key] / count:.4f}')
    return '  '.join(parts)







def _build_bdd100k_optimizer(net, args, batches_per_epoch, epochs):
    """YOLO-style grouped SGD and local cosine schedule for BDD100K only."""
    momentum = float(args.get('bdd100k_momentum', 0.937))
    nominal_batch = max(1, int(args.get('bdd100k_nominal_batch_size', 64)))
    batch_size = max(1, int(args['bs']))
    accumulate = max(int(round(nominal_batch / batch_size)), 1)
    base_decay = float(args.get('bdd100k_weight_decay', 5e-4))
    scaled_decay = base_decay * batch_size * accumulate / nominal_batch

    no_decay, decay, biases = [], [], []
    for name, parameter in net.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith('.bias'):
            biases.append(parameter)
        elif parameter.ndim == 1:
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    if not no_decay:
        no_decay = decay
        decay = []

    optimizer = torch.optim.SGD(
        no_decay, lr=float(args['eta']), momentum=momentum,
        nesterov=True)
    roles = ['no_decay']
    if decay:
        optimizer.add_param_group({
            'params': decay, 'weight_decay': scaled_decay})
        roles.append('decay')
    if biases:
        optimizer.add_param_group({'params': biases})
        roles.append('bias')

    steps_per_epoch = max(1, math.ceil(batches_per_epoch / accumulate))
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup_steps = min(
        int(round(float(args.get('bdd100k_warmup_epochs', 3.0)) *
                  steps_per_epoch)),
        max(total_steps - 1, 0),
    )
    schedule = _BDD100KCosineSchedule(
        optimizer=optimizer,
        group_roles=roles,
        base_lr=float(args['eta']),
        final_factor=float(args.get('bdd100k_lr_final_factor', 0.1)),
        momentum=momentum,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
    )
    return optimizer, schedule, accumulate, {
        'momentum': momentum,
        'weight_decay': scaled_decay,
        'accumulate': accumulate,
        'effective_batch_size': batch_size * accumulate,
        'warmup_steps': warmup_steps,
        'total_steps': total_steps,
    }


class _BDD100KCosineSchedule:
    def __init__(self, optimizer, group_roles, base_lr, final_factor,
                 momentum, warmup_steps, total_steps):
        self.optimizer = optimizer
        self.group_roles = group_roles
        self.base_lr = base_lr
        self.final_factor = final_factor
        self.momentum = momentum
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def step(self, step_index):
        progress = min(max(step_index, 0), self.total_steps - 1)
        cosine_progress = progress / max(self.total_steps - 1, 1)
        cosine_factor = (self.final_factor +
                         0.5 * (1.0 - self.final_factor) *
                         (1.0 + math.cos(math.pi * cosine_progress)))
        target_lr = self.base_lr * cosine_factor
        for group, role in zip(self.optimizer.param_groups, self.group_roles):
            if self.warmup_steps > 0 and progress < self.warmup_steps:
                fraction = progress / self.warmup_steps
                initial_lr = 0.1 if role == 'bias' else 0.0
                group['lr'] = initial_lr + fraction * (target_lr - initial_lr)
                group['momentum'] = 0.8 + fraction * (self.momentum - 0.8)
            else:
                group['lr'] = target_lr
                group['momentum'] = self.momentum


def _bdd100k_amp_enabled(args):
    return bool(args.get('bdd100k_amp', True) and
                args.get('device') == 'cuda' and torch.cuda.is_available())













class LocalUpdate(object):
    def __init__(self, args, dataset=None):
        self.args = args
        self.dataset = dataset
        detection_loader_kwargs = {}
        if args.get('model', '').lower().startswith('yolov8'):
            detection_workers = max(
                0, int(args.get('detection_num_workers', 0)))
            detection_loader_kwargs = {
                'num_workers': detection_workers,
                'pin_memory': args.get('device') == 'cuda',
            }
            if detection_workers > 0:
                detection_loader_kwargs['persistent_workers'] = True
        self.ldr_train = DataLoader(
            dataset, batch_size=self.args['bs'], shuffle=True,
            collate_fn=bdd100k_detection_collate_fn if args.get('model', '').lower().startswith('yolov8') else None,
            **detection_loader_kwargs,
        )
        self.ldr_fisher = self.ldr_train
        if (args.get('dataset') == 'BDD100K' and
                args.get('yolo_official_detection_loss', False)):
            self.ldr_fisher = _build_bdd100k_fisher_loader(dataset, args)
        self.transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4),transforms.RandomHorizontalFlip(),])

        # Class weights and focal loss gamma from args
        self.class_weights = args.get('class_weights')
        self.focal_gamma = args.get('focal_gamma', 2.0)
        self.yolo_official_detection_loss = bool(
            args.get('yolo_official_detection_loss', False))
        is_ul_yolo = args.get('model', '').lower().startswith('yolov8')
        if is_ul_yolo:
            # Ultralytics YOLO uses its own built-in loss; no external loss needed here.
            # Focal loss + class weights are passed via train_step().
            self.loss_func = None
            self._is_ul_yolo = True
        else:
            self.loss_func = nn.CrossEntropyLoss()
            self._is_ul_yolo = False

    def train_and_compute_fisher(self, net, n_c, compute_fisher=True):
        net.train()
        requested_epochs = int(self.args['local_epochs'])
        bdd_accumulate = 1
        bdd_scaler = None
        if self.yolo_official_detection_loss:
            optimizer, scheduler, bdd_accumulate, sched_info = (
                _build_bdd100k_optimizer(
                    net, self.args, len(self.ldr_train), requested_epochs))
            bdd_scaler = torch.cuda.amp.GradScaler(
                enabled=_bdd100k_amp_enabled(self.args))
            optimizer.zero_grad(set_to_none=True)
            print('[BDD100K optimizer] '
                  f"SGD lr={self.args['eta']} momentum={sched_info['momentum']} "
                  f"nesterov=True weight_decay={sched_info['weight_decay']:.6g} "
                  f"accumulate={sched_info['accumulate']} "
                  f"effective_batch={sched_info['effective_batch_size']} "
                  f"warmup_steps={sched_info['warmup_steps']} "
                  f"cosine_steps={sched_info['total_steps']} "
                  f"amp={bdd_scaler.is_enabled()}")
        else:
            optimizer = torch.optim.SGD(net.parameters(), lr=self.args['eta'], momentum = 0.9)
            scheduler, sched_info = None, None
        step_count = 0
        training_loss = 0

        epoch_iter = _progress(
            range(requested_epochs),
            desc='Local training epochs',
            unit='epoch',
        )
        for epoch in epoch_iter:
            batch_loss = []
            batch_iter = _progress(
                self.ldr_train,
                desc=f'Train epoch {epoch + 1}/{requested_epochs}',
                total=len(self.ldr_train),
                unit='batch',
                leave=False,
            )
            for batch_idx, batch in enumerate(batch_iter):
                images, labels = batch


                images = images.to(self.args['device'])
                if self._is_ul_yolo:
                    if self.yolo_official_detection_loss:
                        from utils.bdd100k_yolo_loss import bdd100k_yolo_loss
                        with torch.cuda.amp.autocast(
                                enabled=bdd_scaler.is_enabled()):
                            loss = bdd100k_yolo_loss(
                                net, images, labels,
                                device=self.args['device'],
                                class_weights=self.class_weights,
                                focal_gamma=self.focal_gamma,
                            ).sum()
                        bdd_scaler.scale(loss).backward()
                        should_step = (
                            (batch_idx + 1) % bdd_accumulate == 0 or
                            batch_idx + 1 == len(self.ldr_train))
                        if should_step:
                            scheduler.step(step_count)
                            bdd_scaler.unscale_(optimizer)
                            clip_grad_norm_(net.parameters(), max_norm=10.0)
                            bdd_scaler.step(optimizer)
                            bdd_scaler.update()
                            optimizer.zero_grad(set_to_none=True)
                            step_count += 1
                        batch_loss.append(loss.detach().item())
                        continue
                    else:
                        loss = net.train_step(
                            images, labels,
                            device=self.args['device'],
                            class_weights=self.class_weights,
                            focal_gamma=self.focal_gamma,
                        )
                    loss = loss.sum()
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    batch_loss.append(loss.item())
                else:
                    labels = labels.to(self.args['device'])
                    if(self.args['augmentation']==True):
                        images = self.transform_train(images)
                    optimizer.zero_grad()
                    log_probs = net(images)
                    loss = self.loss_func(log_probs, labels)
                    loss.backward()
                    optimizer.step()
                    batch_loss.append(loss.item())

            if batch_loss and torch.is_tensor(batch_loss[0]):
                avg_epoch_loss = torch.stack(batch_loss).mean().item()
            else:
                avg_epoch_loss = sum(batch_loss)/len(batch_loss)
            if tqdm is not None:
                epoch_iter.set_postfix(loss=f'{avg_epoch_loss:.4f}')
            print ("Epoch No. ", epoch, "Loss " , avg_epoch_loss)
            training_loss = avg_epoch_loss


        # Algorithms such as FedAvg and Dense only consume the trained model.
        # Returning before Fisher construction avoids retaining very large,
        # unused ResNet K-FAC factors for every client.
        if not compute_fisher:
            net.eval()
            return (parameters_to_vector(net.parameters()).detach(), net,
                    None, None, training_loss)

        # Switch to eval mode before Fisher computation so BatchNorm buffers stay stable.
        net.eval()

        if self._is_ul_yolo and self.yolo_official_detection_loss:
            from utils.yolo_fisher import compute_yolo_detection_fisher
            fisher_progress = lambda loader: _progress(
                loader, desc='YOLO detection-loss Fisher', total=len(loader),
                unit='batch', leave=False)
            F_kfac, F_diag = compute_yolo_detection_fisher(
                net, self.ldr_fisher, self.args['device'],
                class_weights=self.class_weights,
                focal_gamma=self.focal_gamma,
                compute_kfac=self.args.get('current_alg') == 'fedfisher_kfac',
                progress=fisher_progress,
                official_detection_loss=self.yolo_official_detection_loss,
                strict_per_sample=True,
                normalization=self.args.get(
                    'bdd100k_fisher_normalization', 'mean_diag'))
            print('[YOLO Fisher] Complete detection loss: '
                  f'{sum(len(v) == 2 for v in F_kfac.data.values())} '
                  'Conv/Linear K-FAC blocks, '
                  f'{sum(len(v) == 1 for v in F_kfac.data.values())} '
                  f'Diag fallback blocks; full Diag parameters={F_diag.numel()}.')
            kfac_params = int(getattr(F_kfac, 'kfac_parameter_count', 0))
            fallback_params = int(getattr(
                F_kfac, 'diag_fallback_parameter_count', 0))
            total_params = max(1, int(getattr(
                F_kfac, 'total_parameter_count', F_diag.numel())))
            print('[YOLO Fisher coverage] '
                  f'KFAC parameters={kfac_params} '
                  f'({100.0 * kfac_params / total_params:.2f}%), '
                  f'Diag fallback parameters={fallback_params} '
                  f'({100.0 * fallback_params / total_params:.2f}%).')
            print('[YOLO Fisher normalization] '
                  f"mode={getattr(F_kfac, 'normalization', 'none')} "
                  f"raw_mean_diag={getattr(F_kfac, 'raw_mean_diagonal', float('nan')):.6e} "
                  f"scale={getattr(F_kfac, 'normalization_scale', 1.0):.6e}")
            component_means = getattr(F_kfac, 'loss_component_means', None)
            component_shares = getattr(F_kfac, 'loss_component_shares', None)
            if component_means is not None:
                print('[YOLO Fisher loss components] '
                      f'box/cls/dfl means={component_means} '
                      f'shares={component_shares}')
            return (parameters_to_vector(net.parameters()), net, F_kfac,
                    F_diag, training_loss)

        # Complex models use mixed Fisher: K-FAC for Conv/Linear and Diag for remaining layers.

        is_complex_model = ('resnet' in self.args['model'].lower()
                            or 'yolo' in self.args['model'].lower())

        if is_complex_model:
            lc_all = LayerCollection.from_model(net)
            lc_kfac = LayerCollection.from_model(net)
            lc_diag = LayerCollection.from_model(net)

            kfac_to_remove = [l_id for l_id, l in lc_kfac.layers.items()
                              if l.__class__.__name__ not in ['Conv2dLayer', 'LinearLayer']]
            diag_to_remove = [l_id for l_id, l in lc_diag.layers.items()
                              if l.__class__.__name__ in ['Conv2dLayer', 'LinearLayer']]
            for l_id in kfac_to_remove:
                del lc_kfac.layers[l_id]
            for l_id in diag_to_remove:
                del lc_diag.layers[l_id]

            F_kfac_partial = FIM(model=net, loader=_progress_loader(self.ldr_train, desc='Fisher KFAC', total=len(self.ldr_train), unit='batch', leave=False), representation=PMatKFAC, device='cuda', n_output=n_c, layer_collection=lc_kfac)
            F_diag_partial = FIM(model=net, loader=_progress_loader(self.ldr_train, desc='Fisher Diag', total=len(self.ldr_train), unit='batch', leave=False), representation=PMatDiag, device='cuda', n_output=n_c, layer_collection=lc_diag)

            # Rebuild the Diag Fisher tensor dictionary for non-KFAC layers.
            f_diag_partial_flat = F_diag_partial.get_diag()
            f_diag_dict = {}
            ptr = 0
            for l_id, layer in lc_diag.layers.items():
                numel = layer.numel()
                f_diag_dict[l_id] = (f_diag_partial_flat[ptr:ptr+numel], )
                ptr += numel

            class MixedFisherWrapper:
                def __init__(self, f_kfac, f_diag, f_diag_dict, lc_all, lc_kfac, lc_diag):
                    self.f_kfac = f_kfac
                    self.f_diag = f_diag
                    self.layer_collection = lc_all
                    self.lc_kfac = lc_kfac
                    self.lc_diag = lc_diag
                    self.data = {**f_diag_dict} if f_kfac is None else {**f_kfac.data, **f_diag_dict}

                def mv(self, w):
                    w_dict = w.dict_repr

                    if self.f_kfac is not None:
                        # Keep wrapper data synchronized before applying Fisher-vector products.
                        for l_id in self.lc_kfac.layers:
                            self.f_kfac.data[l_id] = tuple(self.data[l_id])

                        # Apply K-FAC blocks to Conv/Linear layer vectors.
                        w_kfac_dict = {k: w_dict[k] for k in self.lc_kfac.layers if k in w_dict}
                        w_kfac = PVector(self.lc_kfac, dict_repr=w_kfac_dict)
                        v_kfac = self.f_kfac.mv(w_kfac)
                        v_dict = {**v_kfac.dict_repr}
                    else:
                        v_dict = {}

                    # Apply Diag Fisher blocks to remaining layer vectors.
                    for l_id in self.lc_diag.layers:
                        if l_id in w_dict:
                            w_tensors = w_dict[l_id]
                            diag_tensor = self.data[l_id][0]
                            res = []
                            ptr = 0
                            for w_t in w_tensors:
                                numel = w_t.numel()
                                res.append(w_t * diag_tensor[ptr:ptr+numel].view_as(w_t))
                                ptr += numel
                            v_dict[l_id] = tuple(res)

                    for l_id in self.layer_collection.layers:
                        if l_id not in v_dict and l_id in w_dict:
                            v_dict[l_id] = tuple(torch.zeros_like(t) for t in w_dict[l_id])

                    return PVector(self.layer_collection, dict_repr=v_dict)

            F_kfac = MixedFisherWrapper(F_kfac_partial, F_diag_partial, f_diag_dict, lc_all, lc_kfac, lc_diag)
        else:
            F_kfac = FIM(model=net,
                        loader=_progress_loader(self.ldr_train, desc='Fisher KFAC', total=len(self.ldr_train), unit='batch', leave=False),
                        representation=PMatKFAC,
                        device='cuda',
                        n_output=n_c)

        F_diag = FIM(model=net,
                    loader=_progress_loader(self.ldr_train, desc='Fisher Diag', total=len(self.ldr_train), unit='batch', leave=False),
                    representation=PMatDiag,
                    device='cuda',
                    n_output=n_c)
        F_diag = F_diag.get_diag()
        vec_curr = parameters_to_vector(net.parameters())
        return vec_curr, net, F_kfac, F_diag, training_loss


class FineTuningLocalUpdate(object):
    def __init__(self, args, dataset=None):
        self.args = args
        self.dataset = dataset
        detection_loader_kwargs = {}
        if args.get('model', '').lower().startswith('yolov8'):
            detection_workers = max(
                0, int(args.get('detection_num_workers', 0)))
            detection_loader_kwargs = {
                'num_workers': detection_workers,
                'pin_memory': args.get('device') == 'cuda',
            }
            if detection_workers > 0:
                detection_loader_kwargs['persistent_workers'] = True
        self.ldr_train = DataLoader(
            dataset, batch_size=self.args['bs'], shuffle=True,
            collate_fn=bdd100k_detection_collate_fn if args.get('model', '').lower().startswith('yolov8') else None,
            **detection_loader_kwargs,
        )
        self.ldr_fisher = self.ldr_train
        if (args.get('dataset') == 'BDD100K' and
                args.get('yolo_official_detection_loss', False)):
            self.ldr_fisher = _build_bdd100k_fisher_loader(dataset, args)
        self.transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4),transforms.RandomHorizontalFlip(),])

        # Class weights and focal loss gamma from args
        self.class_weights = args.get('class_weights')
        self.focal_gamma = args.get('focal_gamma', 2.0)
        self.yolo_official_detection_loss = bool(
            args.get('yolo_official_detection_loss', False))
        is_ul_yolo = args.get('model', '').lower().startswith('yolov8')
        if is_ul_yolo:
            self.loss_func = None
            self._is_ul_yolo = True
        else:
            self.loss_func = nn.CrossEntropyLoss()
            self._is_ul_yolo = False

    def train_and_compute_fisher(self, epochs, net, n_c):
        net.train()
        requested_epochs = int(epochs)
        bdd_accumulate = 1
        bdd_scaler = None
        if self.yolo_official_detection_loss:
            optimizer, scheduler, bdd_accumulate, sched_info = (
                _build_bdd100k_optimizer(
                    net, self.args, len(self.ldr_train), requested_epochs))
            bdd_scaler = torch.cuda.amp.GradScaler(
                enabled=_bdd100k_amp_enabled(self.args))
            optimizer.zero_grad(set_to_none=True)
            print('[BDD100K fine-tune optimizer] '
                  f"SGD lr={self.args['eta']} momentum={sched_info['momentum']} "
                  f"nesterov=True weight_decay={sched_info['weight_decay']:.6g} "
                  f"accumulate={sched_info['accumulate']} "
                  f"effective_batch={sched_info['effective_batch_size']} "
                  f"warmup_steps={sched_info['warmup_steps']} "
                  f"cosine_steps={sched_info['total_steps']} "
                  f"amp={bdd_scaler.is_enabled()}")
        else:
            optimizer = torch.optim.SGD(net.parameters(), lr=self.args['eta'], momentum = 0.9)
            scheduler, sched_info = None, None
        step_count = 0
        training_loss = None

        epoch_iter = _progress(
            range(requested_epochs),
            desc='Fine-tune epochs',
            unit='epoch',
        )
        for epoch in epoch_iter:
            batch_loss = []
            batch_iter = _progress(
                self.ldr_train,
                desc=f'Fine-tune epoch {epoch + 1}/{requested_epochs}',
                total=len(self.ldr_train),
                unit='batch',
                leave=False,
            )
            for batch_idx, batch in enumerate(batch_iter):
                images, labels = batch

                images = images.to(self.args['device'])
                if self._is_ul_yolo:
                    if self.yolo_official_detection_loss:
                        from utils.bdd100k_yolo_loss import bdd100k_yolo_loss
                        with torch.cuda.amp.autocast(
                                enabled=bdd_scaler.is_enabled()):
                            loss = bdd100k_yolo_loss(
                                net, images, labels,
                                device=self.args['device'],
                                class_weights=self.class_weights,
                                focal_gamma=self.focal_gamma,
                            ).sum()
                        bdd_scaler.scale(loss).backward()
                        should_step = (
                            (batch_idx + 1) % bdd_accumulate == 0 or
                            batch_idx + 1 == len(self.ldr_train))
                        if should_step:
                            scheduler.step(step_count)
                            bdd_scaler.unscale_(optimizer)
                            clip_grad_norm_(net.parameters(), max_norm=10.0)
                            bdd_scaler.step(optimizer)
                            bdd_scaler.update()
                            optimizer.zero_grad(set_to_none=True)
                            step_count += 1
                        batch_loss.append(loss.detach().item())
                        continue
                    else:
                        loss = net.train_step(
                            images, labels,
                            device=self.args['device'],
                            class_weights=self.class_weights,
                            focal_gamma=self.focal_gamma,
                        )
                    loss = loss.sum()
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    batch_loss.append(loss.item())
                else:
                    labels = labels.to(self.args['device'])
                    if(self.args['augmentation']==True):
                        images = self.transform_train(images)
                    optimizer.zero_grad()
                    log_probs = net(images)
                    loss = self.loss_func(log_probs, labels)
                    loss.backward()
                    optimizer.step()
                    batch_loss.append(loss.item())

            if batch_loss and torch.is_tensor(batch_loss[0]):
                avg_epoch_loss = torch.stack(batch_loss).mean().item()
            else:
                avg_epoch_loss = sum(batch_loss)/len(batch_loss)
            if tqdm is not None:
                epoch_iter.set_postfix(loss=f'{avg_epoch_loss:.4f}')
            print ("Epoch No. ", epoch, "Loss " , avg_epoch_loss)
            training_loss = avg_epoch_loss


        # Rebuild the Diag Fisher tensor dictionary for non-KFAC layers.
        net.eval()

        if self._is_ul_yolo and self.yolo_official_detection_loss:
            from utils.yolo_fisher import compute_yolo_detection_fisher
            fisher_progress = lambda loader: _progress(
                loader, desc='YOLO detection-loss Fisher', total=len(loader),
                unit='batch', leave=False)
            F_kfac, F_diag = compute_yolo_detection_fisher(
                net, self.ldr_fisher, self.args['device'],
                class_weights=self.class_weights,
                focal_gamma=self.focal_gamma,
                compute_kfac=self.args.get('current_alg') == 'fedfisher_kfac',
                progress=fisher_progress,
                official_detection_loss=self.yolo_official_detection_loss,
                strict_per_sample=True,
                normalization=self.args.get(
                    'bdd100k_fisher_normalization', 'mean_diag'))
            print('[YOLO Fisher] Fine-tune complete detection loss: '
                  f'{sum(len(v) == 2 for v in F_kfac.data.values())} '
                  'Conv/Linear K-FAC blocks, '
                  f'{sum(len(v) == 1 for v in F_kfac.data.values())} '
                  f'Diag fallback blocks; full Diag parameters={F_diag.numel()}.')
            kfac_params = int(getattr(F_kfac, 'kfac_parameter_count', 0))
            fallback_params = int(getattr(
                F_kfac, 'diag_fallback_parameter_count', 0))
            total_params = max(1, int(getattr(
                F_kfac, 'total_parameter_count', F_diag.numel())))
            print('[YOLO Fisher coverage] '
                  f'KFAC parameters={kfac_params} '
                  f'({100.0 * kfac_params / total_params:.2f}%), '
                  f'Diag fallback parameters={fallback_params} '
                  f'({100.0 * fallback_params / total_params:.2f}%).')
            print('[YOLO Fisher normalization] '
                  f"mode={getattr(F_kfac, 'normalization', 'none')} "
                  f"raw_mean_diag={getattr(F_kfac, 'raw_mean_diagonal', float('nan')):.6e} "
                  f"scale={getattr(F_kfac, 'normalization_scale', 1.0):.6e}")
            component_means = getattr(F_kfac, 'loss_component_means', None)
            component_shares = getattr(F_kfac, 'loss_component_shares', None)
            if component_means is not None:
                print('[YOLO Fisher loss components] '
                      f'box/cls/dfl means={component_means} '
                      f'shares={component_shares}')
            return (parameters_to_vector(net.parameters()), net, F_kfac,
                    F_diag, training_loss)


        # Keep wrapper data synchronized before applying Fisher-vector products.
        is_complex_model = ('resnet' in self.args['model'].lower()
                            or 'yolo' in self.args['model'].lower())

        if is_complex_model:
            lc_all = LayerCollection.from_model(net)
            lc_kfac = LayerCollection.from_model(net)
            lc_diag = LayerCollection.from_model(net)

            kfac_to_remove = [l_id for l_id, l in lc_kfac.layers.items() if l.__class__.__name__ not in ['Conv2dLayer', 'LinearLayer']]
            diag_to_remove = [l_id for l_id, l in lc_diag.layers.items() if l.__class__.__name__ in ['Conv2dLayer', 'LinearLayer']]

            for l_id in kfac_to_remove: del lc_kfac.layers[l_id]
            for l_id in diag_to_remove: del lc_diag.layers[l_id]

            F_kfac_partial = FIM(model=net, loader=_progress_loader(self.ldr_train, desc='Fisher KFAC', total=len(self.ldr_train), unit='batch', leave=False), representation=PMatKFAC, device='cuda', n_output=n_c, layer_collection=lc_kfac)
            F_diag_partial = FIM(model=net, loader=_progress_loader(self.ldr_train, desc='Fisher Diag', total=len(self.ldr_train), unit='batch', leave=False), representation=PMatDiag, device='cuda', n_output=n_c, layer_collection=lc_diag)

            f_diag_partial_flat = F_diag_partial.get_diag()
            f_diag_dict = {}
            ptr = 0
            for l_id, layer in lc_diag.layers.items():
                numel = layer.numel()
                f_diag_dict[l_id] = (f_diag_partial_flat[ptr:ptr+numel], )
                ptr += numel

            class MixedFisherWrapper:
                def __init__(self, f_kfac, f_diag, f_diag_dict, lc_all, lc_kfac, lc_diag):
                    self.f_kfac = f_kfac
                    self.f_diag = f_diag
                    self.layer_collection = lc_all
                    self.lc_kfac = lc_kfac
                    self.lc_diag = lc_diag
                    self.data = {**f_diag_dict} if f_kfac is None else {**f_kfac.data, **f_diag_dict}

                def mv(self, w):
                    w_dict = w.dict_repr

                    if self.f_kfac is not None:
                        # Keep wrapper data synchronized before applying Fisher-vector products.
                        for l_id in self.lc_kfac.layers:
                            self.f_kfac.data[l_id] = tuple(self.data[l_id])

                        w_kfac_dict = {k: w_dict[k] for k in self.lc_kfac.layers if k in w_dict}
                        w_kfac = PVector(self.lc_kfac, dict_repr=w_kfac_dict)
                        v_kfac = self.f_kfac.mv(w_kfac)
                        v_dict = {**v_kfac.dict_repr}
                    else:
                        v_dict = {}

                    for l_id in self.lc_diag.layers:
                        if l_id in w_dict:
                            w_tensors = w_dict[l_id]
                            diag_tensor = self.data[l_id][0]
                            res = []
                            ptr = 0
                            for w_t in w_tensors:
                                numel = w_t.numel()
                                res.append(w_t * diag_tensor[ptr:ptr+numel].view_as(w_t))
                                ptr += numel
                            v_dict[l_id] = tuple(res)

                    for l_id in self.layer_collection.layers:
                        if l_id not in v_dict and l_id in w_dict:
                            v_dict[l_id] = tuple(torch.zeros_like(t) for t in w_dict[l_id])

                    return PVector(self.layer_collection, dict_repr=v_dict)

            F_kfac = MixedFisherWrapper(F_kfac_partial, F_diag_partial, f_diag_dict, lc_all, lc_kfac, lc_diag)
        else:
            F_kfac = FIM(model=net,
                        loader=_progress_loader(self.ldr_train, desc='Fisher KFAC', total=len(self.ldr_train), unit='batch', leave=False),
                        representation=PMatKFAC,
                        device='cuda',
                        n_output=n_c)

        F_diag = FIM(model=net,
                    loader=_progress_loader(self.ldr_train, desc='Fisher Diag', total=len(self.ldr_train), unit='batch', leave=False),
                    representation=PMatDiag,
                    device='cuda',
                    n_output=n_c)
        F_diag = F_diag.get_diag()
        vec_curr = parameters_to_vector(net.parameters())
        return vec_curr, net, F_kfac, F_diag, training_loss
