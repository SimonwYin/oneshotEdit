import torch
import time
from nngeometry.metrics import FIM
from nngeometry.object import PMatKFAC, PMatDiag, PVector, PMatBlockDiag, PMatEKFAC
import numpy as np
import copy
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from nngeometry.layercollection import LayerCollection
from utils.yolo_fisher import (
    add_bdd100k_diagnostic_time,
    move_bdd100k_tensor_to,
)

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _progress(iterable, **kwargs):
    if tqdm is None:
        return iterable
    return tqdm(iterable, dynamic_ncols=True, ascii=True, **kwargs)

# Models that require ASDL for Fisher computation (complex architectures)


### Quantizing each layer of a neural network
def quantize_layer(v, model, s):
    v_copy = v.clone().detach()
    count_prev = 0
    for parameter in model.parameters():
        x = torch.numel(parameter)
        v_copy[count_prev:count_prev + x] = quantize(v[count_prev:count_prev+x],s)
        count_prev += x

    return v_copy


## For quantizing tensor up to 2**(s+1) bits
def quantize(A,s):

    levels = 2**(s)-1
    d1=0
    m = torch.max(torch.abs(A))

    # 修复除零异常：如果张量全为0，直接返回零张量，避免 0/0=NaN 导致模型参数崩溃
    if m == 0:
        return torch.zeros_like(A)

    C = A/m
    C_1 = torch.round(levels*C)
    C_2 = m*C_1/levels
    return C_2


### Compressing a matrix using both quantization and low-rank decomposition
def compress_mat(A, s_quant, s_svd):

    A_svd = torch.linalg.svd(A)
    b = A.shape[0]
    U = quantize(A_svd[0][:,0:s_svd],s_quant)
    S = quantize(A_svd[1][0:s_svd], s_quant)
    V = quantize(A_svd[2][0:s_svd], s_quant)
    A_low_rank = torch.mm(torch.mm(U,torch.diag(S)),V)

    return A_low_rank






def compress_fisher_kfac(args,F_kfac_list_org,models,model_vectors,dataset_train,p):

    if (F_kfac_list_org and
            (getattr(F_kfac_list_org[0], 'is_pointpillars_kfac', False) or
             getattr(F_kfac_list_org[0], 'is_yolo_detection_kfac', False))):
        from utils.pointpillars_fisher import (
            QuantizedLowRankPointPillarsMatrix,
            QuantizedPointPillarsTensor,
        )

        n = len(F_kfac_list_org)
        d = model_vectors[0].numel()
        d1 = sum(sum(t.numel() for t in values)
                 for values in F_kfac_list_org[0].data.values())
        # Match the generic CNN/ResNet target: 16-bit model plus a Fisher
        # payload no larger than 16*d bits, i.e. about one FP32 model/client.
        fisher_budget_bits = 16 * d
        dense_diag_bits = 0
        matrix_shapes = []
        for values in F_kfac_list_org[0].data.values():
            if len(values) == 2:
                matrix_shapes.extend(
                    (int(value.shape[0]), int(value.shape[1]))
                    for value in values)
            else:
                dense_diag_bits += values[0].numel() * 8 + 32

        def low_rank_bits(rank):
            total = dense_diag_bits
            for rows, cols in matrix_shapes:
                local_rank = min(rank, rows, cols)
                total += (rows * local_rank + local_rank +
                          local_rank * cols) * 8 + 3 * 32
            return total

        max_rank = max((min(shape) for shape in matrix_shapes), default=1)
        lo, hi, selected_rank = 1, max_rank, 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if low_rank_bits(mid) <= fisher_budget_bits:
                selected_rank = mid
                lo = mid + 1
            else:
                hi = mid - 1

        fisher_list, grad_avg = [], None
        fvp_cosines, fvp_relative_errors = [], []
        is_yolo_kfac = getattr(
            F_kfac_list_org[0], 'is_yolo_detection_kfac', False)
        work_device = torch.device(args['device']) if is_yolo_kfac else None
        diversity_enabled = bool(
            is_yolo_kfac and args.get('bdd100k_fisher_diagnostics', True)
            and n > 1)
        diversity_probe = None
        normalized_fvp_sum = None
        diversity_norms = []
        diversity_rayleigh = []
        if diversity_enabled:
            diagnostic_started = time.perf_counter()
            generator = torch.Generator(device=work_device)
            generator.manual_seed(20260721)
            diversity_probe = torch.empty(
                d, device=work_device, dtype=torch.float32)
            diversity_probe.bernoulli_(0.5, generator=generator)
            diversity_probe.mul_(2.0).sub_(1.0).div_(np.sqrt(d))
            normalized_fvp_sum = torch.zeros_like(diversity_probe)
            add_bdd100k_diagnostic_time(
                args, time.perf_counter() - diagnostic_started)
        for i in _progress(range(n), desc='Compress KFAC Fisher', unit='client'):
            fisher = copy.deepcopy(F_kfac_list_org[i])
            for layer_id, values in fisher.data.items():
                if len(values) == 2:
                    compressed = []
                    for value in F_kfac_list_org[i].data[layer_id]:
                        work_value = (move_bdd100k_tensor_to(
                                      value, work_device, args)
                                      if work_device is not None else value)
                        rank = min(selected_rank, work_value.shape[0],
                                   work_value.shape[1])
                        u, s, vh = torch.linalg.svd(
                            work_value, full_matrices=False)
                        compressed.append(QuantizedLowRankPointPillarsMatrix(
                            u[:, :rank], s[:rank], vh[:rank, :]))
                        del work_value, u, s, vh
                    fisher.data[layer_id] = compressed
                else:
                    diag_value = F_kfac_list_org[i].data[layer_id][0]
                    if work_device is not None:
                        diag_value = move_bdd100k_tensor_to(
                            diag_value, work_device, args)
                    fisher.data[layer_id] = [
                        QuantizedPointPillarsTensor.from_tensor(
                            diag_value)]
                    del diag_value
            fisher_list.append(fisher)
            model_vector_source = model_vectors[i]
            if work_device is not None:
                model_vector_source = move_bdd100k_tensor_to(
                    model_vector_source, work_device, args)
            model_vector = quantize_layer(
                model_vector_source, models[0], 15)
            compressed_product = fisher.mv_flat(model_vector)
            if is_yolo_kfac:
                diagnostic_started = time.perf_counter()
                raw_product = F_kfac_list_org[i].mv_flat(model_vector)
                denominator = (
                    raw_product.norm() * compressed_product.norm()
                ).clamp_min(1e-12)
                cosine = torch.dot(
                    raw_product, compressed_product) / denominator
                relative_error = (
                    (compressed_product - raw_product).norm() /
                    raw_product.norm().clamp_min(1e-12))
                fvp_cosines.append(float(cosine))
                fvp_relative_errors.append(float(relative_error))
                del raw_product
                add_bdd100k_diagnostic_time(
                    args, time.perf_counter() - diagnostic_started)
            if diversity_enabled:
                diagnostic_started = time.perf_counter()
                probe_product = fisher.mv_flat(diversity_probe)
                product_norm = probe_product.norm().clamp_min(1e-12)
                normalized_fvp_sum.add_(probe_product / product_norm)
                diversity_norms.append(float(product_norm))
                diversity_rayleigh.append(float(torch.dot(
                    diversity_probe, probe_product)))
                del probe_product, product_norm
                add_bdd100k_diagnostic_time(
                    args, time.perf_counter() - diagnostic_started)
            contribution = compressed_product.__rmul__(1 / p[i])
            grad_avg = contribution if grad_avg is None else grad_avg + contribution
            del (model_vector_source, model_vector, compressed_product,
                 contribution)

        if fvp_cosines:
            print('[YOLO KFAC compression fidelity] '
                  f'FVP cosine mean/min={np.mean(fvp_cosines):.6f}/'
                  f'{np.min(fvp_cosines):.6f} '
                  f'relative_error mean/max='
                  f'{np.mean(fvp_relative_errors):.6e}/'
                  f'{np.max(fvp_relative_errors):.6e}')
        if diversity_enabled:
            diagnostic_started = time.perf_counter()
            mean_pairwise_cosine = float(
                (normalized_fvp_sum.square().sum() - n) /
                max(n * (n - 1), 1))
            norm_mean = max(float(np.mean(diversity_norms)), 1e-12)
            rayleigh_mean = max(
                abs(float(np.mean(diversity_rayleigh))), 1e-12)
            print('[YOLO KFAC client diversity] common-probe FVP '
                  f'mean_pairwise_cosine={mean_pairwise_cosine:.6f} '
                  f'norm_cv={np.std(diversity_norms) / norm_mean:.6f} '
                  f'rayleigh_cv='
                  f'{np.std(diversity_rayleigh) / rayleigh_mean:.6f}')
            del diversity_probe, normalized_fvp_sum
            add_bdd100k_diagnostic_time(
                args, time.perf_counter() - diagnostic_started)

        fisher_bits = sum(
            value.communication_bits()
            for values in fisher_list[0].data.values() for value in values)
        total_comm = n * (fisher_bits + 16 * d) / (8 * 1024 * 1024)
        raw_ratio = (d1 + d) / d
        compressed_ratio = (fisher_bits + 16 * d) / (32 * d)
        # Keep these labels identical to the CNN/ResNet18 KFAC branch so
        # experiment logs can be parsed and compared uniformly.
        print('Ratio of parameters in Fisher KFAC to Vanilla Avg.', raw_ratio)
        print('Ratio after compression', compressed_ratio)
        compression_name = ('YOLO detection KFAC compression'
                            if getattr(F_kfac_list_org[0],
                                       'is_yolo_detection_kfac', False)
                            else 'PointPillars KFAC compression')
        print(f'[{compression_name}] '
              f'rank={selected_rank} fisher={fisher_bits / (8 * 1024 * 1024):.4f} MB '
              f'model_fp16={16 * d / (8 * 1024 * 1024):.4f} MB '
              f'ratio_after_compression={compressed_ratio:.4f}')
        return fisher_list, grad_avg, total_comm

    F_kfac_list = []
    n = len(F_kfac_list_org)
    d = parameters_to_vector(models[0].parameters()).numel()
    d1 = 0
    total_comm_comp = 0    # 压缩量化k-fac list与模型权重的总通信开销


    for i in range(n):
        ind = np.random.choice(len(dataset_train[i]), 1)
        dataset_train_subset = torch.utils.data.Subset(dataset_train[i], ind)
        data_loader = DataLoader(dataset_train_subset, batch_size=args['bs'], shuffle=True)

        models[i].eval()
        # 让 yolo 也加入这个判断分支
        # is_complex_model = 'resnet' in args.get('model', '').lower() or 'yolo' in args.get('model', '').lower()
        is_complex_model = ('resnet' in args.get('model', '').lower()
                        or 'yolo' in args.get('model', '').lower())

        if is_complex_model:
            # ----------------------------------------------------------
            # MINIMAL FIX for nuScenes/YOLO path:
            # The original code below recomputed F_kfac_partial and
            # F_diag_partial from 1 random sample (almost-zero Fisher),
            # which collapsed the global model to mAP=0%.
            #
            # Fix: deep-copy the training Fisher from F_kfac_list_org[i]
            # (which was computed over the full local dataset in
            # train_model.py) and reuse its layer_collections.
            # No other branches are touched, so other datasets are
            # completely unaffected.
            # ----------------------------------------------------------
            orig = F_kfac_list_org[i]

            # Deep-copy the PMatKFAC and PMatDiag so that mutating
            # .data later (compression) does not poison the original
            # training Fisher that the caller may still need.
            f_kfac_dc = copy.deepcopy(orig.f_kfac)
            f_diag_dc = copy.deepcopy(orig.f_diag)

            # CRITICAL: also deep-copy the KFAC block tensors inside
            # .data, otherwise f_kfac_dc.data still aliases the same
            # tensors as orig.f_kfac.data and the compression loop
            # would still mutate the training Fisher.
            for l_id in f_kfac_dc.data.keys():
                f_kfac_dc.data[l_id] = tuple(
                    t.clone().detach() if isinstance(t, torch.Tensor) else t
                    for t in f_kfac_dc.data[l_id]
                )

            # Rebuild the diag layer dict from the deep-copied diag.
            lc_all  = orig.layer_collection
            lc_kfac = orig.lc_kfac
            lc_diag = orig.lc_diag

            f_diag_dc_flat = f_diag_dc.get_diag()
            f_diag_dict = {}
            ptr = 0
            for l_id, layer in lc_diag.layers.items():
                numel = layer.numel()
                f_diag_dict[l_id] = (f_diag_dc_flat[ptr:ptr+numel].clone().detach(), )
                ptr += numel

            class MixedFisherWrapper:
                def __init__(self, f_kfac, f_diag, f_diag_dict, lc_all, lc_kfac, lc_diag):
                    self.f_kfac = f_kfac
                    self.f_diag = f_diag
                    self.layer_collection = lc_all
                    self.lc_kfac = lc_kfac
                    self.lc_diag = lc_diag
                    self.data = {**f_kfac.data, **f_diag_dict}

                def mv(self, w):
                    w_dict = w.dict_repr

                    # 【核心修复】：同步真实数据引用
                    for l_id in self.lc_kfac.layers:
                        self.f_kfac.data[l_id] = tuple(self.data[l_id])

                    w_kfac_dict = {k: w_dict[k] for k in self.lc_kfac.layers if k in w_dict}
                    w_kfac = PVector(self.lc_kfac, dict_repr=w_kfac_dict)
                    v_kfac = self.f_kfac.mv(w_kfac)
                    v_dict = {**v_kfac.dict_repr}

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

            F_kfac = MixedFisherWrapper(f_kfac_dc, f_diag_dc, f_diag_dict,
                                        lc_all, lc_kfac, lc_diag)
        else:
            F_kfac = FIM(model=models[i],loader=data_loader, representation=PMatKFAC,device='cuda',
                        variant='classif_logits', n_output=args['n_c'])

        if i == 0:
            for layer_id in F_kfac.data.keys():
                if len(F_kfac.data[layer_id]) == 2:
                    d1 = d1 + torch.numel(F_kfac.data[layer_id][0]) + torch.numel(F_kfac.data[layer_id][1])
                else:
                    d1 = d1 + torch.numel(F_kfac.data[layer_id][0])

        F_kfac_list.append(F_kfac)

    # -------------------------------------------------------------------------
    # Compression starts here — identical logic for both backends.
    # The downstream code only accesses .data dict and .mv() method, which
    # both backends provide via the adapter.
    # -------------------------------------------------------------------------
    for i in _progress(range(n), desc='Compress KFAC Fisher', unit='client'):

        print(i)
        F_kfac = F_kfac_list[i]
        F_kfac_org = F_kfac_list_org[i]

        r1 = 0
        if i == 0:
            print("Ratio of parameters in Fisher KFAC to Vanilla Avg.", (d1+d)/d)

        quant_comp = 4
        svd_comp = (d1/quant_comp)/((d/2))
        s_quant = int(32/quant_comp)

        if i == 0:
            for layer_id in F_kfac.data.keys():
                if len(F_kfac.data[layer_id]) == 2:
                    b1 = F_kfac.data[layer_id][0].shape[0]
                    b2 = F_kfac.data[layer_id][1].shape[0]
                    r1 = r1 + 2*b1 + 2*b2 + 2
                else:
                    b1 = F_kfac.data[layer_id][0].shape[0]
                    r1 = r1 + b1 + 1

            s_svd = int((d1)/(svd_comp*r1))
            d_new = 0
            for layer_id in F_kfac.data.keys():
                if len(F_kfac.data[layer_id]) == 2:
                    b1 = F_kfac.data[layer_id][0].shape[0]
                    b2 = F_kfac.data[layer_id][1].shape[0]
                    d_new = d_new + 2*b1*min(b1,s_svd)*(s_quant+1) + 2*b2*min(b2,s_svd)*(s_quant+1) \
                            + min(b1,s_svd)*(s_quant+1) + min(b2,s_svd)*(s_quant+1) + 6*32
                else:
                    b1 = F_kfac.data[layer_id][0].shape[0]
                    d_new = d_new + b1 * (s_quant + 1) + 32

            print("Ratio after compression", (d_new+16*d)/(32*d))    ### We aim to get this ratio close to 1

        for layer_id in F_kfac.data.keys():

            F_kfac.data[layer_id] = list(F_kfac.data[layer_id])
            if len(F_kfac.data[layer_id]) == 2:
                F_kfac.data[layer_id][0] = compress_mat(F_kfac_org.data[layer_id][0], s_quant, s_svd)
                F_kfac.data[layer_id][1] = compress_mat(F_kfac_org.data[layer_id][1], s_quant, s_svd)
            else:
                F_kfac.data[layer_id][0] = quantize(F_kfac_org.data[layer_id][0], s_quant)

        # Quantizing the model
        model_vector_quantized = quantize_layer(model_vectors[i], models[0], 15)
        model_proxy = copy.deepcopy(models[0])
        vector_to_parameters(model_vector_quantized, model_proxy.parameters())

        v_base_model = PVector.from_model(model_proxy)

        v = F_kfac.mv(v_base_model)
        v = v.__rmul__(1/p[i])

        if i == 0:
            grad_avg = v
        else:
            grad_avg = grad_avg.__add__(v)

    total_comm_comp = total_comm_comp + n * (d_new+16*d) / (8*1024*1024)   # 计算kfac和模型的总通信开销

    return F_kfac_list, grad_avg, total_comm_comp
