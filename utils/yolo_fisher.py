"""Detection-loss empirical Fisher representations for Ultralytics YOLO."""

from collections import OrderedDict
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parameters_to_vector

from utils.pointpillars_fisher import PointPillarsKFAC


BDD100K_MEMORY_TIME_KEY = '_bdd100k_memory_management_time'
BDD100K_DIAGNOSTIC_TIME_KEY = '_bdd100k_diagnostic_time'


def add_bdd100k_memory_management_time(args, elapsed):
    if args.get('dataset') == 'BDD100K':
        args[BDD100K_MEMORY_TIME_KEY] = (
            float(args.get(BDD100K_MEMORY_TIME_KEY, 0.0)) + float(elapsed))


def add_bdd100k_diagnostic_time(args, elapsed):
    if args.get('dataset') == 'BDD100K':
        args[BDD100K_DIAGNOSTIC_TIME_KEY] = (
            float(args.get(BDD100K_DIAGNOSTIC_TIME_KEY, 0.0)) +
            float(elapsed))


def move_bdd100k_tensor_to(tensor, device, args, non_blocking=True):
    """Move a tensor while accounting separately for BDD memory staging."""
    target = torch.device(device)
    if (tensor.device.type == target.type and
            (target.index is None or tensor.device.index == target.index)):
        return tensor
    started = time.perf_counter()
    result = tensor.to(target, non_blocking=non_blocking)
    add_bdd100k_memory_management_time(
        args, time.perf_counter() - started)
    return result


class YoloDetectionKFAC(PointPillarsKFAC):
    """Flat K-FAC/Diag representation compatible with the FL aggregator."""

    def __init__(self, model, data, blocks):
        super().__init__(model, data, blocks)
        self.is_pointpillars_kfac = False
        self.is_yolo_detection_kfac = True
        self.is_flat_kfac = True


def offload_yolo_client_artifacts(model, model_vector, fisher_kfac,
                                  fisher_diag):
    """Move completed YOLO client state out of CUDA memory in place.

    The one-shot/editing code retains every client until server aggregation.
    Keeping those full artifacts on CUDA makes memory grow linearly with the
    number of clients. CPU storage preserves the exact tensors while the
    server-side code streams one client at a time back to CUDA.
    """
    model.zero_grad(set_to_none=True)

    # Ultralytics loss objects cache device tensors and are cheap to rebuild.
    for attribute in (
            '_bdd100k_criterion', '_bdd100k_criterion_profile',
            'criterion', 'last_detection_loss_items'):
        if hasattr(model, attribute):
            delattr(model, attribute)

    model.cpu()
    model_vector = model_vector.detach().cpu()
    if fisher_diag is not None:
        fisher_diag = fisher_diag.detach().cpu()

    if fisher_kfac is not None:
        for layer_id, values in fisher_kfac.data.items():
            fisher_kfac.data[layer_id] = [
                value.detach().cpu() if torch.is_tensor(value) else value
                for value in values
            ]

    return model_vector, model, fisher_kfac, fisher_diag


def _is_supported(module):
    if isinstance(module, nn.Linear):
        return True
    return isinstance(module, nn.Conv2d) and module.groups == 1


def _activation_matrix(module, activation):
    activation = activation.detach().float()
    if isinstance(module, nn.Conv2d):
        patches = F.unfold(
            activation, kernel_size=module.kernel_size,
            dilation=module.dilation, padding=module.padding,
            stride=module.stride)
        matrix = patches.transpose(1, 2).reshape(-1, patches.shape[1])
    elif isinstance(module, nn.Linear):
        matrix = activation.reshape(-1, activation.shape[-1])
    else:
        raise TypeError(type(module).__name__)
    if module.bias is not None:
        matrix = torch.cat([
            matrix,
            torch.ones(matrix.shape[0], 1, device=matrix.device),
        ], dim=1)
    return matrix


def _gradient_matrix(output_gradient):
    gradient = output_gradient.detach().float()
    if gradient.ndim == 2:
        return gradient.reshape(-1, gradient.shape[-1])
    dimensions = [0] + list(range(2, gradient.ndim)) + [1]
    return gradient.permute(*dimensions).reshape(-1, gradient.shape[1])


def _set_detection_loss_mode(model):
    states = [(module, module.training) for module in model.modules()]
    model.train()
    # Detect must expose raw feature maps, but Fisher must not update BN buffers.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    return states


def _restore_training_modes(states):
    for module, training in states:
        module.training = training


def compute_yolo_detection_fisher(model, loader, device, class_weights=None,
                                  focal_gamma=2.0, compute_kfac=True,
                                  progress=None,
                                  official_detection_loss=False,
                                  strict_per_sample=False,
                                  normalization='none'):
    """Compute minibatch empirical Fisher from the complete YOLO loss.

    One backward pass supplies squared gradients for the full diagonal Fisher
    and Kronecker factors for supported Conv2d/Linear modules. Grouped
    convolutions and all other trainable parameters use diagonal fallback.
    """
    supported = OrderedDict(
        (name, module) for name, module in model.named_modules()
        if (compute_kfac and _is_supported(module) and
            any(parameter.requires_grad
                for parameter in module.parameters(recurse=False))))
    activations = {}
    output_gradients = {}
    handles = []

    for name, module in supported.items():
        def capture(mod, inputs, output, key=name):
            if not torch.is_tensor(output):
                return
            activations.setdefault(key, []).append(inputs[0].detach())
            output_gradients.setdefault(key, []).append(None)
            call_index = len(output_gradients[key]) - 1
            if output.requires_grad:
                output.register_hook(
                    lambda gradient, hook_key=key, index=call_index:
                    output_gradients[hook_key].__setitem__(
                        index, gradient.detach()))
        handles.append(module.register_forward_hook(capture))

    all_named_params = OrderedDict(model.named_parameters())
    named_params = OrderedDict(
        (name, parameter) for name, parameter in all_named_params.items()
        if parameter.requires_grad)
    diagonal = OrderedDict(
        (name, torch.zeros_like(parameter, device=device))
        for name, parameter in all_named_params.items())
    factor_sums = OrderedDict()
    factor_weights = OrderedDict()
    total_examples = 0
    loss_component_sum = None
    loss_component_count = 0
    states = _set_detection_loss_mode(model)
    iterable = progress(loader) if progress is not None else loader

    try:
        for images, labels in iterable:
            if strict_per_sample and int(images.shape[0]) != 1:
                raise ValueError(
                    'Strict YOLO empirical Fisher requires batch_size=1.')
            images = images.to(device, non_blocking=True)
            batch_size = int(images.shape[0])
            activations.clear()
            output_gradients.clear()
            model.zero_grad(set_to_none=True)
            if official_detection_loss:
                from utils.bdd100k_yolo_loss import bdd100k_yolo_loss
                # Native YOLO loss is batch-summed; Fisher uses a batch-mean
                # gradient so its scale does not depend on loader batch size.
                loss = bdd100k_yolo_loss(
                    model, images, labels, device=device,
                    class_weights=class_weights,
                    focal_gamma=focal_gamma).sum() / max(batch_size, 1)
                loss_items = getattr(model, 'last_detection_loss_items', None)
                if loss_items is not None:
                    items = loss_items.detach().float().reshape(-1).cpu()
                    loss_component_sum = (
                        items.clone() if loss_component_sum is None
                        else loss_component_sum + items)
                    loss_component_count += 1
            else:
                loss = model.train_step(
                    images, labels, device=device,
                    class_weights=class_weights,
                    focal_gamma=focal_gamma).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f'YOLO detection Fisher received non-finite loss: {loss.item()}')
            loss.backward()

            for name, parameter in named_params.items():
                if parameter.grad is not None:
                    diagonal[name].add_(
                        parameter.grad.detach().float().square(),
                        alpha=batch_size)

            for name, module in supported.items():
                for activation, output_gradient in zip(
                        activations.get(name, []),
                        output_gradients.get(name, [])):
                    if output_gradient is None:
                        continue
                    activation_matrix = _activation_matrix(module, activation)
                    gradient_matrix = _gradient_matrix(output_gradient)
                    a_factor = (activation_matrix.T @ activation_matrix /
                                max(activation_matrix.shape[0], 1))
                    g_factor = (gradient_matrix.T @ gradient_matrix /
                                max(gradient_matrix.shape[0], 1))
                    if name not in factor_sums:
                        factor_sums[name] = [
                            a_factor * batch_size,
                            g_factor * batch_size,
                        ]
                        factor_weights[name] = batch_size
                    else:
                        factor_sums[name][0].add_(
                            a_factor, alpha=batch_size)
                        factor_sums[name][1].add_(
                            g_factor, alpha=batch_size)
                        factor_weights[name] += batch_size
            total_examples += batch_size
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
        _restore_training_modes(states)

    denominator = float(max(total_examples, 1))
    for value in diagonal.values():
        value.div_(denominator)

    data = OrderedDict()
    blocks = []
    covered = set()
    for name, module in supported.items():
        if name not in factor_sums:
            continue
        weight = float(factor_weights[name])
        block_id = f'kfac::{name}'
        data[block_id] = [
            factor_sums[name][0] / weight,
            factor_sums[name][1] / weight,
        ]
        weight_name = f'{name}.weight' if name else 'weight'
        bias_name = None
        if module.bias is not None:
            bias_name = f'{name}.bias' if name else 'bias'
        blocks.append({
            'id': block_id, 'kind': 'kfac', 'weight': weight_name,
            'bias': bias_name,
        })
        covered.add(weight_name)
        if bias_name is not None:
            covered.add(bias_name)

    for name in all_named_params:
        if name in covered:
            continue
        block_id = f'diag::{name}'
        data[block_id] = [diagonal[name].reshape(-1)]
        blocks.append({'id': block_id, 'kind': 'diag', 'params': [name]})

    diagonal_vector = parameters_to_vector([
        diagonal[name].reshape_as(parameter)
        for name, parameter in all_named_params.items()
    ]).detach()
    if normalization not in {'none', 'mean_diag'}:
        raise ValueError(
            f'Unknown YOLO Fisher normalization {normalization!r}.')
    raw_mean_diagonal = float(diagonal_vector.double().mean())
    normalization_scale = 1.0
    if normalization == 'mean_diag':
        normalization_scale = 1.0 / max(raw_mean_diagonal, 1e-12)
        diagonal_vector.mul_(normalization_scale)
        for block in blocks:
            values = data[block['id']]
            if block['kind'] == 'kfac':
                # A kron (scale * G) scales the complete K-FAC block while
                # preserving its activation/output geometry.
                values[1].mul_(normalization_scale)
            else:
                values[0].mul_(normalization_scale)
    fisher = YoloDetectionKFAC(model, data, blocks)
    fisher.kfac_parameter_count = sum(
        all_named_params[name].numel() for name in covered)
    fisher.diag_fallback_parameter_count = sum(
        parameter.numel() for name, parameter in all_named_params.items()
        if name not in covered)
    fisher.total_parameter_count = sum(
        parameter.numel() for parameter in all_named_params.values())
    fisher.raw_mean_diagonal = raw_mean_diagonal
    fisher.normalization_scale = normalization_scale
    fisher.normalization = normalization
    if loss_component_sum is not None and loss_component_count > 0:
        component_means = loss_component_sum / loss_component_count
        component_shares = component_means / component_means.sum().clamp_min(1e-12)
        fisher.loss_component_means = [
            round(float(value), 6) for value in component_means]
        fisher.loss_component_shares = [
            round(float(value), 6) for value in component_shares]
    return fisher, diagonal_vector
