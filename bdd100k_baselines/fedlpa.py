"""Detection-aware FedLPA layer-wise posterior aggregation for YOLOv8."""

from __future__ import annotations

import copy
import math
from typing import Callable, Dict, Sequence, Tuple

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from .common import ClientArtifact, ExperimentContext, average_buffers


def _cg_matrix_solve(
    operator: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    initial: torch.Tensor,
    iterations: int,
    tolerance: float,
) -> Tuple[torch.Tensor, float, int]:
    """Conjugate-gradient solve for a self-adjoint K-FAC matrix operator."""
    estimate = initial.clone()
    residual = rhs - operator(estimate)
    direction = residual.clone()
    residual_sq = torch.sum(residual * residual)
    rhs_norm = torch.linalg.vector_norm(rhs).clamp_min(1e-12)
    relative = float(torch.sqrt(residual_sq) / rhs_norm)
    if relative <= tolerance:
        return estimate, relative, 0
    completed = 0
    for completed in range(1, iterations + 1):
        transformed = operator(direction)
        denominator = torch.sum(direction * transformed).clamp_min(1e-20)
        step = residual_sq / denominator
        estimate.add_(direction, alpha=float(step))
        residual.add_(transformed, alpha=-float(step))
        next_residual_sq = torch.sum(residual * residual)
        relative = float(torch.sqrt(next_residual_sq) / rhs_norm)
        if not math.isfinite(relative):
            raise FloatingPointError("FedLPA CG produced a non-finite residual.")
        if relative <= tolerance:
            break
        direction.mul_(float(next_residual_sq / residual_sq)).add_(residual)
        residual_sq = next_residual_sq
    return estimate, relative, completed


def aggregate_fedlpa(
    ctx: ExperimentContext,
    artifacts: Sequence[ClientArtifact],
    weights: Sequence[float],
    coordinator: float = 0.0001,
    damping: float = 1e-6,
    cg_iterations: int = 100,
    cg_tolerance: float = 1e-5,
    solver_device: str = "cpu",
) -> Tuple[torch.nn.Module, float]:
    """Solve the FedLPA posterior equation independently for every layer.

    For each K-FAC layer this solves

        sum_k p_k G_k M A_k = sum_k p_k G_k M_k A_k

    with conjugate gradients.  Unsupported/grouped-convolution parameters use
    their diagonal empirical Fisher and BatchNorm buffers use weighted means.
    """
    if not artifacts or len(artifacts) != len(weights):
        raise ValueError("FedLPA needs one weight per client artifact.")
    if any(item.fisher_kfac is None for item in artifacts):
        raise ValueError("FedLPA requires raw K-FAC artifacts.")
    if not 0 <= coordinator < 1:
        raise ValueError("FedLPA coordinator must be in [0, 1).")
    if damping <= 0 or cg_iterations <= 0 or cg_tolerance <= 0:
        raise ValueError("FedLPA damping/CG settings must be positive.")

    if solver_device not in {"cpu", "cuda"}:
        raise ValueError("FedLPA solver_device must be cpu or cuda.")
    if solver_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("FedLPA CUDA solve requested without CUDA.")
    # CPU is the safe default: retaining every client's YOLOv8s K-FAC
    # factors on CUDA would make peak memory grow linearly with client count.
    device = torch.device(solver_device)
    local_vectors = [item.vector.to(device).float() for item in artifacts]
    aggregate = torch.zeros_like(local_vectors[0])
    for weight, vector in zip(weights, local_vectors):
        aggregate.add_(vector, alpha=float(weight))

    reference = artifacts[0].fisher_kfac
    layout: Dict[str, Tuple[int, int, Tuple[int, ...]]] = {
        name: (start, end, tuple(shape))
        for name, start, end, shape in reference.param_layout
    }
    regularizer = math.sqrt(1.0 - coordinator)
    # Count one shared state_dict broadcast and the selected clients' uploads
    # of A, G and G@M@A for each layer.
    state_dict_values = sum(
        tensor.numel() for tensor in ctx.initial_model.state_dict().values())
    communicated_values = state_dict_values

    for block_index, block in enumerate(reference.blocks, start=1):
        block_id = block["id"]
        local_values = [item.fisher_kfac.data[block_id]
                        for item in artifacts]
        communicated_values += sum(value.numel() for values in local_values
                                   for value in values)

        if block["kind"] == "diag":
            transformed_values = 0
            for parameter_name in block["params"]:
                start, end, _ = layout[parameter_name]
                transformed_values += end - start
                numerator = torch.zeros(end - start, device=device)
                denominator = torch.zeros(end - start, device=device)
                for weight, values, vector in zip(
                        weights, local_values, local_vectors):
                    diagonal = values[0].to(device).float()
                    denominator.add_(diagonal, alpha=float(weight))
                    numerator.add_(diagonal * vector[start:end],
                                   alpha=float(weight))
                stable = denominator > damping
                solved = aggregate[start:end].clone()
                solved[stable] = numerator[stable] / denominator[stable]
                aggregate[start:end] = solved
            communicated_values += transformed_values * len(artifacts)
            continue

        weight_name = block["weight"]
        start, end, shape = layout[weight_name]
        rows = shape[0]
        columns = (end - start) // rows
        local_matrices = [vector[start:end].reshape(rows, columns)
                          for vector in local_vectors]
        bias_name = block.get("bias")
        if bias_name is not None:
            bias_start, bias_end, _ = layout[bias_name]
            local_matrices = [
                torch.cat([matrix, vector[bias_start:bias_end, None]], dim=1)
                for matrix, vector in zip(local_matrices, local_vectors)
            ]
        communicated_values += local_matrices[0].numel() * len(artifacts)
        matrices = []
        factors = []
        for values, matrix in zip(local_values, local_matrices):
            if len(values) != 2:
                raise RuntimeError(f"FedLPA block {block_id} is not K-FAC.")
            a_factor = values[0].to(device).float()
            g_factor = values[1].to(device).float()
            factors.append((a_factor, g_factor))
            matrices.append(matrix)

        def regularized_product(
                matrix: torch.Tensor,
                a_factor: torch.Tensor,
                g_factor: torch.Tensor) -> torch.Tensor:
            # (G + rI) M (A + rI), expanded to avoid allocating one large
            # identity matrix per client and factor.
            g_matrix = g_factor @ matrix
            matrix_a = matrix @ a_factor
            return (g_matrix @ a_factor + regularizer * g_matrix +
                    regularizer * matrix_a +
                    (regularizer * regularizer) * matrix)

        rhs = torch.zeros_like(matrices[0])
        initial = torch.zeros_like(matrices[0])
        for weight, matrix, (a_factor, g_factor) in zip(
                weights, matrices, factors):
            rhs.add_(regularized_product(matrix, a_factor, g_factor),
                     alpha=float(weight))
            initial.add_(matrix, alpha=float(weight))
        # Damping stabilizes the linear solve without pulling the posterior
        # toward zero; its prior centre is the weighted FedAvg initialization.
        rhs.add_(initial, alpha=damping)

        def operator(matrix: torch.Tensor) -> torch.Tensor:
            result = damping * matrix
            for probability, (a_factor, g_factor) in zip(weights, factors):
                result = result + float(probability) * (
                    regularized_product(matrix, a_factor, g_factor))
            return result

        solved, residual, completed = _cg_matrix_solve(
            operator, rhs, initial, cg_iterations, cg_tolerance)
        print(f"[FedLPA YOLO] block={block_index}/{len(reference.blocks)} "
              f"id={block_id} cg_steps={completed} residual={residual:.3e}")
        aggregate[start:end] = solved[:, :columns].reshape(-1)
        if bias_name is not None:
            aggregate[bias_start:bias_end] = solved[:, -1]
        del matrices, factors, rhs, initial, solved

    if not torch.isfinite(aggregate).all():
        raise FloatingPointError("FedLPA produced non-finite parameters.")
    model = copy.deepcopy(ctx.initial_model).to(ctx.device)
    vector_to_parameters(aggregate.to(ctx.device), model.parameters())
    average_buffers(model, [item.model for item in artifacts], weights)
    model.eval()
    communication_mb = communicated_values * 32 / (8.0 * 1024.0 * 1024.0)
    return model, float(communication_mb)
