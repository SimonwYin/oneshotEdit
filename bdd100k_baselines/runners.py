"""Experiment orchestration for additive BDD100K baseline entry points."""

from __future__ import annotations

import time
from typing import Any, Dict, Sequence

import torch

from .common import (
    ExperimentContext,
    aggregate_fedfisher,
    client_weights,
    evaluate,
    parameter_megabytes,
    select_clients,
    train_client,
    train_clients,
    write_results,
)
from .dense_yolo import aggregate_dense
from .fedlpa import aggregate_fedlpa
from .legacy_costs import (
    fp32_payload_mb,
    parallel_round_seconds,
    retrain_fisher_mb,
)


def _evaluate_on_device(
    ctx: ExperimentContext,
    model: torch.nn.Module,
) -> Dict[str, Any]:
    """Evaluate a possibly CPU-offloaded client model, preserving its device."""
    try:
        original_device = next(model.parameters()).device
    except StopIteration:
        original_device = torch.device("cpu")
    model.to(ctx.device)
    metrics = evaluate(ctx, model, split="test")
    model.to(original_device)
    if ctx.device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def _timed_training(
    ctx: ExperimentContext,
    client_ids: Sequence[int],
    evaluate_locals: bool = False,
    **kwargs: Any,
):
    """Time the legacy local phase, optionally including client test passes."""
    started = time.time()
    local_metrics: Dict[int, Dict[str, Any]] = {}
    if not evaluate_locals:
        artifacts = train_clients(ctx, client_ids, **kwargs)
    else:
        from utils.yolo_fisher import offload_yolo_client_artifacts

        artifacts = []
        for ordinal, client_id in enumerate(client_ids, start=1):
            print(f"[BDD baseline] client {client_id} "
                  f"({ordinal}/{len(client_ids)})")
            artifact = train_client(
                ctx, client_id, offload_artifacts=False, **kwargs)
            local_metrics[artifact.client_id] = _evaluate_on_device(
                ctx, artifact.model)
            if artifact.fisher_kfac is not None:
                (artifact.vector, artifact.model, artifact.fisher_kfac,
                 artifact.fisher_diag) = offload_yolo_client_artifacts(
                    artifact.model, artifact.vector, artifact.fisher_kfac,
                    artifact.fisher_diag)
            else:
                artifact.model.cpu()
            artifacts.append(artifact)
            if ctx.device.type == "cuda":
                torch.cuda.empty_cache()
    elapsed = time.time() - started
    return artifacts, elapsed, local_metrics


def run_oneshot(ctx: ExperimentContext, options: Any) -> Dict[str, Any]:
    baseline = "fedfisher_kfac" if options.baseline == "fedfisher" else options.baseline
    active = list(range(len(ctx.client_datasets)))
    selected = select_clients(ctx, active, options.rho)
    weighting = "data" if baseline == "fedlpa" else options.client_weighting
    weights = client_weights(ctx, selected, weighting)
    need_fisher = baseline if baseline in {"fedfisher_kfac", "fedfisher_diag"} else None
    normalization = None
    if baseline == "fedlpa":
        need_fisher = "fedlpa"
        normalization = "none"

    artifacts, local_seconds, local_metrics = _timed_training(
        ctx, selected, need_fisher=need_fisher,
        fisher_normalization=normalization, evaluate_locals=True)
    aggregate_started = time.time()
    if baseline in {"fedfisher_kfac", "fedfisher_diag"}:
        model, communication_mb = aggregate_fedfisher(
            ctx, artifacts, weights, baseline)
    elif baseline == "fedlpa":
        model, communication_mb = aggregate_fedlpa(
            ctx, artifacts, weights,
            coordinator=options.fedlpa_coordinator,
            damping=options.fedlpa_damping,
            cg_iterations=options.fedlpa_cg_iterations,
            cg_tolerance=options.fedlpa_cg_tolerance,
            solver_device=options.fedlpa_solver_device,
        )
    elif baseline == "dense":
        model, communication_mb = aggregate_dense(
            ctx, artifacts, weights,
            epochs=options.dense_epochs,
            synthesis_steps=options.dense_synthesis_steps,
            synthesis_batch_size=options.dense_batch_size,
            synthesis_resolution=options.dense_synthesis_resolution,
            latent_dim=options.dense_latent_dim,
            generator_lr=options.dense_generator_lr,
            student_lr=options.dense_student_lr,
            temperature=options.dense_temperature,
            bn_weight=options.dense_bn_weight,
            one_hot_weight=options.dense_one_hot_weight,
            adversarial_weight=options.dense_adversarial_weight,
            tv_weight=options.dense_tv_weight,
            box_weight=options.dense_box_weight,
            class_weight=options.dense_class_weight,
            dfl_weight=options.dense_dfl_weight,
        )
    else:
        raise ValueError(baseline)
    model_mb = parameter_megabytes(model)
    if baseline == "fedlpa":
        broadcast_mb = fp32_payload_mb(sum(
            tensor.numel() for tensor in ctx.initial_model.state_dict().values()))
        aggregate_upload_mb = float(communication_mb) - broadcast_mb
    else:
        broadcast_mb = model_mb
        aggregate_upload_mb = float(communication_mb)
        communication_mb = retrain_fisher_mb(aggregate_upload_mb, broadcast_mb)
    aggregate_seconds = time.time() - aggregate_started
    time_divisor = len(active) if baseline == "fedlpa" else len(selected)
    local_work = (
        "serial_local_train_fisher_tests"
        if need_fisher is not None else "serial_local_train_tests")
    parallel_time = parallel_round_seconds(
        local_seconds, time_divisor, aggregate_seconds)
    metrics = evaluate(ctx, model, split="test")
    result = {
        "task": "F-SOSA-baseline",
        "baseline": baseline,
        "cost_accounting": "single_broadcast_per_round",
        "selected_clients": selected,
        "client_weights": weights,
        "client_weighting": weighting,
        "local_training_seconds_serial": local_seconds,
        "local_training_seconds_parallel_estimate": local_seconds / time_divisor,
        "aggregation_seconds": aggregate_seconds,
        "communication_mb": communication_mb,
        "parallel_time_seconds": parallel_time,
        "sum_comm": communication_mb,
        "sum_time": parallel_time,
        "aggregation_upload_mb": aggregate_upload_mb,
        "model_broadcast_mb": broadcast_mb,
        "model_payload_mb": model_mb,
        "local_metrics": local_metrics,
        "legacy_cost": {
            "source": ("main.py one-shot accounting" if baseline != "fedlpa"
                       else "FedLPA/experiments_our.py accounting"),
            "time_formula": (
                f"aggregation + {local_work} / M"
                if baseline == "fedlpa"
                else f"aggregation + {local_work} / P"),
            "communication_formula": (
                "aggregator_upload + FP32_model"
                if baseline in {"fedfisher_kfac", "fedfisher_diag"}
                else "(P+1)*FP32_model"
                if baseline == "dense"
                else "sum_clients_layers(A+G+GMA)*FP32 + state_dict*FP32"
            ),
            "P": len(selected),
            "M": len(active),
        },
        "legacy_accumulate": {
            "test_acc": [float(metrics.get("mAP50", 0.0))],
            "sum_comm": [float(communication_mb)],
            "sum_time": [float(parallel_time)],
        },
        "metrics": metrics,
        "mia": "not_applicable_to_detection",
    }
    write_results(options.output_dir, options.run_name, result)
    return result
