"""Method adapters for the shared classification editing protocol."""

import copy
from dataclasses import asdict
import math
from pathlib import Path
import random
import shutil
import statistics
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from utils.editing import apply_atomic_subsample_edit, participant_count

from .core import (
    ArtifactStore,
    BenchmarkConfig,
    RoundCost,
    aggregate_diag_fisher,
    build_model,
    evaluate_state,
    initial_model_state,
    model_payload_mb,
    server_validation_dataset,
    stable_seed,
    train_fedavg_round,
    train_fisher_clients,
)
from .data import ClassificationData
from .protocol import EditProtocol


UNLEARNING_METHODS = ("retrain", "federaser", "fedrr", "fats_cu", "f_sosa_u")
INCREMENTAL_METHODS = ("retrain", "fine_tuning", "f_sosa_i")


def canonical_method(name: str) -> str:
    key = str(name).strip().replace("-", "_").lower()
    aliases = {
        "finetuning": "fine_tuning",
        "fine_tune": "fine_tuning",
        "fats": "fats_cu",
        "fsosa_u": "f_sosa_u",
        "fsosau": "f_sosa_u",
        "fsosa_i": "f_sosa_i",
        "fsosai": "f_sosa_i",
    }
    return aliases.get(key, key)


def _select(active: Sequence[int], rho: float, rng: random.Random) -> List[int]:
    count = participant_count(rho, len(active))
    return rng.sample(list(active), count)


def _apply_request(active: List[int], request) -> List[int]:
    updated = list(active)
    for client_id in request.exited:
        if client_id not in updated:
            raise ValueError(f"Cannot exit inactive client {client_id}.")
        updated.remove(client_id)
    for client_id in request.entered:
        if client_id in updated:
            raise ValueError(f"Cannot enter active client {client_id}.")
        updated.append(client_id)
    if not updated:
        raise ValueError("An edit cannot remove every active client.")
    return updated


def _state_vector(config: BenchmarkConfig,
                  state: Dict[str, torch.Tensor]) -> torch.Tensor:
    model = build_model(config, state=state, device=torch.device("cpu"))
    return parameters_to_vector(model.parameters()).detach().cpu()


def _state_with_vector(config: BenchmarkConfig,
                       state: Dict[str, torch.Tensor],
                       vector: torch.Tensor) -> Dict[str, torch.Tensor]:
    model = build_model(config, state=state, device=torch.device("cpu"))
    vector_to_parameters(vector, model.parameters())
    return {key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()}


def _federaser_calibrate(config: BenchmarkConfig,
                         old_local_mean: torch.Tensor,
                         old_global_state: Dict[str, torch.Tensor],
                         new_global_state: Dict[str, torch.Tensor],
                         new_local_mean) -> Dict[str, torch.Tensor]:
    """Detection-safe form of the legacy FedEraser calibration.

    Client IDs, rather than list positions, align old and new survivors.
    Integer BN buffers stay at the newly retrained global state.  The zero
    direction guard prevents the legacy 0/0 NaN when FedAvg equals the local
    mean exactly.
    """
    old_global = _state_vector(config, old_global_state).float()
    new_global = _state_vector(config, new_global_state).float()
    old_update = old_local_mean - old_global
    new_update = new_local_mean.vector.float() - new_global

    # The legacy implementation calibrates each parameter tensor separately.
    # Preserve that boundary while excluding integer BatchNorm buffers and
    # guarding the mathematically zero FedAvg direction from NaNs.
    calibrated = new_global.clone()
    template = build_model(
        config, state=new_global_state, device=torch.device("cpu"))
    offset = 0
    for parameter in template.parameters():
        width = parameter.numel()
        old_slice = old_update[offset:offset + width]
        new_slice = new_update[offset:offset + width]
        direction_norm = new_slice.norm()
        if float(direction_norm) > 1e-12:
            calibrated[offset:offset + width].add_(
                old_slice.norm() * new_slice / direction_norm)
        offset += width
    del template
    return _state_with_vector(config, new_global_state, calibrated)


def _check_artifact_disk_budget(config: BenchmarkConfig, method: str,
                                artifact_root: Path, model_mb: float) -> Dict:
    """Fail before training if a disk-backed method cannot fit its cache."""
    if method.startswith("f_sosa"):
        cached_clients = min(
            config.num_clients,
            participant_count(config.fsosa_rho, config.num_clients) +
            config.request_count)
        # FP16 model vector + FP16 diagonal Fisher.
        estimated_mib = cached_clients * model_mb
        storage_dtype = "float16"
    elif method == "federaser":
        cached_clients = config.request_count
        # The survivor mean is updated from one FP32 total vector and only the
        # 15 scheduled exit-client vectors are cached.  This is exact and
        # avoids materializing all N initial local models.
        estimated_mib = cached_clients * model_mb
        storage_dtype = "float32"
    else:
        return {"cached_clients": 0, "estimated_cache_mib": 0.0}
    free_mib = shutil.disk_usage(artifact_root).free / (1024 * 1024)
    required_mib = estimated_mib * 1.25
    if free_mib < required_mib:
        raise RuntimeError(
            f"Insufficient artifact disk for {method}: estimated cache "
            f"{estimated_mib:.1f} MiB plus 25% headroom, but only "
            f"{free_mib:.1f} MiB is free under {artifact_root}.")
    print(
        f"[scale storage] method={method} cached_clients<={cached_clients} "
        f"estimated_cache={estimated_mib:.1f}MiB free={free_mib:.1f}MiB",
        flush=True)
    return {
        "cached_clients": int(cached_clients),
        "estimated_cache_mib": float(estimated_mib),
        "required_with_headroom_mib": float(required_mib),
        "free_at_start_mib": float(free_mib),
        "storage_dtype": storage_dtype,
    }


def _initial_fedavg(config: BenchmarkConfig, data: ClassificationData,
                    initial_state: Dict[str, torch.Tensor],
                    selected: Sequence[int], method: str,
                    optimizer_kind: str = "sgd",
                    artifact_store: ArtifactStore = None,
                    artifact_client_ids: Sequence[int] = None,
                    mean_artifact_out: List = None) -> Tuple[Dict, RoundCost]:
    state, cost = train_fedavg_round(
        config, data, initial_state, selected, phase=f"{method}_initial",
        request_id=0, optimizer_kind=optimizer_kind,
        artifact_store=artifact_store,
        artifact_client_ids=artifact_client_ids,
        mean_artifact_out=mean_artifact_out)
    return state, cost


def _initial_fsosa(config: BenchmarkConfig, data: ClassificationData,
                    initial_state: Dict[str, torch.Tensor],
                    selected: Sequence[int], store: ArtifactStore) -> Tuple[Dict, RoundCost]:
    local_seconds = train_fisher_clients(
        config, data, initial_state, selected, store,
        phase="f_sosa_initial", request_id=0)
    validation = server_validation_dataset(
        data, selected, config.server_validation_samples,
        stable_seed(config.seed, config.task, "initial_validation"))
    state, upload_mb, aggregate_seconds = aggregate_diag_fisher(
        config, initial_state, store, selected, validation)
    parallel_local = local_seconds / len(selected)
    communication = upload_mb + model_payload_mb(config, initial_state)
    return state, RoundCost(
        local_training_seconds_serial=local_seconds,
        local_training_seconds_parallel=parallel_local,
        aggregation_seconds=aggregate_seconds,
        parallel_time_seconds=parallel_local + aggregate_seconds,
        communication_mb=communication,
        trained_clients=list(map(int, selected)))


def _event_row(config: BenchmarkConfig, method: str, request,
               active: Sequence[int], selected: Sequence[int],
               cost: RoundCost, accuracy: float, loss: float,
               evaluation_seconds: float, no_op: bool = False) -> Dict:
    return {
        "request_id": int(request.request_id),
        "entered": list(map(int, request.entered)),
        "exited": list(map(int, request.exited)),
        "active_clients": list(map(int, active)),
        "active_count": len(active),
        "selected_clients": list(map(int, selected)),
        "selected_count": len(selected),
        "trained_clients": list(map(int, cost.trained_clients)),
        "trained_count": len(cost.trained_clients),
        "no_op": bool(no_op),
        "accuracy_pct": float(accuracy),
        "test_loss": float(loss),
        "evaluation_seconds_excluded": float(evaluation_seconds),
        "local_training_seconds_serial": float(
            cost.local_training_seconds_serial),
        "local_training_seconds_parallel": float(
            cost.local_training_seconds_parallel),
        "aggregation_seconds": float(cost.aggregation_seconds),
        "wall_algorithm_seconds": float(
            cost.local_training_seconds_serial + cost.aggregation_seconds),
        "parallel_time_seconds": float(cost.parallel_time_seconds),
        "communication_mb": float(cost.communication_mb),
    }


def _summary(events: List[Dict]) -> Dict:
    if len(events) != 15:
        raise ValueError(f"Expected exactly 15 events, got {len(events)}.")
    accuracy = [row["accuracy_pct"] for row in events]
    times = [row["parallel_time_seconds"] for row in events]
    wall = [row["wall_algorithm_seconds"] for row in events]
    communication = [row["communication_mb"] for row in events]
    return {
        "request_count": 15,
        "mean_accuracy_pct": float(statistics.fmean(accuracy)),
        "std_accuracy_pct": float(statistics.pstdev(accuracy)),
        "mean_parallel_time_seconds": float(statistics.fmean(times)),
        "sum_parallel_time_seconds": float(sum(times)),
        "mean_wall_algorithm_seconds": float(statistics.fmean(wall)),
        "sum_wall_algorithm_seconds": float(sum(wall)),
        "mean_communication_mb": float(statistics.fmean(communication)),
        "sum_communication_mb": float(sum(communication)),
        "no_op_requests": int(sum(row["no_op"] for row in events)),
    }


RESULT_SCHEMA_VERSION = 2


def _communication_formula(method: str) -> str:
    formulas = {
        "retrain": "(selected_count + 1) * FP32_model_MiB",
        "fine_tuning": "3 * FP32_model_MiB (unicast, upload, broadcast)",
        "federaser": "(selected_count + 1) * FP32_model_MiB",
        "fedrr": "(selected_count + 1) * FP32_model_MiB",
        "fats_cu": "(selected_count + 1) * FP32_model_MiB",
        "f_sosa_i": (
            "changed: selected_count * (FP16_model + FP16_diag_Fisher) "
            "+ one FP32_model broadcast; no-op: 0"),
        "f_sosa_u": (
            "changed: selected_count * (FP16_model + FP16_diag_Fisher) "
            "+ one FP32_model broadcast; no-op: 0"),
    }
    return formulas[method]



def reprice_saved_result(result: Dict) -> Dict:
    """Read v1 scale results using single-broadcast accounting without training."""
    version = result.get("schema_version")
    if version == RESULT_SCHEMA_VERSION:
        return result
    if version != 1:
        raise ValueError(f"Unsupported scale result schema: {version!r}.")

    method = canonical_method(result["method"])
    initial = dict(result["initial"])
    active_count = len(initial["active_clients"])
    selected_count = len(initial["selected_clients"])
    # The v1 initial upload per participant is one FP32-sized payload.
    # For F-SOSA, it is the sum of the FP16 model and the equally sized Diag.
    model_mib = initial["communication_mb"] / (active_count + selected_count)
    initial["communication_mb"] = model_mib * (selected_count + 1)
    events = []
    for old in result["events"]:
        event = dict(old)
        if not event["no_op"]:
            recipients = (event["selected_count"] if method == "federaser"
                          else event["active_count"])
            event["communication_mb"] -= (recipients - 1) * model_mib
        events.append(event)

    return {
        **result,
        "schema_version": RESULT_SCHEMA_VERSION,
        "cost_contract": {
            **result["cost_contract"],
            "communication_formula": _communication_formula(method),
        },
        "initial": initial,
        "events": events,
        "summary": _summary(events),
    }


def run_method(config: BenchmarkConfig, data: ClassificationData,
               protocol: EditProtocol, method_name: str,
               run_dir: Path) -> Dict:
    """Run one method against the exact persisted request manifest."""
    config.validate()
    protocol.validate()
    if (protocol.task != config.task or
            protocol.dataset != config.dataset or
            protocol.num_clients != config.num_clients or
            protocol.seed != config.seed or
            protocol.request_count != config.request_count):
        raise ValueError(
            "Edit protocol metadata does not match the benchmark config.")
    if (data.dataset != config.dataset or
            len(data.clients_train) != config.num_clients):
        raise ValueError("Loaded client data does not match the benchmark config.")
    if protocol.native_client_ids != data.native_client_ids:
        raise ValueError("Protocol native client IDs do not match loaded data.")
    method = canonical_method(method_name)
    allowed = (UNLEARNING_METHODS if config.task == "unlearning"
               else INCREMENTAL_METHODS)
    if method not in allowed:
        raise ValueError(
            f"Method {method!r} is not valid for {config.task}; choose {allowed}.")
    run_dir = Path(run_dir)
    artifact_root = run_dir / "artifacts" / method
    if artifact_root.exists():
        import shutil
        shutil.rmtree(artifact_root)
    store = ArtifactStore(artifact_root, fp16=method.startswith("f_sosa"))
    old_store = ArtifactStore(artifact_root / "old")
    initial_state = initial_model_state(config)
    active = list(protocol.initial_active)
    # The initial subsample is method-independent.  Methods with the same rho
    # therefore start from the same clients; later schedules diverge only when
    # their algorithmic update rules consume randomness differently.
    rng = random.Random(stable_seed(
        config.seed, config.task, "shared_participant_schedule"))
    model_mb = model_payload_mb(config, initial_state)
    artifact_budget = _check_artifact_disk_budget(
        config, method, artifact_root, model_mb)

    if method.startswith("f_sosa"):
        selected = _select(active, config.fsosa_rho, rng)
        state, initial_cost = _initial_fsosa(
            config, data, initial_state, selected, store)
    elif method == "fats_cu":
        selected = _select(active, config.fats_rho, rng)
        state, initial_cost = _initial_fedavg(
            config, data, initial_state, selected, method)
    elif method == "fedrr":
        selected = list(active)
        optimizer_kind = config.fedrr_optimizer
        state, initial_cost = _initial_fedavg(
            config, data, initial_state, selected, method,
            optimizer_kind=optimizer_kind)
    elif method == "federaser":
        selected = list(active)
        planned_exits = [request.exited[0] for request in protocol.requests]
        initial_mean = []
        state, initial_cost = _initial_fedavg(
            config, data, initial_state, selected, method,
            artifact_store=old_store,
            artifact_client_ids=planned_exits,
            mean_artifact_out=initial_mean)
        old_global_state = copy.deepcopy(state)
        old_survivor_sum = initial_mean[0].vector.float().mul_(len(active))
    else:
        selected = _select(active, config.retrain_rho, rng)
        state, initial_cost = _initial_fedavg(
            config, data, initial_state, selected, method)

    initial_test = data.test_for_active(active)
    initial_accuracy, initial_loss, initial_eval_seconds = evaluate_state(
        config, state, initial_test)
    initial_result = {
        "active_clients": list(active),
        "selected_clients": list(selected),
        "accuracy_pct": initial_accuracy,
        "test_loss": initial_loss,
        "evaluation_seconds_excluded": initial_eval_seconds,
        **asdict(initial_cost),
    }

    events: List[Dict] = []
    for request in protocol.requests:
        no_op = False
        if method.startswith("f_sosa"):
            active, selected, _, changed = apply_atomic_subsample_edit(
                active, selected, request.entered, request.exited,
                config.fsosa_rho, rng=rng)
            # Preserve every previously trained active-client artifact.  A
            # client temporarily displaced from the reservoir can later be
            # sampled again and must be reused, not retrained.  Permanently
            # exited clients can be discarded in this exit-only protocol.
            for client_id in request.exited:
                if store.contains(client_id):
                    store.remove(client_id)
            missing = [client_id for client_id in selected
                       if not store.contains(client_id)]
            local_seconds = train_fisher_clients(
                config, data, initial_state, missing, store,
                phase=method, request_id=request.request_id)
            if changed:
                validation = server_validation_dataset(
                    data, selected, config.server_validation_samples,
                    stable_seed(config.seed, config.task, request.request_id,
                                "validation"))
                state, upload_mb, aggregate_seconds = aggregate_diag_fisher(
                    config, initial_state, store, selected, validation)
                communication = upload_mb + model_mb
                parallel_local = (local_seconds / len(missing)
                                  if missing else 0.0)
                cost = RoundCost(
                    local_training_seconds_serial=local_seconds,
                    local_training_seconds_parallel=parallel_local,
                    aggregation_seconds=aggregate_seconds,
                    parallel_time_seconds=parallel_local + aggregate_seconds,
                    communication_mb=communication,
                    trained_clients=missing)
            else:
                no_op = True
                cost = RoundCost(0.0, 0.0, 0.0, 0.0, 0.0, [])
        else:
            active = _apply_request(active, request)
            if method == "fine_tuning":
                selected = list(request.entered)
                state, cost = train_fedavg_round(
                    config, data, state, selected, phase=method,
                    request_id=request.request_id,
                    epochs=config.fine_tune_epochs,
                    learning_rate=config.fine_tune_learning_rate)
                cost.communication_mb = 3 * model_mb
            elif method == "retrain":
                selected = _select(active, config.retrain_rho, rng)
                state, cost = train_fedavg_round(
                    config, data, initial_state, selected, phase=method,
                    request_id=request.request_id)
            elif method == "fats_cu":
                selected = _select(active, config.fats_rho, rng)
                state, cost = train_fedavg_round(
                    config, data, initial_state, selected, phase=method,
                    request_id=request.request_id)
            elif method == "fedrr":
                selected = list(active)
                state, cost = train_fedavg_round(
                    config, data, initial_state, selected, phase=method,
                    request_id=request.request_id,
                    optimizer_kind=config.fedrr_optimizer)
            elif method == "federaser":
                selected = list(active)
                new_mean = []
                state, cost = train_fedavg_round(
                    config, data, initial_state, selected, phase=method,
                    request_id=request.request_id,
                    mean_artifact_out=new_mean)
                calibration_started = time.perf_counter()
                for client_id in request.exited:
                    old_survivor_sum.sub_(
                        old_store.load(client_id).vector.float())
                    old_store.remove(client_id)
                old_local_mean = old_survivor_sum / float(len(active))
                state = _federaser_calibrate(
                    config, old_local_mean, old_global_state, state,
                    new_mean[0])
                calibration_seconds = time.perf_counter() - calibration_started
                cost.aggregation_seconds += calibration_seconds
                cost.parallel_time_seconds += calibration_seconds
            else:
                raise AssertionError(method)

        test_dataset = data.test_for_active(active)
        accuracy, loss, evaluation_seconds = evaluate_state(
            config, state, test_dataset)
        row = _event_row(
            config, method, request, active, selected, cost,
            accuracy, loss, evaluation_seconds, no_op=no_op)
        events.append(row)
        print(
            f"[scale result] task={config.task} dataset={config.dataset} "
            f"N={config.num_clients} method={method} "
            f"request={request.request_id}/15 accuracy={accuracy:.4f}% "
            f"parallel_time={cost.parallel_time_seconds:.6f}s "
            f"communication={cost.communication_mb:.6f}MB",
            flush=True)

    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "task": config.task,
        "dataset": config.dataset,
        "model": config.model,
        "alpha": (None if config.dataset == "FEMNIST" else config.alpha),
        "num_clients": config.num_clients,
        "seed": config.seed,
        "method": method,
        "fisher_variant": ("diag" if method.startswith("f_sosa") else None),
        "client_weighting": "uniform",
        "protocol_sha256": protocol.digest,
        "partition_sha256": data.partition_digest,
        "native_femnist_clients": data.native_client_ids,
        "artifact_storage": artifact_budget,
        "cost_contract": {
            "accuracy_unit": "percent",
            "communication_unit": "MiB (field name retained as _mb)",
            "communication_payload": "trainable parameters only; FP32 unless method-specific FP16 model/Fisher is stated",
            "communication_formula": _communication_formula(method),
            "parallel_time": "serial local training divided by simultaneously trained clients plus server aggregation",
            "wall_algorithm_time": "serial local training plus server aggregation",
            "metric_evaluation": (
                "post-request held-out test evaluation is excluded and "
                "reported separately; F-SOSA server-validation evaluations "
                "used to select its aggregate are algorithm work and remain "
                "inside aggregation time"),
            "request_average": "arithmetic mean of exactly 15 post-request rows; initial row excluded",
        },
        "participation_contract": {
            "unlearning_initial_active": "all N clients",
            "incremental_initial_active": "N-15 clients",
            "rho_definition": (
                "direct selected fraction of the current active population; "
                "there is no additional e_rho edge-client sampling layer"),
            "retrain_rho": float(config.retrain_rho),
            "fats_rho": float(config.fats_rho),
            "fsosa_rho": float(config.fsosa_rho),
        },
        "implementation_notes": {
            "fats_cu": (
                "Matches the repository's executable FATS-CU baseline: "
                "rho-subsampled local retraining from the shared initial "
                "model followed by FedAvg; its commented cache-reuse path "
                "is not treated as executed behavior."
                if method == "fats_cu" else None),
            "federaser": (
                "Client IDs align old/new survivors; calibration is applied "
                "per trainable parameter tensor with a finite zero-direction "
                "guard, while non-floating buffers retain the new global value."
                if method == "federaser" else None),
        },
        "config": asdict(config),
        "initial": initial_result,
        "events": events,
        "summary": _summary(events),
    }
    if not config.keep_artifacts:
        store.clear()
    return result
