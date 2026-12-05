"""Shared BDD100K/YOLOv8 baseline data, training and aggregation helpers."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_, parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader


@dataclass
class ClientArtifact:
    client_id: int
    model: torch.nn.Module
    vector: torch.Tensor
    loss: float
    fisher_kfac: Any = None
    fisher_diag: Optional[torch.Tensor] = None


@dataclass
class ExperimentContext:
    args: Dict[str, Any]
    client_datasets: Sequence[Any]
    train_eval_dataset: Any
    server_validation_dataset: Any
    final_test_dataset: Any
    net_cls_counts: Mapping[int, Mapping[int, int]]
    initial_model: torch.nn.Module
    rng: random.Random

    @property
    def device(self) -> torch.device:
        return torch.device(self.args["device"])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_context(options: Any) -> ExperimentContext:
    """Build the public BDD data/model stack without importing ``main.py``."""
    from data_bdd100k import (
        BDD100K_DETECTION_CLASSES,
        BDD100K_DETECTION_NUM_CLASSES,
        _compute_class_weights,
        get_bdd100k_detection_data,
        split_bdd100k_validation_dataset,
    )
    from models import get_model

    seed_everything(options.seed)
    if options.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable.")

    (client_datasets, train_eval_dataset, official_val_dataset,
     net_cls_counts, class_weights, global_class_counts) = (
        get_bdd100k_detection_data(
            n_client=options.num_clients,
            alpha=options.alpha,
            dataroot=options.dataroot,
            img_size=options.img_size,
            min_samples_per_client=options.min_samples_per_client,
            max_train_samples=options.max_train_samples,
            max_val_samples=options.max_val_samples,
            mosaic_prob=options.mosaic_prob,
            partition=options.partition,
        )
    )
    server_validation_dataset, final_test_dataset = (
        split_bdd100k_validation_dataset(
            official_val_dataset,
            sample_count=options.server_val_samples,
            seed=options.seed,
        )
    )
    if options.use_class_weights and options.class_weight_power > 0:
        class_weights = _compute_class_weights(
            global_class_counts,
            power=options.class_weight_power,
            norm=True,
        )
    else:
        class_weights = None

    args: Dict[str, Any] = {
        "dataset": "BDD100K",
        "model": options.model,
        "n_c": BDD100K_DETECTION_NUM_CLASSES,
        "bs": options.batch_size,
        "local_epochs": options.local_epochs,
        "eta": options.lr,
        "device": options.device,
        "augmentation": True,
        "num_clients": options.num_clients,
        "current_alg": "fedavg",
        "mode": "baseline",
        "rho": options.rho,
        "edit_type": getattr(options, "edit_type", "stream"),
        "img_size": options.img_size,
        "class_weights": class_weights,
        "focal_gamma": options.focal_gamma,
        "detection_class_names": list(BDD100K_DETECTION_CLASSES),
        "detection_dataset_name": "BDD100K",
        "detection_num_workers": options.num_workers,
        "yolo_official_detection_loss": True,
        "bdd100k_fisher_max_samples": options.fisher_max_samples,
        "bdd100k_fisher_batch_size": 1,
        "bdd100k_fisher_normalization": options.fisher_normalization,
        "bdd100k_fisher_diagnostics": options.fisher_diagnostics,
        "bdd100k_momentum": options.momentum,
        "bdd100k_weight_decay": options.weight_decay,
        "bdd100k_nominal_batch_size": options.nominal_batch_size,
        "bdd100k_warmup_epochs": options.warmup_epochs,
        "bdd100k_lr_final_factor": options.lr_final_factor,
        "bdd100k_amp": options.amp,
        "bdd100k_eval_conf_thr": options.eval_conf_threshold,
        "bdd100k_eval_nms_iou_thr": options.eval_nms_iou_threshold,
        "bdd100k_eval_max_det": options.eval_max_detections,
        "fisher_steps": options.fisher_steps,
        "fisher_eval_interval": options.fisher_eval_interval,
        "yolo_kfac_lr": options.kfac_lr,
        "yolo_kfac_damping": options.kfac_damping,
        "affix": time.strftime("%Y%m%d-%H%M%S"),
    }

    initial_model = get_model(
        options.model,
        BDD100K_DETECTION_NUM_CLASSES,
        bias=False,
        dataset="BDD100K",
        img_size=options.img_size,
    ).cpu()
    return ExperimentContext(
        args=args,
        client_datasets=client_datasets,
        train_eval_dataset=train_eval_dataset,
        server_validation_dataset=server_validation_dataset,
        final_test_dataset=final_test_dataset,
        net_cls_counts=net_cls_counts,
        initial_model=initial_model,
        rng=random.Random(options.seed),
    )


def participant_count(rho: float, active_count: int) -> int:
    if not 0 < rho <= 1:
        raise ValueError("rho must be in (0, 1].")
    if active_count <= 0:
        return 0
    return min(active_count, max(1, int(rho * active_count)))


def select_clients(ctx: ExperimentContext, active: Sequence[int], rho: float) -> List[int]:
    count = participant_count(rho, len(active))
    if count == 0:
        raise ValueError("At least one active client is required.")
    return ctx.rng.sample(list(active), count)


def client_weights(ctx: ExperimentContext, client_ids: Sequence[int], mode: str) -> List[float]:
    if not client_ids:
        raise ValueError("Cannot weight an empty client set.")
    if mode == "uniform":
        return [1.0 / len(client_ids)] * len(client_ids)
    if mode == "data":
        sizes = [len(ctx.client_datasets[client_id]) for client_id in client_ids]
        total = float(sum(sizes))
        return [size / total for size in sizes]
    raise ValueError(f"Unknown client-weighting mode {mode!r}.")


def _training_loader(ctx: ExperimentContext, dataset: Any) -> DataLoader:
    from data_bdd100k import bdd100k_detection_collate_fn

    workers = max(0, int(ctx.args.get("detection_num_workers", 0)))
    kwargs: Dict[str, Any] = {
        "batch_size": int(ctx.args["bs"]),
        "shuffle": True,
        "collate_fn": bdd100k_detection_collate_fn,
        "num_workers": workers,
        "pin_memory": ctx.device.type == "cuda",
    }
    if workers:
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)


def train_only(
    ctx: ExperimentContext,
    dataset: Any,
    start_model: Optional[torch.nn.Module] = None,
    epochs: Optional[int] = None,
    optimizer_kind: str = "yolo_sgd",
    learning_rate: Optional[float] = None,
    offload_model: bool = True,
) -> Tuple[torch.nn.Module, float]:
    """Train with the complete native box + BCE-classification + DFL loss."""
    from train_model import _build_bdd100k_optimizer
    from utils.bdd100k_yolo_loss import bdd100k_yolo_loss

    model = copy.deepcopy(start_model or ctx.initial_model).to(ctx.device)
    model.train()
    loader = _training_loader(ctx, dataset)
    epoch_count = int(epochs if epochs is not None else ctx.args["local_epochs"])
    lr = float(learning_rate if learning_rate is not None else ctx.args["eta"])
    if epoch_count <= 0:
        raise ValueError("Training epochs must be positive.")

    if optimizer_kind != "yolo_sgd":
        raise ValueError(f"Unknown optimizer {optimizer_kind!r}.")
    train_args = dict(ctx.args)
    train_args["eta"] = lr
    optimizer, scheduler, accumulate, _ = _build_bdd100k_optimizer(
        model, train_args, len(loader), epoch_count)
    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(ctx.args.get("bdd100k_amp", True) and
                     ctx.device.type == "cuda"))

    optimizer.zero_grad(set_to_none=True)
    optimizer_steps = 0
    last_loss = float("nan")
    for epoch in range(epoch_count):
        epoch_losses: List[float] = []
        for batch_index, (images, labels) in enumerate(loader):
            images = images.to(ctx.device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                loss = bdd100k_yolo_loss(
                    model, images, labels, device=ctx.device,
                    class_weights=ctx.args.get("class_weights"),
                    focal_gamma=ctx.args.get("focal_gamma", 0.0),
                ).sum()
            scaler.scale(loss).backward()
            should_step = ((batch_index + 1) % accumulate == 0 or
                           batch_index + 1 == len(loader))
            if should_step:
                scheduler.step(optimizer_steps)
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            epoch_losses.append(float(loss.detach()))
        if not epoch_losses:
            raise RuntimeError("A BDD100K client training loader was empty.")
        last_loss = float(np.mean(epoch_losses))
        print(f"[BDD baseline train] epoch={epoch + 1}/{epoch_count} "
              f"loss={last_loss:.6f} optimizer={optimizer_kind}")

    model.eval()
    model.zero_grad(set_to_none=True)
    for attribute in ("_bdd100k_criterion", "_bdd100k_criterion_profile",
                      "criterion", "last_detection_loss_items"):
        if hasattr(model, attribute):
            delattr(model, attribute)
    return (model.cpu() if offload_model else model), last_loss


def train_client(
    ctx: ExperimentContext,
    client_id: int,
    start_model: Optional[torch.nn.Module] = None,
    need_fisher: Optional[str] = None,
    epochs: Optional[int] = None,
    optimizer_kind: str = "yolo_sgd",
    learning_rate: Optional[float] = None,
    fisher_normalization: Optional[str] = None,
    offload_artifacts: bool = True,
) -> ClientArtifact:
    if not 0 <= client_id < len(ctx.client_datasets):
        raise ValueError(f"Client id {client_id} is outside the partition.")
    if need_fisher is None:
        model, loss = train_only(
            ctx, ctx.client_datasets[client_id], start_model=start_model,
            epochs=epochs, optimizer_kind=optimizer_kind,
            learning_rate=learning_rate, offload_model=offload_artifacts,
        )
        vector = parameters_to_vector(model.parameters()).detach().cpu()
        return ClientArtifact(client_id, model, vector, loss)

    if need_fisher not in {"fedfisher_kfac", "fedfisher_diag", "fedlpa"}:
        raise ValueError(f"Unsupported Fisher consumer {need_fisher!r}.")
    from train_model import LocalUpdate
    from utils.yolo_fisher import offload_yolo_client_artifacts

    local_args = dict(ctx.args)
    local_args["current_alg"] = (
        "fedfisher_kfac" if need_fisher in {"fedfisher_kfac", "fedlpa"}
        else "fedfisher_diag")
    if epochs is not None:
        local_args["local_epochs"] = int(epochs)
    if learning_rate is not None:
        local_args["eta"] = float(learning_rate)
    if fisher_normalization is not None:
        local_args["bdd100k_fisher_normalization"] = fisher_normalization
    model = copy.deepcopy(start_model or ctx.initial_model).to(ctx.device)
    updater = LocalUpdate(local_args, dataset=ctx.client_datasets[client_id])
    vector, model, fisher_kfac, fisher_diag, loss = (
        updater.train_and_compute_fisher(model, ctx.args["n_c"])
    )
    if offload_artifacts:
        vector, model, fisher_kfac, fisher_diag = offload_yolo_client_artifacts(
            model, vector, fisher_kfac, fisher_diag)
    del updater
    if ctx.device.type == "cuda":
        torch.cuda.empty_cache()
    return ClientArtifact(
        client_id=client_id,
        model=model,
        vector=vector,
        loss=float(loss),
        fisher_kfac=fisher_kfac,
        fisher_diag=fisher_diag,
    )


def train_clients(
    ctx: ExperimentContext,
    client_ids: Sequence[int],
    start_model: Optional[torch.nn.Module] = None,
    need_fisher: Optional[str] = None,
    epochs: Optional[int] = None,
    optimizer_kind: str = "yolo_sgd",
    learning_rate: Optional[float] = None,
    fisher_normalization: Optional[str] = None,
    offload_artifacts: bool = True,
) -> List[ClientArtifact]:
    artifacts = []
    for ordinal, client_id in enumerate(client_ids, start=1):
        print(f"[BDD baseline] client {client_id} ({ordinal}/{len(client_ids)})")
        artifacts.append(train_client(
            ctx, client_id, start_model=start_model,
            need_fisher=need_fisher, epochs=epochs,
            optimizer_kind=optimizer_kind, learning_rate=learning_rate,
            fisher_normalization=fisher_normalization,
            offload_artifacts=offload_artifacts,
        ))
    return artifacts


def average_buffers(
    target: torch.nn.Module,
    models: Sequence[torch.nn.Module],
    weights: Sequence[float],
) -> None:
    """Average floating buffers and round integer counters safely."""
    if not models:
        return
    source_buffers = [dict(model.named_buffers()) for model in models]
    with torch.no_grad():
        for name, target_buffer in target.named_buffers():
            values = [buffers[name].detach().to(target_buffer.device)
                      for buffers in source_buffers]
            if target_buffer.is_floating_point() or target_buffer.is_complex():
                mean = torch.zeros_like(target_buffer, dtype=torch.float32)
                for weight, value in zip(weights, values):
                    mean.add_(value.float(), alpha=float(weight))
                target_buffer.copy_(mean.to(target_buffer.dtype))
            else:
                scalar = sum(float(weight) * value.double()
                             for weight, value in zip(weights, values))
                target_buffer.copy_(scalar.round().to(target_buffer.dtype))


def fedavg(
    ctx: ExperimentContext,
    artifacts: Sequence[ClientArtifact],
    weights: Sequence[float],
    template: Optional[torch.nn.Module] = None,
) -> torch.nn.Module:
    if len(artifacts) != len(weights) or not artifacts:
        raise ValueError("FedAvg needs one weight for every non-empty artifact.")
    model = copy.deepcopy(template or ctx.initial_model).to(ctx.device)
    vector = torch.zeros_like(artifacts[0].vector, device=ctx.device)
    for weight, artifact in zip(weights, artifacts):
        vector.add_(artifact.vector.to(ctx.device), alpha=float(weight))
    vector_to_parameters(vector, model.parameters())
    average_buffers(model, [item.model for item in artifacts], weights)
    model.eval()
    return model


def aggregate_fedfisher(
    ctx: ExperimentContext,
    artifacts: Sequence[ClientArtifact],
    weights: Sequence[float],
    algorithm: str,
) -> Tuple[torch.nn.Module, float]:
    """Reuse the repository's existing BDD FedFisher server implementation."""
    from run_one_shot_algs import get_one_shot_model
    from utils.editing import scale_cached_fisher

    if algorithm not in {"fedfisher_kfac", "fedfisher_diag"}:
        raise ValueError(algorithm)
    if any(item.fisher_kfac is None or item.fisher_diag is None
           for item in artifacts):
        raise ValueError("FedFisher artifacts must include Fisher information.")
    # The shared FedFisher server follows the repository cache convention:
    # Diag stores pF, two-factor K-FAC stores (pA, pG), and one-tensor K-FAC
    # fallbacks store p^2 D.  LocalUpdate returns unweighted Fisher, so apply
    # that convention exactly once immediately before aggregation.
    for probability, artifact in zip(weights, artifacts):
        cached_weight = getattr(
            artifact.fisher_kfac, "_bdd_baseline_cache_weight", 1.0)
        scale_cached_fisher(
            artifact.fisher_kfac, artifact.fisher_diag,
            old_weight=cached_weight, new_weight=float(probability))
        artifact.fisher_kfac._bdd_baseline_cache_weight = float(probability)
    server_args = dict(ctx.args)
    server_args["current_alg"] = algorithm
    template = copy.deepcopy(ctx.initial_model).to(ctx.device)
    dimension = sum(parameter.numel() for parameter in template.parameters())
    result = get_one_shot_model(
        algorithm, dimension, len(artifacts), list(weights), server_args,
        template,
        [item.model for item in artifacts],
        [item.vector for item in artifacts],
        [item.fisher_kfac for item in artifacts],
        [item.fisher_diag for item in artifacts],
        ctx.server_validation_dataset,
        ctx.client_datasets,
        ctx.train_eval_dataset,
        ctx.final_test_dataset,
        str(Path("results") / "bdd100k_dense_pool"),
        ctx.net_cls_counts,
        None,
    )
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError("The shared one-shot aggregator returned an invalid result.")
    model, communication_mb = result
    model.eval()
    return model, float(communication_mb)


def evaluate(ctx: ExperimentContext, model: torch.nn.Module, split: str = "test") -> Dict[str, Any]:
    from utils.compute_accuracy import test_img

    dataset = (ctx.server_validation_dataset if split == "server"
               else ctx.final_test_dataset)
    score, _ = test_img(model, dataset, ctx.args, verbose=True)
    metrics = copy.deepcopy(ctx.args.get("nuscenes_metrics", {}))
    metrics["mAP50"] = float(score)
    metrics["split"] = split
    return metrics


def parameter_megabytes(model: torch.nn.Module, bits: int = 32) -> float:
    count = sum(parameter.numel() for parameter in model.parameters())
    return count * bits / (8.0 * 1024.0 * 1024.0)


def json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def write_results(output_dir: str, run_name: str, payload: Mapping[str, Any]) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{run_name}.json"
    temporary = target.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(json_ready(payload), stream, indent=2, ensure_ascii=False)
    os.replace(temporary, target)
    print(f"[BDD baseline] results: {target.resolve()}")
    return target
