"""Training, aggregation, accounting, and artifact primitives."""

from dataclasses import asdict, dataclass
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from .data import CLASS_COUNT_BY_DATASET, MODEL_BY_DATASET, ClassificationData


MIB = 1024 * 1024


@dataclass
class BenchmarkConfig:
    task: str
    dataset: str
    num_clients: int
    seed: int = 41
    alpha: float = 0.5
    request_count: int = 15
    local_epochs: int = 50
    fine_tune_epochs: int = 5
    batch_size: int = 64
    eval_batch_size: int = 256
    learning_rate: float = 0.01
    fine_tune_learning_rate: float = 0.001
    device: str = "cuda"
    num_workers: int = 0
    fsosa_rho: float = 0.5
    fats_rho: float = 0.5
    retrain_rho: float = 0.5
    fisher_steps: int = 2000
    fisher_eval_interval: int = 100
    server_validation_samples: int = 500
    fedrr_optimizer: str = "adahessian"
    data_root: str = "data"
    femnist_root: Optional[str] = None
    femnist_min_samples: int = 100
    femnist_train_ratio: float = 0.8
    output_dir: str = "results/classification_scale_editing"
    keep_artifacts: bool = False
    quick: bool = False

    @property
    def model(self) -> str:
        return MODEL_BY_DATASET[self.dataset]

    @property
    def num_classes(self) -> int:
        return CLASS_COUNT_BY_DATASET[self.dataset]

    def validate(self) -> None:
        if self.task not in {"unlearning", "incremental"}:
            raise ValueError(self.task)
        if self.num_clients <= self.request_count:
            raise ValueError("num_clients must exceed request_count.")
        for name in ("fsosa_rho", "fats_rho", "retrain_rho"):
            value = float(getattr(self, name))
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1].")
        if self.local_epochs <= 0 or self.fine_tune_epochs <= 0:
            raise ValueError("Epoch counts must be positive.")
        if self.batch_size <= 0 or self.eval_batch_size <= 0:
            raise ValueError("Batch sizes must be positive.")
        if self.fisher_steps <= 0:
            raise ValueError("fisher_steps must be positive.")
        if self.fedrr_optimizer not in {"adahessian", "sgd"}:
            raise ValueError("fedrr_optimizer must be adahessian or sgd.")
        if self.femnist_min_samples < 2:
            raise ValueError("femnist_min_samples must be at least two.")
        if not 0 < self.femnist_train_ratio < 1:
            raise ValueError("femnist_train_ratio must be in (0, 1).")


@dataclass
class LocalArtifact:
    client_id: int
    vector: torch.Tensor
    buffers: Dict[str, torch.Tensor]
    loss: float
    fisher_diag: Optional[torch.Tensor] = None


@dataclass
class RoundCost:
    local_training_seconds_serial: float
    local_training_seconds_parallel: float
    aggregation_seconds: float
    parallel_time_seconds: float
    communication_mb: float
    trained_clients: List[int]


class ArtifactStore:
    """Disk-backed client statistics, preventing O(N) GPU growth.

    ``fp16=True`` affects storage only.  Callers promote tensors back to FP32
    before aggregation.  F-SOSA already transmits 16-bit quantized model and
    Fisher values, so storing those caches in FP16 avoids doubling the disk
    budget without changing the declared communication precision.
    """

    def __init__(self, root: Path, fp16: bool = False):
        self.root = Path(root)
        self.fp16 = bool(fp16)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, client_id: int) -> Path:
        return self.root / f"client_{int(client_id):06d}.pt"

    def save(self, artifact: LocalArtifact) -> None:
        vector = artifact.vector.detach().cpu()
        fisher_diag = (None if artifact.fisher_diag is None else
                       artifact.fisher_diag.detach().cpu())
        if self.fp16:
            vector = vector.to(torch.float16)
            if fisher_diag is not None:
                fisher_diag = fisher_diag.to(torch.float16)
        payload = {
            "client_id": int(artifact.client_id),
            "vector": vector,
            "buffers": {key: value.detach().cpu()
                        for key, value in artifact.buffers.items()},
            "loss": float(artifact.loss),
            "fisher_diag": fisher_diag,
        }
        target = self.path(artifact.client_id)
        temporary = target.with_name(
            f"{target.name}.{uuid.uuid4().hex}.tmp")
        torch.save(payload, temporary)
        temporary.replace(target)

    def load(self, client_id: int) -> LocalArtifact:
        target = self.path(client_id)
        if not target.exists():
            raise KeyError(f"No cached artifact for client {client_id}.")
        payload = torch.load(target, map_location="cpu")
        return LocalArtifact(**payload)

    def contains(self, client_id: int) -> bool:
        return self.path(client_id).exists()

    def remove(self, client_id: int) -> None:
        target = self.path(client_id)
        if target.exists():
            target.unlink()

    def clear(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)


def stable_seed(base_seed: int, *parts: object) -> int:
    text = ":".join([str(base_seed), *(str(part) for part in parts)])
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def set_reproducible_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_model(config: BenchmarkConfig, state: Optional[Dict[str, torch.Tensor]] = None,
                device: Optional[torch.device] = None) -> nn.Module:
    from models import get_model

    target = device or resolve_device(config.device)
    model = get_model(
        config.model, config.num_classes, bias=False, dataset=config.dataset)
    if state is not None:
        model.load_state_dict(state)
    return model.to(target)


def initial_model_state(config: BenchmarkConfig) -> Dict[str, torch.Tensor]:
    set_reproducible_seed(config.seed)
    model = build_model(config, device=torch.device("cpu"))
    return {key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()}


def parameter_count(config: BenchmarkConfig,
                    state: Optional[Dict[str, torch.Tensor]] = None) -> int:
    model = build_model(config, state=state, device=torch.device("cpu"))
    return int(parameters_to_vector(model.parameters()).numel())


def model_payload_mb(config: BenchmarkConfig,
                     state: Optional[Dict[str, torch.Tensor]] = None) -> float:
    return parameter_count(config, state) * 32 / (8 * MIB)


def _training_loader(dataset: Dataset, config: BenchmarkConfig,
                     seed: int, shuffle: bool = True) -> DataLoader:
    generator = torch.Generator().manual_seed(int(seed))
    kwargs = {
        "batch_size": int(config.batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(config.num_workers),
        "generator": generator,
    }
    if config.num_workers > 0:
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)


def _augment_cifar(images: torch.Tensor) -> torch.Tensor:
    # All methods use the same augmentation policy.  The legacy scripts used
    # different flags, which made CIFAR comparisons method-dependent.
    from torchvision.transforms import functional as TF

    padded = TF.pad(images, [4, 4, 4, 4])
    height, width = padded.shape[-2:]
    top = int(torch.randint(0, height - 32 + 1, (1,)).item())
    left = int(torch.randint(0, width - 32 + 1, (1,)).item())
    images = padded[..., top:top + 32, left:left + 32]
    flips = torch.rand(images.shape[0], device=images.device) < 0.5
    if bool(flips.any()):
        images[flips] = torch.flip(images[flips], dims=[-1])
    return images


def train_local(config: BenchmarkConfig, dataset: Dataset,
                start_state: Dict[str, torch.Tensor], client_id: int,
                phase: str, request_id: int, epochs: Optional[int] = None,
                learning_rate: Optional[float] = None,
                optimizer_kind: str = "sgd",
                compute_fisher_diag: bool = False) -> Tuple[LocalArtifact, float]:
    device = resolve_device(config.device)
    # Method labels never influence minibatch order. Equivalent local work in
    # two methods therefore receives identical stochastic training. F-SOSA's
    # one-shot artifact is additionally independent of the request at which a
    # client first enters the maintained subsample.
    seed_request = 0 if phase.startswith("f_sosa") else request_id
    local_seed = stable_seed(
        config.seed, config.dataset, config.task, seed_request, client_id,
        "local")
    set_reproducible_seed(local_seed)
    model = build_model(config, state=start_state, device=device)
    loader = _training_loader(dataset, config, local_seed, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    lr = float(learning_rate if learning_rate is not None
               else config.learning_rate)
    if optimizer_kind == "adahessian":
        try:
            from torch_optimizer import Adahessian
        except ImportError as exc:
            raise RuntimeError(
                "FedRR requires torch-optimizer. Install "
                "scale_edit_benchmarks/requirements.txt or run the explicit "
                "FEDRR_OPTIMIZER=sgd ablation.") from exc
        optimizer = Adahessian(model.parameters(), lr=lr)
    elif optimizer_kind == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(optimizer_kind)
    epoch_count = int(epochs if epochs is not None else config.local_epochs)
    synchronize(device)
    started = time.perf_counter()
    last_loss = float("nan")
    model.train()
    for epoch in range(epoch_count):
        losses: List[float] = []
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if config.dataset == "CIFAR10":
                images = _augment_cifar(images)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if optimizer_kind == "adahessian":
                loss.backward(create_graph=True)
            else:
                loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if not losses:
            raise RuntimeError(f"Client {client_id} has an empty training loader.")
        last_loss = float(np.mean(losses))
        print(f"[scale {phase}] request={request_id} client={client_id} "
              f"epoch={epoch + 1}/{epoch_count} loss={last_loss:.6f}",
              flush=True)

    fisher_diag = None
    if compute_fisher_diag:
        from nngeometry.metrics import FIM
        from nngeometry.object import PMatDiag

        model.eval()
        fisher_loader = _training_loader(
            dataset, config, stable_seed(local_seed, "fisher"), shuffle=False)
        fisher = FIM(
            model=model, loader=fisher_loader, representation=PMatDiag,
            device=str(device), n_output=config.num_classes)
        fisher_diag = fisher.get_diag().detach().cpu()
        del fisher, fisher_loader
    synchronize(device)
    model.eval()
    artifact = LocalArtifact(
        client_id=int(client_id),
        vector=parameters_to_vector(model.parameters()).detach().cpu(),
        buffers={key: value.detach().cpu().clone()
                 for key, value in model.named_buffers()},
        loss=last_loss,
        fisher_diag=fisher_diag)
    model.cpu()
    del model, loader, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    synchronize(device)
    elapsed = time.perf_counter() - started
    return artifact, elapsed


def _load_vector_and_buffers(config: BenchmarkConfig,
                             state: Dict[str, torch.Tensor],
                             vector: torch.Tensor,
                             buffers: Dict[str, torch.Tensor],
                             device: torch.device) -> nn.Module:
    model = build_model(config, state=state, device=device)
    vector_to_parameters(vector.to(device), model.parameters())
    named_buffers = dict(model.named_buffers())
    with torch.no_grad():
        for name, value in buffers.items():
            named_buffers[name].copy_(value.to(
                device=device, dtype=named_buffers[name].dtype))
    return model


def average_artifacts(config: BenchmarkConfig,
                      initial_state: Dict[str, torch.Tensor],
                      artifacts: Iterable[LocalArtifact]) -> Dict[str, torch.Tensor]:
    artifacts = list(artifacts)
    if not artifacts:
        raise ValueError("Cannot aggregate no client artifacts.")
    device = resolve_device(config.device)
    model = build_model(config, state=initial_state, device=device)
    vector_sum = torch.zeros_like(
        parameters_to_vector(model.parameters()), device=device)
    buffer_sums: Dict[str, torch.Tensor] = {
        name: torch.zeros_like(value, dtype=torch.float32, device=device)
        for name, value in model.named_buffers()
    }
    weight = 1.0 / len(artifacts)
    for artifact in artifacts:
        vector_sum.add_(artifact.vector.to(device), alpha=weight)
        for name, value in artifact.buffers.items():
            buffer_sums[name].add_(value.to(device=device, dtype=torch.float32),
                                   alpha=weight)
    vector_to_parameters(vector_sum, model.parameters())
    with torch.no_grad():
        for name, value in model.named_buffers():
            averaged = buffer_sums[name]
            if not value.dtype.is_floating_point:
                averaged = averaged.round()
            value.copy_(averaged.to(value.dtype))
    result = {key: value.detach().cpu().clone()
              for key, value in model.state_dict().items()}
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def train_fedavg_round(config: BenchmarkConfig, data: ClassificationData,
                       initial_state: Dict[str, torch.Tensor],
                       selected: Sequence[int], phase: str, request_id: int,
                       optimizer_kind: str = "sgd",
                       artifact_store: Optional[ArtifactStore] = None,
                       artifact_client_ids: Optional[Sequence[int]] = None,
                       mean_artifact_out: Optional[List[LocalArtifact]] = None,
                       epochs: Optional[int] = None,
                       learning_rate: Optional[float] = None) -> Tuple[Dict[str, torch.Tensor], RoundCost]:
    if not selected:
        raise ValueError("A federated round requires at least one client.")
    local_seconds = 0.0
    vector_sum = None
    buffer_sums: Dict[str, torch.Tensor] = {}
    aggregation_accumulate_seconds = 0.0
    for client_id in selected:
        artifact, elapsed = train_local(
            config, data.clients_train[client_id], initial_state,
            client_id, phase, request_id, epochs=epochs,
            learning_rate=learning_rate, optimizer_kind=optimizer_kind)
        local_seconds += elapsed
        accumulate_started = time.perf_counter()
        if (artifact_store is not None and
                (artifact_client_ids is None or
                 client_id in artifact_client_ids)):
            artifact_store.save(artifact)
        if vector_sum is None:
            vector_sum = artifact.vector.float().clone()
            buffer_sums = {
                name: value.float().clone()
                for name, value in artifact.buffers.items()
            }
        else:
            vector_sum.add_(artifact.vector.float())
            for name, value in artifact.buffers.items():
                buffer_sums[name].add_(value.float())
        aggregation_accumulate_seconds += (
            time.perf_counter() - accumulate_started)
        del artifact
    device = resolve_device(config.device)
    synchronize(device)
    aggregation_started = time.perf_counter()
    divisor = float(len(selected))
    mean_artifact = LocalArtifact(
        client_id=-1,
        vector=vector_sum.div_(divisor),
        buffers={name: value.div_(divisor)
                 for name, value in buffer_sums.items()},
        loss=float("nan"))
    if mean_artifact_out is not None:
        mean_artifact_out.append(LocalArtifact(
            client_id=-1,
            vector=mean_artifact.vector.detach().cpu().clone(),
            buffers={name: value.detach().cpu().clone()
                     for name, value in mean_artifact.buffers.items()},
            loss=float("nan")))
    state = average_artifacts(config, initial_state, [mean_artifact])
    synchronize(device)
    aggregation_seconds = (aggregation_accumulate_seconds +
                           time.perf_counter() - aggregation_started)
    parallel_local = local_seconds / len(selected)
    model_mb = model_payload_mb(config, initial_state)
    return state, RoundCost(
        local_training_seconds_serial=local_seconds,
        local_training_seconds_parallel=parallel_local,
        aggregation_seconds=aggregation_seconds,
        parallel_time_seconds=parallel_local + aggregation_seconds,
        communication_mb=(1 + len(selected)) * model_mb,
        trained_clients=list(map(int, selected)))


def quantize_tensor(value: torch.Tensor, bits: int = 15) -> torch.Tensor:
    maximum = value.abs().max()
    if float(maximum) == 0.0:
        return torch.zeros_like(value)
    levels = 2 ** bits - 1
    return maximum * torch.round(levels * value / maximum) / levels


def server_validation_dataset(data: ClassificationData,
                              active: Sequence[int], count: int,
                              seed: int) -> Dataset:
    combined = ConcatDataset([data.clients_train[index] for index in active])
    sample_count = min(max(1, int(count)), len(combined))
    rng = np.random.RandomState(int(seed))
    indices = rng.choice(len(combined), size=sample_count, replace=False).tolist()
    return Subset(combined, indices)


def evaluate_state(config: BenchmarkConfig, state: Dict[str, torch.Tensor],
                   dataset: Dataset) -> Tuple[float, float, float]:
    device = resolve_device(config.device)
    model = build_model(config, state=state, device=device)
    loader = DataLoader(dataset, batch_size=config.eval_batch_size,
                        shuffle=False, num_workers=config.num_workers)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    correct = 0
    loss_sum = 0.0
    synchronize(device)
    started = time.perf_counter()
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += float(criterion(logits, labels))
            correct += int((logits.argmax(dim=1) == labels).sum())
    synchronize(device)
    elapsed = time.perf_counter() - started
    total = len(dataset)
    if total <= 0:
        raise ValueError("Evaluation dataset is empty.")
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return 100.0 * correct / total, loss_sum / total, elapsed


def aggregate_diag_fisher(config: BenchmarkConfig,
                          initial_state: Dict[str, torch.Tensor],
                          store: ArtifactStore,
                          selected: Sequence[int],
                          validation_dataset: Dataset) -> Tuple[Dict[str, torch.Tensor], float, float]:
    """Stream raw cached Diag Fisher and apply current uniform p at use time.

    Keeping raw Fisher immutable avoids the stale-probability bug and permits
    scale 500 without retaining every client model/Fisher on the GPU.
    """
    if not selected:
        raise ValueError("F-SOSA aggregation requires selected clients.")
    device = resolve_device(config.device)
    model = build_model(config, state=initial_state, device=device)
    d = parameters_to_vector(model.parameters()).numel()
    fisher_sum = torch.zeros(d, device=device)
    gradient_sum = torch.zeros(d, device=device)
    model_sum = torch.zeros(d, device=device)
    buffer_sums = {
        name: torch.zeros_like(value, dtype=torch.float32, device=device)
        for name, value in model.named_buffers()
    }
    weight = 1.0 / len(selected)
    synchronize(device)
    started = time.perf_counter()
    for client_id in selected:
        artifact = store.load(client_id)
        if artifact.fisher_diag is None:
            raise ValueError(f"Client {client_id} has no Diag Fisher cache.")
        fisher = quantize_tensor(
            artifact.fisher_diag.to(device=device, dtype=torch.float32), 15)
        vector = quantize_tensor(
            artifact.vector.to(device=device, dtype=torch.float32), 15)
        fisher_sum.add_(fisher, alpha=weight)
        gradient_sum.add_(fisher * vector, alpha=weight)
        model_sum.add_(vector, alpha=weight)
        for name, value in artifact.buffers.items():
            buffer_sums[name].add_(value.to(device=device, dtype=torch.float32),
                                   alpha=weight)
        del artifact, fisher, vector

    vector_to_parameters(model_sum, model.parameters())
    with torch.no_grad():
        for name, value in model.named_buffers():
            averaged = buffer_sums[name]
            if not value.dtype.is_floating_point:
                averaged = averaged.round()
            value.copy_(averaged.to(value.dtype))

    initial_vector = model_sum.clone()
    candidate = initial_vector.clone()
    momentum = torch.zeros_like(candidate)
    variance = torch.zeros_like(candidate)
    learning_rate = 0.001 if config.model.startswith("resnet18") else 0.01
    best_vector = candidate.clone()
    best_accuracy = -math.inf
    evaluated = False
    for step in range(config.fisher_steps):
        with torch.no_grad():
            gradient = fisher_sum * candidate - gradient_sum
            momentum.mul_(0.9).add_(gradient)
            variance.mul_(0.99).addcmul_(gradient, gradient)
            candidate.addcdiv_(momentum, variance.sqrt().add_(0.01),
                               value=-learning_rate)
        should_evaluate = (
            config.fisher_eval_interval > 0 and
            ((step + 1) % config.fisher_eval_interval == 0 or
             step + 1 == config.fisher_steps))
        if should_evaluate:
            vector_to_parameters(candidate, model.parameters())
            state = {key: value.detach().cpu().clone()
                     for key, value in model.state_dict().items()}
            accuracy, _, _ = evaluate_state(config, state, validation_dataset)
            print(f"[F-SOSA Diag server] step={step + 1}/"
                  f"{config.fisher_steps} val_accuracy={accuracy:.4f}%",
                  flush=True)
            evaluated = True
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_vector = candidate.clone()
    result_vector = best_vector if evaluated else candidate
    if not bool(torch.isfinite(result_vector).all()):
        raise FloatingPointError("F-SOSA Diag aggregation produced non-finite weights.")
    vector_to_parameters(result_vector, model.parameters())
    result = {key: value.detach().cpu().clone()
              for key, value in model.state_dict().items()}
    synchronize(device)
    elapsed = time.perf_counter() - started
    # FP16 model + FP16 diagonal = one FP32 parameter payload/client.
    communication_mb = len(selected) * d * 32 / (8 * MIB)
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, communication_mb, elapsed


def train_fisher_clients(config: BenchmarkConfig, data: ClassificationData,
                         initial_state: Dict[str, torch.Tensor],
                         clients: Sequence[int], store: ArtifactStore,
                         phase: str, request_id: int) -> float:
    elapsed = 0.0
    for client_id in clients:
        artifact, client_elapsed = train_local(
            config, data.clients_train[client_id], initial_state,
            client_id, phase, request_id, optimizer_kind="sgd",
            compute_fisher_diag=True)
        save_started = time.perf_counter()
        store.save(artifact)
        elapsed += client_elapsed + (time.perf_counter() - save_started)
    return elapsed


def write_json_atomic(path: Path, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    temporary.replace(path)
