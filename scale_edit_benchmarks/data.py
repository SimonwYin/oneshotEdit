"""Memory-conscious classification data adapters for scale benchmarks."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset, TensorDataset


DATASET_ALIASES = {
    "mnist": "MNIST",
    "svhn": "SVHN",
    "cifar10": "CIFAR10",
    "femnist": "FEMNIST",
    "femnist62": "FEMNIST",
}

MODEL_BY_DATASET = {
    "MNIST": "mnistcnn",
    "SVHN": "cnn",
    "FEMNIST": "nistcnn",
    "CIFAR10": "resnet18_pretrained",
}

CLASS_COUNT_BY_DATASET = {
    "MNIST": 10,
    "SVHN": 10,
    "FEMNIST": 62,
    "CIFAR10": 10,
}


@dataclass
class ClassificationData:
    dataset: str
    clients_train: List[Dataset]
    fixed_test: Optional[Dataset]
    clients_test: Optional[List[Dataset]]
    native_client_ids: Optional[List[str]]
    partition_digest: str
    client_sample_indices: Optional[List[List[int]]] = None

    def test_for_active(self, active_clients: Sequence[int]) -> Dataset:
        if self.clients_test is None:
            if self.fixed_test is None:
                raise RuntimeError("No test dataset is configured.")
            return self.fixed_test
        if not active_clients:
            raise ValueError("Cannot build a FEMNIST test set with no active clients.")
        return ConcatDataset([self.clients_test[index]
                              for index in active_clients])


def canonical_dataset(name: str) -> str:
    key = str(name).replace("-", "").replace("_", "").lower()
    if key == "femnist":
        return "FEMNIST"
    if key not in DATASET_ALIASES:
        raise ValueError(f"Unsupported classification dataset {name!r}.")
    return DATASET_ALIASES[key]


def legacy_dirichlet_partition(labels: np.ndarray, n_clients: int,
                               alpha: float, seed: int,
                               min_samples: int = 1,
                               max_attempts: int = 100) -> List[List[int]]:
    """Reproduce the repository's class-wise Dirichlet call order safely."""
    labels = np.asarray(labels, dtype=np.int64)
    if n_clients <= 0 or alpha <= 0:
        raise ValueError("n_clients and alpha must be positive.")
    classes = int(labels.max()) + 1
    for attempt in range(max_attempts):
        rng = np.random.RandomState(int(seed) + attempt * 1009)
        proportions = np.zeros((n_clients, classes), dtype=np.float64)
        for client_id in range(n_clients):
            proportions[client_id] = rng.dirichlet(
                np.repeat(float(alpha), classes))
        partitions: List[List[int]] = [[] for _ in range(n_clients)]
        for class_id in range(classes):
            class_indices = np.where(labels == class_id)[0]
            rng.shuffle(class_indices)
            class_proportions = proportions[:, class_id]
            class_proportions /= class_proportions.sum()
            cuts = (np.cumsum(class_proportions) * len(class_indices)).astype(int)[:-1]
            for client, split in zip(partitions, np.split(class_indices, cuts)):
                client.extend(split.tolist())
        for client in partitions:
            rng.shuffle(client)
        if min(map(len, partitions), default=0) >= min_samples:
            flattened = [index for client in partitions for index in client]
            if sorted(flattened) != list(range(len(labels))):
                raise RuntimeError("Dirichlet partition lost or duplicated samples.")
            return partitions
    raise RuntimeError(
        f"Could not create {n_clients} non-empty clients after {max_attempts} "
        f"Dirichlet attempts (alpha={alpha}).")


def _partition_digest(partitions: Sequence[Sequence[int]]) -> str:
    digest = hashlib.sha256()
    for client_id, indices in enumerate(partitions):
        digest.update(client_id.to_bytes(8, "little"))
        digest.update(np.asarray(indices, dtype=np.int64).tobytes())
    return digest.hexdigest()


def _load_torchvision(dataset: str, root: Path, num_clients: int,
                      alpha: float, seed: int) -> ClassificationData:
    from torchvision import datasets, transforms

    root.mkdir(parents=True, exist_ok=True)
    if dataset == "MNIST":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train = datasets.MNIST(str(root / "mnist"), train=True,
                               download=True, transform=transform)
        test = datasets.MNIST(str(root / "mnist"), train=False,
                              download=True, transform=transform)
        labels = np.asarray(train.targets)
    elif dataset == "SVHN":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5),
                                 (0.5, 0.5, 0.5)),
        ])
        train = datasets.SVHN(str(root / "svhn"), split="train",
                              download=True, transform=transform)
        test = datasets.SVHN(str(root / "svhn"), split="test",
                             download=True, transform=transform)
        labels = np.asarray(train.labels)
    elif dataset == "CIFAR10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.491, 0.482, 0.447),
                                 (0.247, 0.243, 0.262)),
        ])
        train = datasets.CIFAR10(str(root / "cifar10"), train=True,
                                 download=True, transform=transform)
        test = datasets.CIFAR10(str(root / "cifar10"), train=False,
                                download=True, transform=transform)
        labels = np.asarray(train.targets)
    else:
        raise ValueError(dataset)
    partitions = legacy_dirichlet_partition(
        labels, num_clients, alpha, seed, min_samples=1)
    return ClassificationData(
        dataset=dataset,
        clients_train=[Subset(train, indices) for indices in partitions],
        fixed_test=test,
        clients_test=None,
        native_client_ids=None,
        partition_digest=_partition_digest(partitions),
        client_sample_indices=partitions,
    )


def _json_split(path: Path) -> str:
    parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    if "train" in parts or "train" in name:
        return "train"
    if "test" in parts or "test" in name:
        return "test"
    return "unspecified"


def _femnist_metadata(root: Path) -> Tuple[List[Path], Dict[str, List[Tuple[Path, str, int]]]]:
    files = sorted(root.rglob("*.json"))
    if not files:
        raise FileNotFoundError(
            f"No LEAF FEMNIST JSON files were found under {root}. "
            f"Expected files below {root / 'train'} and {root / 'test'}; "
            "check --femnist-root or FEMNIST_ROOT.")
    references: Dict[str, List[Tuple[Path, str, int]]] = defaultdict(list)
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        users = payload.get("users", [])
        counts = payload.get("num_samples", [])
        user_data = payload.get("user_data", {})
        if len(users) != len(counts):
            raise ValueError(f"users/num_samples length mismatch in {path}.")
        for user_id, count in zip(users, counts):
            if user_id not in user_data:
                raise ValueError(f"Missing user_data[{user_id!r}] in {path}.")
            references[str(user_id)].append(
                (path, _json_split(path), int(count)))
    return files, references


def _tensor_dataset(parts: List[Tuple[List, List]]) -> TensorDataset:
    if not parts:
        return TensorDataset(torch.empty((0, 1, 28, 28)),
                             torch.empty((0,), dtype=torch.long))
    features = torch.tensor(
        [sample for samples, _ in parts for sample in samples],
        dtype=torch.float32)
    labels = torch.tensor(
        [label for _, labels_part in parts for label in labels_part],
        dtype=torch.long)
    if features.ndim == 2:
        features = features.reshape(-1, 1, 28, 28)
    if features.ndim != 4 or tuple(features.shape[1:]) != (1, 28, 28):
        raise ValueError(f"Unexpected FEMNIST feature shape {tuple(features.shape)}.")
    if len(features) != len(labels):
        raise ValueError("FEMNIST feature/label count mismatch.")
    if len(labels) and (int(labels.min()) < 0 or int(labels.max()) >= 62):
        raise ValueError("FEMNIST labels must be in [0, 61].")
    return TensorDataset(features, labels)


def _split_native_user(dataset: TensorDataset, user_id: str,
                       seed: int, train_ratio: float) -> Tuple[Dataset, Dataset]:
    if len(dataset) < 2:
        raise ValueError(f"FEMNIST user {user_id!r} has fewer than two samples.")
    train_size = min(len(dataset) - 1,
                     max(1, int(train_ratio * len(dataset))))
    generator = torch.Generator().manual_seed(
        int(hashlib.sha256(f"{seed}:{user_id}".encode()).hexdigest()[:16], 16))
    order = torch.randperm(len(dataset), generator=generator).tolist()
    return (Subset(dataset, order[:train_size]),
            Subset(dataset, order[train_size:]))


def _update_native_dataset_digest(digest, dataset: Dataset) -> None:
    """Hash the actual selected FEMNIST samples, not only user/count metadata."""
    if isinstance(dataset, TensorDataset):
        features, labels = dataset.tensors
    elif (isinstance(dataset, Subset) and
          isinstance(dataset.dataset, TensorDataset)):
        indices = torch.as_tensor(dataset.indices, dtype=torch.long)
        features = dataset.dataset.tensors[0].index_select(0, indices)
        labels = dataset.dataset.tensors[1].index_select(0, indices)
    else:
        raise TypeError(
            f"Unsupported native FEMNIST dataset type {type(dataset).__name__}.")
    digest.update(np.asarray(features.contiguous()).tobytes())
    digest.update(np.asarray(labels.contiguous()).tobytes())


def _load_native_femnist(root: Path, num_clients: int, seed: int,
                          min_samples: int, train_ratio: float) -> ClassificationData:
    files, references = _femnist_metadata(root)
    eligible = sorted(
        user_id for user_id, refs in references.items()
        if sum(count for _, _, count in refs) >= min_samples)
    if len(eligible) < num_clients:
        raise ValueError(
            f"FEMNIST has {len(eligible)} eligible native users with at least "
            f"{min_samples} samples, but scale {num_clients} was requested.")
    # One global permutation makes the 20/50/100/200/500 samples nested.
    rng = np.random.RandomState(int(seed))
    selected = [eligible[index] for index in rng.permutation(len(eligible))[:num_clients]]
    selected_set = set(selected)
    by_user_split: Dict[str, Dict[str, List[Tuple[List, List]]]] = {
        user_id: defaultdict(list) for user_id in selected
    }
    for path in files:
        relevant = [user_id for user_id in selected
                    if any(ref_path == path for ref_path, _, _ in references[user_id])]
        if not relevant:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        split = _json_split(path)
        for user_id in relevant:
            if user_id not in selected_set or user_id not in payload["user_data"]:
                continue
            record = payload["user_data"][user_id]
            xs, ys = record.get("x", []), record.get("y", [])
            if len(xs) != len(ys):
                raise ValueError(f"Feature/label mismatch for FEMNIST user {user_id}.")
            by_user_split[user_id][split].append((xs, ys))

    clients_train: List[Dataset] = []
    clients_test: List[Dataset] = []
    count_manifest: List[List[int]] = []
    for user_id in selected:
        split_parts = by_user_split[user_id]
        if split_parts.get("train") and split_parts.get("test"):
            train_dataset = _tensor_dataset(split_parts["train"])
            test_dataset = _tensor_dataset(split_parts["test"])
        else:
            all_parts = []
            for parts in split_parts.values():
                all_parts.extend(parts)
            combined = _tensor_dataset(all_parts)
            train_dataset, test_dataset = _split_native_user(
                combined, user_id, seed, train_ratio)
        if not len(train_dataset) or not len(test_dataset):
            raise ValueError(f"FEMNIST user {user_id!r} has an empty train/test split.")
        clients_train.append(train_dataset)
        clients_test.append(test_dataset)
        count_manifest.append([len(train_dataset), len(test_dataset)])
    digest = hashlib.sha256()
    for user_id, counts, train_dataset, test_dataset in zip(
            selected, count_manifest, clients_train, clients_test):
        digest.update(user_id.encode("utf-8"))
        digest.update(np.asarray(counts, dtype=np.int64).tobytes())
        _update_native_dataset_digest(digest, train_dataset)
        _update_native_dataset_digest(digest, test_dataset)
    return ClassificationData(
        dataset="FEMNIST", clients_train=clients_train, fixed_test=None,
        clients_test=clients_test, native_client_ids=selected,
        partition_digest=digest.hexdigest(),
        client_sample_indices=None)


def load_classification_data(dataset: str, root: Path, num_clients: int,
                             alpha: float, seed: int,
                             femnist_root: Optional[Path] = None,
                             femnist_min_samples: int = 100,
                             femnist_train_ratio: float = 0.8) -> ClassificationData:
    dataset = canonical_dataset(dataset)
    if dataset == "FEMNIST":
        target = Path(femnist_root) if femnist_root else Path(root) / "FeMNIST"
        return _load_native_femnist(
            target, num_clients, seed, femnist_min_samples,
            femnist_train_ratio)
    return _load_torchvision(dataset, Path(root), num_clients, alpha, seed)
