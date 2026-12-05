"""Deterministic, shared edit-request manifests."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Dict, List, Optional
import uuid


@dataclass(frozen=True)
class EditRequest:
    request_id: int
    entered: List[int]
    exited: List[int]


@dataclass(frozen=True)
class EditProtocol:
    version: int
    task: str
    dataset: str
    num_clients: int
    seed: int
    request_count: int
    initial_active: List[int]
    requests: List[EditRequest]
    native_client_ids: Optional[List[str]] = None

    def validate(self) -> None:
        if self.version != 1:
            raise ValueError(f"Unsupported edit protocol version {self.version}.")
        if self.task not in {"unlearning", "incremental"}:
            raise ValueError(f"Unsupported edit task {self.task!r}.")
        if self.num_clients <= self.request_count:
            raise ValueError("num_clients must be larger than request_count.")
        if len(self.requests) != self.request_count:
            raise ValueError(
                f"Expected {self.request_count} requests, got {len(self.requests)}.")
        universe = set(range(self.num_clients))
        active = list(self.initial_active)
        if not active or len(active) != len(set(active)):
            raise ValueError("initial_active must be non-empty and unique.")
        if not set(active).issubset(universe):
            raise ValueError("initial_active contains an out-of-range client.")
        for expected_id, request in enumerate(self.requests, start=1):
            if request.request_id != expected_id:
                raise ValueError("request_id values must be consecutive from one.")
            if set(request.entered).intersection(request.exited):
                raise ValueError("A client cannot enter and exit in one request.")
            if self.task == "unlearning":
                if request.entered or len(request.exited) != 1:
                    raise ValueError("Unlearning manifests require one exit per request.")
                client_id = request.exited[0]
                if client_id not in active:
                    raise ValueError(f"Request exits inactive client {client_id}.")
                active.remove(client_id)
            else:
                if request.exited or len(request.entered) != 1:
                    raise ValueError("Incremental manifests require one entry per request.")
                client_id = request.entered[0]
                if client_id in active or client_id not in universe:
                    raise ValueError(f"Request enters invalid client {client_id}.")
                active.append(client_id)
        if not active:
            raise ValueError("The request stream cannot remove every client.")
        if self.native_client_ids is not None:
            if len(self.native_client_ids) != self.num_clients:
                raise ValueError("native_client_ids length does not match num_clients.")
            if len(set(self.native_client_ids)) != len(self.native_client_ids):
                raise ValueError("native_client_ids must be unique.")

    def to_dict(self) -> Dict:
        return asdict(self)

    @property
    def digest(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def save(self, path: Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["sha256"] = self.digest
        temporary = path.with_name(
            f"{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "EditProtocol":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        expected_digest = payload.pop("sha256", None)
        payload["requests"] = [EditRequest(**item) for item in payload["requests"]]
        protocol = cls(**payload)
        protocol.validate()
        if expected_digest is not None and expected_digest != protocol.digest:
            raise ValueError(f"Protocol digest mismatch in {path}.")
        return protocol


def build_protocol(task: str, dataset: str, num_clients: int, seed: int,
                   request_count: int = 15,
                   native_client_ids: Optional[List[str]] = None) -> EditProtocol:
    """Build one request stream shared verbatim by every method.

    Unlearning begins with all ``N`` clients and removes 15.  Incremental
    learning begins with ``N-15`` clients and adds the held-out 15.  The latter
    definition is required for N=20: an initial 50% edge set would leave only
    ten clients and cannot support fifteen unique arrivals.
    """
    if num_clients <= request_count:
        raise ValueError(
            f"num_clients={num_clients} cannot support {request_count} unique edits.")
    rng = random.Random(int(seed) + (104729 if task == "incremental" else 0))
    order = list(range(num_clients))
    rng.shuffle(order)
    if task == "unlearning":
        initial_active = list(range(num_clients))
        edited = order[:request_count]
        requests = [
            EditRequest(index + 1, entered=[], exited=[client_id])
            for index, client_id in enumerate(edited)
        ]
    elif task == "incremental":
        edited = order[:request_count]
        edited_set = set(edited)
        initial_active = [client_id for client_id in range(num_clients)
                          if client_id not in edited_set]
        requests = [
            EditRequest(index + 1, entered=[client_id], exited=[])
            for index, client_id in enumerate(edited)
        ]
    else:
        raise ValueError(f"Unsupported task {task!r}.")
    protocol = EditProtocol(
        version=1, task=task, dataset=dataset, num_clients=num_clients,
        seed=seed, request_count=request_count,
        initial_active=initial_active, requests=requests,
        native_client_ids=native_client_ids)
    protocol.validate()
    return protocol
