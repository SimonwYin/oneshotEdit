"""Command line entry point for one scale/method job and aggregation."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, Iterable, List
import uuid

from .core import BenchmarkConfig, write_json_atomic
from .data import canonical_dataset, load_classification_data
from .methods import (
    INCREMENTAL_METHODS,
    UNLEARNING_METHODS,
    canonical_method,
    reprice_saved_result,
    run_method,
)
from .protocol import EditProtocol, build_protocol


SUMMARY_FIELDS = [
    "task", "dataset", "model", "alpha", "num_clients", "seed", "method",
    "fisher_variant", "request_count", "mean_accuracy_pct", "std_accuracy_pct",
    "mean_parallel_time_seconds", "sum_parallel_time_seconds",
    "mean_wall_algorithm_seconds", "sum_wall_algorithm_seconds",
    "mean_communication_mb", "sum_communication_mb", "no_op_requests",
    "protocol_sha256", "partition_sha256", "source_schema_version", "result_file",
]


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("task", choices=["unlearning", "incremental"])
    parser.add_argument("--dataset", required=True,
                        choices=["MNIST", "SVHN", "FEMNIST", "FeMNIST", "CIFAR10"])
    parser.add_argument("--num-clients", type=int, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--request-count", type=int, default=15)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--femnist-root", default=None)
    parser.add_argument("--femnist-min-samples", type=int, default=100)
    parser.add_argument("--femnist-train-ratio", type=float, default=0.8)
    parser.add_argument("--output-dir", default="results/classification_scale_editing")
    parser.add_argument("--local-epochs", type=int, default=50)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument(
        "--fine-tune-lr", type=float, default=None,
        help="Fine-tuning LR; defaults to --lr / 10.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--fsosa-rho", type=float, default=0.5)
    parser.add_argument("--fats-rho", type=float, default=0.5)
    parser.add_argument("--retrain-rho", type=float, default=0.5)
    parser.add_argument("--fisher-steps", type=int, default=2000)
    parser.add_argument("--fisher-eval-interval", type=int, default=100)
    parser.add_argument("--server-validation-samples", type=int, default=500)
    parser.add_argument("--fedrr-optimizer", choices=["adahessian", "sgd"],
                        default="adahessian")
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Shared-request classification model-editing scale benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run one dataset/scale/method")
    _add_run_arguments(run_parser)
    summary_parser = subparsers.add_parser(
        "summarize", help="rebuild task summary CSV/JSON from result files")
    summary_parser.add_argument("--output-dir", required=True)
    summary_parser.add_argument("--task", choices=["unlearning", "incremental"],
                                required=True)
    return parser


def _result_path(output_dir: Path, task: str, dataset: str,
                 num_clients: int, seed: int, method: str) -> Path:
    return (output_dir / task / dataset.lower() / f"n{num_clients}" /
            f"seed{seed}" / f"{method}.json")


def _protocol_path(output_dir: Path, task: str, dataset: str,
                   num_clients: int, seed: int) -> Path:
    return (output_dir / task / "protocols" /
            f"{dataset.lower()}_n{num_clients}_seed{seed}.json")


def _partition_path(output_dir: Path, task: str, dataset: str,
                    num_clients: int, seed: int) -> Path:
    return (output_dir / task / "partitions" /
            f"{dataset.lower()}_n{num_clients}_seed{seed}.json")


def _persist_or_validate_partition(path: Path, data, dataset: str,
                                   num_clients: int, seed: int,
                                   alpha: float) -> None:
    payload = {
        "schema_version": 1,
        "dataset": dataset,
        "num_clients": int(num_clients),
        "seed": int(seed),
        "alpha": None if dataset == "FEMNIST" else float(alpha),
        "partition_sha256": data.partition_digest,
        "native_client_ids": data.native_client_ids,
        "client_sample_indices": data.client_sample_indices,
        "client_train_sizes": [len(item) for item in data.clients_train],
        "client_test_sizes": (None if data.clients_test is None else
                              [len(item) for item in data.clients_test]),
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(
                f"Regenerated data partition does not match persisted manifest {path}.")
    else:
        write_json_atomic(path, payload)


def _write_events_csv(path: Path, events: List[Dict]) -> None:
    if not events:
        return
    fields = list(events[0].keys())
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for event in events:
            row = dict(event)
            for field in ("entered", "exited", "active_clients",
                          "selected_clients", "trained_clients"):
                row[field] = json.dumps(row[field], separators=(",", ":"))
            writer.writerow(row)
    temporary.replace(path)


def _summary_rows(output_dir: Path, task: str) -> List[Dict]:
    root = output_dir / task
    rows = []
    if not root.exists():
        return rows
    for path in sorted(root.rglob("*.json")):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if result.get("task") != task or "summary" not in result:
            continue
        source_schema = result["schema_version"]
        result = reprice_saved_result(result)
        row = {
            "task": result["task"],
            "dataset": result["dataset"],
            "model": result["model"],
            "alpha": result.get("alpha"),
            "num_clients": result["num_clients"],
            "seed": result["seed"],
            "method": result["method"],
            "fisher_variant": result.get("fisher_variant"),
            **result["summary"],
            "protocol_sha256": result["protocol_sha256"],
            "partition_sha256": result["partition_sha256"],
            "source_schema_version": source_schema,
            "result_file": str(path.resolve()),
        }
        rows.append(row)
    rows.sort(key=lambda item: (
        item["dataset"], int(item["num_clients"]), item["method"],
        int(item["seed"])))
    return rows


def summarize(output_dir: Path, task: str) -> List[Dict]:
    output_dir = Path(output_dir)
    rows = _summary_rows(output_dir, task)
    target_dir = output_dir / task
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_target = target_dir / "summary_15_requests.csv"
    csv_temp = csv_target.with_name(
        f"{csv_target.name}.{uuid.uuid4().hex}.tmp")
    with csv_temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in SUMMARY_FIELDS})
    csv_temp.replace(csv_target)
    write_json_atomic(target_dir / "summary_15_requests.json", {
        "task": task,
        "row_count": len(rows),
        "request_count_per_row": 15,
        "communication_accounting": "single_broadcast_per_round",
        "rows": rows,
    })
    print(f"[scale summary] rows={len(rows)} csv={csv_target.resolve()}",
          flush=True)
    return rows


def run_job(options: argparse.Namespace) -> int:
    dataset = canonical_dataset(options.dataset)
    method = canonical_method(options.method)
    if options.request_count != 15:
        raise ValueError(
            "This benchmark is defined for exactly 15 requests; "
            "--request-count must be 15.")
    allowed = (UNLEARNING_METHODS if options.task == "unlearning"
               else INCREMENTAL_METHODS)
    if method not in allowed:
        raise ValueError(f"{method!r} is not valid for {options.task}: {allowed}")
    output_dir = Path(options.output_dir)
    result_path = _result_path(
        output_dir, options.task, dataset, options.num_clients,
        options.seed, method)
    if options.dry_run:
        print(json.dumps(vars(options), indent=2, ensure_ascii=False), flush=True)
        print(f"[scale runner] would write {result_path.resolve()}", flush=True)
        return 0

    local_epochs = 1 if options.quick else options.local_epochs
    fine_epochs = 1 if options.quick else options.fine_tune_epochs
    fine_tune_lr = (options.lr / 10.0 if options.fine_tune_lr is None
                    else options.fine_tune_lr)
    fisher_steps = 2 if options.quick else options.fisher_steps
    fisher_interval = 0 if options.quick else options.fisher_eval_interval
    validation_samples = 16 if options.quick else options.server_validation_samples
    config = BenchmarkConfig(
        task=options.task, dataset=dataset, num_clients=options.num_clients,
        seed=options.seed, alpha=options.alpha,
        request_count=options.request_count, local_epochs=local_epochs,
        fine_tune_epochs=fine_epochs, batch_size=options.batch_size,
        eval_batch_size=options.eval_batch_size,
        learning_rate=options.lr,
        fine_tune_learning_rate=fine_tune_lr,
        device=options.device, num_workers=options.num_workers,
        fsosa_rho=options.fsosa_rho, fats_rho=options.fats_rho,
        retrain_rho=options.retrain_rho, fisher_steps=fisher_steps,
        fisher_eval_interval=fisher_interval,
        server_validation_samples=validation_samples,
        fedrr_optimizer=options.fedrr_optimizer,
        data_root=str(Path(options.data_root).resolve()),
        femnist_root=(None if not options.femnist_root else
                      str(Path(options.femnist_root).resolve())),
        femnist_min_samples=options.femnist_min_samples,
        femnist_train_ratio=options.femnist_train_ratio,
        output_dir=str(output_dir), keep_artifacts=options.keep_artifacts,
        quick=options.quick)
    config.validate()
    data = load_classification_data(
        dataset, Path(options.data_root), options.num_clients,
        options.alpha, options.seed,
        femnist_root=(Path(options.femnist_root)
                       if options.femnist_root else None),
        femnist_min_samples=options.femnist_min_samples,
        femnist_train_ratio=options.femnist_train_ratio)
    _persist_or_validate_partition(
        _partition_path(output_dir, options.task, dataset,
                        options.num_clients, options.seed),
        data, dataset, options.num_clients, options.seed, options.alpha)
    protocol_path = _protocol_path(
        output_dir, options.task, dataset, options.num_clients, options.seed)
    if protocol_path.exists():
        protocol = EditProtocol.load(protocol_path)
        if (protocol.task != options.task or
                protocol.dataset != dataset or
                protocol.native_client_ids != data.native_client_ids or
                protocol.num_clients != options.num_clients or
                protocol.seed != options.seed or
                protocol.request_count != options.request_count):
            raise ValueError(
                f"Existing protocol {protocol_path} does not match this data job.")
    else:
        protocol = build_protocol(
            options.task, dataset, options.num_clients, options.seed,
            request_count=options.request_count,
            native_client_ids=data.native_client_ids)
        protocol.save(protocol_path)
    if options.resume and result_path.exists():
        try:
            existing = json.loads(result_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"Cannot resume from unreadable result {result_path}.") from exc
        mismatches = []
        if existing.get("config") != asdict(config):
            mismatches.append("configuration")
        if existing.get("protocol_sha256") != protocol.digest:
            mismatches.append("protocol")
        if existing.get("partition_sha256") != data.partition_digest:
            mismatches.append("partition")
        if existing.get("method") != method:
            mismatches.append("method")
        if mismatches:
            raise ValueError(
                f"Refusing stale --resume result {result_path}: "
                f"{', '.join(mismatches)} changed. Use RESUME=0 to rerun "
                "and replace this method result, or choose a new OUTPUT_DIR.")
        repriced = reprice_saved_result(existing)
        if repriced is not existing:
            _write_events_csv(result_path.with_suffix(".events.csv"), repriced["events"])
            write_json_atomic(result_path, repriced)
            print(f"[scale runner] repriced archived communication: {result_path.resolve()}",
                  flush=True)
        print(
            f"[scale runner] resume verified: keeping {result_path.resolve()}",
            flush=True)
        return 0
    print(
        f"[scale runner] task={options.task} dataset={dataset} "
        f"model={config.model} alpha="
        f"{'N/A' if dataset == 'FEMNIST' else options.alpha} "
        f"N={options.num_clients} method={method} "
        f"protocol={protocol.digest} partition={data.partition_digest}",
        flush=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result = run_method(
        config, data, protocol, method, run_dir=result_path.parent)
    write_json_atomic(result_path, result)
    _write_events_csv(result_path.with_suffix(".events.csv"), result["events"])
    print(f"[scale runner] result={result_path.resolve()}", flush=True)
    print(
        "[scale runner] summary is rebuilt once by the launcher after all "
        "jobs, avoiding concurrent summary-writer races.",
        flush=True)
    return 0


def main(argv: Iterable[str] = None) -> int:
    parser = build_parser()
    options = parser.parse_args(argv)
    if options.command == "summarize":
        summarize(Path(options.output_dir), options.task)
        return 0
    return run_job(options)
