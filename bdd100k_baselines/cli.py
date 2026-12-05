"""Command-line interface for the BDD100K + YOLOv8s one-shot baselines."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .common import build_context, json_ready
from .runners import run_oneshot


def _boolean(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, received {value!r}.")


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataroot", default=None)
    parser.add_argument("--model", default="yolov8s",
                        choices=["yolov8s"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--num-clients", "--num_clients", dest="num_clients", type=int, default=20)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--partition", default="multilabel_domain",
                        choices=["multilabel_domain", "primary"])
    parser.add_argument("--min-samples-per-client", type=int, default=50)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--server-val-samples", type=int, default=500)
    parser.add_argument("--img-size", "--img_size", dest="img_size", type=int, default=640)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=16)
    parser.add_argument("--local-epochs", "--local_epochs", dest="local_epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mosaic-prob", type=float, default=1.0)
    parser.add_argument("--use-class-weights", type=_boolean, default=False)
    parser.add_argument("--class-weight-power", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--nominal-batch-size", type=int, default=64)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--lr-final-factor", type=float, default=0.1)
    parser.add_argument("--amp", type=_boolean, default=True)
    parser.add_argument("--fisher-max-samples", type=int, default=256)
    parser.add_argument("--fisher-normalization", default="mean_diag",
                        choices=["mean_diag", "none"])
    parser.add_argument("--fisher-diagnostics", type=_boolean, default=True)
    parser.add_argument("--fisher-steps", type=int, default=2000)
    parser.add_argument("--fisher-eval-interval", type=int, default=100)
    parser.add_argument("--kfac-lr", type=float, default=0.001)
    parser.add_argument("--kfac-damping", type=float, default=1e-6)
    parser.add_argument("--eval-conf-threshold", type=float, default=0.001)
    parser.add_argument("--eval-nms-iou-threshold", type=float, default=0.7)
    parser.add_argument("--eval-max-detections", type=int, default=300)
    parser.add_argument("--client-weighting", default="uniform",
                        choices=["uniform", "data"])
    parser.add_argument("--output-dir", default="results/bdd100k_baselines")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BDD100K + YOLOv8s one-shot baselines")
    subparsers = parser.add_subparsers(dest="task", required=True)

    oneshot = subparsers.add_parser("oneshot", help="F-SOSA comparison baselines")
    _add_common(oneshot)
    oneshot.add_argument("--baseline", required=True,
                         choices=["fedfisher", "fedfisher_kfac", "fedfisher_diag",
                                  "fedlpa", "dense"])
    oneshot.add_argument("--fedlpa-coordinator", type=float, default=0.0001)
    oneshot.add_argument("--fedlpa-damping", type=float, default=1e-6)
    oneshot.add_argument("--fedlpa-cg-iterations", type=int, default=100)
    oneshot.add_argument("--fedlpa-cg-tolerance", type=float, default=1e-5)
    oneshot.add_argument("--fedlpa-solver-device", default="cpu",
                         choices=["cpu", "cuda"])
    oneshot.add_argument("--dense-epochs", type=int, default=20)
    oneshot.add_argument("--dense-synthesis-steps", type=int, default=30)
    oneshot.add_argument("--dense-batch-size", type=int, default=2)
    oneshot.add_argument("--dense-synthesis-resolution", type=int, default=128)
    oneshot.add_argument("--dense-latent-dim", type=int, default=256)
    oneshot.add_argument("--dense-generator-lr", type=float, default=1e-3)
    oneshot.add_argument("--dense-student-lr", type=float, default=1e-3)
    oneshot.add_argument("--dense-temperature", type=float, default=4.0)
    oneshot.add_argument("--dense-bn-weight", type=float, default=1.0)
    oneshot.add_argument("--dense-one-hot-weight", type=float, default=1.0)
    oneshot.add_argument("--dense-adversarial-weight", type=float, default=0.5)
    oneshot.add_argument("--dense-tv-weight", type=float, default=1e-4)
    oneshot.add_argument("--dense-box-weight", type=float, default=7.5)
    oneshot.add_argument("--dense-class-weight", type=float, default=0.5)
    oneshot.add_argument("--dense-dfl-weight", type=float, default=1.5)

    return parser


def _resolve_defaults(options: Any) -> None:
    if options.rho is None:
        options.rho = 1.0
    if not 0 < options.rho <= 1:
        raise ValueError("--rho must be in (0, 1].")
    if options.num_clients <= 0 or options.batch_size <= 0:
        raise ValueError("Client and batch counts must be positive.")
    if options.quick:
        options.local_epochs = 1
        options.batch_size = min(options.batch_size, 2)
        options.min_samples_per_client = 1
        options.max_train_samples = options.max_train_samples or max(40, options.num_clients * 2)
        options.max_val_samples = options.max_val_samples or 24
        options.server_val_samples = min(options.server_val_samples, 8)
        options.num_workers = 0
        options.fisher_max_samples = min(options.fisher_max_samples, 2)
        options.fisher_steps = min(options.fisher_steps, 2)
        options.fisher_eval_interval = 0
        if hasattr(options, "dense_epochs"):
            options.dense_epochs = 1
            options.dense_synthesis_steps = min(options.dense_synthesis_steps, 1)
            options.dense_batch_size = min(options.dense_batch_size, 1)
    normalized = options.baseline.replace("-", "_")
    options.run_name = options.run_name or (
        f"bdd100k_{options.model}_{options.task}_{normalized}_seed{options.seed}")


def main(argv: Any = None) -> int:
    parser = build_parser()
    options = parser.parse_args(argv)
    try:
        _resolve_defaults(options)
        print("[BDD baseline] resolved configuration:")
        print(json.dumps(vars(options), indent=2, ensure_ascii=False))
        if options.dry_run:
            return 0
        context = build_context(options)
        result = run_oneshot(context, options)
        print("[BDD baseline] completed:")
        print(json.dumps(json_ready(result), indent=2, ensure_ascii=False))
        return 0
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
