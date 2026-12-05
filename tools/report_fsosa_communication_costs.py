#!/usr/bin/env python3
"""Report F-SOSA communication payloads without data loading or training.

The report mirrors the accounting used by ``main.py`` and
``utils/compress_fisher.py``:

* one shared FP32 broadcast (32 bits/parameter) reaches all active clients;
* only the ``P`` selected clients upload an FP16-accounted quantized model
  (16 bits/parameter);
* FedFisher-Diag uploads one 16-bit value per parameter;
* FedFisher-KFAC uploads the repository's low-rank quantized payload.

Despite the historical ``MB`` label, the repository divides by 1024**2, so
all values emitted here are MiB-compatible MB values.  This module deliberately
uses only the Python standard library: it does not import torch, construct a
model, load a dataset, load a checkpoint, or run Fisher/training code.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple


BITS_PER_BYTE = 8
BYTES_PER_MB = 1024 * 1024
FP32_BITS = 32
QUANTIZED_MODEL_BITS = 16
DIAG_FISHER_BITS = 16
KFAC_VALUE_BITS = 9
KFAC_SCALE_BITS = 32


@dataclass(frozen=True)
class ModelSpec:
    dataset: str
    model: str
    parameter_count: int
    # Each pair is (activation-factor dimension, gradient-factor dimension).
    kfac_factor_dims: Tuple[Tuple[int, int], ...] = ()
    # One size for each parameter block represented by fallback Diag Fisher.
    kfac_diag_block_sizes: Tuple[int, ...] = ()
    # Used when the exact payload comes from the current real experiment path.
    kfac_fisher_bits_override: Optional[int] = None
    kfac_rank_override: Optional[int] = None
    source: str = ""


@dataclass(frozen=True)
class KfacPayload:
    bits: int
    rank: Optional[int]
    method: str


def _resnet18_factor_dims() -> Tuple[Tuple[int, int], ...]:
    """KFAC dimensions for the repository's CIFAR ResNet18 (10 classes)."""
    pairs = [(3 * 3 * 3, 64)]
    pairs.extend([(64 * 3 * 3, 64), (64 * 3 * 3, 64)] * 2)
    pairs.extend([
        (64 * 3 * 3, 128), (128 * 3 * 3, 128), (64, 128),
        (128 * 3 * 3, 128), (128 * 3 * 3, 128),
        (128 * 3 * 3, 256), (256 * 3 * 3, 256), (128, 256),
        (256 * 3 * 3, 256), (256 * 3 * 3, 256),
        (256 * 3 * 3, 512), (512 * 3 * 3, 512), (256, 512),
        (512 * 3 * 3, 512), (512 * 3 * 3, 512),
    ])
    # nngeometry appends a constant input for the Linear bias: 512 + 1.
    pairs.append((513, 10))
    return tuple(pairs)


# These are the model/dataset pairs used by the repository's F-SOSA scripts.
# CIFAR10 intentionally has both the legacy CNN and ResNet18-pretrained paths.
MODEL_SPECS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        dataset="MNIST",
        model="mnistcnn",
        parameter_count=421_408,
        kfac_factor_dims=((9, 32), (32 * 3 * 3, 64),
                          (64 * 7 * 7, 128), (128, 10)),
        source="models.MNISTCNN (bias=False, 10 classes)",
    ),
    ModelSpec(
        dataset="SVHN",
        model="cnn",
        parameter_count=939_616,
        kfac_factor_dims=((3 * 5 * 5, 32), (32 * 5 * 5, 64),
                          (64 * 5 * 5, 512), (512, 128), (128, 10)),
        source="models.FedNet (bias=False, 10 classes)",
    ),
    ModelSpec(
        dataset="CIFAR10",
        model="cnn",
        parameter_count=939_616,
        kfac_factor_dims=((3 * 5 * 5, 32), (32 * 5 * 5, 64),
                          (64 * 5 * 5, 512), (512, 128), (128, 10)),
        source="models.FedNet (bias=False, 10 classes)",
    ),
    ModelSpec(
        dataset="CIFAR10",
        model="resnet18_pretrained",
        parameter_count=11_173_962,
        kfac_factor_dims=_resnet18_factor_dims(),
        # ResNet18 has five BN blocks at each width; weight+bias are Diag.
        kfac_diag_block_sizes=tuple(
            size for channels in (64, 128, 256, 512)
            for size in [2 * channels] * 5
        ),
        source="models.ResNet18_pretrained (CIFAR stem, 10 classes)",
    ),
    ModelSpec(
        dataset="FEMNIST",
        model="nistcnn",
        parameter_count=6_601_504,
        kfac_factor_dims=((25, 32), (32 * 5 * 5, 64),
                          (64 * 7 * 7, 2048), (2048, 62)),
        source="models.NISTNet (bias=False, 62 classes)",
    ),
    ModelSpec(
        dataset="BDD100K",
        model="yolov8s",
        parameter_count=11_139_470,
        # Exact current 10-class YOLOv8s result: rank=161 and 22,229,281 B.
        kfac_fisher_bits_override=177_834_248,
        kfac_rank_override=161,
        source=("current BDD100K YOLOv8s run metadata; 63 KFAC blocks, "
                "115 fallback-Diag blocks"),
    ),
)


def bits_to_mb(bits: int) -> float:
    return bits / (BITS_PER_BYTE * BYTES_PER_MB)


def generic_kfac_payload(spec: ModelSpec) -> KfacPayload:
    """Reproduce ``compress_fisher_kfac``'s generic d_new calculation."""
    if spec.kfac_fisher_bits_override is not None:
        return KfacPayload(
            bits=spec.kfac_fisher_bits_override,
            rank=spec.kfac_rank_override,
            method="exact_experiment_payload",
        )
    if not spec.kfac_factor_dims:
        raise ValueError(f"No KFAC structure metadata for {spec.dataset}/{spec.model}")

    # This is r1 from utils/compress_fisher.py.  Its s_svd expression reduces
    # exactly to floor(2*d/r1) for positive values.
    r1 = sum(2 * a + 2 * g + 2 for a, g in spec.kfac_factor_dims)
    r1 += sum(block_size + 1 for block_size in spec.kfac_diag_block_sizes)
    rank = (2 * spec.parameter_count) // r1

    payload_bits = 0
    for a_dim, g_dim in spec.kfac_factor_dims:
        a_rank = min(a_dim, rank)
        g_rank = min(g_dim, rank)
        payload_values = (
            2 * a_dim * a_rank + a_rank
            + 2 * g_dim * g_rank + g_rank
        )
        payload_bits += payload_values * KFAC_VALUE_BITS + 6 * KFAC_SCALE_BITS
    for block_size in spec.kfac_diag_block_sizes:
        payload_bits += block_size * KFAC_VALUE_BITS + KFAC_SCALE_BITS

    return KfacPayload(
        bits=payload_bits,
        rank=rank,
        method="repository_generic_low_rank_formula",
    )


def build_group_rows(
    specs: Sequence[ModelSpec] = MODEL_SPECS,
    epochs: int = 1,
) -> tuple[list[dict], list[dict]]:
    if epochs != 1:
        raise ValueError("This cost-only report is intentionally fixed to one epoch")

    selected_rows: list[dict] = []
    unselected_rows: list[dict] = []
    for spec in specs:
        kfac = generic_kfac_payload(spec)
        broadcast_mb = bits_to_mb(spec.parameter_count * FP32_BITS)
        upload_model_mb = bits_to_mb(
            spec.parameter_count * QUANTIZED_MODEL_BITS)
        diag_fisher_mb = bits_to_mb(
            spec.parameter_count * DIAG_FISHER_BITS)
        kfac_fisher_mb = bits_to_mb(kfac.bits)

        common = {
            "epoch": 1,
            "aggregation": 1,
            "dataset": spec.dataset,
            "model": spec.model,
            "parameter_count": spec.parameter_count,
            "whole_round_broadcast_mb": broadcast_mb,
            "whole_round_downlink_formula_mb": f"{broadcast_mb:.6f}",
            "whole_round_uplink_diag_formula_mb": (
                f"P * {upload_model_mb + diag_fisher_mb:.6f}"),
            "whole_round_uplink_kfac_formula_mb": (
                f"P * {upload_model_mb + kfac_fisher_mb:.6f}"),
            "whole_round_total_diag_formula_mb": (
                f"{broadcast_mb:.6f} + P * {upload_model_mb + diag_fisher_mb:.6f}"),
            "whole_round_total_kfac_formula_mb": (
                f"{broadcast_mb:.6f} + P * {upload_model_mb + kfac_fisher_mb:.6f}"),
            "kfac_rank": kfac.rank,
            "kfac_payload_method": kfac.method,
        }
        selected_rows.append({
            **common,
            "client_group": "selected",
            "client_count_symbol": "P",
            "uplink_model_quant16_per_client_mb": upload_model_mb,
            "uplink_model_group_formula_mb": (
                f"P * {upload_model_mb:.6f}"),
            "uplink_diag_fisher_quant16_per_client_mb": diag_fisher_mb,
            "uplink_diag_fisher_group_formula_mb": (
                f"P * {diag_fisher_mb:.6f}"),
            "uplink_kfac_fisher_compressed_per_client_mb": kfac_fisher_mb,
            "uplink_kfac_fisher_group_formula_mb": (
                f"P * {kfac_fisher_mb:.6f}"),
            "uplink_total_diag_group_formula_mb": (
                f"P * {upload_model_mb + diag_fisher_mb:.6f}"),
            "uplink_total_kfac_group_formula_mb": (
                f"P * {upload_model_mb + kfac_fisher_mb:.6f}"),
        })
        unselected_rows.append({
            **common,
            "client_group": "unselected",
            "client_count_symbol": "M - P",
            "uplink_model_quant16_per_client_mb": 0.0,
            "uplink_model_group_formula_mb": "0",
            "uplink_diag_fisher_quant16_per_client_mb": 0.0,
            "uplink_diag_fisher_group_formula_mb": "0",
            "uplink_kfac_fisher_compressed_per_client_mb": 0.0,
            "uplink_kfac_fisher_group_formula_mb": "0",
            "uplink_total_diag_group_formula_mb": "0",
            "uplink_total_kfac_group_formula_mb": "0",
        })
    return selected_rows, unselected_rows


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty report")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _rounded(row: dict) -> dict:
    return {
        key: round(value, 6) if isinstance(value, float) else value
        for key, value in row.items()
    }


def _print_group_table(title: str, rows: Sequence[dict]) -> None:
    print(title)
    header = (
        f"{'dataset/model':<36} {'count':<7} "
        f"{'up model':>11} {'up Diag F':>11} {'up KFAC F':>11}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        name = f"{row['dataset']}/{row['model']}"
        print(
            f"{name:<36} {row['client_count_symbol']:<7} "
            f"{row['uplink_model_group_formula_mb']:>11} "
            f"{row['uplink_diag_fisher_group_formula_mb']:>11} "
            f"{row['uplink_kfac_fisher_group_formula_mb']:>11}"
        )


def print_report(
    selected_rows: Sequence[dict],
    unselected_rows: Sequence[dict],
) -> None:
    print("F-SOSA communication-only report (MB = 1024^2 bytes)")
    print("epochs=1, aggregations=1, total clients=M, selected=P")
    for row in selected_rows:
        print(f"{row['dataset']}/{row['model']} shared broadcast: "
              f"{row['whole_round_broadcast_mb']:.6f} MiB")
    print()
    _print_group_table("Selected clients", selected_rows)
    print()
    _print_group_table("Unselected clients", unselected_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report F-SOSA communication without loading data/training")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/fsosa_communication_costs"),
        help="Directory for CSV and JSON output",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        choices=[1],
        help="Fixed at one; retained in the report as requested",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected_rows, unselected_rows = build_group_rows(epochs=args.epochs)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        output_dir / "fsosa_selected_clients_communication_mb.csv",
        selected_rows,
    )
    write_csv(
        output_dir / "fsosa_unselected_clients_communication_mb.csv",
        unselected_rows,
    )
    payload = {
        "assumptions": {
            "epochs": 1,
            "aggregations": 1,
            "active_client_count_symbol": "M",
            "selected_client_count_symbol": "P",
            "unselected_client_count_symbol": "M - P",
            "selected_client_uploads": True,
            "unselected_client_uploads": False,
            "all_active_clients_receive_fp32_downlink": True,
            "broadcasts_charged_per_aggregation": 1,
            "mb_definition": "1024^2 bytes (repository-compatible MiB)",
            "training_or_data_loading": False,
            "model_and_diag_scale_metadata_counted": False,
        },
        "model_specs": [asdict(spec) for spec in MODEL_SPECS],
        "selected_clients": [_rounded(row) for row in selected_rows],
        "unselected_clients": [_rounded(row) for row in unselected_rows],
    }
    with (output_dir / "fsosa_communication_mb.json").open(
            "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print_report(selected_rows, unselected_rows)
    print()
    print(f"Wrote reports to: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
