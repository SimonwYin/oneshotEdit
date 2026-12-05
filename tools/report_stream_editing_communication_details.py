#!/usr/bin/env python3
"""Report detailed stream-editing communication without expensive work.

The report covers BDD100K, MNIST, SVHN, CIFAR10, and FEMNIST.  It reuses the
exact cost-only stream state transitions and repository Fisher payload
metadata, but does not import torch, load a dataset/checkpoint, train a model,
compute a Fisher matrix, aggregate, evaluate, or plot.

An optional original result/log pair can be used to replay a historical
``main.py`` request sequence, Bernoulli outcomes, and selected clients exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

try:
    from .report_fsosa_communication_costs import (
        MODEL_SPECS,
        bits_to_mb,
        generic_kfac_payload,
    )
    from .simulate_bdd100k_yolov8s_stream_editing_costs import (
        CostConfig,
        EditRequest,
        ReferenceFsosaTrace,
        ReferenceMainLogTrace,
        load_edit_requests,
        load_reference_fsosa_trace,
        load_reference_main_log_trace,
        simulate,
    )
except ImportError:  # Support direct ``python tools/<this-file>.py`` usage.
    from report_fsosa_communication_costs import (  # type: ignore
        MODEL_SPECS,
        bits_to_mb,
        generic_kfac_payload,
    )
    from simulate_bdd100k_yolov8s_stream_editing_costs import (  # type: ignore
        CostConfig,
        EditRequest,
        ReferenceFsosaTrace,
        ReferenceMainLogTrace,
        load_edit_requests,
        load_reference_fsosa_trace,
        load_reference_main_log_trace,
        simulate,
    )


@dataclass(frozen=True)
class DatasetProfile:
    dataset: str
    model: str
    parameter_count: int
    kfac_fisher_bits_per_client: int
    kfac_rank: Optional[int]
    payload_source: str
    fisher_method: str = "kfac"

    @property
    def slug(self) -> str:
        return f"{self.dataset}_{self.model}".lower()

    @property
    def fp32_model_mib(self) -> float:
        return bits_to_mb(self.parameter_count * 32)

    @property
    def fp16_local_model_mib(self) -> float:
        return bits_to_mb(self.parameter_count * 16)

    @property
    def kfac_fisher_mib(self) -> float:
        return bits_to_mb(self.kfac_fisher_bits_per_client)


def default_profiles() -> List[DatasetProfile]:
    profiles = []
    for dataset, model in (
        ("BDD100K", "yolov8s"),
        ("MNIST", "mnistcnn"),
        ("SVHN", "cnn"),
        ("CIFAR10", "cnn"),
        ("FEMNIST", "nistcnn"),
    ):
        spec = next(
            item for item in MODEL_SPECS
            if item.dataset == dataset and item.model == model)
        if dataset == "MNIST":
            # The supplied historical stream run explicitly uses
            # fedfisher_diag.  Its quantized diagonal Fisher payload has one
            # FP16 value per model parameter.
            fisher_bits = spec.parameter_count * 16
            fisher_rank = None
            payload_source = "historical_main_py_fedfisher_diag"
            fisher_method = "diag"
        else:
            kfac = generic_kfac_payload(spec)
            fisher_bits = kfac.bits
            fisher_rank = kfac.rank
            payload_source = kfac.method
            fisher_method = "kfac"
        if fisher_method == "kfac" and fisher_rank is None:
            raise ValueError(f"Missing K-FAC rank for {dataset}/{model}")
        profiles.append(DatasetProfile(
            dataset=dataset,
            model=model,
            parameter_count=spec.parameter_count,
            kfac_fisher_bits_per_client=fisher_bits,
            kfac_rank=fisher_rank,
            payload_source=payload_source,
            fisher_method=fisher_method,
        ))
    return profiles


def _initial_selected(
    initial_active: Sequence[int], seed: int, rho: float,
) -> List[int]:
    count = max(1, int(rho * len(initial_active)))
    return random.Random(seed).sample(list(initial_active), count)


def _identity(
    profile: DatasetProfile,
    round_index: int,
    request_id: int,
    timestamp: str,
    request_label: str,
    edit_type: str,
    method: str,
    method_family: str,
    client_id: str,
    bernoulli_probability,
    bernoulli_sample,
    needs_retrain: bool,
    decision_reason: str,
    communication_performed: bool,
    active: Sequence[int],
    selected: Sequence[int],
    decision_source: str = "",
    reference_fsosa_communication_mib=None,
) -> dict:
    selected_set = set(selected)
    unselected = [client_id for client_id in active
                  if client_id not in selected_set]
    return {
        "dataset": profile.dataset,
        "model": profile.model,
        "parameter_count": profile.parameter_count,
        "fisher_method": profile.fisher_method,
        "fisher_payload_bits_per_client": (
            profile.kfac_fisher_bits_per_client),
        "kfac_rank": profile.kfac_rank,
        "kfac_payload_source": profile.payload_source,
        "round_index": round_index,
        "request_id": request_id,
        "timestamp": timestamp,
        "request_label": request_label,
        "edit_type": edit_type,
        "method": method,
        "method_family": method_family,
        "client_id": client_id,
        "bernoulli_probability": bernoulli_probability,
        "bernoulli_sample": bernoulli_sample,
        "needs_retrain": needs_retrain,
        "decision_reason": decision_reason,
        "decision_source": decision_source,
        "reference_fsosa_communication_mib": (
            reference_fsosa_communication_mib),
        "communication_performed": communication_performed,
        "active_client_count": len(active),
        "selected_client_count": len(selected),
        "unselected_client_count": len(unselected),
        "active_client_ids": " ".join(map(str, active)),
        "selected_client_ids": " ".join(map(str, selected)),
        "unselected_client_ids": " ".join(map(str, unselected)),
    }


def _communication_detail(
    identity: dict,
    profile: DatasetProfile,
    cumulative_mib: float,
) -> dict:
    performed = bool(identity["communication_performed"])
    selected_count = int(identity["selected_client_count"])
    broadcast = profile.fp32_model_mib if performed else 0.0
    selected_uplink_model = (
        selected_count * profile.fp16_local_model_mib if performed else 0.0)
    selected_uplink_fisher = (
        selected_count * profile.kfac_fisher_mib if performed else 0.0)
    selected_uplink = selected_uplink_model + selected_uplink_fisher
    round_total = broadcast + selected_uplink

    return {
        **identity,
        "selected_uplink_fp16_local_model_per_client_mib": (
            profile.fp16_local_model_mib if performed else 0.0),
        "selected_uplink_fp16_local_model_total_mib": selected_uplink_model,
        "selected_uplink_kfac_fisher_per_client_mib": (
            profile.kfac_fisher_mib if performed else 0.0),
        "selected_uplink_kfac_fisher_total_mib": selected_uplink_fisher,
        "selected_uplink_fisher_per_client_mib": (
            profile.kfac_fisher_mib if performed else 0.0),
        "selected_uplink_fisher_total_mib": selected_uplink_fisher,
        "selected_uplink_total_mib": selected_uplink,
        "selected_group_total_mib": selected_uplink,
        "unselected_uplink_fp16_local_model_per_client_mib": 0.0,
        "unselected_uplink_fp16_local_model_total_mib": 0.0,
        "unselected_uplink_kfac_fisher_per_client_mib": 0.0,
        "unselected_uplink_kfac_fisher_total_mib": 0.0,
        "unselected_uplink_fisher_per_client_mib": 0.0,
        "unselected_uplink_fisher_total_mib": 0.0,
        "unselected_uplink_total_mib": 0.0,
        "unselected_group_total_mib": 0.0,
        "round_downlink_total_mib": broadcast,
        "round_uplink_local_model_total_mib": selected_uplink_model,
        "round_uplink_fisher_total_mib": selected_uplink_fisher,
        "round_uplink_total_mib": selected_uplink,
        "round_total_communication_mib": round_total,
        "method_cumulative_communication_mib": cumulative_mib + round_total,
    }


def _request_label(request: EditRequest) -> tuple[str, str, str]:
    if request.entered:
        client_id = request.entered[0]
        return f"{client_id}+", "incremental", str(client_id)
    client_id = request.exited[0]
    return f"{client_id}-", "unlearning", str(client_id)


def build_profile_rows(
    profile: DatasetProfile,
    initial_active: Sequence[int],
    requests: Sequence[EditRequest],
    seed: int,
    rho: float,
    num_clients: int,
    reference_fsosa_trace: Optional[ReferenceFsosaTrace] = None,
    reference_main_log_trace: Optional[ReferenceMainLogTrace] = None,
) -> List[dict]:
    """Build two method rows for the initial round and every edit request."""
    config = CostConfig(
        seed=seed,
        rho=rho,
        num_clients=num_clients,
        parameter_count=profile.parameter_count,
        kfac_fisher_bits_per_client=profile.kfac_fisher_bits_per_client,
    )
    selected = (
        list(reference_main_log_trace.initial_selected_clients)
        if reference_main_log_trace is not None
        else _initial_selected(initial_active, seed, rho))
    _, _, simulated_events = simulate(
        initial_active, requests, config, reference_fsosa_trace,
        reference_main_log_trace)
    active = list(initial_active)
    rows: List[dict] = []
    cumulative: Dict[str, float] = {"F-SOSA": 0.0, "Retrain": 0.0}

    # main.py stores the same initial one-shot F-SOSA round as the starting
    # point of both comparison curves, so retain both method-family rows.
    for method_family in ("F-SOSA", "Retrain"):
        identity = _identity(
            profile=profile,
            round_index=0,
            request_id=0,
            timestamp="",
            request_label="initial F-SOSA",
            edit_type="initial",
            method=("F-SOSA" if method_family == "F-SOSA"
                    else "Retrain (initial reference)"),
            method_family=method_family,
            client_id="",
            bernoulli_probability=None,
            bernoulli_sample=None,
            needs_retrain=True,
            decision_reason="initial_training_and_aggregation",
            communication_performed=True,
            active=active,
            selected=selected,
            decision_source=(
                "main_py_reference_log"
                if reference_main_log_trace is not None
                else "main_py_reference_result_trace"
                if (method_family == "F-SOSA" and
                    reference_fsosa_trace is not None)
                else "main_py_python_random_sample"),
            reference_fsosa_communication_mib=(
                reference_fsosa_trace.initial_communication_mib
                if (method_family == "F-SOSA" and
                    reference_fsosa_trace is not None)
                else None),
        )
        row = _communication_detail(
            identity, profile, cumulative[method_family])
        cumulative[method_family] = row[
            "method_cumulative_communication_mib"]
        rows.append(row)

    for request, event in zip(requests, simulated_events):
        if request.entered:
            active.append(request.entered[0])
        else:
            active.remove(request.exited[0])
        selected = [int(value) for value in event["selected_clients"].split()]
        request_label, edit_type, client_id = _request_label(request)

        fsosa_identity = _identity(
            profile=profile,
            round_index=request.request_id,
            request_id=request.request_id,
            timestamp=request.timestamp,
            request_label=request_label,
            edit_type=edit_type,
            method=event["method"],
            method_family="F-SOSA",
            client_id=client_id,
            bernoulli_probability=event["bernoulli_probability"],
            bernoulli_sample=event["bernoulli_sample"],
            needs_retrain=bool(event["fsosa_needs_retrain"]),
            decision_reason=event["decision_reason"],
            communication_performed=bool(event["fsosa_needs_retrain"]),
            active=active,
            selected=selected,
            decision_source=event["decision_source"],
            reference_fsosa_communication_mib=event[
                "reference_fsosa_communication_mib"],
        )
        fsosa_row = _communication_detail(
            fsosa_identity, profile, cumulative["F-SOSA"])
        cumulative["F-SOSA"] = fsosa_row[
            "method_cumulative_communication_mib"]
        rows.append(fsosa_row)

        retrain_selected = [
            int(value)
            for value in event["retrain_selected_clients"].split()
        ]
        retrain_identity = _identity(
            profile=profile,
            round_index=request.request_id,
            request_id=request.request_id,
            timestamp=request.timestamp,
            request_label=request_label,
            edit_type=edit_type,
            method="Retrain",
            method_family="Retrain",
            client_id=client_id,
            bernoulli_probability=None,
            bernoulli_sample=None,
            needs_retrain=True,
            decision_reason="retrain_every_request",
            communication_performed=True,
            active=active,
            selected=retrain_selected,
            decision_source=(
                "main_py_reference_log"
                if reference_main_log_trace is not None
                else "main_py_python_random_sample"),
        )
        retrain_row = _communication_detail(
            retrain_identity, profile, cumulative["Retrain"])
        cumulative["Retrain"] = retrain_row[
            "method_cumulative_communication_mib"]
        rows.append(retrain_row)

    return rows


def selected_group_rows(rows: Sequence[dict]) -> List[dict]:
    result = []
    for row in rows:
        result.append({
            **{key: row[key] for key in (
                "dataset", "model", "round_index", "request_id",
                "request_label", "edit_type", "method", "method_family",
                "client_id", "bernoulli_probability", "bernoulli_sample",
                "needs_retrain", "decision_reason",
                "decision_source", "reference_fsosa_communication_mib",
                "communication_performed", "fisher_method",
                "fisher_payload_bits_per_client")},
            "client_group": "selected",
            "client_count": row["selected_client_count"],
            "client_ids": row["selected_client_ids"],
            "uplink_fp16_local_model_per_client_mib": row[
                "selected_uplink_fp16_local_model_per_client_mib"],
            "uplink_fp16_local_model_total_mib": row[
                "selected_uplink_fp16_local_model_total_mib"],
            "uplink_kfac_fisher_per_client_mib": row[
                "selected_uplink_kfac_fisher_per_client_mib"],
            "uplink_kfac_fisher_total_mib": row[
                "selected_uplink_kfac_fisher_total_mib"],
            "uplink_fisher_per_client_mib": row[
                "selected_uplink_fisher_per_client_mib"],
            "uplink_fisher_total_mib": row[
                "selected_uplink_fisher_total_mib"],
            "uplink_total_mib": row["selected_uplink_total_mib"],
            "client_group_total_mib": row["selected_group_total_mib"],
            "round_total_communication_mib": row[
                "round_total_communication_mib"],
        })
    return result


def unselected_group_rows(rows: Sequence[dict]) -> List[dict]:
    result = []
    for row in rows:
        result.append({
            **{key: row[key] for key in (
                "dataset", "model", "round_index", "request_id",
                "request_label", "edit_type", "method", "method_family",
                "client_id", "bernoulli_probability", "bernoulli_sample",
                "needs_retrain", "decision_reason",
                "decision_source", "reference_fsosa_communication_mib",
                "communication_performed", "fisher_method",
                "fisher_payload_bits_per_client")},
            "client_group": "unselected",
            "client_count": row["unselected_client_count"],
            "client_ids": row["unselected_client_ids"],
            "uplink_fp16_local_model_per_client_mib": 0.0,
            "uplink_fp16_local_model_total_mib": 0.0,
            "uplink_kfac_fisher_per_client_mib": 0.0,
            "uplink_kfac_fisher_total_mib": 0.0,
            "uplink_fisher_per_client_mib": 0.0,
            "uplink_fisher_total_mib": 0.0,
            "uplink_total_mib": 0.0,
            "client_group_total_mib": row["unselected_group_total_mib"],
            "round_total_communication_mib": row[
                "round_total_communication_mib"],
        })
    return result


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty communication report")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_latex_tables(
    path: Path,
    profiles: Sequence[DatasetProfile],
    rows: Sequence[dict],
    rho: float = 0.5,
) -> None:
    """Write appendix-style tables with the shared broadcast in its own column."""
    lines = [
        r"% Requires: \usepackage{booktabs,graphicx}",
        r"% Every communication entry is reported as F-SOSA/Retrain.",
        "",
    ]
    component_keys = (
        "round_downlink_total_mib",
        "selected_uplink_fp16_local_model_total_mib",
        "selected_uplink_fisher_total_mib",
        "unselected_uplink_total_mib",
        "round_total_communication_mib",
    )
    for profile in profiles:
        profile_rows = [row for row in rows if
                        (row["dataset"], row["model"]) ==
                        (profile.dataset, profile.model)]
        safe_model = profile.model.replace("_", r"\_")
        label_slug = f"{profile.dataset}_{profile.model}".lower().replace("_", "-")
        lines.extend([
            r"\begin{table*}[t]",
            r"\centering",
            (
                r"\caption{Detailed per-round communication costs (MiB) on "
                f"{profile.dataset} with {safe_model} and $\\rho={rho:g}$. "
                r"Each entry reports F-SOSA/Retrain. A communicating round "
                r"charges one shared FP32 global-model broadcast and the "
                r"selected clients' FP16 model and approximate Fisher uploads. "
                r"A zero F-SOSA cost indicates that no communication occurred.}"
            ),
            f"\\label{{tab:{label_slug}-stream-comm-detail}}",
            r"\scriptsize",
            r"\resizebox{\textwidth}{!}{",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Request & Broadcast & \multicolumn{2}{c}{Selected Clients} & "
            r"Unselected Clients & Round Total \\",
            r"\cmidrule(lr){3-4}",
            r" & Downlink & Model Up. & Fisher Up. & Uplink & F-SOSA/Retrain \\",
            r"\midrule",
        ])

        rounds: Dict[int, Dict[str, dict]] = {}
        for row in profile_rows:
            rounds.setdefault(int(row["round_index"]), {})[row["method_family"]] = row

        for round_index, methods in sorted(rounds.items()):
            fsosa, retrain = methods["F-SOSA"], methods["Retrain"]
            request_label = "Initial" if round_index == 0 else fsosa["request_label"]
            values = [f"{fsosa[key]:.2f}/{retrain[key]:.2f}" for key in component_keys]
            lines.append(" & ".join([request_label, *values]) + r" \\")

        totals = {
            method: {key: sum(row[key] for row in profile_rows
                              if row["method_family"] == method)
                     for key in component_keys}
            for method in ("F-SOSA", "Retrain")
        }
        total_values = [f"{totals['F-SOSA'][key]:.2f}/{totals['Retrain'][key]:.2f}"
                        for key in component_keys]
        lines.extend([
            r"\midrule",
            " & ".join(r"\textbf{" + value + "}" for value in ["Total", *total_values]) + r" \\",
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table*}",
            "",
        ])

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _summary(rows: Sequence[dict]) -> List[dict]:
    result = []
    keys = sorted({(row["dataset"], row["model"], row["method_family"])
                   for row in rows})
    for dataset, model, method_family in keys:
        group = [row for row in rows
                 if row["dataset"] == dataset
                 and row["model"] == model
                 and row["method_family"] == method_family]
        result.append({
            "dataset": dataset,
            "model": model,
            "method_family": method_family,
            "round_count_including_initial": len(group),
            "editing_request_count": sum(
                row["round_index"] > 0 for row in group),
            "communication_round_count": sum(
                bool(row["communication_performed"]) for row in group),
            "no_communication_round_count": sum(
                not bool(row["communication_performed"]) for row in group),
            "downlink_total_mib": sum(
                row["round_downlink_total_mib"] for row in group),
            "uplink_local_model_total_mib": sum(
                row["round_uplink_local_model_total_mib"] for row in group),
            "uplink_fisher_total_mib": sum(
                row["round_uplink_fisher_total_mib"] for row in group),
            "total_communication_mib": sum(
                row["round_total_communication_mib"] for row in group),
        })
    return result


def print_report(rows: Sequence[dict]) -> None:
    print("Detailed stream-editing communication (MiB; initial + 31 edits)")
    print("Selected upload: FP16 local model + compressed Fisher payload")
    print("Shared downlink: one FP32 global-model broadcast per communicating round")
    for dataset, model in sorted({(row["dataset"], row["model"])
                                  for row in rows}):
        print()
        print(f"{dataset}/{model}")
        header = (
            f"{'round':>5} {'method':<27} {'M':>3} {'P':>3} {'M-P':>4} "
            f"{'Bernoulli(p)':>14} {'retry':>5} {'broadcast':>9} "
            f"{'sel.up.M':>9} {'sel.up.F':>9} "
            f"{'unsel.up.M':>10} {'unsel.up.F':>10} {'total':>10}"
        )
        print(header)
        print("-" * len(header))
        for row in rows:
            if row["dataset"] != dataset or row["model"] != model:
                continue
            if row["bernoulli_sample"] is None:
                bernoulli = "N/A"
            else:
                bernoulli = (
                    f"{row['bernoulli_sample']}"
                    f"({row['bernoulli_probability']:.3f})")
            print(
                f"{row['round_index']:>5} {row['method']:<27} "
                f"{row['active_client_count']:>3} "
                f"{row['selected_client_count']:>3} "
                f"{row['unselected_client_count']:>4} "
                f"{bernoulli:>14} "
                f"{('yes' if row['needs_retrain'] else 'no'):>5} "
                f"{row['round_downlink_total_mib']:>9.3f} "
                f"{row['selected_uplink_fp16_local_model_total_mib']:>9.3f} "
                f"{row['selected_uplink_kfac_fisher_total_mib']:>9.3f} "
                f"{row['unselected_uplink_fp16_local_model_total_mib']:>10.3f} "
                f"{row['unselected_uplink_kfac_fisher_total_mib']:>10.3f} "
                f"{row['round_total_communication_mib']:>10.3f}"
            )


def build_parser() -> argparse.ArgumentParser:
    defaults = {profile.dataset: profile for profile in default_profiles()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edit-requests-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    for slug, dataset in (
        ("mnist", "MNIST"),
        ("svhn", "SVHN"),
        ("cifar10", "CIFAR10"),
        ("femnist", "FEMNIST"),
    ):
        parser.add_argument(
            f"--{slug}-reference-fsosa-results-file",
            type=Path,
            help=(
                f"Original {dataset} main.py per-request result file used "
                "to replay the exact F-SOSA Bernoulli/no-op trajectory."),
        )
        parser.add_argument(
            f"--{slug}-reference-main-log-file",
            type=Path,
            help=(
                f"Original main.py log used to replay every {dataset} "
                "F-SOSA and Retrain client selection. Requires the matching "
                "result trace."),
        )
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--rho", type=float, default=0.5)
    parser.add_argument("--num-clients", type=int, default=28)
    parser.add_argument(
        "--bdd100k-parameter-count", type=int,
        default=defaults["BDD100K"].parameter_count)
    parser.add_argument(
        "--bdd100k-kfac-fisher-bits", type=int,
        default=defaults["BDD100K"].kfac_fisher_bits_per_client)
    parser.add_argument(
        "--mnist-parameter-count", type=int,
        default=defaults["MNIST"].parameter_count)
    parser.add_argument(
        "--mnist-fisher-bits", type=int,
        default=defaults["MNIST"].kfac_fisher_bits_per_client,
        help="Per-client Fisher bits (historical MNIST run uses Diag).")
    parser.add_argument(
        "--svhn-parameter-count", type=int,
        default=defaults["SVHN"].parameter_count)
    parser.add_argument(
        "--svhn-kfac-fisher-bits", type=int,
        default=defaults["SVHN"].kfac_fisher_bits_per_client)
    parser.add_argument(
        "--cifar10-parameter-count", type=int,
        default=defaults["CIFAR10"].parameter_count)
    parser.add_argument(
        "--cifar10-kfac-fisher-bits", type=int,
        default=defaults["CIFAR10"].kfac_fisher_bits_per_client)
    parser.add_argument(
        "--femnist-parameter-count", type=int,
        default=defaults["FEMNIST"].parameter_count)
    parser.add_argument(
        "--femnist-kfac-fisher-bits", type=int,
        default=defaults["FEMNIST"].kfac_fisher_bits_per_client)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    defaults = {profile.dataset: profile for profile in default_profiles()}
    profiles = [
        DatasetProfile(
            dataset="BDD100K",
            model="yolov8s",
            parameter_count=args.bdd100k_parameter_count,
            kfac_fisher_bits_per_client=args.bdd100k_kfac_fisher_bits,
            kfac_rank=defaults["BDD100K"].kfac_rank,
            payload_source=defaults["BDD100K"].payload_source,
            fisher_method=defaults["BDD100K"].fisher_method,
        ),
        DatasetProfile(
            dataset="MNIST",
            model="mnistcnn",
            parameter_count=args.mnist_parameter_count,
            kfac_fisher_bits_per_client=args.mnist_fisher_bits,
            kfac_rank=defaults["MNIST"].kfac_rank,
            payload_source=defaults["MNIST"].payload_source,
            fisher_method=defaults["MNIST"].fisher_method,
        ),
        DatasetProfile(
            dataset="SVHN",
            model="cnn",
            parameter_count=args.svhn_parameter_count,
            kfac_fisher_bits_per_client=args.svhn_kfac_fisher_bits,
            kfac_rank=defaults["SVHN"].kfac_rank,
            payload_source=defaults["SVHN"].payload_source,
            fisher_method=defaults["SVHN"].fisher_method,
        ),
        DatasetProfile(
            dataset="CIFAR10",
            model="cnn",
            parameter_count=args.cifar10_parameter_count,
            kfac_fisher_bits_per_client=args.cifar10_kfac_fisher_bits,
            kfac_rank=defaults["CIFAR10"].kfac_rank,
            payload_source=defaults["CIFAR10"].payload_source,
            fisher_method=defaults["CIFAR10"].fisher_method,
        ),
        DatasetProfile(
            dataset="FEMNIST",
            model="nistcnn",
            parameter_count=args.femnist_parameter_count,
            kfac_fisher_bits_per_client=args.femnist_kfac_fisher_bits,
            kfac_rank=defaults["FEMNIST"].kfac_rank,
            payload_source=defaults["FEMNIST"].payload_source,
            fisher_method=defaults["FEMNIST"].fisher_method,
        ),
    ]
    initial_active, requests = load_edit_requests(
        args.edit_requests_file, args.num_clients)
    if len(requests) != 31:
        raise ValueError(
            f"Expected 31 editing requests after the initial row; "
            f"got {len(requests)}")
    reference_traces: Dict[str, Optional[ReferenceFsosaTrace]] = {}
    reference_main_log_traces: Dict[
        str, Optional[ReferenceMainLogTrace]] = {}
    for dataset, slug in (
        ("MNIST", "mnist"),
        ("SVHN", "svhn"),
        ("CIFAR10", "cifar10"),
        ("FEMNIST", "femnist"),
    ):
        result_path = getattr(
            args, f"{slug}_reference_fsosa_results_file")
        main_log_path = getattr(args, f"{slug}_reference_main_log_file")
        trace = (
            load_reference_fsosa_trace(result_path, requests)
            if result_path is not None else None)
        if main_log_path is not None and trace is None:
            raise ValueError(
                f"--{slug}-reference-main-log-file requires "
                f"--{slug}-reference-fsosa-results-file")
        main_log_trace = (
            load_reference_main_log_trace(
                main_log_path,
                initial_active,
                requests,
                trace,
                args.rho)
            if main_log_path is not None else None)
        reference_traces[dataset] = trace
        reference_main_log_traces[dataset] = main_log_trace

    rows = []
    for profile in profiles:
        profile_rows = build_profile_rows(
            profile, initial_active, requests,
            args.seed, args.rho, args.num_clients,
            reference_traces.get(profile.dataset),
            reference_main_log_traces.get(profile.dataset))
        rows.extend(profile_rows)
        write_csv(
            args.output_dir /
            f"{profile.slug}_stream_editing_communication_details.csv",
            profile_rows,
        )

    selected_rows = selected_group_rows(rows)
    unselected_rows = unselected_group_rows(rows)
    write_csv(
        args.output_dir / "stream_editing_communication_details.csv", rows)
    write_csv(
        args.output_dir /
        "stream_editing_selected_clients_communication_details.csv",
        selected_rows)
    write_csv(
        args.output_dir /
        "stream_editing_unselected_clients_communication_details.csv",
        unselected_rows)

    payload = {
        "assumptions": {
            "training_or_data_loading": False,
            "initial_round_count": 1,
            "editing_request_count": 31,
            "method_rows_per_round": 2,
            "mb_definition": "1024^2 bytes (repository-compatible MiB)",
            "selected_uplink": (
                "FP16 local model + compressed Fisher payload; historical "
                "MNIST uses Diag and the other profiles use K-FAC"),
            "broadcast_downlink": "one shared FP32 global model",
            "unselected_uplink": "none",
            "fsosa_no_op_communication": 0,
            "retrain_communication": "performed for every round/request",
            "fsosa_decision_modes": {
                profile.dataset: (
                    "replay_main_py_reference_log"
                    if reference_main_log_traces.get(profile.dataset)
                    is not None
                    else "replay_main_py_reference_trace"
                    if reference_traces.get(profile.dataset) is not None
                    else "dedicated_cost_only_rng")
                for profile in profiles
            },
        },
        "reference_traces": {
            dataset: {
                "fsosa_results": (
                    str(reference_traces[dataset].source_path.resolve())
                    if reference_traces.get(dataset) is not None else None),
                "main_log": (
                    str(reference_main_log_traces[
                        dataset].source_path.resolve())
                    if reference_main_log_traces.get(dataset) is not None
                    else None),
            }
            for dataset in ("MNIST", "SVHN", "CIFAR10", "FEMNIST")
        },
        "communication_formulas": {
            "broadcast_downlink": "one FP32 global model on communicating rounds",
            "selected_clients": "P * (FP16 local-model upload + Fisher upload)",
            "unselected_clients": "0",
            "f_sosa_changed_round": "broadcast + selected uploads",
            "f_sosa_no_op_round": "0",
            "retrain_round": "broadcast + selected uploads",
        },
        "profiles": [asdict(profile) for profile in profiles],
        "summary": _summary(rows),
        "rounds": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir /
          "stream_editing_communication_details.json").open(
              "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    write_latex_tables(
        args.output_dir / "stream_editing_communication_costs_tables.tex",
        profiles,
        rows,
        rho=args.rho,
    )

    print_report(rows)
    print()
    print(f"Wrote reports to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
