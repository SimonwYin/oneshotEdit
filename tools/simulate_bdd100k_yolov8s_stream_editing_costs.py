#!/usr/bin/env python3
"""Simulate BDD100K stream-edit decisions and communication only.

This is the cost-only counterpart of the stream-editing loop in ``main.py``.
It deliberately does not import torch, construct a model, load BDD100K, train,
aggregate, evaluate, or plot.  It reads the small editing-request CSV, scalar
model-payload metadata, and optionally an original result/log pair used to
replay historical main.py Bernoulli and client-selection outcomes exactly.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np


MIB = 1024 * 1024

# Measured from parameters_to_vector(net_glob_org.parameters()) in the current
# BDD100K 10-class YOLOv8s path.  This is the model whose original stream run
# reports a 42.49370574951172 MiB FP32 parameter payload.
DEFAULT_YOLOV8S_BDD100K_PARAMETER_COUNT = 11_139_470

# Exact per-client K-FAC payload produced by the current YOLO compression path:
# 22,229,281 bytes.  Together with the FP16 model payload, this reproduces the
# legacy communication numbers for validation when replaying older logs.
DEFAULT_YOLOV8S_BDD100K_KFAC_FISHER_BITS = 177_834_248


@dataclass(frozen=True)
class EditRequest:
    request_id: int
    timestamp: str
    entered: List[int]
    exited: List[int]


@dataclass(frozen=True)
class ReferenceFsosaDecision:
    request_id: int
    request_label: str
    communication_mib: float

    @property
    def needs_retrain(self) -> bool:
        return self.communication_mib > 0.0


@dataclass(frozen=True)
class ReferenceFsosaTrace:
    source_path: Path
    initial_communication_mib: float
    decisions: List[ReferenceFsosaDecision]


@dataclass(frozen=True)
class ReferenceClientSelection:
    request_id: int
    request_label: str
    bernoulli_sample: Optional[int]
    fsosa_selected_clients: List[int]
    retrain_selected_clients: List[int]


@dataclass(frozen=True)
class ReferenceMainLogTrace:
    source_path: Path
    initial_selected_clients: List[int]
    events: List[ReferenceClientSelection]
    shared_retrain_selection: bool = True


@dataclass(frozen=True)
class CostConfig:
    seed: int
    rho: float
    num_clients: int
    parameter_count: int
    kfac_fisher_bits_per_client: int

    @property
    def fp32_model_mib(self) -> float:
        return self.parameter_count * 32 / (8 * MIB)

    @property
    def fp16_model_mib(self) -> float:
        return self.parameter_count * 16 / (8 * MIB)

    @property
    def compressed_kfac_fisher_mib(self) -> float:
        return self.kfac_fisher_bits_per_client / (8 * MIB)

    @property
    def upload_per_participant_mib(self) -> float:
        return self.fp16_model_mib + self.compressed_kfac_fisher_mib


def _parse_client_ids(raw: str) -> List[int]:
    return [int(value) for value in re.findall(r"\d+", raw or "")]


def edit_request_label(request: EditRequest) -> str:
    if request.entered:
        return f"{request.entered[0]}+"
    return f"{request.exited[0]}-"


def load_reference_fsosa_trace(
    path: Path,
    requests: Sequence[EditRequest],
) -> ReferenceFsosaTrace:
    """Load an original ``main.py`` per-request result trace.

    ``main.py`` writes one single-entry Python dictionary per line.  The first
    line is the initial ``SOSA`` result and every following line is one stream
    request such as ``12+`` or ``3-``.  Its second list item is the raw
    communication cost; zero/non-zero therefore records the exact historical
    F-SOSA no-op/retrain decision without replaying dataset/training RNG use.
    """
    entries = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = ast.literal_eval(line)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(
                    f"{path} line {line_number} is not a literal result row"
                ) from exc
            if not isinstance(value, dict) or len(value) != 1:
                raise ValueError(
                    f"{path} line {line_number} must be a single-entry dict")
            label, metrics = next(iter(value.items()))
            if not isinstance(label, str):
                raise ValueError(
                    f"{path} line {line_number} has a non-string label")
            if not isinstance(metrics, (list, tuple)) or len(metrics) < 2:
                raise ValueError(
                    f"{path} line {line_number} must contain [metric, comm, ...]")
            try:
                communication_mib = float(metrics[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path} line {line_number} has invalid communication cost"
                ) from exc
            if communication_mib < 0 or not math.isfinite(communication_mib):
                raise ValueError(
                    f"{path} line {line_number} has invalid communication cost "
                    f"{communication_mib}")
            entries.append((label, communication_mib))

    if len(entries) != len(requests) + 1:
        raise ValueError(
            f"{path} must contain the initial SOSA row plus {len(requests)} "
            f"request rows; got {len(entries)} rows")
    if entries[0][0] != "SOSA":
        raise ValueError(
            f"{path} first row must be labelled SOSA; got {entries[0][0]!r}")

    decisions = []
    for request, (label, communication_mib) in zip(requests, entries[1:]):
        expected_label = edit_request_label(request)
        if label != expected_label:
            raise ValueError(
                f"{path} request {request.request_id} label mismatch: "
                f"expected {expected_label!r}, got {label!r}")
        decisions.append(ReferenceFsosaDecision(
            request_id=request.request_id,
            request_label=label,
            communication_mib=communication_mib,
        ))

    return ReferenceFsosaTrace(
        source_path=path,
        initial_communication_mib=entries[0][1],
        decisions=decisions,
    )


_EDIT_LOG_RE = re.compile(
    r"^Edit request time:(.*?),\s*enter requests:\[(.*?)\],\s*"
    r"exit requests:\s*\[(.*?)\]")
_INITIAL_SELECTED_LOG_RE = re.compile(
    r"^Selected clients for SOSA:\s*\[(.*?)\]")
_EDIT_SELECTED_LOG_RE = re.compile(
    r"^Selected clients for (?:incremental learning|unlearning):\s*"
    r"\[(.*?)\]")
_TRAINING_CLIENT_LOG_RE = re.compile(r"^Training Local Model\s+(\d+)\s*$")
_BERNOULLI_LOG_RE = re.compile(r"^Bernoulli random variable:\s*([01])\s*$")
_ONESHOT_COMM_LOG_RE = re.compile(
    r"^One-shot FL Comm\. Cost .*:\s*([0-9eE+.-]+)\s+MB\s*$")
_FSOSA_COMM_LOG_RE = re.compile(
    r".*for SOSA >> Comm\. Cost .*:\s*([0-9eE+.-]+)\s+MB\s*$")
_RETRAIN_COMM_LOG_RE = re.compile(
    r".*for Retrain >> Comm\. Cost .*:\s*([0-9eE+.-]+)\s+MB\s*$")
_INDEPENDENT_SELECTION_LOG = "Stream client selection: independent F-SOSA and Retrain"


def _parse_log_id_list(raw: str) -> List[int]:
    return [int(value) for value in re.findall(r"\d+", raw)]


def _parse_main_log_candidate(
    lines: Sequence[str],
    one_shot_index: int,
    initial_active: Sequence[int],
    requests: Sequence[EditRequest],
    fsosa_trace: ReferenceFsosaTrace,
    rho: float,
    shared_retrain_selection: bool,
) -> Optional[tuple[List[int], List[ReferenceClientSelection]]]:
    initial_selected = None
    for index in range(one_shot_index - 1, -1, -1):
        match = _INITIAL_SELECTED_LOG_RE.match(lines[index].strip())
        if match:
            initial_selected = _parse_log_id_list(match.group(1))
            break
    if initial_selected is None:
        return None

    request_positions = []
    cursor = one_shot_index + 1
    while cursor < len(lines) and len(request_positions) < len(requests):
        if _INITIAL_SELECTED_LOG_RE.match(lines[cursor].strip()):
            return None
        match = _EDIT_LOG_RE.match(lines[cursor].strip())
        if match:
            entered = _parse_log_id_list(match.group(2))
            exited = _parse_log_id_list(match.group(3))
            expected = requests[len(request_positions)]
            if entered != expected.entered or exited != expected.exited:
                return None
            request_positions.append(cursor)
        cursor += 1
    if len(request_positions) != len(requests):
        return None

    active = list(map(int, initial_active))
    selected = list(initial_selected)
    events = []
    for request_index, (request, result_decision) in enumerate(zip(
            requests, fsosa_trace.decisions)):
        previous_selected = list(selected)
        start = request_positions[request_index] + 1
        if request_index + 1 < len(request_positions):
            end = request_positions[request_index + 1]
        else:
            end = min(len(lines), start + 50000)
            for index in range(start, end):
                if _INITIAL_SELECTED_LOG_RE.match(lines[index].strip()):
                    end = index
                    break
        segment = [line.strip() for line in lines[start:end]]

        fsosa_comm_matches = [
            _FSOSA_COMM_LOG_RE.match(line) for line in segment]
        fsosa_comm_values = [
            float(match.group(1)) for match in fsosa_comm_matches if match]
        if (not fsosa_comm_values or not math.isclose(
                fsosa_comm_values[0], result_decision.communication_mib,
                rel_tol=1e-12, abs_tol=1e-9)):
            return None

        if request.entered:
            active.append(request.entered[0])
        else:
            try:
                active.remove(request.exited[0])
            except ValueError:
                return None
        participant_count = _participant_count(rho, len(active))

        retrain_markers = [
            index for index, line in enumerate(segment)
            if line.startswith(">>>>>> Retrain on timestamp")]
        if len(retrain_markers) != 1:
            return None
        retrain_marker = retrain_markers[0]

        edit_selected = None
        for line in segment[:retrain_marker]:
            match = _EDIT_SELECTED_LOG_RE.match(line)
            if match:
                edit_selected = _parse_log_id_list(match.group(1))
        if result_decision.needs_retrain:
            if edit_selected is None:
                return None
            selected = edit_selected
        elif edit_selected is not None:
            return None

        if (len(selected) != participant_count or
                len(set(selected)) != participant_count or
                not set(selected).issubset(active)):
            return None

        bernoulli_values = []
        for line in segment[:retrain_marker]:
            match = _BERNOULLI_LOG_RE.match(line)
            if match:
                bernoulli_values.append(int(match.group(1)))
        if len(bernoulli_values) > 1:
            return None
        bernoulli_sample = (
            bernoulli_values[0] if bernoulli_values else None)
        if request.entered and participant_count == len(previous_selected):
            if bernoulli_sample is None or bool(bernoulli_sample) != result_decision.needs_retrain:
                return None
            if bernoulli_sample and (
                    request.entered[0] not in selected or
                    len(set(previous_selected) & set(selected)) != participant_count - 1):
                return None
        if request.exited and participant_count == len(previous_selected):
            if (request.exited[0] in previous_selected) != result_decision.needs_retrain:
                return None

        retrain_selected = []
        retrain_comm_found = False
        for line in segment[retrain_marker + 1:]:
            match = _TRAINING_CLIENT_LOG_RE.match(line)
            if match:
                retrain_selected.append(int(match.group(1)))
            if _RETRAIN_COMM_LOG_RE.match(line):
                retrain_comm_found = True
                break
        if (not retrain_comm_found or
                len(retrain_selected) != participant_count or
                len(set(retrain_selected)) != participant_count or
                not set(retrain_selected).issubset(active)):
            return None

        events.append(ReferenceClientSelection(
            request_id=request.request_id,
            request_label=edit_request_label(request),
            bernoulli_sample=bernoulli_sample,
            fsosa_selected_clients=list(selected),
            retrain_selected_clients=retrain_selected,
        ))
        if shared_retrain_selection:
            selected = list(retrain_selected)
    return initial_selected, events


def load_reference_main_log_trace(
    path: Path,
    initial_active: Sequence[int],
    requests: Sequence[EditRequest],
    fsosa_trace: ReferenceFsosaTrace,
    rho: float,
) -> ReferenceMainLogTrace:
    """Recover exact F-SOSA and Retrain client selections from a main.py log."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    candidates = []
    for index, line in enumerate(lines):
        match = _ONESHOT_COMM_LOG_RE.match(line.strip())
        if (match and math.isclose(
                float(match.group(1)),
                fsosa_trace.initial_communication_mib,
                rel_tol=1e-12,
                abs_tol=1e-9)):
            marked_independent = any(
                _INDEPENDENT_SELECTION_LOG in line
                for line in lines[max(0, index - 6):index])
            policies = (False,) if marked_independent else (True, False)
            for shared_selection in policies:
                parsed = _parse_main_log_candidate(
                    lines, index, initial_active, requests, fsosa_trace, rho,
                    shared_selection)
                if parsed is not None:
                    candidates.append((*parsed, shared_selection))
                    break
    if not candidates:
        raise ValueError(
            f"{path} does not contain a complete main.py stream run matching "
            f"{fsosa_trace.source_path}")

    signatures = {
        (
            tuple(initial_selected),
            tuple((tuple(event.fsosa_selected_clients),
                   tuple(event.retrain_selected_clients),
                   event.bernoulli_sample) for event in events),
        )
        for initial_selected, events, _ in candidates
    }
    if len(signatures) != 1:
        raise ValueError(
            f"{path} contains multiple matching runs with different client "
            "selection traces")
    initial_selected, events, shared_selection = candidates[0]
    return ReferenceMainLogTrace(
        source_path=path,
        initial_selected_clients=initial_selected,
        events=events,
        shared_retrain_selection=shared_selection,
    )


def load_edit_requests(path: Path, num_clients: int) -> tuple[List[int], List[EditRequest]]:
    """Load the same three-column CSV layout consumed by ``main.py``.

    The original implementation uses ``csv.reader``, skips the first row and
    addresses columns 0/1/2 by position.  Do the same here so a UTF-8 BOM or a
    header such as ``timestamp,entered,exited`` cannot change the behavior.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path} is empty")
        if len(header) < 3:
            raise ValueError(
                f"{path} must contain at least three columns; got {header}")
        rows = []
        for line_number, row in enumerate(reader, start=2):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) < 3:
                raise ValueError(
                    f"{path} line {line_number} must contain at least three "
                    f"columns; got {row}")
            rows.append(row)

    if not rows:
        raise ValueError(f"{path} contains no stream state or requests")

    initial_active = _parse_client_ids(rows[0][1])
    if not initial_active:
        raise ValueError("The first CSV row must provide the initial active clients")
    if _parse_client_ids(rows[0][2]):
        raise ValueError("The initial stream-state row cannot contain exited clients")

    requests: List[EditRequest] = []
    for request_id, row in enumerate(rows[1:], start=1):
        entered = _parse_client_ids(row[1])
        exited = _parse_client_ids(row[2])
        # main.py's stream branches use the first item of one side.  Rejecting
        # a malformed row is safer than silently ignoring additional clients.
        if (len(entered), len(exited)) not in {(1, 0), (0, 1)}:
            raise ValueError(
                f"Stream request {request_id} must contain exactly one entry "
                f"or one exit; got entered={entered}, exited={exited}")
        requests.append(EditRequest(
            request_id=request_id,
            timestamp=(row[0] or "").strip(),
            entered=entered,
            exited=exited,
        ))

    all_ids = initial_active + [
        client_id
        for request in requests
        for client_id in request.entered + request.exited
    ]
    invalid = sorted({
        client_id for client_id in all_ids
        if client_id < 0 or client_id >= num_clients
    })
    if invalid:
        raise ValueError(
            f"Client IDs {invalid} are outside [0, {num_clients - 1}]")
    if len(set(initial_active)) != len(initial_active):
        raise ValueError("The initial active-client list contains duplicates")
    return initial_active, requests


def _participant_count(rho: float, active_count: int) -> int:
    if active_count <= 0:
        raise ValueError("At least one active client is required")
    return max(1, int(rho * active_count))


def _round_communication_mib(config: CostConfig, participant_count: int) -> float:
    """Compressed uploads and one shared FP32 model broadcast."""
    return participant_count * config.upload_per_participant_mib + config.fp32_model_mib


def _match_reference_communication(
    recorded_mib: float,
    current_mib: float,
    legacy_extra_mib: float,
    possible_conventions: tuple[bool, ...],
    label: str,
) -> tuple[bool, ...]:
    """Validate an old or current trace without transferring its costs to output."""
    expected = {
        legacy: current_mib + (legacy_extra_mib if legacy else 0.0)
        for legacy in possible_conventions
    }
    matching = tuple(legacy for legacy, amount in expected.items()
                     if math.isclose(recorded_mib, amount, rel_tol=1e-12,
                                     abs_tol=1e-9))
    if not matching:
        raise ValueError(
            f"Reference communication mismatch at {label}: expected one of "
            f"{list(expected.values())} MiB, got {recorded_mib} MiB")
    return matching


def simulate(
    initial_active: Sequence[int],
    requests: Sequence[EditRequest],
    config: CostConfig,
    reference_fsosa_trace: Optional[ReferenceFsosaTrace] = None,
    reference_main_log_trace: Optional[ReferenceMainLogTrace] = None,
) -> tuple[List[int], List[int], List[dict]]:
    """Reproduce the cheap state transitions from main.py's stream loop.

    When ``reference_fsosa_trace`` is supplied, incremental Bernoulli outcomes
    are replayed from an original ``main.py`` result file.  This is necessary
    for exact historical reproduction because the full run advances NumPy's
    global RNG while partitioning data and compressing Fisher information.
    When ``reference_main_log_trace`` is also supplied, every F-SOSA and
    Retrain client draw is replayed from that original run as well.
    """
    if not 0 < config.rho <= 1:
        raise ValueError("rho must be in (0, 1]")
    if config.parameter_count <= 0:
        raise ValueError("parameter_count must be positive")
    if config.kfac_fisher_bits_per_client < 0:
        raise ValueError("kfac_fisher_bits_per_client cannot be negative")

    # Keep Python and NumPy RNGs separate just as main.py does.  These are
    # dedicated cost-only streams, so results are reproducible without dataset
    # partitioning or augmentation consuming unrelated random values.
    python_rng = random.Random(config.seed)
    numpy_rng = np.random.RandomState(config.seed)

    if reference_main_log_trace is not None and reference_fsosa_trace is None:
        raise ValueError(
            "A reference main.py log trace requires a reference F-SOSA "
            "result trace")

    active = list(map(int, initial_active))
    participant_count = _participant_count(config.rho, len(active))
    selected = (
        list(reference_main_log_trace.initial_selected_clients)
        if reference_main_log_trace is not None
        else python_rng.sample(active, participant_count))
    if (len(selected) != participant_count or
            len(set(selected)) != participant_count or
            not set(selected).issubset(active)):
        raise ValueError(
            "Initial selected-client trace is invalid for the active set")
    reference_conventions = (False, True)  # single broadcast, legacy per recipient
    if reference_fsosa_trace is not None:
        if len(reference_fsosa_trace.decisions) != len(requests):
            raise ValueError(
                "Reference F-SOSA trace length does not match request count: "
                f"{len(reference_fsosa_trace.decisions)} != {len(requests)}")
        reference_conventions = _match_reference_communication(
            reference_fsosa_trace.initial_communication_mib,
            _round_communication_mib(config, participant_count),
            (len(active) - 1) * config.fp32_model_mib,
            reference_conventions, "initial round")
    if (reference_main_log_trace is not None and
            len(reference_main_log_trace.events) != len(requests)):
        raise ValueError(
            "Reference main.py log trace length does not match request count: "
            f"{len(reference_main_log_trace.events)} != {len(requests)}")
    events: List[dict] = []
    fsosa_cumulative = 0.0
    retrain_cumulative = 0.0

    for request_index, request in enumerate(requests):
        reference_decision = (
            reference_fsosa_trace.decisions[request_index]
            if reference_fsosa_trace is not None else None)
        reference_client_selection = (
            reference_main_log_trace.events[request_index]
            if reference_main_log_trace is not None else None)
        if reference_decision is not None:
            expected_label = edit_request_label(request)
            if (reference_decision.request_id != request.request_id or
                    reference_decision.request_label != expected_label):
                raise ValueError(
                    "Reference F-SOSA trace is not aligned with request "
                    f"{request.request_id} ({expected_label})")
        if reference_client_selection is not None:
            expected_label = edit_request_label(request)
            if (reference_client_selection.request_id != request.request_id or
                    reference_client_selection.request_label != expected_label):
                raise ValueError(
                    "Reference main.py log trace is not aligned with request "
                    f"{request.request_id} ({expected_label})")
        bernoulli_probability: Optional[float] = None
        bernoulli_sample: Optional[int] = None
        fsosa_needs_retrain = False
        previous_selected = list(selected)

        if request.entered:
            method = "F-SOSA-I"
            client_id = request.entered[0]
            if client_id in active:
                raise ValueError(
                    f"Request {request.request_id} enters active client {client_id}")
            active.append(client_id)
            target_count = _participant_count(config.rho, len(active))

            if participant_count < target_count:
                participant_count = target_count
                selected = (
                    list(reference_client_selection.fsosa_selected_clients)
                    if reference_client_selection is not None
                    else python_rng.sample(active, participant_count))
                fsosa_needs_retrain = True
                decision_reason = "participant_count_increased"
            else:
                bernoulli_probability = participant_count / len(active)
                if reference_client_selection is not None:
                    bernoulli_sample = (
                        reference_client_selection.bernoulli_sample)
                    if bernoulli_sample is None:
                        raise ValueError(
                            f"Reference main.py log is missing the Bernoulli "
                            f"sample for request {request.request_id}")
                elif reference_decision is not None:
                    # The original result row records whether the Bernoulli
                    # draw changed the selected set: positive communication
                    # means b=1, while zero communication means b=0.
                    bernoulli_sample = int(reference_decision.needs_retrain)
                else:
                    bernoulli_sample = int(numpy_rng.binomial(
                        1, bernoulli_probability))
                fsosa_needs_retrain = bernoulli_sample == 1
                if reference_client_selection is not None:
                    selected = list(
                        reference_client_selection.fsosa_selected_clients)
                    if fsosa_needs_retrain:
                        if (client_id not in selected or
                                len(set(previous_selected) & set(selected)) !=
                                participant_count - 1):
                            raise ValueError(
                                f"Reference selected clients at request "
                                f"{request.request_id} do not match main.py's "
                                "Bernoulli replacement transition")
                        decision_reason = "bernoulli_selected_new_client"
                    else:
                        if selected != previous_selected:
                            raise ValueError(
                                f"Reference selected clients changed during "
                                f"no-op request {request.request_id}")
                        decision_reason = "bernoulli_no_change"
                elif fsosa_needs_retrain:
                    replaced = python_rng.choice(selected)
                    selected.remove(replaced)
                    selected.append(client_id)
                    decision_reason = "bernoulli_selected_new_client"
                else:
                    decision_reason = "bernoulli_no_change"
        else:
            method = "F-SOSA-U"
            client_id = request.exited[0]
            if client_id not in active:
                raise ValueError(
                    f"Request {request.request_id} exits inactive client {client_id}")
            active.remove(client_id)
            if not active:
                raise ValueError(
                    f"Request {request.request_id} removes every active client")
            target_count = _participant_count(config.rho, len(active))

            if participant_count > target_count:
                participant_count = target_count
                selected = (
                    list(reference_client_selection.fsosa_selected_clients)
                    if reference_client_selection is not None
                    else python_rng.sample(active, participant_count))
                fsosa_needs_retrain = True
                decision_reason = "participant_count_decreased"
            elif client_id in selected:
                selected = (
                    list(reference_client_selection.fsosa_selected_clients)
                    if reference_client_selection is not None
                    else python_rng.sample(active, participant_count))
                fsosa_needs_retrain = True
                decision_reason = "selected_client_exited"
            else:
                fsosa_needs_retrain = False
                decision_reason = "unselected_client_exited"
                if reference_client_selection is not None:
                    selected = list(
                        reference_client_selection.fsosa_selected_clients)
                    if selected != previous_selected:
                        raise ValueError(
                            f"Reference selected clients changed during "
                            f"no-op request {request.request_id}")

        if (reference_decision is not None and
                fsosa_needs_retrain != reference_decision.needs_retrain):
            raise ValueError(
                f"Reference decision mismatch at request {request.request_id} "
                f"({reference_decision.request_label}): main.py result says "
                f"needs_retrain={reference_decision.needs_retrain}, but the "
                "replayed selected-client state implies "
                f"needs_retrain={fsosa_needs_retrain}")

        if len(selected) != participant_count or not set(selected).issubset(active):
            raise RuntimeError(
                f"Invalid selected-client state after request {request.request_id}")

        changed_round_mib = _round_communication_mib(config, participant_count)
        fsosa_mib = changed_round_mib if fsosa_needs_retrain else 0.0
        if reference_decision is not None:
            legacy_extra_mib = ((len(active) - 1) * config.fp32_model_mib
                                if fsosa_needs_retrain else 0.0)
            reference_conventions = _match_reference_communication(
                reference_decision.communication_mib, fsosa_mib, legacy_extra_mib,
                reference_conventions,
                f"request {request.request_id} ({reference_decision.request_label})")
        # The original Retrain block always resamples, retrains and invokes the
        # same fedfisher_kfac upload/broadcast accounting for every request.
        retrain_mib = changed_round_mib

        fsosa_cumulative += fsosa_mib
        retrain_cumulative += retrain_mib
        events.append({
            "request_id": request.request_id,
            "timestamp": request.timestamp,
            "method": method,
            "client_id": client_id,
            "entered": " ".join(map(str, request.entered)),
            "exited": " ".join(map(str, request.exited)),
            "active_count": len(active),
            "active_clients": " ".join(map(str, active)),
            "participant_count": participant_count,
            "bernoulli_probability": bernoulli_probability,
            "bernoulli_sample": bernoulli_sample,
            "fsosa_needs_retrain": fsosa_needs_retrain,
            "decision_reason": decision_reason,
            "decision_source": (
                "main_py_reference_log"
                if reference_client_selection is not None
                else "main_py_reference_result_trace"
                if reference_decision is not None
                else "dedicated_cost_only_rng"),
            "reference_fsosa_communication_mib": (
                reference_decision.communication_mib
                if reference_decision is not None else None),
            "fsosa_communication_mib": fsosa_mib,
            "retrain_communication_mib": retrain_mib,
            "fsosa_cumulative_communication_mib": fsosa_cumulative,
            "retrain_cumulative_communication_mib": retrain_cumulative,
            "selected_clients": " ".join(map(str, selected)),
        })

        # Preserve and expose main.py's cheap Retrain participant-resampling
        # RNG draw.  No model, data, training, Fisher, aggregation, or
        # evaluation work is performed here.
        retrain_selected = (
            list(reference_client_selection.retrain_selected_clients)
            if reference_client_selection is not None
            else python_rng.sample(active, participant_count))
        if (len(retrain_selected) != participant_count or
                len(set(retrain_selected)) != participant_count or
                not set(retrain_selected).issubset(active)):
            raise ValueError(
                f"Invalid Retrain selected-client trace at request "
                f"{request.request_id}")
        events[-1]["retrain_selected_clients"] = " ".join(
            map(str, retrain_selected))

        if (reference_main_log_trace is not None and
                reference_main_log_trace.shared_retrain_selection):
            selected = list(retrain_selected)

    return active, selected, events


def _format_bernoulli(event: dict) -> str:
    if event["bernoulli_sample"] is None:
        return "N/A"
    return (
        f'{event["bernoulli_sample"]}'
        f'(p={event["bernoulli_probability"]:.6f})'
    )


def print_events(events: Sequence[dict]) -> None:
    for event in events:
        print(
            f'request={event["request_id"]:02d} '
            f'{event["method"]} client={event["client_id"]} '
            f'bernoulli={_format_bernoulli(event)} '
            f'needs_retrain={"yes" if event["fsosa_needs_retrain"] else "no"} '
            f'F-SOSA={event["fsosa_communication_mib"]:.6f} MiB '
            f'Retrain={event["retrain_communication_mib"]:.6f} MiB'
        )


def write_csv(path: Path, events: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not events:
        raise ValueError("No editing requests were simulated")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(events[0]))
        writer.writeheader()
        writer.writerows(events)


def write_json(
    path: Path,
    source_csv: Path,
    config: CostConfig,
    initial_active: Sequence[int],
    initial_selected: Sequence[int],
    final_active: Sequence[int],
    final_selected: Sequence[int],
    events: Sequence[dict],
    reference_fsosa_trace: Optional[ReferenceFsosaTrace] = None,
    reference_main_log_trace: Optional[ReferenceMainLogTrace] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_edit_requests_file": str(source_csv.resolve()),
        "source_reference_fsosa_results_file": (
            str(reference_fsosa_trace.source_path.resolve())
            if reference_fsosa_trace is not None else None),
        "source_reference_main_log_file": (
            str(reference_main_log_trace.source_path.resolve())
            if reference_main_log_trace is not None else None),
        "decision_mode": (
            "replay_main_py_reference_log"
            if reference_main_log_trace is not None
            else "replay_main_py_reference_trace"
            if reference_fsosa_trace is not None
            else "dedicated_cost_only_rng"),
        "config": {
            **asdict(config),
            "fp32_model_mib": config.fp32_model_mib,
            "fp16_model_mib": config.fp16_model_mib,
            "compressed_kfac_fisher_mib_per_client": (
                config.compressed_kfac_fisher_mib),
            "upload_mib_per_participant": (
                config.upload_per_participant_mib),
        },
        "communication_formulas": {
            "f_sosa_i_u": (
                "changed ? P * (FP16 model + compressed K-FAC Fisher) "
                "+ one FP32 model broadcast : 0"),
            "retrain": (
                "P * (FP16 model + compressed K-FAC Fisher) "
                "+ one FP32 model broadcast"),
        },
        "initial_active_clients": list(initial_active),
        "initial_selected_clients": list(initial_selected),
        "initial_communication_mib": _round_communication_mib(
            config, len(initial_selected)),
        "final_active_clients": list(final_active),
        "final_selected_clients": list(final_selected),
        "summary": {
            "request_count": len(events),
            "fsosa_retrain_requests": sum(
                bool(event["fsosa_needs_retrain"]) for event in events),
            "fsosa_no_op_requests": sum(
                not bool(event["fsosa_needs_retrain"]) for event in events),
            "fsosa_total_communication_mib": sum(
                event["fsosa_communication_mib"] for event in events),
            "retrain_total_communication_mib": sum(
                event["retrain_communication_mib"] for event in events),
        },
        "events": list(events),
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edit-requests-file", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--reference-fsosa-results-file",
        type=Path,
        help=(
            "Optional original main.py *_model_editing_original_results.txt "
            "file. Its per-request zero/non-zero F-SOSA communication values "
            "replay the exact historical Bernoulli/no-op trajectory."),
    )
    parser.add_argument(
        "--reference-main-log-file",
        type=Path,
        help=(
            "Optional original main.py log containing Selected clients and "
            "Training Local Model lines. Requires --reference-fsosa-results-"
            "file and replays every historical F-SOSA/Retrain client draw."),
    )
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--rho", type=float, default=0.5)
    parser.add_argument("--num-clients", type=int, default=28)
    parser.add_argument(
        "--parameter-count", type=int,
        default=DEFAULT_YOLOV8S_BDD100K_PARAMETER_COUNT)
    parser.add_argument(
        "--kfac-fisher-bits-per-client", type=int,
        default=DEFAULT_YOLOV8S_BDD100K_KFAC_FISHER_BITS)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = CostConfig(
        seed=args.seed,
        rho=args.rho,
        num_clients=args.num_clients,
        parameter_count=args.parameter_count,
        kfac_fisher_bits_per_client=args.kfac_fisher_bits_per_client,
    )
    initial_active, requests = load_edit_requests(
        args.edit_requests_file, config.num_clients)
    reference_fsosa_trace = (
        load_reference_fsosa_trace(
            args.reference_fsosa_results_file, requests)
        if args.reference_fsosa_results_file is not None else None)
    if (args.reference_main_log_file is not None and
            reference_fsosa_trace is None):
        raise ValueError(
            "--reference-main-log-file requires "
            "--reference-fsosa-results-file")
    reference_main_log_trace = (
        load_reference_main_log_trace(
            args.reference_main_log_file,
            initial_active,
            requests,
            reference_fsosa_trace,
            config.rho)
        if args.reference_main_log_file is not None else None)

    # Capture the initial sample without disturbing simulate()'s RNG stream.
    if reference_main_log_trace is not None:
        initial_selected = list(
            reference_main_log_trace.initial_selected_clients)
    else:
        initial_rng = random.Random(config.seed)
        initial_selected = initial_rng.sample(
            initial_active, _participant_count(config.rho, len(initial_active)))
    final_active, final_selected, events = simulate(
        initial_active, requests, config, reference_fsosa_trace,
        reference_main_log_trace)

    print(
        f"model_parameters={config.parameter_count} "
        f"FP32_model={config.fp32_model_mib:.6f} MiB "
        f"upload_per_participant={config.upload_per_participant_mib:.6f} MiB"
    )
    print_events(events)
    write_csv(args.output_csv, events)
    write_json(
        args.output_json, args.edit_requests_file, config,
        initial_active, initial_selected, final_active, final_selected, events,
        reference_fsosa_trace, reference_main_log_trace)
    print(f"CSV: {args.output_csv}")
    print(f"JSON: {args.output_json}")


if __name__ == "__main__":
    main()
