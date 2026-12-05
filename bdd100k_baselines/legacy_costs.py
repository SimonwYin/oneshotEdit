"""Communication payloads and timing estimates for the BDD100K baselines."""

from __future__ import annotations

BITS_PER_PARAMETER = 32
BITS_PER_BYTE = 8
BYTES_PER_MEBIBYTE = 1024 * 1024


def fp32_payload_mb(parameter_count: int) -> float:
    """Return the legacy FP32 payload size in MiB (historically labelled MB)."""
    if parameter_count < 0:
        raise ValueError("parameter_count must be non-negative")
    return (float(parameter_count) * BITS_PER_PARAMETER /
            (BITS_PER_BYTE * BYTES_PER_MEBIBYTE))


def parallel_round_seconds(
    local_serial_seconds: float,
    participant_count: int,
    server_seconds: float = 0.0,
    setup_seconds: float = 0.0,
) -> float:
    """Legacy ``setup + local/P + server`` one-shot time estimate."""
    if participant_count <= 0:
        raise ValueError("participant_count must be positive")
    return (float(setup_seconds) +
            float(local_serial_seconds) / participant_count +
            float(server_seconds))


def retrain_fisher_mb(
    aggregation_upload_mb: float, model_mb: float, edge_count: int | None = None,
) -> float:
    """Keep the aggregator's upload payloads and charge one shared broadcast."""
    return float(aggregation_upload_mb) + float(model_mb)
