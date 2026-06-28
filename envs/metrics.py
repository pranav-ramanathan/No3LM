from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RolloutMetrics:
    completion_rate: float
    dead_end_rate: float
    avg_prefix_length: float
    valid_rate: float
