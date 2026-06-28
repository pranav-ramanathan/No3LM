from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Point = tuple[int, int]


@dataclass(frozen=True)
class PermutationSequence:
    n: int
    A: list[int]
    B: list[int]
    symmetry: str = "none"
    source: str = "known"
    metadata: dict[str, Any] = field(default_factory=dict)

    def points(self) -> list[Point]:
        return [(r, self.A[r]) for r in range(self.n)] + [(r, self.B[r]) for r in range(self.n)]


@dataclass(frozen=True)
class PartialPointSequence:
    n: int
    points: list[Point]
    source: str = "patternboost"
    valid: bool = True
    violation_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class EncodedSequence:
    input_ids: list[int]
    labels: list[int] | None = None
    loss_mask: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BoardRecord:
    n: int
    points: list[Point]
    seed: int
    sample_id: int
    heuristic_name: str
    heuristic_version: str
    k: int
    valid_partial: bool
    full_2n_valid: bool
    violation_count: int
    row_counts: list[int]
    col_counts: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "points": [list(p) for p in self.points],
            "seed": self.seed,
            "sample_id": self.sample_id,
            "heuristic_name": self.heuristic_name,
            "heuristic_version": self.heuristic_version,
            "k": self.k,
            "valid_partial": self.valid_partial,
            "full_2n_valid": self.full_2n_valid,
            "violation_count": self.violation_count,
            "row_counts": self.row_counts,
            "col_counts": self.col_counts,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "BoardRecord":
        return cls(
            n=int(row["n"]),
            points=[tuple(map(int, p)) for p in row["points"]],
            seed=int(row.get("seed", 0)),
            sample_id=int(row.get("sample_id", 0)),
            heuristic_name=str(row.get("heuristic_name", "unknown")),
            heuristic_version=str(row.get("heuristic_version", "unknown")),
            k=int(row.get("k", len(row["points"]))),
            valid_partial=bool(row.get("valid_partial", False)),
            full_2n_valid=bool(row.get("full_2n_valid", False)),
            violation_count=int(row.get("violation_count", 0)),
            row_counts=list(map(int, row.get("row_counts", []))),
            col_counts=list(map(int, row.get("col_counts", []))),
            metadata=dict(row.get("metadata", {})),
        )
