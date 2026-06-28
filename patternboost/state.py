from __future__ import annotations

from dataclasses import dataclass, field

from data.types import Point
from verify.incremental import IncrementalLineState


@dataclass
class BoardState:
    n: int
    full_compatible: bool = True
    line_state: IncrementalLineState = field(init=False)
    row_counts: list[int] = field(init=False)
    col_counts: list[int] = field(init=False)

    def __post_init__(self) -> None:
        self.line_state = IncrementalLineState(self.n)
        self.row_counts = [0] * self.n
        self.col_counts = [0] * self.n

    @property
    def points(self) -> list[Point]:
        return list(self.line_state.points)

    def clone(self) -> 'BoardState':
        other = BoardState(self.n, self.full_compatible)
        other.line_state = self.line_state.clone()
        other.row_counts = list(self.row_counts)
        other.col_counts = list(self.col_counts)
        return other

    def can_add(self, p: Point) -> bool:
        r, c = p
        if self.full_compatible and (self.row_counts[r] >= 2 or self.col_counts[c] >= 2):
            return False
        return self.line_state.can_add(p)

    def add(self, p: Point) -> bool:
        if not self.can_add(p):
            return False
        ok = self.line_state.add(p)
        if ok:
            r, c = p
            self.row_counts[r] += 1
            self.col_counts[c] += 1
        return ok

    def legal_points(self) -> list[Point]:
        return [(r, c) for r in range(self.n) for c in range(self.n) if self.can_add((r, c))]

    def legal_points_by_row(self, row: int) -> list[Point]:
        return [(row, c) for c in range(self.n) if self.can_add((row, c))]

    def row_col_imbalance(self) -> float:
        target = 2 if self.full_compatible else max(1, len(self.points) / max(self.n, 1))
        return sum(abs(v - target) for v in self.row_counts) + sum(abs(v - target) for v in self.col_counts)

    def dead_underfilled_rows_cols(self) -> int:
        if not self.full_compatible:
            return 0
        dead_rows = 0
        for r in range(self.n):
            if self.row_counts[r] < 2 and not self.legal_points_by_row(r):
                dead_rows += 1
        dead_cols = 0
        legal = self.legal_points()
        legal_cols = {c for _, c in legal}
        for c in range(self.n):
            if self.col_counts[c] < 2 and c not in legal_cols:
                dead_cols += 1
        return dead_rows + dead_cols
