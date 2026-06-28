from __future__ import annotations

from dataclasses import dataclass, field

from verify.lines import Point, canonical_line


@dataclass
class IncrementalLineState:
    n: int
    points: list[Point] = field(default_factory=list)
    occupied: set[Point] = field(default_factory=set)
    seen_lines: set[tuple[int, int, int]] = field(default_factory=set)

    def clone(self) -> "IncrementalLineState":
        return IncrementalLineState(
            n=self.n,
            points=list(self.points),
            occupied=set(self.occupied),
            seen_lines=set(self.seen_lines),
        )

    def in_bounds(self, p: Point) -> bool:
        r, c = p
        return 0 <= r < self.n and 0 <= c < self.n

    def can_add(self, p: Point) -> bool:
        p = tuple(map(int, p))
        if not self.in_bounds(p) or p in self.occupied:
            return False
        for q in self.points:
            if canonical_line(p, q) in self.seen_lines:
                return False
        return True

    def add(self, p: Point) -> bool:
        p = tuple(map(int, p))
        if not self.can_add(p):
            return False
        for q in self.points:
            self.seen_lines.add(canonical_line(p, q))
        self.points.append(p)
        self.occupied.add(p)
        return True

    def legal_points(self) -> list[Point]:
        return [(r, c) for r in range(self.n) for c in range(self.n) if self.can_add((r, c))]

    def legal_mask_flat(self) -> list[bool]:
        return [self.can_add((r, c)) for r in range(self.n) for c in range(self.n)]
