from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import combinations

from verify.lines import Point, collinear


@dataclass(frozen=True)
class VerificationResult:
    valid: bool
    n: int
    k: int
    reasons: list[str]
    violation_count: int
    row_counts: list[int]
    col_counts: list[int]
    first_violation: list[Point] | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def _counts(n: int, points: list[Point]) -> tuple[list[int], list[int]]:
    rows = [0] * n
    cols = [0] * n
    for r, c in points:
        if 0 <= r < n:
            rows[r] += 1
        if 0 <= c < n:
            cols[c] += 1
    return rows, cols


def count_collinear_triples(points: list[Point], cap: int | None = None) -> tuple[int, list[Point] | None]:
    count = 0
    first = None
    for triple in combinations(points, 3):
        if collinear(*triple):
            count += 1
            if first is None:
                first = list(triple)
            if cap is not None and count >= cap:
                break
    return count, first


def verify_partial(n: int, points: list[Point], *, cap_violations: int | None = None) -> VerificationResult:
    points = [tuple(map(int, p)) for p in points]
    reasons: list[str] = []
    if n <= 0:
        reasons.append("n must be positive")
    seen: set[Point] = set()
    for p in points:
        r, c = p
        if not (0 <= r < n and 0 <= c < n):
            reasons.append(f"out of bounds: {p}")
        if p in seen:
            reasons.append(f"duplicate point: {p}")
        seen.add(p)
    violation_count, first = count_collinear_triples(points, cap=cap_violations)
    if violation_count:
        reasons.append(f"collinear triples: {violation_count}")
    rows, cols = _counts(n, points)
    return VerificationResult(
        valid=not reasons,
        n=n,
        k=len(points),
        reasons=reasons,
        violation_count=violation_count,
        row_counts=rows,
        col_counts=cols,
        first_violation=first,
    )


def verify_full_solution(n: int, points: list[Point], *, cap_violations: int | None = None) -> VerificationResult:
    partial = verify_partial(n, points, cap_violations=cap_violations)
    reasons = list(partial.reasons)
    if len(points) != 2 * n:
        reasons.append(f"expected {2 * n} points, got {len(points)}")
    if any(v != 2 for v in partial.row_counts):
        reasons.append("each row must contain exactly 2 points")
    if any(v != 2 for v in partial.col_counts):
        reasons.append("each column must contain exactly 2 points")
    return VerificationResult(
        valid=not reasons,
        n=n,
        k=len(points),
        reasons=reasons,
        violation_count=partial.violation_count,
        row_counts=partial.row_counts,
        col_counts=partial.col_counts,
        first_violation=partial.first_violation,
    )
