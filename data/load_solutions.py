from __future__ import annotations

import json
from pathlib import Path

from data.types import Point
from verify.verifier import verify_full_solution


def load_points_jsonl(path: Path) -> list[tuple[int, list[Point]]]:
    rows = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            n = int(obj['n'])
            points = [tuple(map(int, p)) for p in obj['points']]
            result = verify_full_solution(n, points)
            if not result.valid:
                raise ValueError(f'invalid solution in {path}: {result.reasons}')
            rows.append((n, points))
    return rows
