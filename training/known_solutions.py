from __future__ import annotations

import json
from pathlib import Path

from data.canonicalize import canonical_signature
from data.convert_to_permutations import points_to_two_permutations
from data.types import PermutationSequence, Point
from verify.verifier import verify_full_solution


def load_achim_permutation_sequences(
    path: Path,
    *,
    n_values: set[int] | None = None,
    valid_only: bool = True,
    dedupe: bool = True,
) -> list[PermutationSequence]:
    sequences: list[PermutationSequence] = []
    seen: set[str] = set()
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            n = int(row['n'])
            if n_values is not None and n not in n_values:
                continue
            if valid_only and not bool(row.get('valid', False)):
                continue
            points: list[Point] = [tuple(map(int, p)) for p in row['points']]
            result = verify_full_solution(n, points, cap_violations=1)
            if not result.valid:
                if valid_only:
                    continue
                raise ValueError(f"invalid Achim solution in {path}: {result.reasons}")
            sig = canonical_signature(n, points)
            if dedupe and sig in seen:
                continue
            seen.add(sig)
            seq = points_to_two_permutations(
                n,
                points,
                symmetry='none',
                source='achim',
            )
            seq.metadata['achim_symmetry'] = str(row.get('symmetry', 'unknown'))
            sequences.append(seq)
    return sequences
