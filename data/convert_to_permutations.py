from __future__ import annotations

from data.types import Point, PermutationSequence


def permutations_to_points(seq: PermutationSequence) -> list[Point]:
    return seq.points()


def points_to_row_pairs(n: int, points: list[Point]) -> list[tuple[int, int]]:
    rows: list[list[int]] = [[] for _ in range(n)]
    for r, c in points:
        rows[r].append(c)
    pairs = []
    for r, cols in enumerate(rows):
        if len(cols) != 2:
            raise ValueError(f'row {r} has {len(cols)} points, expected 2')
        a, b = sorted(cols)
        pairs.append((a, b))
    return pairs


def _find_perfect_matching(row_to_cols: list[list[int]], n: int) -> list[int]:
    match_col_to_row = [-1] * n

    def dfs(r: int, seen: set[int]) -> bool:
        for c in row_to_cols[r]:
            if c in seen:
                continue
            seen.add(c)
            if match_col_to_row[c] == -1 or dfs(match_col_to_row[c], seen):
                match_col_to_row[c] = r
                return True
        return False

    for r in range(n):
        if not dfs(r, set()):
            raise ValueError('no perfect matching found')
    A = [-1] * n
    for c, r in enumerate(match_col_to_row):
        A[r] = c
    return A


def points_to_two_permutations(n: int, points: list[Point], *, symmetry: str = 'none', source: str = 'known') -> PermutationSequence:
    row_to_cols: list[list[int]] = [[] for _ in range(n)]
    col_counts = [0] * n
    for r, c in points:
        row_to_cols[r].append(c)
        col_counts[c] += 1
    if any(len(cols) != 2 for cols in row_to_cols):
        raise ValueError('every row must have exactly two points')
    if any(v != 2 for v in col_counts):
        raise ValueError('every column must have exactly two points')
    A = _find_perfect_matching(row_to_cols, n)
    B = []
    for r, cols in enumerate(row_to_cols):
        remaining = [c for c in cols if c != A[r]]
        if len(remaining) != 1:
            raise ValueError('matching did not leave exactly one edge per row')
        B.append(remaining[0])
    if sorted(A) != list(range(n)) or sorted(B) != list(range(n)):
        raise ValueError('decomposition did not produce two permutations')
    return PermutationSequence(n=n, A=A, B=B, symmetry=symmetry, source=source)
