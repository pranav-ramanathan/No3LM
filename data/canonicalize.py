from __future__ import annotations

from data.types import Point


def point_signature(points: list[Point]) -> str:
    return ';'.join(f'{r},{c}' for r, c in sorted(points))


def transform_points(n: int, points: list[Point], transform: str) -> list[Point]:
    out = []
    for r, c in points:
        if transform == 'identity':
            q = (r, c)
        elif transform == 'rot90':
            q = (c, n - 1 - r)
        elif transform == 'rot180':
            q = (n - 1 - r, n - 1 - c)
        elif transform == 'rot270':
            q = (n - 1 - c, r)
        elif transform == 'reflect_h':
            q = (n - 1 - r, c)
        elif transform == 'reflect_v':
            q = (r, n - 1 - c)
        elif transform == 'reflect_diag':
            q = (c, r)
        elif transform == 'reflect_antidiag':
            q = (n - 1 - c, n - 1 - r)
        else:
            raise ValueError(f'unknown transform: {transform}')
        out.append(q)
    return out


def symmetries(n: int, points: list[Point]) -> list[list[Point]]:
    names = ['identity', 'rot90', 'rot180', 'rot270', 'reflect_h', 'reflect_v', 'reflect_diag', 'reflect_antidiag']
    return [transform_points(n, points, name) for name in names]


def canonical_signature(n: int, points: list[Point]) -> str:
    return min(point_signature(p) for p in symmetries(n, points))
