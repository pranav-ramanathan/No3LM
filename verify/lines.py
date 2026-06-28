from __future__ import annotations

from functools import reduce
from math import gcd

Point = tuple[int, int]
Line = tuple[int, int, int]


def _gcd_many(values: tuple[int, ...]) -> int:
    return reduce(gcd, (abs(v) for v in values), 0) or 1


def canonical_line(p1: Point, p2: Point) -> Line:
    if p1 == p2:
        raise ValueError("cannot define a line from duplicate points")
    x1, y1 = p1
    x2, y2 = p2
    a = y2 - y1
    b = x1 - x2
    c = -(a * x1 + b * y1)
    g = _gcd_many((a, b, c))
    a, b, c = a // g, b // g, c // g
    for value in (a, b, c):
        if value != 0:
            if value < 0:
                a, b, c = -a, -b, -c
            break
    return a, b, c


def point_on_line(line: Line, p: Point) -> bool:
    a, b, c = line
    x, y = p
    return a * x + b * y + c == 0


def collinear(p1: Point, p2: Point, p3: Point) -> bool:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    return (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) == 0


def points_on_line_in_grid(line: Line, n: int) -> list[Point]:
    return [(r, c) for r in range(n) for c in range(n) if point_on_line(line, (r, c))]
