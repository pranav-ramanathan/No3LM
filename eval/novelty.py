from __future__ import annotations

from data.canonicalize import canonical_signature
from data.types import Point


def is_novel(n: int, points: list[Point], known_signatures: set[str]) -> bool:
    return canonical_signature(n, points) not in known_signatures
