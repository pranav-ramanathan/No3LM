from __future__ import annotations

from pathlib import Path

from data.types import Point


def decode_legacy_tokens(n: int, token_string: str) -> list[Point]:
    points = []
    for raw in token_string.strip().split(','):
        raw = raw.strip()
        if not raw:
            continue
        if not raw.startswith('V'):
            raise ValueError(f'legacy token must start with V: {raw}')
        tok = int(raw[1:])
        points.append((tok // n, tok % n))
    return points


def read_legacy_file(n: int, path: Path) -> list[list[Point]]:
    with path.open() as f:
        return [decode_legacy_tokens(n, line) for line in f if line.strip()]
