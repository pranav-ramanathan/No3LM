from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from data.types import Point
from verify.verifier import verify_full_solution

BASE_URL = 'https://wwwhomes.uni-bielefeld.de/~achim/no3in/download/'
CONFIG_URL = urllib.parse.urljoin(BASE_URL, 'configurations/')
# Achim Flammenkamp's current coordinate alphabet, documented on the readme page.
ENCODING_ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz#$%&@?!()[]<>{}=*+|-/~^_:;,.'
SYM_CHARS = '.:/-ocx+*'
CONFIG_RE = re.compile(r'^n(?P<n>\d+)_(?P<sym>[A-Za-z0-9]+)(?:\.few)?$')
HREF_RE = re.compile(r'href="([^"]+)"')


@dataclass(frozen=True)
class RemoteConfigFile:
    name: str
    url: str
    n: int
    symmetry: str
    few: bool


@dataclass(frozen=True)
class AchimSolution:
    n: int
    symmetry: str
    code: str
    points: list[Point]
    source_file: str
    index_in_file: int
    valid: bool
    reasons: list[str]

    def to_json_dict(self) -> dict:
        row = asdict(self)
        row['points'] = [list(p) for p in self.points]
        return row


def fetch_text(url: str, *, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={'User-Agent': 'No3LM corpus scraper/0.1'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode('utf-8', errors='replace')


def list_configuration_files(base_url: str = CONFIG_URL) -> list[RemoteConfigFile]:
    html = fetch_text(base_url)
    files: list[RemoteConfigFile] = []
    for href in HREF_RE.findall(html):
        name = urllib.parse.unquote(href.rstrip('/'))
        match = CONFIG_RE.match(name)
        if not match:
            continue
        n = int(match.group('n'))
        symmetry = match.group('sym')
        files.append(
            RemoteConfigFile(
                name=name,
                url=urllib.parse.urljoin(base_url, href),
                n=n,
                symmetry=symmetry,
                few=name.endswith('.few'),
            )
        )
    return sorted(files, key=lambda f: (f.n, f.symmetry, f.name))


def decode_code(n: int, code: str) -> list[Point]:
    if not code:
        raise ValueError('empty configuration code')
    body = code[1:] if code[0] in SYM_CHARS else code
    if len(body) != 2 * n:
        raise ValueError(f'expected {2 * n} coordinate chars for n={n}, got {len(body)}')
    points: list[Point] = []
    for r in range(n):
        for ch in body[2 * r: 2 * r + 2]:
            try:
                c = ENCODING_ALPHABET.index(ch)
            except ValueError as exc:
                raise ValueError(f'unknown coordinate character {ch!r}') from exc
            points.append((r, c))
    return points


def parse_config_file(remote: RemoteConfigFile, text: str) -> list[AchimSolution]:
    codes = text.split()
    rows: list[AchimSolution] = []
    for idx, code in enumerate(codes):
        try:
            points = decode_code(remote.n, code)
            result = verify_full_solution(remote.n, points, cap_violations=1)
            rows.append(
                AchimSolution(
                    n=remote.n,
                    symmetry=remote.symmetry,
                    code=code,
                    points=points,
                    source_file=remote.name,
                    index_in_file=idx,
                    valid=result.valid,
                    reasons=result.reasons,
                )
            )
        except Exception as exc:
            rows.append(
                AchimSolution(
                    n=remote.n,
                    symmetry=remote.symmetry,
                    code=code,
                    points=[],
                    source_file=remote.name,
                    index_in_file=idx,
                    valid=False,
                    reasons=[str(exc)],
                )
            )
    return rows


def scrape_achim_solutions(
    out_jsonl: Path,
    *,
    raw_dir: Path | None = None,
    min_n: int | None = None,
    max_n: int | None = None,
    symmetries: set[str] | None = None,
    limit_files: int | None = None,
    delay_seconds: float = 0.0,
) -> dict[str, int]:
    files = list_configuration_files()
    if min_n is not None:
        files = [f for f in files if f.n >= min_n]
    if max_n is not None:
        files = [f for f in files if f.n <= max_n]
    if symmetries is not None:
        files = [f for f in files if f.symmetry in symmetries]
    if limit_files is not None:
        files = files[:limit_files]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    valid = 0
    invalid = 0
    with out_jsonl.open('w') as out:
        for i, remote in enumerate(files):
            text = fetch_text(remote.url)
            if raw_dir is not None:
                (raw_dir / remote.name).write_text(text)
            rows = parse_config_file(remote, text)
            for row in rows:
                total += 1
                valid += int(row.valid)
                invalid += int(not row.valid)
                out.write(json.dumps(row.to_json_dict()) + '\n')
            if delay_seconds and i + 1 < len(files):
                time.sleep(delay_seconds)
    return {'files': len(files), 'total': total, 'valid': valid, 'invalid': invalid}


def iter_solutions_jsonl(path: Path) -> Iterable[AchimSolution]:
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            yield AchimSolution(
                n=int(row['n']),
                symmetry=str(row['symmetry']),
                code=str(row['code']),
                points=[tuple(map(int, p)) for p in row['points']],
                source_file=str(row['source_file']),
                index_in_file=int(row['index_in_file']),
                valid=bool(row['valid']),
                reasons=list(row['reasons']),
            )
