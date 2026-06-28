from __future__ import annotations

import json
from pathlib import Path

from data.types import BoardRecord


def write_records_jsonl(records: list[BoardRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        for record in records:
            f.write(json.dumps(record.to_dict()) + '\n')


def read_records_jsonl(path: Path) -> list[BoardRecord]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(BoardRecord.from_dict(json.loads(line)))
    return rows
