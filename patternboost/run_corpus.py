from __future__ import annotations

from pathlib import Path

from patternboost.export_outputs import write_records_jsonl
from patternboost.generator import PatternBoostConfig, run_patternboost


def run_corpus(config: PatternBoostConfig, out: Path) -> None:
    write_records_jsonl(run_patternboost(config), out)
