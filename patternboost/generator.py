from __future__ import annotations

import random
from dataclasses import dataclass

from data.types import BoardRecord
from patternboost.heuristics import HEURISTIC_VERSION, choose_point
from patternboost.state import BoardState
from verify.verifier import verify_full_solution, verify_partial


@dataclass(frozen=True)
class PatternBoostConfig:
    n: int
    samples: int = 100
    seed: int = 0
    policy: str = 'balanced_damage_lookahead'
    full_compatible: bool = True
    max_points: int | None = None
    lookahead_top_m: int = 16
    rollout_count: int = 2


def generate_one(cfg: PatternBoostConfig, sample_id: int) -> BoardRecord:
    rng = random.Random(cfg.seed * 1_000_003 + sample_id)
    state = BoardState(cfg.n, full_compatible=cfg.full_compatible)
    target = cfg.max_points or 2 * cfg.n
    while len(state.points) < target:
        p = choose_point(
            state,
            rng,
            cfg.policy,
            top_m=cfg.lookahead_top_m,
            rollout_count=cfg.rollout_count,
        )
        if p is None:
            break
        state.add(p)
    partial = verify_partial(cfg.n, state.points)
    full = verify_full_solution(cfg.n, state.points)
    return BoardRecord(
        n=cfg.n,
        points=state.points,
        seed=cfg.seed,
        sample_id=sample_id,
        heuristic_name=cfg.policy,
        heuristic_version=HEURISTIC_VERSION,
        k=len(state.points),
        valid_partial=partial.valid,
        full_2n_valid=full.valid,
        violation_count=partial.violation_count,
        row_counts=partial.row_counts,
        col_counts=partial.col_counts,
        metadata={
            'full_compatible': cfg.full_compatible,
            'lookahead_top_m': cfg.lookahead_top_m,
            'rollout_count': cfg.rollout_count,
            'full_reasons': full.reasons,
        },
    )


def run_patternboost(cfg: PatternBoostConfig) -> list[BoardRecord]:
    return [generate_one(cfg, i) for i in range(cfg.samples)]
