from __future__ import annotations

import random
from dataclasses import dataclass

from data.types import Point
from patternboost.state import BoardState

HEURISTIC_VERSION = 'v1'


@dataclass(frozen=True)
class CandidateScore:
    point: Point
    score: float


def _score_state_after(state: BoardState, point: Point) -> float:
    trial = state.clone()
    trial.add(point)
    legal_after = len(trial.legal_points())
    r, c = point
    quota_relief = 0.0
    if state.full_compatible:
        quota_relief += float(state.row_counts[r] < 2)
        quota_relief += float(state.col_counts[c] < 2)
    return (
        legal_after
        + 0.20 * quota_relief
        - 3.0 * trial.dead_underfilled_rows_cols()
        - 0.25 * trial.row_col_imbalance()
    )


def random_reference(state: BoardState, rng: random.Random) -> Point | None:
    legal = state.legal_points()
    return rng.choice(legal) if legal else None


def greedy_reference_options(state: BoardState, rng: random.Random) -> Point | None:
    legal = state.legal_points()
    if not legal:
        return None
    scores = []
    for p in legal:
        trial = state.clone()
        trial.add(p)
        scores.append((len(trial.legal_points()), p))
    best = max(score for score, _ in scores)
    tied = [p for score, p in scores if score == best]
    return rng.choice(tied)


def balanced_damage_lookahead(
    state: BoardState,
    rng: random.Random,
    *,
    top_m: int = 16,
    rollout_count: int = 2,
) -> Point | None:
    legal = state.legal_points()
    if not legal:
        return None
    scored = sorted(
        (CandidateScore(p, _score_state_after(state, p)) for p in legal),
        key=lambda x: (x.score, -x.point[0], -x.point[1]),
        reverse=True,
    )
    finalists = scored[: max(1, min(top_m, len(scored)))]
    if rollout_count <= 0:
        best = finalists[0].score
        tied = [s.point for s in finalists if s.score == best]
        return rng.choice(tied)

    rollout_scores: list[tuple[float, Point]] = []
    for cand in finalists:
        total = cand.score
        for _ in range(rollout_count):
            trial = state.clone()
            trial.add(cand.point)
            while True:
                p = random_reference(trial, rng)
                if p is None or len(trial.points) >= 2 * trial.n:
                    break
                trial.add(p)
            total += len(trial.points)
        rollout_scores.append((total / (rollout_count + 1), cand.point))
    best = max(score for score, _ in rollout_scores)
    tied = [p for score, p in rollout_scores if score == best]
    return rng.choice(tied)


def choose_point(state: BoardState, rng: random.Random, policy: str, **kwargs) -> Point | None:
    if policy == 'random_reference':
        return random_reference(state, rng)
    if policy == 'greedy_reference_options':
        return greedy_reference_options(state, rng)
    if policy == 'balanced_damage_lookahead':
        return balanced_damage_lookahead(state, rng, **kwargs)
    raise ValueError(f'unknown PatternBoost policy: {policy}')
