from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from data.types import PermutationSequence
from decode.masks import DecodeState, allowed_token_mask
from tokenizer.n3l_tokenizer import N3LTokenizer
from verify.verifier import verify_full_solution


@dataclass
class _Beam:
    ids: list[int]
    state: DecodeState
    score: float


def _sample_from_logits(logits: torch.Tensor, allowed: torch.Tensor, temperature: float, top_k: int | None, top_p: float | None) -> int:
    logits = logits.clone()
    logits[~allowed.to(logits.device)] = -torch.inf
    logits = logits / max(temperature, 1e-6)
    if top_k is not None and top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.numel()))
        logits[logits < values[-1]] = -torch.inf
    probs = F.softmax(logits, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        keep = torch.cumsum(sorted_probs, dim=-1) <= top_p
        keep[0] = True
        filtered = torch.zeros_like(probs)
        filtered[sorted_idx[keep]] = probs[sorted_idx[keep]]
        probs = filtered / filtered.sum().clamp_min(1e-12)
    return int(torch.multinomial(probs, 1).item())


def _finalize_candidate(n: int, ids: list[int], state: DecodeState) -> dict[str, Any]:
    points = PermutationSequence(n=n, A=state.A, B=state.B).points() if len(state.A) == n and len(state.B) == n else state.selected_points()
    result = verify_full_solution(n, points)
    return {
        'n': n,
        'tokens': ids,
        'A': state.A,
        'B': state.B,
        'points': [list(p) for p in points],
        'valid': result.valid,
        'reasons': result.reasons,
        'aborted': state.aborted,
    }


@torch.no_grad()
def generate_one(
    model,
    tokenizer: N3LTokenizer,
    n: int,
    *,
    device: torch.device | str,
    mask_mode: str = 'permutation_collinearity',
    temperature: float = 0.9,
    top_k: int | None = 64,
    top_p: float | None = 0.95,
    generic_n: bool = False,
) -> dict[str, Any]:
    state = DecodeState(n=n)
    ids = tokenizer.full_prompt(n, generic_n=generic_n)
    while not state.finished and not state.aborted:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        n_values = torch.tensor([n], dtype=torch.long, device=device)
        logits, _ = model(x, n_values=n_values)
        allowed = allowed_token_mask(tokenizer, state, mask_mode=mask_mode)
        if not allowed.any():
            state.aborted = True
            break
        next_id = _sample_from_logits(logits[0, -1].detach().cpu(), allowed, temperature, top_k, top_p)
        c = tokenizer.column_from_id(next_id)
        if c is None:
            state.aborted = True
            break
        ids.append(next_id)
        state.update_column(c)
        if state.phase == 'B' and len(state.A) == n and len(state.B) == 0 and ids[-1] != tokenizer.ids.b:
            ids.append(tokenizer.ids.b)
    if state.finished:
        ids.append(tokenizer.ids.eos)
    return _finalize_candidate(n, ids, state)


@torch.no_grad()
def generate_beam_candidates(
    model,
    tokenizer: N3LTokenizer,
    n: int,
    *,
    device: torch.device | str,
    mask_mode: str = 'permutation_collinearity',
    beam_width: int = 32,
    beam_branching: int | None = None,
    num_candidates: int = 1,
    generic_n: bool = False,
) -> list[dict[str, Any]]:
    branching = beam_branching or beam_width
    beams = [_Beam(ids=tokenizer.full_prompt(n, generic_n=generic_n), state=DecodeState(n=n), score=0.0)]
    complete: list[_Beam] = []
    max_steps = 2 * n
    for _ in range(max_steps):
        expanded: list[_Beam] = []
        for beam in beams:
            if beam.state.finished:
                complete.append(beam)
                continue
            x = torch.tensor([beam.ids], dtype=torch.long, device=device)
            n_values = torch.tensor([n], dtype=torch.long, device=device)
            logits, _ = model(x, n_values=n_values)
            logits = logits[0, -1].detach().cpu()
            allowed = allowed_token_mask(tokenizer, beam.state, mask_mode=mask_mode)
            if not allowed.any():
                dead = _Beam(ids=beam.ids, state=beam.state.clone(), score=beam.score)
                dead.state.aborted = True
                expanded.append(dead)
                continue
            masked_logits = logits.clone()
            masked_logits[~allowed] = -torch.inf
            log_probs = F.log_softmax(masked_logits, dim=-1)
            values, indices = torch.topk(log_probs, min(branching, int(allowed.sum().item())))
            for value, idx in zip(values.tolist(), indices.tolist()):
                c = tokenizer.column_from_id(int(idx))
                if c is None:
                    continue
                state = beam.state.clone()
                ids = list(beam.ids)
                ids.append(int(idx))
                state.update_column(c)
                if state.phase == 'B' and len(state.A) == n and len(state.B) == 0 and ids[-1] != tokenizer.ids.b:
                    ids.append(tokenizer.ids.b)
                expanded.append(_Beam(ids=ids, state=state, score=beam.score + float(value)))
        if not expanded:
            break
        finished = [beam for beam in expanded if beam.state.finished]
        complete.extend(finished)
        complete = sorted(
            complete,
            key=lambda beam: beam.score / max(len(beam.ids), 1),
            reverse=True,
        )[:max(num_candidates, beam_width)]
        unfinished = [beam for beam in expanded if not beam.state.finished and not beam.state.aborted]
        if not unfinished:
            break
        beams = sorted(
            unfinished or expanded,
            key=lambda beam: (len(beam.state.selected_points()), beam.score / max(len(beam.ids), 1)),
            reverse=True,
        )[:beam_width]
    pool = complete or beams
    ranked = sorted(
        pool,
        key=lambda beam: (
            int(beam.state.finished),
            len(beam.state.selected_points()),
            beam.score / max(len(beam.ids), 1),
        ),
        reverse=True,
    )
    out = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for beam in ranked:
        state = beam.state.clone()
        ids = list(beam.ids)
        if state.finished:
            if ids[-1] != tokenizer.ids.eos:
                ids.append(tokenizer.ids.eos)
        else:
            state.aborted = True
        key = (tuple(state.A), tuple(state.B))
        if key in seen:
            continue
        seen.add(key)
        out.append(_finalize_candidate(n, ids, state))
        if len(out) >= num_candidates:
            break
    return out


@torch.no_grad()
def generate_one_beam(
    model,
    tokenizer: N3LTokenizer,
    n: int,
    *,
    device: torch.device | str,
    mask_mode: str = 'permutation_collinearity',
    beam_width: int = 32,
    beam_branching: int | None = None,
    generic_n: bool = False,
) -> dict[str, Any]:
    return generate_beam_candidates(
        model,
        tokenizer,
        n,
        device=device,
        mask_mode=mask_mode,
        beam_width=beam_width,
        beam_branching=beam_branching,
        num_candidates=1,
        generic_n=generic_n,
    )[0]


@torch.no_grad()
def generate_candidates(
    model,
    tokenizer: N3LTokenizer,
    n: int,
    num_samples: int,
    *,
    device: torch.device | str,
    mask_mode: str = 'permutation_collinearity',
    seed: int = 0,
    temperature: float = 0.9,
    top_k: int | None = 64,
    top_p: float | None = 0.95,
    generic_n: bool = False,
    beam_width: int = 1,
    beam_branching: int | None = None,
) -> list[dict[str, Any]]:
    random.seed(seed)
    torch.manual_seed(seed)
    if beam_width > 1:
        return generate_beam_candidates(
            model,
            tokenizer,
            n,
            device=device,
            mask_mode=mask_mode,
            beam_width=beam_width,
            beam_branching=beam_branching,
            num_candidates=num_samples,
            generic_n=generic_n,
        )
    return [
        generate_one(
            model,
            tokenizer,
            n,
            device=device,
            mask_mode=mask_mode,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generic_n=generic_n,
        )
        for _ in range(num_samples)
    ]
