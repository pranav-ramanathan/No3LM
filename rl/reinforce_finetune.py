from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from data.types import PermutationSequence
from decode.masks import DecodeState, allowed_token_mask
from tokenizer.n3l_tokenizer import N3LTokenizer
from verify.verifier import verify_full_solution


@dataclass(frozen=True)
class ReinforceConfig:
    n_values: list[int]
    steps: int = 0
    batch_size: int = 8
    learning_rate: float = 1e-5
    temperature: float = 1.0
    entropy_coef: float = 0.01
    kl_coef: float = 0.02
    top_k: int | None = 16
    top_p: float | None = 0.95
    reward_valid: float = 2.0
    reward_prefix_scale: float = 1.0
    dead_end_penalty: float = -0.2
    normalize_advantages: bool = True
    seed: int = 0


@dataclass
class Rollout:
    n: int
    reward: float
    points: int
    valid: bool
    aborted: bool
    log_prob_sum: torch.Tensor
    entropy_sum: torch.Tensor
    kl_sum: torch.Tensor
    sequence: PermutationSequence | None = None


def _terminal_reward(*, valid: bool, aborted: bool, points: int, target: int, cfg: ReinforceConfig) -> float:
    prefix_reward = cfg.reward_prefix_scale * points / max(target, 1)
    if valid:
        return cfg.reward_valid + prefix_reward
    if aborted:
        return prefix_reward + cfg.dead_end_penalty
    return prefix_reward


def _filtered_logits(logits: torch.Tensor, allowed: torch.Tensor, cfg: ReinforceConfig) -> torch.Tensor:
    base = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)
    out = base / max(cfg.temperature, 1e-6)
    out = out.masked_fill(~allowed, -torch.inf)
    allowed_count = int(allowed.sum().item())
    if cfg.top_k is not None and 0 < cfg.top_k < allowed_count:
        values, _ = torch.topk(out, cfg.top_k)
        out = out.masked_fill(out < values[-1], -torch.inf)
    if cfg.top_p is not None and cfg.top_p < 1.0:
        probs = F.softmax(out, dim=-1)
        if not torch.isfinite(probs).all() or probs.sum() <= 0:
            return base.masked_fill(~allowed, -torch.inf)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        keep = torch.cumsum(sorted_probs, dim=-1) <= cfg.top_p
        keep[0] = True
        allowed_top_p = torch.zeros_like(allowed)
        allowed_top_p[sorted_idx[keep]] = True
        out = out.masked_fill(~allowed_top_p, -torch.inf)
    if not torch.isfinite(out[allowed]).any():
        out = base.masked_fill(~allowed, -torch.inf)
    return out


def _masked_kl(policy_logits: torch.Tensor, reference_logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    policy_logits = torch.nan_to_num(policy_logits, nan=0.0, posinf=1e4, neginf=-1e4)
    reference_logits = torch.nan_to_num(reference_logits, nan=0.0, posinf=1e4, neginf=-1e4)
    policy_log_probs = F.log_softmax(policy_logits.masked_fill(~allowed, -1e9), dim=-1)
    reference_log_probs = F.log_softmax(reference_logits.masked_fill(~allowed, -1e9), dim=-1)
    probs = policy_log_probs.exp()
    terms = probs * (policy_log_probs - reference_log_probs)
    return terms[allowed].sum()


def _rollout_one(
    model,
    tokenizer: N3LTokenizer,
    *,
    n: int,
    device: torch.device,
    cfg: ReinforceConfig,
    reference_model=None,
) -> Rollout:
    state = DecodeState(n=n)
    ids = tokenizer.full_prompt(n, generic_n=True)
    log_probs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    kls: list[torch.Tensor] = []
    while not state.finished and not state.aborted:
        x = torch.tensor([ids], dtype=torch.long, device=device)
        n_values = torch.tensor([n], dtype=torch.long, device=device)
        logits, _ = model(x, n_values=n_values)
        allowed = allowed_token_mask(tokenizer, state, mask_mode='permutation_collinearity').to(device)
        if not allowed.any():
            state.aborted = True
            break
        action_logits = _filtered_logits(logits[0, -1], allowed, cfg)
        dist = Categorical(logits=action_logits)
        action = dist.sample()
        c = tokenizer.column_from_id(int(action.item()))
        if c is None:
            state.aborted = True
            break
        log_probs.append(dist.log_prob(action))
        entropies.append(dist.entropy())
        if reference_model is not None:
            with torch.no_grad():
                ref_logits, _ = reference_model(x, n_values=n_values)
            kls.append(_masked_kl(logits[0, -1], ref_logits[0, -1], allowed))
        ids.append(int(action.item()))
        state.update_column(c)
        if state.phase == 'B' and len(state.A) == n and len(state.B) == 0 and ids[-1] != tokenizer.ids.b:
            ids.append(tokenizer.ids.b)
    points = len(state.selected_points())
    valid = False
    seq = None
    if state.finished and len(state.A) == n and len(state.B) == n:
        seq = PermutationSequence(n=n, A=list(state.A), B=list(state.B), source='rl')
        valid = verify_full_solution(n, seq.points()).valid
        points = 2 * n
    zero = torch.zeros((), dtype=torch.float32, device=device)
    return Rollout(
        n=n,
        reward=_terminal_reward(valid=valid, aborted=state.aborted, points=points, target=2 * n, cfg=cfg),
        points=points,
        valid=valid,
        aborted=state.aborted,
        log_prob_sum=torch.stack(log_probs).sum() if log_probs else zero,
        entropy_sum=torch.stack(entropies).sum() if entropies else zero,
        kl_sum=torch.stack(kls).sum() if kls else zero,
        sequence=seq,
    )


def reinforce_finetune(
    model,
    tokenizer: N3LTokenizer,
    *,
    device: torch.device,
    cfg: ReinforceConfig,
    reference_model=None,
) -> dict[str, Any]:
    if cfg.steps <= 0 or not cfg.n_values:
        return {'enabled': False, 'steps': 0, 'history': []}
    rng = random.Random(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.0)
    if reference_model is not None:
        reference_model.eval()
        for parameter in reference_model.parameters():
            parameter.requires_grad_(False)
    baseline = 0.0
    history: list[dict[str, Any]] = []
    model.train()
    skipped_updates = 0
    for step in range(1, cfg.steps + 1):
        rollouts = [
            _rollout_one(model, tokenizer, n=rng.choice(cfg.n_values), device=device, cfg=cfg, reference_model=reference_model)
            for _ in range(cfg.batch_size)
        ]
        rewards = torch.tensor([r.reward for r in rollouts], dtype=torch.float32, device=device)
        mean_reward = float(rewards.mean().detach().cpu().item())
        baseline = mean_reward if step == 1 else 0.9 * baseline + 0.1 * mean_reward
        if cfg.normalize_advantages and len(rollouts) > 1:
            advantages = (rewards - rewards.mean()) / rewards.std(unbiased=False).clamp_min(1e-6)
        else:
            advantages = rewards - baseline
        policy_terms = []
        entropy_terms = []
        kl_terms = []
        for rollout, advantage in zip(rollouts, advantages):
            policy_terms.append(-advantage.detach() * rollout.log_prob_sum)
            entropy_terms.append(rollout.entropy_sum)
            kl_terms.append(rollout.kl_sum)
        loss = (
            torch.stack(policy_terms).mean()
            - cfg.entropy_coef * torch.stack(entropy_terms).mean()
            + cfg.kl_coef * torch.stack(kl_terms).mean()
        )
        update_applied = False
        grad_norm_value = None
        rollback_reason = None
        if torch.isfinite(loss):
            previous = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_norm_value = float(grad_norm.detach().cpu().item()) if torch.isfinite(grad_norm) else None
            if torch.isfinite(grad_norm):
                opt.step()
                update_applied = all(torch.isfinite(parameter).all().item() for parameter in model.parameters())
                rollback_reason = None if update_applied else 'nonfinite_parameter'
            else:
                rollback_reason = 'nonfinite_gradient'
            if not update_applied:
                for name, parameter in model.named_parameters():
                    parameter.data.copy_(previous[name])
                opt.zero_grad(set_to_none=True)
                skipped_updates += 1
        else:
            rollback_reason = 'nonfinite_loss'
            skipped_updates += 1
        if step == 1 or step % max(1, cfg.steps // 5) == 0 or step == cfg.steps:
            history.append({
                'step': step,
                'loss': float(loss.detach().cpu().item()),
                'update_applied': update_applied,
                'rollback_reason': rollback_reason,
                'grad_norm': grad_norm_value,
                'skipped_updates': skipped_updates,
                'mean_reward': mean_reward,
                'baseline': baseline,
                'valid_rate': sum(1 for r in rollouts if r.valid) / max(len(rollouts), 1),
                'abort_rate': sum(1 for r in rollouts if r.aborted) / max(len(rollouts), 1),
                'avg_points': sum(r.points for r in rollouts) / max(len(rollouts), 1),
                'avg_kl': sum(float(r.kl_sum.detach().cpu().item()) for r in rollouts) / max(len(rollouts), 1),
            })
    return {
        'enabled': True,
        'steps': cfg.steps,
        'batch_size': cfg.batch_size,
        'learning_rate': cfg.learning_rate,
        'temperature': cfg.temperature,
        'entropy_coef': cfg.entropy_coef,
        'kl_coef': cfg.kl_coef,
        'top_k': cfg.top_k,
        'top_p': cfg.top_p,
        'dead_end_penalty': cfg.dead_end_penalty,
        'normalize_advantages': cfg.normalize_advantages,
        'n_values': cfg.n_values,
        'history': history,
    }
