from __future__ import annotations

from dataclasses import dataclass

import torch

from decode.masks import DecodeState, allowed_column_mask
from verify.verifier import verify_full_solution


@dataclass
class BatchObs:
    A: torch.Tensor
    B: torch.Tensor
    phase: torch.Tensor
    row: torch.Tensor
    n: torch.Tensor
    action_mask: torch.Tensor


@dataclass
class StepResult:
    obs: BatchObs
    reward: torch.Tensor
    done: torch.Tensor
    dead_end: torch.Tensor
    points_placed: torch.Tensor


class NoThreeLMTorchEnv:
    def __init__(self, n_max: int, batch_size: int, mask_mode: str = 'permutation_collinearity', device: str | torch.device = 'cpu'):
        self.n_max = n_max
        self.batch_size = batch_size
        self.mask_mode = mask_mode
        self.device = torch.device(device)
        self.states: list[DecodeState] = []
        self.done = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        self.dead_end = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

    def reset(self, n: int | torch.Tensor, seed: int | None = None, prefix=None) -> BatchObs:
        if isinstance(n, torch.Tensor):
            ns = [int(x) for x in n.flatten().tolist()]
        else:
            ns = [int(n)] * self.batch_size
        self.states = [DecodeState(n=x) for x in ns]
        self.done = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        self.dead_end = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        return self.observe()

    def action_mask(self, mode: str | None = None) -> torch.Tensor:
        mode = mode or self.mask_mode
        mask = torch.zeros((self.batch_size, self.n_max), dtype=torch.bool, device=self.device)
        for i, state in enumerate(self.states):
            if self.done[i] or self.dead_end[i]:
                continue
            cols = allowed_column_mask(state, mask_mode=mode)
            mask[i, :len(cols)] = torch.tensor(cols, dtype=torch.bool, device=self.device)
        return mask

    def observe(self) -> BatchObs:
        A = torch.full((self.batch_size, self.n_max), -1, dtype=torch.long, device=self.device)
        B = torch.full((self.batch_size, self.n_max), -1, dtype=torch.long, device=self.device)
        phase = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        row = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        ns = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        for i, state in enumerate(self.states):
            A[i, :len(state.A)] = torch.tensor(state.A, dtype=torch.long, device=self.device)
            B[i, :len(state.B)] = torch.tensor(state.B, dtype=torch.long, device=self.device)
            phase[i] = 0 if state.phase == 'A' else 1
            row[i] = state.row
            ns[i] = state.n
        return BatchObs(A=A, B=B, phase=phase, row=row, n=ns, action_mask=self.action_mask())

    def step(self, actions: torch.LongTensor) -> StepResult:
        actions = actions.to(self.device).flatten()
        reward = torch.zeros(self.batch_size, dtype=torch.float32, device=self.device)
        for i, action in enumerate(actions.tolist()):
            if self.done[i] or self.dead_end[i]:
                continue
            state = self.states[i]
            mask = self.action_mask()[i]
            if action < 0 or action >= state.n or not bool(mask[action].item()):
                self.dead_end[i] = True
                reward[i] = -0.1
                continue
            state.update_column(int(action))
            reward[i] = 1.0 / max(2 * state.n, 1)
            if state.finished:
                points = [(r, state.A[r]) for r in range(state.n)] + [(r, state.B[r]) for r in range(state.n)]
                valid = verify_full_solution(state.n, points).valid
                reward[i] += 1.0 if valid else 0.1
                self.done[i] = True
            elif not self.action_mask()[i].any():
                self.dead_end[i] = True
                reward[i] += 0.4 * (len(state.A) + len(state.B)) / max(2 * state.n, 1)
        obs = self.observe()
        points = torch.tensor([len(s.A) + len(s.B) for s in self.states], dtype=torch.long, device=self.device)
        return StepResult(obs=obs, reward=reward, done=self.done.clone(), dead_end=self.dead_end.clone(), points_placed=points)

    def to_sequences(self):
        from data.types import PermutationSequence
        return [PermutationSequence(n=s.n, A=s.A, B=s.B) for s in self.states if len(s.A) == s.n and len(s.B) == s.n]
