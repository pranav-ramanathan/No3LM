from __future__ import annotations

from dataclasses import dataclass, field

import torch

from tokenizer.n3l_tokenizer import N3LTokenizer
from verify.incremental import IncrementalLineState


@dataclass
class DecodeState:
    n: int
    phase: str = 'A'
    row: int = 0
    A: list[int] = field(default_factory=list)
    B: list[int] = field(default_factory=list)
    line_state: IncrementalLineState = field(init=False)
    finished: bool = False
    aborted: bool = False

    def __post_init__(self) -> None:
        self.line_state = IncrementalLineState(self.n)

    def selected_points(self) -> list[tuple[int, int]]:
        return self.line_state.points

    def clone(self) -> "DecodeState":
        out = DecodeState(n=self.n, phase=self.phase, row=self.row, A=list(self.A), B=list(self.B))
        out.line_state = self.line_state.clone()
        out.finished = self.finished
        out.aborted = self.aborted
        return out

    def update_column(self, c: int) -> None:
        if self.phase == 'A':
            point = (self.row, c)
            self.A.append(c)
            self.line_state.add(point)
            self.row += 1
            if self.row == self.n:
                self.phase = 'B'
                self.row = 0
        else:
            point = (self.row, c)
            self.B.append(c)
            self.line_state.add(point)
            self.row += 1
            if self.row == self.n:
                self.finished = True


def _b_derangement_ok(state: DecodeState, c: int) -> bool:
    if state.phase != 'B':
        return True
    remaining_rows = list(range(state.row + 1, state.n))
    remaining_cols = [x for x in range(state.n) if x not in set(state.B + [c])]
    if len(remaining_rows) == 1 and len(remaining_cols) == 1:
        return remaining_cols[0] != state.A[remaining_rows[0]]
    return True


def allowed_column_mask(state: DecodeState, mask_mode: str = 'permutation_collinearity') -> list[bool]:
    used = set(state.A if state.phase == 'A' else state.B)
    mask = []
    for c in range(state.n):
        ok = c not in used
        if state.phase == 'B':
            ok = ok and c != state.A[state.row] and _b_derangement_ok(state, c)
        if ok and 'collinearity' in mask_mode:
            ok = state.line_state.can_add((state.row, c))
        mask.append(ok)
    return mask


def allowed_token_mask(tokenizer: N3LTokenizer, state: DecodeState, mask_mode: str = 'permutation_collinearity') -> torch.Tensor:
    mask = torch.zeros(tokenizer.vocab_size, dtype=torch.bool)
    if state.finished:
        mask[tokenizer.ids.eos] = True
        return mask
    for c, ok in enumerate(allowed_column_mask(state, mask_mode=mask_mode)):
        if ok:
            mask[tokenizer.column_id(c)] = True
    return mask
