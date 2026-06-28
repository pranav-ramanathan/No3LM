from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import torch
from torch.utils.data import Dataset

from data.types import PartialPointSequence, PermutationSequence
from tokenizer.n3l_tokenizer import N3LTokenizer


class CompleteSolutionDataset(Dataset):
    def __init__(self, sequences: Sequence[PermutationSequence], tokenizer: N3LTokenizer):
        self.sequences = list(sequences)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> list[int]:
        return self.tokenizer.encode_full(self.sequences[idx])


class PatternBoostDataset(Dataset):
    def __init__(self, sequences: Sequence[PartialPointSequence], tokenizer: N3LTokenizer):
        self.sequences = list(sequences)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> list[int]:
        return self.tokenizer.encode_partial(self.sequences[idx])


class SyntheticPermutationDataset(Dataset):
    def __init__(self, n_values: Sequence[int], tokenizer: N3LTokenizer, length: int = 1000, seed: int = 0):
        self.n_values = list(n_values)
        self.tokenizer = tokenizer
        self.length = length
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> list[int]:
        rng = random.Random(self.seed + idx)
        n = rng.choice(self.n_values)
        A = list(range(n))
        B = list(range(n))
        rng.shuffle(A)
        rng.shuffle(B)
        for i in range(n):
            if A[i] == B[i]:
                j = (i + 1) % n
                B[i], B[j] = B[j], B[i]
        return self.tokenizer.encode_full(PermutationSequence(n=n, A=A, B=B, source='synthetic'))


def collate_token_batch(rows: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), max_len - 1), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), max_len - 1), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), max_len - 1), dtype=torch.bool)
    for i, row in enumerate(rows):
        x = row[:-1]
        y = row[1:]
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        labels[i, :len(y)] = torch.tensor(y, dtype=torch.long)
        attention_mask[i, :len(x)] = True
    return {'input_ids': input_ids, 'labels': labels, 'attention_mask': attention_mask}
