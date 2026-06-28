from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NoThreeLMConfig:
    vocab_size: int
    n_max: int = 128
    context_length: int = 1024
    layers: int = 8
    d_model: int = 384
    heads: int = 6
    ffn_hidden: int = 1024
    dropout: float = 0.05
    tie_lm_head: bool = True
    token_type_vocab_size: int = 16
    use_rope: bool = True
