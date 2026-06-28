from __future__ import annotations

import torch
from torch import nn

from models.blocks import RMSNorm, TransformerBlock
from models.config import NoThreeLMConfig
from training.objectives import next_token_loss


class N3LEmbeddings(nn.Module):
    def __init__(self, config: NoThreeLMConfig):
        super().__init__()
        self.n_max = config.n_max
        self.token = nn.Embedding(config.vocab_size, config.d_model)
        self.token_type = nn.Embedding(config.token_type_vocab_size, config.d_model)
        self.slot = nn.Embedding(config.context_length, config.d_model)
        self.n_mlp = nn.Sequential(nn.Linear(1, config.d_model), nn.SiLU(), nn.Linear(config.d_model, config.d_model))
        self.coord_mlp = nn.Sequential(nn.Linear(2, config.d_model), nn.SiLU(), nn.Linear(config.d_model, config.d_model))

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        n_values: torch.Tensor | None = None,
        coord_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t = input_ids.shape
        x = self.token(input_ids)
        pos = torch.arange(t, device=input_ids.device).expand(b, t)
        x = x + self.slot(pos)
        if token_type_ids is not None:
            x = x + self.token_type(token_type_ids.clamp_min(0))
        if n_values is not None:
            n_feat = n_values.float().view(b, 1, 1).expand(b, t, 1)
            x = x + self.n_mlp(n_feat / max(float(self.n_max), 1.0))
        if coord_values is not None:
            x = x + self.coord_mlp(coord_values.float())
        return x


class NoThreeLM(nn.Module):
    def __init__(self, config: NoThreeLMConfig):
        super().__init__()
        self.config = config
        self.emb = N3LEmbeddings(config)
        self.blocks = nn.ModuleList([
            TransformerBlock(config.d_model, config.heads, config.ffn_hidden, config.dropout, use_rope=config.use_rope)
            for _ in range(config.layers)
        ])
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_lm_head:
            self.lm_head.weight = self.emb.token.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        n_values: torch.Tensor | None = None,
        coord_values: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.emb(input_ids, token_type_ids=token_type_ids, n_values=n_values, coord_values=coord_values)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        logits = self.lm_head(self.norm(x))
        loss = next_token_loss(logits, labels, loss_mask=loss_mask) if labels is not None else None
        return logits, loss
