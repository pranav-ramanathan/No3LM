from __future__ import annotations

from pathlib import Path
from dataclasses import asdict

import torch
import yaml
from torch.utils.data import DataLoader

from models.config import NoThreeLMConfig
from models.no_three_lm import NoThreeLM
from tokenizer.n3l_tokenizer import N3LTokenizer
from training.datasets import SyntheticPermutationDataset, collate_token_batch
from utils.device import get_device, seed_all


def train_from_config(path: Path) -> None:
    cfg = yaml.safe_load(path.read_text())
    seed = int(cfg.get('seed', 0))
    seed_all(seed)
    n_max = int(cfg.get('n_max', 16))
    tokenizer = N3LTokenizer(n_max=n_max)
    model_cfg = NoThreeLMConfig(
        vocab_size=tokenizer.vocab_size,
        n_max=n_max,
        layers=int(cfg.get('layers', 2)),
        d_model=int(cfg.get('d_model', 128)),
        heads=int(cfg.get('heads', 4)),
        ffn_hidden=int(cfg.get('ffn_hidden', 256)),
        context_length=int(cfg.get('context_length', 256)),
    )
    device = get_device(cfg.get('device', 'auto'))
    model = NoThreeLM(model_cfg).to(device)
    ds = SyntheticPermutationDataset(range(4, min(n_max, 10) + 1), tokenizer, length=int(cfg.get('synthetic_examples', 256)), seed=seed)
    loader = DataLoader(
        ds,
        batch_size=int(cfg.get('batch_size', 16)),
        shuffle=True,
        collate_fn=lambda rows: collate_token_batch(rows, tokenizer.ids.pad),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('learning_rate', 3e-4)))
    steps = int(cfg.get('steps', 20))
    model.train()
    seen = 0
    while seen < steps:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            _, loss = model(**batch)
            assert loss is not None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            seen += 1
            if seen >= steps:
                break
    out = Path(cfg.get('out', 'outputs/tiny/model.pt'))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_config': asdict(model_cfg), 'state_dict': model.state_dict()}, out)
    print(f'saved {out}')
