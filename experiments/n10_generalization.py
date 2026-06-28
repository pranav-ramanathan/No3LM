from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from decode.sampler import generate_candidates
from models.config import NoThreeLMConfig
from models.no_three_lm import NoThreeLM
from tokenizer.n3l_tokenizer import N3LTokenizer
from training.datasets import CompleteSolutionDataset, collate_token_batch
from training.known_solutions import load_achim_permutation_sequences
from utils.device import get_device, seed_all


def train_n10_model(
    *,
    corpus: Path,
    out_dir: Path,
    seed: int = 0,
    steps: int = 300,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    device_name: str = 'cpu',
    layers: int = 2,
    d_model: int = 128,
    heads: int = 4,
    ffn_hidden: int = 256,
    n_max: int = 16,
    max_train_sequences: int | None = None,
    repeat_factor: int = 1,
) -> tuple[Path, dict[str, Any]]:
    seed_all(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = N3LTokenizer(n_max=n_max)
    train_sequences = load_achim_permutation_sequences(corpus, n_values={10}, dedupe=True)
    if max_train_sequences is not None:
        train_sequences = train_sequences[:max_train_sequences]
    if not train_sequences:
        raise ValueError(f'no n=10 sequences found in {corpus}')
    if repeat_factor > 1:
        train_sequences = train_sequences * repeat_factor
    dataset = CompleteSolutionDataset(train_sequences, tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda rows: collate_token_batch(rows, tokenizer.ids.pad),
    )
    config = NoThreeLMConfig(
        vocab_size=tokenizer.vocab_size,
        n_max=n_max,
        layers=layers,
        d_model=d_model,
        heads=heads,
        ffn_hidden=ffn_hidden,
        context_length=128,
        dropout=0.0,
    )
    device = get_device(device_name)
    model = NoThreeLM(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    history: list[dict[str, float]] = []
    model.train()
    step = 0
    while step < steps:
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            _, loss = model(**batch)
            assert loss is not None
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
                history.append({'step': float(step), 'loss': float(loss.detach().cpu().item())})
            if step >= steps:
                break
    ckpt = out_dir / 'n10_model.pt'
    torch.save({'model_config': asdict(config), 'state_dict': model.state_dict()}, ckpt)
    meta = {
        'checkpoint': str(ckpt),
        'train_n': 10,
        'train_sequences': len(train_sequences),
        'max_train_sequences': max_train_sequences,
        'repeat_factor': repeat_factor,
        'steps': steps,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'device': str(device),
        'history': history,
    }
    (out_dir / 'train_summary.json').write_text(json.dumps(meta, indent=2))
    return ckpt, meta


@torch.no_grad()
def evaluate_checkpoint(
    *,
    checkpoint: Path,
    out_dir: Path,
    eval_ns: list[int],
    samples_per_n: int = 50,
    seed: int = 0,
    device_name: str = 'cpu',
    mask_mode: str = 'permutation_collinearity',
    temperature: float = 0.1,
    top_k: int | None = 1,
    top_p: float | None = 1.0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(device_name)
    obj = torch.load(checkpoint, map_location=device)
    config = NoThreeLMConfig(**obj['model_config'])
    tokenizer = N3LTokenizer(n_max=config.n_max)
    model = NoThreeLM(config).to(device)
    model.load_state_dict(obj['state_dict'])
    model.eval()
    rows = []
    summary: dict[str, Any] = {}
    for n in eval_ns:
        candidates = generate_candidates(
            model,
            tokenizer,
            n,
            samples_per_n,
            device=device,
            mask_mode=mask_mode,
            seed=seed + n,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        valid = sum(1 for c in candidates if c.get('valid'))
        aborted = sum(1 for c in candidates if c.get('aborted'))
        avg_points = sum(len(c.get('points', [])) for c in candidates) / max(len(candidates), 1)
        summary[str(n)] = {
            'samples': len(candidates),
            'valid': valid,
            'valid_rate': valid / max(len(candidates), 1),
            'aborted': aborted,
            'aborted_rate': aborted / max(len(candidates), 1),
            'avg_points': avg_points,
        }
        for c in candidates:
            row = dict(c)
            row['eval_n'] = n
            rows.append(row)
    (out_dir / 'eval_summary.json').write_text(json.dumps(summary, indent=2))
    with (out_dir / 'samples.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    return summary


def run_n10_generalization_experiment(
    *,
    corpus: Path,
    out_dir: Path,
    seed: int = 0,
    steps: int = 300,
    samples_per_n: int = 50,
    device: str = 'cpu',
    max_train_sequences: int | None = None,
    repeat_factor: int = 1,
) -> dict[str, Any]:
    ckpt, train_summary = train_n10_model(
        corpus=corpus,
        out_dir=out_dir,
        seed=seed,
        steps=steps,
        device_name=device,
        max_train_sequences=max_train_sequences,
        repeat_factor=repeat_factor,
    )
    eval_summary = evaluate_checkpoint(
        checkpoint=ckpt,
        out_dir=out_dir,
        eval_ns=[10, 11, 12],
        samples_per_n=samples_per_n,
        seed=seed,
        device_name=device,
    )
    result = {'train': train_summary, 'eval': eval_summary}
    (out_dir / 'experiment_summary.json').write_text(json.dumps(result, indent=2))
    return result
