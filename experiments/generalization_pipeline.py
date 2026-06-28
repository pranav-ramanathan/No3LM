from __future__ import annotations

import json
import random
import time
import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.utils.data import DataLoader, Dataset

from data.canonicalize import canonical_signature, transform_points
from data.convert_to_permutations import points_to_two_permutations
from data.types import PartialPointSequence, PermutationSequence
from decode.sampler import generate_candidates
from models.config import NoThreeLMConfig
from models.no_three_lm import NoThreeLM
from patternboost.generator import PatternBoostConfig, run_patternboost
from rl.reinforce_finetune import ReinforceConfig, reinforce_finetune
from tokenizer.n3l_tokenizer import N3LTokenizer
from training.known_solutions import load_achim_permutation_sequences
from utils.device import get_device, seed_all


class SupervisedSolutionDataset(Dataset):
    def __init__(self, sequences: Iterable[PermutationSequence], tokenizer: N3LTokenizer, *, generic_n: bool = True):
        self.sequences = list(sequences)
        self.tokenizer = tokenizer
        self.generic_n = generic_n

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq = self.sequences[idx]
        return {
            'ids': self.tokenizer.encode_full(seq, generic_n=self.generic_n),
            'n': seq.n,
        }


class PartialPrefixDataset(Dataset):
    def __init__(self, sequences: Iterable[PartialPointSequence], tokenizer: N3LTokenizer, *, generic_n: bool = True):
        self.sequences = list(sequences)
        self.tokenizer = tokenizer
        self.generic_n = generic_n

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq = self.sequences[idx]
        return {
            'ids': self.tokenizer.encode_partial(seq, generic_n=self.generic_n),
            'n': seq.n,
        }


def collate_supervised(rows: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(row['ids']) for row in rows)
    input_ids = torch.full((len(rows), max_len - 1), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), max_len - 1), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), max_len - 1), dtype=torch.bool)
    n_values = torch.tensor([int(row['n']) for row in rows], dtype=torch.long)
    for i, row in enumerate(rows):
        ids = row['ids']
        x = ids[:-1]
        y = ids[1:]
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        labels[i, :len(y)] = torch.tensor(y, dtype=torch.long)
        attention_mask[i, :len(x)] = True
    return {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': attention_mask,
        'n_values': n_values,
    }


def _signature(seq: PermutationSequence) -> str:
    return canonical_signature(seq.n, seq.points())


def _split_list(items: list[PermutationSequence], *, seed: int, val_fraction: float, test_fraction: float) -> dict[str, list[PermutationSequence]]:
    rows = list(items)
    random.Random(seed).shuffle(rows)
    n_test = int(round(len(rows) * test_fraction))
    n_val = int(round(len(rows) * val_fraction))
    test = rows[:n_test]
    val = rows[n_test:n_test + n_val]
    train = rows[n_test + n_val:]
    return {'train': train, 'val': val, 'test': test}


def _dedupe(sequences: Iterable[PermutationSequence], blocked: set[str] | None = None) -> list[PermutationSequence]:
    blocked = blocked or set()
    seen: set[str] = set()
    out: list[PermutationSequence] = []
    for seq in sequences:
        sig = _signature(seq)
        if sig in seen or sig in blocked:
            continue
        seen.add(sig)
        out.append(seq)
    return out


def _augment_sequences(
    sequences: Iterable[PermutationSequence],
    *,
    blocked: set[str] | None = None,
    use_symmetries: bool = True,
    use_swap: bool = True,
) -> list[PermutationSequence]:
    blocked = blocked or set()
    transforms = [
        'identity',
        'rot90',
        'rot180',
        'rot270',
        'reflect_h',
        'reflect_v',
        'reflect_diag',
        'reflect_antidiag',
    ] if use_symmetries else ['identity']
    seen: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
    out: list[PermutationSequence] = []
    for seq in sequences:
        for transform in transforms:
            points = transform_points(seq.n, seq.points(), transform)
            if canonical_signature(seq.n, points) in blocked:
                continue
            aug = points_to_two_permutations(seq.n, points, symmetry='none', source=seq.source)
            aug.metadata.update(seq.metadata)
            aug.metadata['augment_transform'] = transform
            candidates = [aug]
            if use_swap:
                swapped = PermutationSequence(
                    n=aug.n,
                    A=list(aug.B),
                    B=list(aug.A),
                    symmetry=aug.symmetry,
                    source=aug.source,
                    metadata={**aug.metadata, 'augment_swap': True},
                )
                candidates.append(swapped)
            for candidate in candidates:
                key = (candidate.n, tuple(candidate.A), tuple(candidate.B))
                if key in seen:
                    continue
                seen.add(key)
                out.append(candidate)
    return out


def _load_known_splits(
    corpus: Path,
    *,
    train_ns: set[int],
    heldout_ns: set[int],
    test_ns: set[int],
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, list[PermutationSequence]]:
    all_ns = train_ns | heldout_ns | test_ns
    sequences = load_achim_permutation_sequences(corpus, n_values=all_ns, dedupe=True)
    by_n: dict[int, list[PermutationSequence]] = {}
    for seq in sequences:
        by_n.setdefault(seq.n, []).append(seq)

    splits = {'train': [], 'val': [], 'test': []}
    for n in sorted(all_ns):
        rows = by_n.get(n, [])
        if not rows:
            continue
        if n in train_ns:
            split = _split_list(rows, seed=seed + 10_000 + n, val_fraction=val_fraction, test_fraction=test_fraction)
            splits['train'].extend(split['train'])
            splits['val'].extend(split['val'])
            splits['test'].extend(split['test'])
        else:
            split = _split_list(rows, seed=seed + 20_000 + n, val_fraction=0.5, test_fraction=0.5)
            splits['val'].extend(split['val'])
            splits['test'].extend(split['test'])
    return splits


def _patternboost_records(
    *,
    ns: list[int],
    samples_per_n: int,
    seed: int,
    policy: str,
    lookahead_top_m: int,
    rollout_count: int,
    full_compatible: bool,
) -> list[Any]:
    records = []
    for n in ns:
        records.extend(run_patternboost(PatternBoostConfig(
            n=n,
            samples=samples_per_n,
            seed=seed + n,
            policy=policy,
            lookahead_top_m=lookahead_top_m,
            rollout_count=rollout_count,
            full_compatible=full_compatible,
        )))
    return records


def _records_to_full_sequences(records: list[Any], *, blocked: set[str]) -> list[PermutationSequence]:
    sequences: list[PermutationSequence] = []
    for record in records:
        if not record.full_2n_valid:
            continue
        if canonical_signature(record.n, record.points) in blocked:
            continue
        seq = points_to_two_permutations(
            record.n,
            record.points,
            symmetry='none',
            source='patternboost',
        )
        seq.metadata.update({
            'patternboost_seed': record.seed,
            'patternboost_sample_id': record.sample_id,
            'patternboost_policy': record.heuristic_name,
        })
        sequences.append(seq)
    return _dedupe(sequences)


def _records_to_partial_prefixes(
    records: list[Any],
    *,
    blocked: set[str],
    min_k: int,
    stride: int,
) -> list[PartialPointSequence]:
    prefixes: list[PartialPointSequence] = []
    seen: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
    for record in records:
        if record.full_2n_valid and canonical_signature(record.n, record.points) in blocked:
            continue
        upper = len(record.points)
        for k in range(max(1, min_k), upper + 1, max(1, stride)):
            points = [tuple(map(int, p)) for p in record.points[:k]]
            key = (record.n, tuple(points))
            if key in seen:
                continue
            seen.add(key)
            prefixes.append(PartialPointSequence(
                n=record.n,
                points=points,
                source='patternboost',
                valid=bool(record.valid_partial),
                violation_count=int(record.violation_count),
                metadata={
                    'patternboost_seed': record.seed,
                    'patternboost_sample_id': record.sample_id,
                    'patternboost_policy': record.heuristic_name,
                    'prefix_k': k,
                    'record_k': record.k,
                    'record_full_2n_valid': record.full_2n_valid,
                },
            ))
    return prefixes


@torch.no_grad()
def evaluate_loss(model: NoThreeLM, dataset: Dataset, *, tokenizer: N3LTokenizer, batch_size: int, device: torch.device) -> float | None:
    if len(dataset) == 0:
        return None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda rows: collate_supervised(rows, tokenizer.ids.pad),
    )
    model.eval()
    losses: list[float] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        _, loss = model(**batch)
        if loss is not None:
            losses.append(float(loss.detach().cpu().item()))
    model.train()
    return sum(losses) / len(losses) if losses else None


def _run_training_stage(
    *,
    model: NoThreeLM,
    opt: torch.optim.Optimizer,
    sequences: list[PermutationSequence],
    tokenizer: N3LTokenizer,
    device: torch.device,
    stage_name: str,
    steps: int,
    batch_size: int,
    val_dataset: Dataset,
    eval_every: int,
) -> list[dict[str, Any]]:
    if steps <= 0 or not sequences:
        return []
    dataset = SupervisedSolutionDataset(sequences, tokenizer, generic_n=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda rows: collate_supervised(rows, tokenizer.ids.pad),
    )
    history: list[dict[str, Any]] = []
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
            if step == 1 or step % max(1, eval_every) == 0 or step == steps:
                val_loss = evaluate_loss(model, val_dataset, tokenizer=tokenizer, batch_size=batch_size, device=device)
                history.append({
                    'stage': stage_name,
                    'step': step,
                    'train_loss': float(loss.detach().cpu().item()),
                    'val_loss': val_loss,
                })
            if step >= steps:
                break
    return history


def _run_partial_training_stage(
    *,
    model: NoThreeLM,
    opt: torch.optim.Optimizer,
    sequences: list[PartialPointSequence],
    tokenizer: N3LTokenizer,
    device: torch.device,
    stage_name: str,
    steps: int,
    batch_size: int,
    val_dataset: Dataset,
    eval_every: int,
) -> list[dict[str, Any]]:
    if steps <= 0 or not sequences:
        return []
    dataset = PartialPrefixDataset(sequences, tokenizer, generic_n=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda rows: collate_supervised(rows, tokenizer.ids.pad),
    )
    history: list[dict[str, Any]] = []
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
            if step == 1 or step % max(1, eval_every) == 0 or step == steps:
                val_loss = evaluate_loss(model, val_dataset, tokenizer=tokenizer, batch_size=batch_size, device=device)
                history.append({
                    'stage': stage_name,
                    'step': step,
                    'train_loss': float(loss.detach().cpu().item()),
                    'val_loss': val_loss,
                })
            if step >= steps:
                break
    return history


@torch.no_grad()
def evaluate_generation(
    *,
    model: NoThreeLM,
    tokenizer: N3LTokenizer,
    ns: list[int],
    out_dir: Path,
    samples_per_n: int,
    seed: int,
    device: torch.device,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    beam_width: int = 1,
    beam_branching: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    with (out_dir / 'samples.jsonl').open('w') as f:
        for n in ns:
            candidates = generate_candidates(
                model,
                tokenizer,
                n,
                samples_per_n,
                device=device,
                mask_mode='permutation_collinearity',
                seed=seed + n,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generic_n=True,
                beam_width=beam_width,
                beam_branching=beam_branching,
            )
            valid = sum(1 for c in candidates if c.get('valid'))
            aborted = sum(1 for c in candidates if c.get('aborted'))
            point_counts = [len(c.get('points', [])) for c in candidates]
            summary[str(n)] = {
                'samples': len(candidates),
                'valid': valid,
                'valid_rate': valid / max(len(candidates), 1),
                'aborted': aborted,
                'aborted_rate': aborted / max(len(candidates), 1),
                'avg_points': sum(point_counts) / max(len(point_counts), 1),
                'max_points': max(point_counts, default=0),
                'target_points': 2 * n,
                'beam_width': beam_width,
                'beam_branching': beam_branching,
            }
            for row in candidates:
                row = dict(row)
                row['eval_n'] = n
                f.write(json.dumps(row) + '\n')
    (out_dir / 'generation_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def _generation_signature_membership(samples_path: Path, splits: dict[str, list[PermutationSequence]]) -> dict[str, Any]:
    known = {name: {_signature(seq) for seq in rows} for name, rows in splits.items()}
    summary: dict[str, Any] = {}
    if not samples_path.exists():
        return summary
    with samples_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            n = int(row['eval_n'])
            key = str(n)
            current = summary.setdefault(key, {
                'valid': 0,
                'train': 0,
                'val': 0,
                'test': 0,
                'novel': 0,
            })
            if not bool(row.get('valid')):
                continue
            current['valid'] += 1
            A = list(map(int, row.get('A', [])))
            B = list(map(int, row.get('B', [])))
            if len(A) != n or len(B) != n:
                continue
            sig = _signature(PermutationSequence(n=n, A=A, B=B))
            hit = False
            for split_name in ('train', 'val', 'test'):
                if sig in known.get(split_name, set()):
                    current[split_name] += 1
                    hit = True
            if not hit:
                current['novel'] += 1
    return summary


def run_generalization_pipeline(
    *,
    corpus: Path,
    out_dir: Path,
    seed: int = 0,
    known_train_ns: list[int] | None = None,
    heldout_ns: list[int] | None = None,
    test_ns: list[int] | None = None,
    patternboost_train_ns: list[int] | None = None,
    patternboost_samples_per_n: int = 20,
    patternboost_policy: str = 'balanced_damage_lookahead',
    patternboost_lookahead_top_m: int = 16,
    patternboost_rollout_count: int = 2,
    patternboost_full_compatible: bool = True,
    patternboost_prefixes: bool = False,
    patternboost_min_k: int = 4,
    patternboost_prefix_stride: int = 2,
    patternboost_prefix_steps: int = 0,
    pretrain_steps: int = 200,
    finetune_steps: int = 500,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    device_name: str = 'auto',
    layers: int = 3,
    d_model: int = 192,
    heads: int = 6,
    ffn_hidden: int = 512,
    n_max: int = 16,
    eval_samples: int = 50,
    temperature: float = 0.7,
    top_k: int | None = 16,
    top_p: float | None = 0.95,
    beam_width: int = 1,
    beam_branching: int | None = None,
    augment_train: bool = True,
    rl_steps: int = 0,
    rl_batch_size: int = 8,
    rl_learning_rate: float = 1e-5,
    rl_temperature: float = 1.0,
    rl_entropy_coef: float = 0.01,
    rl_kl_coef: float = 0.02,
    rl_top_k: int | None = 16,
    rl_top_p: float | None = 0.95,
    rl_dead_end_penalty: float = -0.2,
    rl_reward_valid: float = 2.0,
    rl_reward_prefix_scale: float = 1.0,
    rl_train_ns: list[int] | None = None,
) -> dict[str, Any]:
    started = time.time()
    seed_all(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if known_train_ns is None:
        known_train_ns = [10, 12]
    if heldout_ns is None:
        heldout_ns = [11]
    if test_ns is None:
        test_ns = heldout_ns
    if patternboost_train_ns is None:
        patternboost_train_ns = list(range(2, 11))

    known_splits = _load_known_splits(
        corpus,
        train_ns=set(known_train_ns),
        heldout_ns=set(heldout_ns),
        test_ns=set(test_ns),
        seed=seed,
        val_fraction=0.1,
        test_fraction=0.1,
    )
    heldout_signatures = {_signature(seq) for seq in known_splits['val'] + known_splits['test']}
    pb_records = _patternboost_records(
        ns=patternboost_train_ns,
        samples_per_n=patternboost_samples_per_n,
        seed=seed,
        policy=patternboost_policy,
        lookahead_top_m=patternboost_lookahead_top_m,
        rollout_count=patternboost_rollout_count,
        full_compatible=patternboost_full_compatible,
    )
    pb_prefix_train = _records_to_partial_prefixes(
        pb_records,
        blocked=heldout_signatures,
        min_k=patternboost_min_k,
        stride=patternboost_prefix_stride,
    ) if patternboost_prefixes else []
    pb_train = _records_to_full_sequences(pb_records, blocked=heldout_signatures)
    known_train = _dedupe(known_splits['train'], blocked=heldout_signatures)
    if augment_train:
        pb_train = _augment_sequences(pb_train, blocked=heldout_signatures)
        known_train = _augment_sequences(known_train, blocked=heldout_signatures)
    val = _dedupe(known_splits['val'])
    test = _dedupe(known_splits['test'])

    tokenizer = N3LTokenizer(n_max=n_max)
    val_dataset = SupervisedSolutionDataset(val, tokenizer, generic_n=True)
    test_dataset = SupervisedSolutionDataset(test, tokenizer, generic_n=True)
    config = NoThreeLMConfig(
        vocab_size=tokenizer.vocab_size,
        n_max=n_max,
        layers=layers,
        d_model=d_model,
        heads=heads,
        ffn_hidden=ffn_hidden,
        context_length=128,
        dropout=0.05,
    )
    device = get_device(device_name)
    model = NoThreeLM(config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    history: list[dict[str, Any]] = []
    history.extend(_run_partial_training_stage(
        model=model,
        opt=opt,
        sequences=pb_prefix_train,
        tokenizer=tokenizer,
        device=device,
        stage_name='patternboost_prefix_pretrain',
        steps=patternboost_prefix_steps,
        batch_size=batch_size,
        val_dataset=val_dataset,
        eval_every=max(1, patternboost_prefix_steps // 5) if patternboost_prefix_steps else 1,
    ))
    history.extend(_run_training_stage(
        model=model,
        opt=opt,
        sequences=pb_train,
        tokenizer=tokenizer,
        device=device,
        stage_name='patternboost_pretrain',
        steps=pretrain_steps,
        batch_size=batch_size,
        val_dataset=val_dataset,
        eval_every=max(1, pretrain_steps // 5),
    ))
    history.extend(_run_training_stage(
        model=model,
        opt=opt,
        sequences=known_train,
        tokenizer=tokenizer,
        device=device,
        stage_name='known_solution_finetune',
        steps=finetune_steps,
        batch_size=batch_size,
        val_dataset=val_dataset,
        eval_every=max(1, finetune_steps // 5),
    ))

    reference_model = copy.deepcopy(model).to(device) if rl_steps > 0 else None
    rl_summary = reinforce_finetune(
        model,
        tokenizer,
        device=device,
        cfg=ReinforceConfig(
            n_values=rl_train_ns if rl_train_ns is not None else [],
            steps=rl_steps,
            batch_size=rl_batch_size,
            learning_rate=rl_learning_rate,
            temperature=rl_temperature,
            entropy_coef=rl_entropy_coef,
            kl_coef=rl_kl_coef,
            top_k=rl_top_k,
            top_p=rl_top_p,
            reward_valid=rl_reward_valid,
            reward_prefix_scale=rl_reward_prefix_scale,
            dead_end_penalty=rl_dead_end_penalty,
            seed=seed + 30_000,
        ),
        reference_model=reference_model,
    )
    val_loss = evaluate_loss(model, val_dataset, tokenizer=tokenizer, batch_size=batch_size, device=device)
    test_loss = evaluate_loss(model, test_dataset, tokenizer=tokenizer, batch_size=batch_size, device=device)
    eval_ns = sorted(set(known_train_ns + heldout_ns + test_ns))
    generation = evaluate_generation(
        model=model,
        tokenizer=tokenizer,
        ns=eval_ns,
        out_dir=out_dir,
        samples_per_n=eval_samples,
        seed=seed,
        device=device,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        beam_width=beam_width,
        beam_branching=beam_branching,
    )
    signature_membership = _generation_signature_membership(out_dir / 'samples.jsonl', known_splits)

    checkpoint = out_dir / 'model.pt'
    torch.save({'model_config': asdict(config), 'state_dict': model.state_dict()}, checkpoint)
    summary = {
        'checkpoint': str(checkpoint),
        'seed': seed,
        'device': str(device),
        'config': asdict(config),
        'data': {
            'known_train_ns': known_train_ns,
            'heldout_ns': heldout_ns,
            'test_ns': test_ns,
            'patternboost_train_ns': patternboost_train_ns,
            'patternboost_records': len(pb_records),
            'patternboost_prefix_sequences': len(pb_prefix_train),
            'patternboost_train_sequences': len(pb_train),
            'patternboost_policy': patternboost_policy,
            'patternboost_lookahead_top_m': patternboost_lookahead_top_m,
            'patternboost_rollout_count': patternboost_rollout_count,
            'patternboost_full_compatible': patternboost_full_compatible,
            'patternboost_prefixes': patternboost_prefixes,
            'patternboost_min_k': patternboost_min_k,
            'patternboost_prefix_stride': patternboost_prefix_stride,
            'known_train_sequences': len(known_train),
            'val_sequences': len(val),
            'test_sequences': len(test),
            'augment_train': augment_train,
        },
        'training': {
            'pretrain_steps': pretrain_steps,
            'patternboost_prefix_steps': patternboost_prefix_steps,
            'finetune_steps': finetune_steps,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'history': history,
            'rl': rl_summary,
            'val_loss': val_loss,
            'test_loss': test_loss,
            'elapsed_seconds': time.time() - started,
        },
        'generation': generation,
        'signature_membership': signature_membership,
    }
    (out_dir / 'experiment_summary.json').write_text(json.dumps(summary, indent=2))
    return summary
