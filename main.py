from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from decode.sampler import generate_candidates
from models.config import NoThreeLMConfig
from models.no_three_lm import NoThreeLM
from patternboost.generator import PatternBoostConfig, run_patternboost
from patternboost.export_outputs import write_records_jsonl
from tokenizer.n3l_tokenizer import N3LTokenizer
from utils.device import get_device, seed_all
from verify.verifier import verify_full_solution, verify_partial

app = typer.Typer(help="NoThreeLM command line interface")
console = Console()


def _parse_int_list(text: str) -> list[int]:
    if not text.strip():
        return []
    return [int(part.strip()) for part in text.split(',') if part.strip()]


@app.command()
def verify(
    n: int = typer.Option(..., "--n", help="Grid size"),
    points_json: str = typer.Option(..., "--points", help="JSON list of [row, col] points"),
    full: bool = typer.Option(False, "--full", help="Require a full 2n solution"),
):
    points = [tuple(map(int, p)) for p in json.loads(points_json)]
    result = verify_full_solution(n, points) if full else verify_partial(n, points)
    console.print_json(result.to_json())
    raise typer.Exit(0 if result.valid else 1)


@app.command()
def patternboost(
    n: int = typer.Option(..., "--n", help="Grid size"),
    samples: int = typer.Option(100, "--samples", help="Number of boards to generate"),
    seed: int = typer.Option(0, "--seed", help="Random seed"),
    policy: str = typer.Option("balanced_damage_lookahead", "--policy"),
    full_compatible: bool = typer.Option(True, "--full-compatible/--partial-only"),
    out: Path = typer.Option(Path("outputs/patternboost.jsonl"), "--out"),
):
    seed_all(seed)
    cfg = PatternBoostConfig(n=n, samples=samples, seed=seed, policy=policy, full_compatible=full_compatible)
    records = run_patternboost(cfg)
    write_records_jsonl(records, out)
    best = max((r.k for r in records), default=0)
    solved = sum(1 for r in records if r.full_2n_valid)
    console.print(f"Wrote {len(records)} records to {out}")
    console.print(f"Best k={best}; solved={solved}/{len(records)}")


@app.command("env-smoke")
def env_smoke(
    n: int = typer.Option(6, "--n"),
    batch_size: int = typer.Option(4, "--batch-size"),
    seed: int = typer.Option(0, "--seed"),
):
    from envs.factory import EnvConfig, make_torch_env

    env = make_torch_env(EnvConfig(n_max=max(16, n), n_values=[n], batch_size=batch_size, seed=seed))
    obs = env.reset(n=n, seed=seed)
    steps = 0
    while not env.done.all().item() and steps < 2 * n:
        mask = env.action_mask()
        actions = mask.float().argmax(dim=1).long()
        result = env.step(actions)
        steps += 1
    console.print(f"steps={steps} done={env.done.tolist()} dead_end={env.dead_end.tolist()}")
    console.print(f"points={result.points_placed.tolist()} reward={result.reward.tolist()}")


@app.command()
def sample(
    n: int = typer.Option(..., "--n"),
    num_samples: int = typer.Option(10, "--num-samples"),
    checkpoint: Optional[Path] = typer.Option(None, "--checkpoint"),
    seed: int = typer.Option(0, "--seed"),
    mask_mode: str = typer.Option("permutation_collinearity", "--mask-mode"),
    out: Path = typer.Option(Path("outputs/samples.jsonl"), "--out"),
):
    import torch

    seed_all(seed)
    device = get_device()
    checkpoint_obj = None
    if checkpoint is not None:
        checkpoint_obj = torch.load(checkpoint, map_location=device)
    if isinstance(checkpoint_obj, dict) and 'model_config' in checkpoint_obj:
        config = NoThreeLMConfig(**checkpoint_obj['model_config'])
        tokenizer = N3LTokenizer(n_max=config.n_max)
        model = NoThreeLM(config).to(device)
        model.load_state_dict(checkpoint_obj['state_dict'])
    else:
        tokenizer = N3LTokenizer(n_max=max(128, n))
        config = NoThreeLMConfig(vocab_size=tokenizer.vocab_size, n_max=tokenizer.n_max)
        model = NoThreeLM(config).to(device)
        if checkpoint_obj is not None:
            model.load_state_dict(checkpoint_obj)
    model.eval()
    candidates = generate_candidates(
        model=model,
        tokenizer=tokenizer,
        n=n,
        num_samples=num_samples,
        device=device,
        mask_mode=mask_mode,
        seed=seed,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for candidate in candidates:
            f.write(json.dumps(candidate) + "\n")
    valid = sum(1 for c in candidates if c.get("valid"))
    console.print(f"Wrote {len(candidates)} candidates to {out}; valid={valid}")


@app.command()
def train(config: Path = typer.Option(Path("configs/tiny.yaml"), "--config")):
    from training.train import train_from_config

    train_from_config(config)


@app.command()
def eval(candidates: Path = typer.Option(..., "--candidates")):
    total = 0
    valid = 0
    with candidates.open() as f:
        for line in f:
            total += 1
            row = json.loads(line)
            valid += int(bool(row.get("valid")))
    console.print(f"total={total} valid={valid} valid_rate={valid / max(total, 1):.4f}")


@app.command('n10-test')
def n10_test(
    corpus: Path = typer.Option(Path('data/achim/n10_12_solutions.jsonl'), '--corpus'),
    out_dir: Path = typer.Option(Path('outputs/n10_generalization'), '--out-dir'),
    seed: int = typer.Option(0, '--seed'),
    steps: int = typer.Option(300, '--steps'),
    samples_per_n: int = typer.Option(50, '--samples-per-n'),
    device: str = typer.Option('cpu', '--device'),
    max_train_sequences: Optional[int] = typer.Option(None, '--max-train-sequences'),
    repeat_factor: int = typer.Option(1, '--repeat-factor'),
):
    from experiments.n10_generalization import run_n10_generalization_experiment

    result = run_n10_generalization_experiment(
        corpus=corpus,
        out_dir=out_dir,
        seed=seed,
        steps=steps,
        samples_per_n=samples_per_n,
        device=device,
        max_train_sequences=max_train_sequences,
        repeat_factor=repeat_factor,
    )
    console.print_json(json.dumps(result['eval']))


@app.command('generalize-test')
def generalize_test(
    corpus: Path = typer.Option(Path('data/achim/n10_12_solutions.jsonl'), '--corpus'),
    out_dir: Path = typer.Option(Path('outputs/generalization_pipeline'), '--out-dir'),
    seed: int = typer.Option(0, '--seed'),
    known_train_ns: str = typer.Option('10,12', '--known-train-ns', help='Comma-separated known-solution sizes allowed in training'),
    heldout_ns: str = typer.Option('11', '--heldout-ns', help='Comma-separated sizes excluded from training and used for validation/test'),
    test_ns: str = typer.Option('11', '--test-ns', help='Comma-separated final test sizes'),
    patternboost_train_ns: str = typer.Option('2,3,4,5,6,7,8,9,10', '--patternboost-train-ns'),
    patternboost_samples_per_n: int = typer.Option(20, '--patternboost-samples-per-n'),
    patternboost_policy: str = typer.Option('balanced_damage_lookahead', '--patternboost-policy'),
    patternboost_lookahead_top_m: int = typer.Option(16, '--patternboost-lookahead-top-m'),
    patternboost_rollout_count: int = typer.Option(2, '--patternboost-rollout-count'),
    patternboost_full_compatible: bool = typer.Option(True, '--patternboost-full-compatible/--patternboost-partial-only'),
    patternboost_prefixes: bool = typer.Option(False, '--patternboost-prefixes/--no-patternboost-prefixes'),
    patternboost_min_k: int = typer.Option(4, '--patternboost-min-k'),
    patternboost_prefix_stride: int = typer.Option(2, '--patternboost-prefix-stride'),
    patternboost_prefix_steps: int = typer.Option(0, '--patternboost-prefix-steps'),
    pretrain_steps: int = typer.Option(200, '--pretrain-steps'),
    finetune_steps: int = typer.Option(500, '--finetune-steps'),
    batch_size: int = typer.Option(32, '--batch-size'),
    learning_rate: float = typer.Option(3e-4, '--learning-rate'),
    device: str = typer.Option('auto', '--device'),
    layers: int = typer.Option(3, '--layers'),
    d_model: int = typer.Option(192, '--d-model'),
    heads: int = typer.Option(6, '--heads'),
    ffn_hidden: int = typer.Option(512, '--ffn-hidden'),
    n_max: int = typer.Option(16, '--n-max'),
    eval_samples: int = typer.Option(50, '--eval-samples'),
    temperature: float = typer.Option(0.7, '--temperature'),
    top_k: Optional[int] = typer.Option(16, '--top-k'),
    top_p: Optional[float] = typer.Option(0.95, '--top-p'),
    beam_width: int = typer.Option(1, '--beam-width'),
    beam_branching: Optional[int] = typer.Option(None, '--beam-branching'),
    augment_train: bool = typer.Option(True, '--augment-train/--no-augment-train'),
    rl_steps: int = typer.Option(0, '--rl-steps'),
    rl_batch_size: int = typer.Option(8, '--rl-batch-size'),
    rl_learning_rate: float = typer.Option(1e-5, '--rl-learning-rate'),
    rl_temperature: float = typer.Option(1.0, '--rl-temperature'),
    rl_entropy_coef: float = typer.Option(0.01, '--rl-entropy-coef'),
    rl_kl_coef: float = typer.Option(0.02, '--rl-kl-coef'),
    rl_top_k: Optional[int] = typer.Option(16, '--rl-top-k'),
    rl_top_p: Optional[float] = typer.Option(0.95, '--rl-top-p'),
    rl_dead_end_penalty: float = typer.Option(-0.2, '--rl-dead-end-penalty'),
    rl_reward_valid: float = typer.Option(2.0, '--rl-reward-valid'),
    rl_reward_prefix_scale: float = typer.Option(1.0, '--rl-reward-prefix-scale'),
    rl_train_ns: str = typer.Option('', '--rl-train-ns', help='Comma-separated n values used for verifier-reward RL rollouts'),
):
    from experiments.generalization_pipeline import run_generalization_pipeline

    result = run_generalization_pipeline(
        corpus=corpus,
        out_dir=out_dir,
        seed=seed,
        known_train_ns=_parse_int_list(known_train_ns),
        heldout_ns=_parse_int_list(heldout_ns),
        test_ns=_parse_int_list(test_ns),
        patternboost_train_ns=_parse_int_list(patternboost_train_ns),
        patternboost_samples_per_n=patternboost_samples_per_n,
        patternboost_policy=patternboost_policy,
        patternboost_lookahead_top_m=patternboost_lookahead_top_m,
        patternboost_rollout_count=patternboost_rollout_count,
        patternboost_full_compatible=patternboost_full_compatible,
        patternboost_prefixes=patternboost_prefixes,
        patternboost_min_k=patternboost_min_k,
        patternboost_prefix_stride=patternboost_prefix_stride,
        patternboost_prefix_steps=patternboost_prefix_steps,
        pretrain_steps=pretrain_steps,
        finetune_steps=finetune_steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device_name=device,
        layers=layers,
        d_model=d_model,
        heads=heads,
        ffn_hidden=ffn_hidden,
        n_max=n_max,
        eval_samples=eval_samples,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        beam_width=beam_width,
        beam_branching=beam_branching,
        augment_train=augment_train,
        rl_steps=rl_steps,
        rl_batch_size=rl_batch_size,
        rl_learning_rate=rl_learning_rate,
        rl_temperature=rl_temperature,
        rl_entropy_coef=rl_entropy_coef,
        rl_kl_coef=rl_kl_coef,
        rl_top_k=rl_top_k,
        rl_top_p=rl_top_p,
        rl_dead_end_penalty=rl_dead_end_penalty,
        rl_reward_valid=rl_reward_valid,
        rl_reward_prefix_scale=rl_reward_prefix_scale,
        rl_train_ns=_parse_int_list(rl_train_ns),
    )
    console.print_json(json.dumps({
        'data': result['data'],
        'training': {
            'val_loss': result['training']['val_loss'],
            'test_loss': result['training']['test_loss'],
            'elapsed_seconds': result['training']['elapsed_seconds'],
            'rl': result['training']['rl'],
        },
        'generation': result['generation'],
        'signature_membership': result['signature_membership'],
    }))


@app.command('scrape-achim')
def scrape_achim(
    out: Path = typer.Option(Path('data/achim/solutions.jsonl'), '--out', help='Output JSONL corpus'),
    raw_dir: Optional[Path] = typer.Option(None, '--raw-dir', help='Optional directory to cache raw downloaded files'),
    min_n: Optional[int] = typer.Option(None, '--min-n'),
    max_n: Optional[int] = typer.Option(None, '--max-n'),
    symmetry: list[str] = typer.Option([], '--symmetry', help='Filter to one or more symmetry names, e.g. iden'),
    limit_files: Optional[int] = typer.Option(None, '--limit-files', help='Debug: scrape only first N files'),
    delay: float = typer.Option(0.0, '--delay', help='Delay between file requests in seconds'),
):
    from data.scrape_achim import scrape_achim_solutions

    stats = scrape_achim_solutions(
        out,
        raw_dir=raw_dir,
        min_n=min_n,
        max_n=max_n,
        symmetries=set(symmetry) if symmetry else None,
        limit_files=limit_files,
        delay_seconds=delay,
    )
    console.print(f"Scraped {stats['total']} configurations from {stats['files']} files to {out}")
    console.print(f"valid={stats['valid']} invalid={stats['invalid']}")


@app.command()
def selftrain():
    console.print("Self-training orchestration will build on sample -> verify -> train once datasets exist.")


if __name__ == "__main__":
    app()
