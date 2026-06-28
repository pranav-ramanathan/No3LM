# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

NoThreeLM (No3LM): a "phage-paper-style" generative system for the **no-three-in-line problem** — place `2n` points on an `n×n` grid with exactly 2 per row/column and no three collinear. The model directly generates complete candidate boards in a single pass; an exact verifier filters them. This is deliberately **not** a guided-search project (no MCTS, no backtracking, no solver-in-the-loop). The research question: can a transformer assign enough probability mass to valid configurations that sampling + filtering discovers novel valid solutions for unseen `n`?

The full design and research plan live in `no_three_in_line_llm_direct_generation_plan.md`. **Current implementation status, experiment results, and the active next-steps are tracked in `handoff.md` — read it before doing experiment work.** `phase_*.md` are the phased build plan; `autoresearch.md`/`autoresearch.jsonl` are the running experiment log.

## Environment & Commands

Python ≥3.11, managed with `uv`. Dependencies are run-time-injected via `uv run --with ...` rather than a synced venv. Device is typically `mps` on this Mac.

Run tests:
```bash
uv run --with pytest --with torch --with numpy --with typer --with rich --with pyyaml --with gymnasium pytest -q
```
Single test: append e.g. `tests/test_verifier.py::test_name`. `pyproject.toml` sets `pythonpath = ["."]` so modules import as top-level packages (`from verify.verifier import ...`).

Lint: `ruff check` (line-length 100).

CLI (Typer, entry `main.py`). All commands need the torch/numpy/typer/rich/pyyaml `--with` flags:
```bash
uv run --with torch --with numpy --with typer --with rich --with pyyaml python main.py <cmd>
```
Key commands:
- `generalize-test` — **the main experiment pipeline** (PatternBoost warm-up → known-solution SFT → optional RL → beam/stochastic eval). Has many flags; see `autoresearch.sh` for a baseline invocation and `handoff.md` for tuned runs.
- `verify --n N --points '[[r,c],...]' [--full]` — exact verifier (exit 0 valid / 1 invalid).
- `patternboost --n N --samples K` — generate PatternBoost boards to JSONL.
- `sample --n N [--checkpoint ckpt.pt]` — sample candidates from a model.
- `train --config configs/tiny.yaml` — tiny smoke-train on synthetic data.
- `scrape-achim` — download/decode known solutions from Achim Flammenkamp's site.
- `env-smoke`, `n10-test`, `eval` — diagnostics.

## Architecture

Pipeline: **PatternBoost geometric warm-up → known perfect-solution CE (SFT) → optional KL-anchored RL → masked/beam decoding → split-aware signature evaluation.**

Module map (each is a top-level package):
- `data/` — `types.py` defines the core dataclasses (`PermutationSequence`, `PartialPointSequence`, `BoardRecord`); `load_solutions.py`/`scrape_achim.py` build the Achim corpus; `convert_to_permutations.py` does the matching decomposition; `canonicalize.py` produces symmetry-canonical signatures for novelty/leakage checks.
- `tokenizer/n3l_tokenizer.py` — custom domain vocab (NOT BPE). Tokens: specials, `<MODE=FULL/PARTIAL>`, `<TARGET=2N>`, size tokens `<N_2..N_max>` **and** a generic `<N>`, `<K_k>`, `R000…`/`C000…` coordinates. `generic_n=True` shares size info across `n`.
- `models/` — `no_three_lm.py` is a LLaMA-style decoder (RoPE, RMSNorm, SwiGLU, tied head) with numeric-`n` MLP conditioning; `config.py` is `NoThreeLMConfig`. Checkpoints are `{'model_config': ..., 'state_dict': ...}` dicts.
- `verify/` — `verifier.py` (`verify_partial`, `verify_full_solution`), `lines.py` (exact integer collinearity via cross-product, canonical-line dedup), `incremental.py` (`IncrementalLineState` for decode-time masking).
- `decode/` — `masks.py` (`DecodeState`, `allowed_token_mask`: grammar + range + permutation + collinearity), `sampler.py` (temperature/top-k/top-p stochastic + beam search).
- `envs/` — torch-native vectorized env (`torch_env.py`) and a Gym wrapper (`gym_env.py`), built via `factory.py`. `test_env_torch_gym_parity.py` guards parity between them.
- `patternboost/` — native PatternBoost-style generator (`generator.py`, `heuristics.py`, `elite_pool.py`) producing partial/near-valid boards as pretraining corpus.
- `training/` — `train.py` (config-driven synthetic smoke train), `datasets.py`, `known_solutions.py` (Achim loader), `objectives.py`.
- `rl/` — masked REINFORCE (`reinforce_finetune.py`, the active RL stage) plus PPO scaffolding; `reward.py`, `rollout.py`.
- `experiments/` — `generalization_pipeline.py` (orchestrates the `generalize-test` command end-to-end), `n10_generalization.py`.
- `eval/novelty.py` — novelty/diversity scoring against training signatures.

### Representation (central design choice)
Full solutions are encoded as **two permutations** `A`, `B` of `0..n-1` with `A[r]≠B[r]`; row `r` gets points `(r,A[r])` and `(r,B[r])`. This bakes in exactly-2-per-row/column and 2n total for free — the only remaining constraint the model must learn is non-collinearity. PatternBoost partial boards (which may not be 2-regular) use a separate `<MODE=PARTIAL>` point-list format for pretraining only. **Known caveat:** the A/B decomposition is arbitrary, which encourages memorization; a row-pair representation is a noted future alternative.

## Project-specific gotchas

- **Loss is not the success metric.** Lower teacher-forced CE has repeatedly correlated with *worse* generation (handoff run 004). Always evaluate actual generation + signature membership (train/val/test/novel), not just val/test loss.
- **Beam search can mask weak ranking.** A valid held-out solution found only at beam rank 11 (run 003) is weak evidence, not strong generation. Report beam ranks/signature class, don't overstate.
- **Split leakage is symmetry-aware.** All D4 symmetry variants of a solution must stay in the same split; use `canonical_signature` for dedup and membership. Strict size-holdout (train 10,12 / test 11) ≠ held-out-solution generalization (some n=11 in train) — keep them distinct in claims.
- **RL is wired but not mature** — masked REINFORCE with KL anchoring to a frozen pre-RL reference, normalized advantages, top-k/top-p rollout filtering, finite (`-1e9`) mask KL, and rollback guards for non-finite updates. It has not yet produced valid on-policy n=11 rollouts; keep the guards.
- **Broad augmentation is off by default** (`--no-augment-train`); D4+A/B swap lowered loss but hurt generation.
- Not a git repo. Corpus: `data/achim/n10_12_solutions.jsonl` (n=10:156, n=11:158, n=12:566).
