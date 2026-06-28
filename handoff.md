# No3LM Handoff

Last updated: 2026-06-28

This document summarizes the current No3LM implementation, experiment state, and next actions.

## Goal

Build a full No3LM pipeline for no-three-in-line grids:

1. PatternBoost geometric warm-up.
2. Supervised training on known perfect solutions.
3. Optional RL/self-improvement refinement.
4. Evaluation with real train/validation/test splits, especially generalization to `n=11`.

Important distinction: the model is still a transformer. Beam search is only the decoding/search wrapper around the transformer. The transformer scores next tokens; beam search keeps many possible partial grids alive instead of committing to one greedy path.

## Initial Vision

The original vision was not just to reproduce the paper's PatternBoost or PPO runs. The idea was to build a new No3LM-style model that can learn the structure of no-three-in-line solutions and generalize across grid sizes.

The target pipeline was:

```text
PatternBoost geometric curriculum -> known perfect-solution training -> self-training/RL refinement -> generalization beyond n=10
```

The motivating observations were:

- The paper's PatternBoost plateaued and did not appear to learn from mistakes.
- PPO could reproduce `n=10` under the fixed-timeout experiments but did not solve larger sizes without violations.
- ILP remained strongest in the fixed-timeout benchmark, so an ML method needs a clearer reason to exist than "it runs PPO."
- A learned model might become useful if it can learn reusable geometric structure from:
  - PatternBoost-generated partial/prefix trajectories,
  - known exact solutions,
  - verifier feedback,
  - and then improve by self-training/RL.

Specific architectural idea:

- Create a "NoThreeLM" or "LineFormer" style transformer, inspired by problem-specific architectures rather than generic GPT-2.
- Let the model accept an integer/grid size `n`.
- Let it output a no-three-in-line grid or sequence.
- Avoid PatternBoost's limitation that one model effectively targets one size.
- Use exact verification during decoding and evaluation.

The current implementation is a first concrete version of that vision:

```text
NoThreeLM transformer + verifier masks + PatternBoost prefix/full pretraining + Achim known-solution CE + optional KL-anchored RL
```

## References And Nearby Repos

### Online References

- Achim Flammenkamp no-three-in-line page:
  - `https://wwwhomes.uni-bielefeld.de/achim/no3in/readme.html`
  - Used as the entry point for known solution data.
- Achim downloadable configuration directory:
  - `https://wwwhomes.uni-bielefeld.de/~achim/no3in/download/configurations/`
  - Used by `data/scrape_achim.py`.
- No-three-in-line problem context:
  - The paper under review compares ILP, PatternBoost, and PPO.
  - The reviewer pushed for fixed-timeout runtime comparison.
- PINNsFormer / SciML discussion:
  - Mentioned only as architectural inspiration: build a task-specific model rather than applying a generic LM unchanged.
  - We did not import SciML code into No3LM.
- Web search / LLM tool analogy:
  - Discussed conceptually. Beam search is not a transformer architecture; it is an inference/search method.
  - Web search is also not inside an LLM; it is an external tool/RAG layer.
- Gurobi:
  - Discussed during the fixed-timeout ILP work because local Gurobi licensing initially failed at `n=15`.
  - Used by the ILP runs in the paper/STRIDE experiments, not by No3LM.
- Apocrita / QMUL HPC:
  - SSH host discussed: `login.hpc.qmul.ac.uk`.
  - Discussed for accessing academic/HPC resources and Gurobi licensing.
- OpenSSH post-quantum warning reference:
  - `https://openssh.com/pq.html`
  - Came from an SSH warning while connecting to Apocrita.
- Setuptools/pkg_resources warning reference:
  - `https://setuptools.pypa.io/en/latest/pkg_resources.html`
  - Came from the old PPO/Pygame environment warning.
- Roth/Heilbronn citation issue:
  - Paper review note: reference originally attributed Erdos/Roth, but DOI page listed Roth only.
  - Relevant to manuscript cleanup, not directly to No3LM implementation.

### Nearby Local Repos And Paths

- Paper/experiment repo:
  - `/Users/pranavr/Developer/Work/Research/Three-Methods-One-Problem-Classical-and-AI-Approaches-to-No-Three-in-Line`
  - Contains the fixed-timeout scripts/results for ILP, PatternBoost, and PPO.
- STRIDE work area:
  - `/Users/pranavr/Developer/Work/STRIDE`
  - Contains the fixed-timeout run outputs used during the reviewer response work.
- Fixed-timeout result directories in STRIDE:
  - `/Users/pranavr/Developer/Work/STRIDE/fixed_timeout_runs/ilp/`
  - `/Users/pranavr/Developer/Work/STRIDE/fixed_timeout_runs/patternboost/`
  - `/Users/pranavr/Developer/Work/STRIDE/fixed_timeout_runs/ppo/`
- RL/PPO repo area:
  - `/Users/pranavr/Developer/Work/STRIDE/RL`
  - Original PPO training code and logs used in the fixed-timeout experiments.
- AI4Math/SciML repo:
  - Discussed as a nearby research repo when considering whether a SciML-style method could inform No3LM.
  - No direct dependency was added to No3LM.
- Current No3LM repo:
  - `/Users/pranavr/Developer/Work/Research/No3LM`

### Important External/Generated Data Artifacts

- Achim corpus:
  - `data/achim/n10_12_solutions.jsonl`
  - Scraped/decoded known solutions for `n=10..12`.
- Raw cached Achim files:
  - `data/achim/raw_n10_12/`
- Main experiment logs:
  - `autoresearch.md`
  - `autoresearch.jsonl`
- Main outputs:
  - `outputs/generalization_run_003_n11_train_split`
  - `outputs/generalization_run_003_n11_beam1024_top100`
  - `outputs/generalization_run_005_full_pipeline_light_rl`
  - `outputs/generalization_pipeline_v2_smoke`
  - `outputs/generalization_run_006_prefix_no_rl_baseline` if/when it finishes.

## Timeline Of Related Work

1. Reviewer response context:
   - Reviewer asked for fair fixed-timeout comparisons across ILP, PatternBoost, and PPO.
   - We created/used fixed-timeout runners in the paper repo and STRIDE output directories.
   - Finding: ILP is strongest up to tested sizes; PatternBoost and PPO are weaker under current settings.

2. PPO debugging:
   - Recreated `n=10` success using MaskablePPO-style setup.
   - Fixed/controlled seed issues.
   - Found PPO solved only `n=10` cleanly in the fixed-timeout table; larger `n` reached `2n` points but with violations.

3. PatternBoost fixed-timeout runs:
   - Solved smaller sizes.
   - Timed out or plateaued on larger sizes.
   - This motivated the idea that PatternBoost outputs should be used as curriculum data rather than as the final learned solver.

4. No3LM architecture discussion:
   - User proposed PatternBoost first, then known solutions, then RL.
   - User proposed a custom architecture like "NoThreeLM" or "LineFormer."
   - We rejected staying with generic GPT-2 as the core plan.
   - We kept transformer architecture but made tokenization, masking, and training problem-specific.

5. Achim corpus:
   - User pointed to Achim's website.
   - We built a scraper/decoder and created `data/achim/n10_12_solutions.jsonl`.
   - This became the perfect-solution SFT corpus.

6. n=10 proof:
   - Small model learned one n=10 solution.
   - It generalized poorly to other `n`.
   - This established that memorization is easy and real generalization is the hard part.

7. n=11 experiments:
   - Run 003 established weak held-out n=11 success with beam1024.
   - Run 004 showed lower CE loss can hurt generation.
- Run 005 added light RL and got a small beam-level held-out signature improvement.
- V2 work added PatternBoost prefixes and safer KL-anchored RL.
- Run 006 tested PatternBoost prefix pretraining without RL and showed lower loss but worse held-out n=11 signature discovery.

## Repository Layout

Main repo:

```text
/Users/pranavr/Developer/Work/Research/No3LM
```

Important files:

- `main.py`: Typer CLI entry point.
- `experiments/generalization_pipeline.py`: main train/evaluate pipeline.
- `experiments/n10_generalization.py`: earlier n=10 experiment harness.
- `tokenizer/n3l_tokenizer.py`: No3LM tokenizer.
- `models/no_three_lm.py`: decoder-only transformer.
- `decode/masks.py`: verifier-backed decoding masks.
- `decode/sampler.py`: sampling and beam decoding.
- `rl/reinforce_finetune.py`: masked REINFORCE refinement stage.
- `patternboost/`: native PatternBoost-style generator and heuristics.
- `data/scrape_achim.py`: scraper/decoder for Achim no-three-in-line configurations.
- `training/known_solutions.py`: loader for Achim perfect solutions.
- `verify/`: exact verifier and incremental line state.
- `autoresearch.md` and `autoresearch.jsonl`: experiment log.

## Data

Current known-solution corpus:

```text
data/achim/n10_12_solutions.jsonl
```

It was scraped from Achim Flammenkamp's no-three-in-line configuration files. The current local corpus contains valid known solutions for:

- `n=10`: 156
- `n=11`: 158
- `n=12`: 566

The loader converts point sets into two-permutation sequences `(A, B)` where each row has two columns. This representation is useful for a compact sequence model, but it is also a memorization risk because a point set can have arbitrary A/B decompositions.

## Model Architecture

The model is a small decoder-only transformer:

- Token embedding.
- Slot/position embedding.
- Optional token type embedding.
- Numeric `n` conditioning through an MLP.
- Causal self-attention with RoPE.
- RMSNorm and SwiGLU blocks.
- Tied LM head by default.

Current config defaults in the main experiment are roughly:

```text
layers=3
d_model=192
heads=6
ffn_hidden=512
n_max=16
dropout=0.05
```

The model predicts next tokens with cross-entropy during supervised stages.

## Tokenization

Important token types:

- Special tokens: `<BOS>`, `<EOS>`, `<A>`, `<B>`, `<P>`, etc.
- Mode tokens: `<MODE=FULL>`, `<MODE=PARTIAL>`.
- Size tokens: specific `<N_10>` style tokens and generic `<N>`.
- Target token: `<TARGET=2N>`.
- Column tokens: `C000`, `C001`, ...
- Row tokens for partial point sequences: `R000`, `R001`, ...

Recent change:

- Added generic `<N>` support so training can share size information across `n`.
- Full solution encoding can use `generic_n=True`.
- Partial PatternBoost prefix encoding can also use `generic_n=True`.

## Decoding

There are two main decoding modes:

1. Stochastic/greedy sampling:
   - The model samples one next column/token at a time.
   - Strict decoding mask prevents duplicate columns, row collisions, and collinear triples.

2. Beam search:
   - The model still scores tokens.
   - The decoder keeps up to `beam_width` partial grids alive.
   - Example: `beam_width=1024` means at most 1024 verifier-valid prefixes are retained at each generation step.
   - Beam search is slower but finds valid completions that greedy/stochastic decoding misses.

Important caveat: if a valid solution appears only at beam rank 11 or deeper, the model has weak ranking even though the search can find a solution.

## Pipeline Stages

The current `generalize-test` pipeline can run these stages:

1. PatternBoost prefix pretraining:
   - Optional.
   - Uses `PartialPointSequence` from PatternBoost records.
   - Trains on `<MODE=PARTIAL>` sequences with CE.
   - Intended as geometric warm-up.

2. PatternBoost full-solution pretraining:
   - Uses only PatternBoost records that complete a valid `2n` board.
   - This is not the same as known perfect-solution training.

3. Known perfect-solution SFT:
   - Uses Achim corpus solutions.
   - This is the main supervised cross-entropy stage.
   - Uses train/val/test splits.

4. RL refinement:
   - Optional.
   - Current implementation is masked REINFORCE in `rl/reinforce_finetune.py`.
   - Uses verifier-backed legal masks.
   - Rewards valid terminal boards and partial prefix length.
   - Now includes KL anchoring to the pre-RL SFT model, top-k/top-p rollout filtering, normalized advantages, finite-mask KL, and rollback guards for non-finite updates.

## Decisions Taken

### Architecture Decisions

1. Use a custom transformer, not GPT-2.
   - Reason: the task has strong structure: grid size, row/column choices, exact legality masks, and collinearity constraints.
   - Decision: implement a small decoder-only transformer in `models/no_three_lm.py`.
   - Consequence: easier to inject `n` conditioning and custom decoding masks.

2. Use a sequence model over columns.
   - Current representation emits two permutations `A` and `B`.
   - Each row gets two points: `(row, A[row])` and `(row, B[row])`.
   - Reason: compact `2n` output instead of an `n x n` bitmap.
   - Risk: A/B decomposition is arbitrary and can encourage memorization.
   - Future alternative: row-pair representation where each row emits a sorted pair `(c1, c2)`.

3. Add generic `<N>` token plus numeric `n` conditioning.
   - Initial size-specific tokens like `<N_10>` risk poor transfer to unseen sizes.
   - Decision: add generic `<N>` and feed `n_values` into the model.
   - Implemented in `tokenizer/n3l_tokenizer.py`, `models/no_three_lm.py`, and `decode/sampler.py`.

4. Use verifier-backed decoding masks.
   - Reason: exact geometry is known; there is no reason to let the model place illegal points during constrained evaluation.
   - Implemented through `DecodeState`, `IncrementalLineState`, and `allowed_token_mask`.
   - This prevents collinear triples in partial prefixes and prevents duplicate/invalid column choices.

5. Keep beam search as evaluation/search, not as the model.
   - Beam search finds legal completions by keeping multiple prefixes.
   - The model remains the transformer.
   - Decision: use beam search diagnostically, and report rank/signature membership to avoid overstating results.

### Data Decisions

1. Scrape Achim known solutions.
   - Source: `https://wwwhomes.uni-bielefeld.de/achim/no3in/readme.html`
   - Config directory: `https://wwwhomes.uni-bielefeld.de/~achim/no3in/download/configurations/`
   - Implemented in `data/scrape_achim.py`.

2. Start with `n=10..12`.
   - Reason: enough to test `n=11` interpolation and held-out solution generalization.
   - Limitation: not enough for broad size generalization.
   - Future: extend scraping to larger known ranges where available.

3. Use canonical signatures for split leakage control.
   - Reason: grid symmetries can make the same solution appear in transformed form.
   - Implemented with `canonical_signature`.
   - Used for deduping and train/val/test membership checks.

4. Do not trust lower CE loss alone.
   - Run 004 lowered val/test loss with D4/A-B augmentation but worsened generation.
   - Decision: evaluate actual generation and signature membership, not just loss.

### Training Decisions

1. Use cross-entropy for supervised stages.
   - PatternBoost prefix pretraining, PatternBoost full-solution pretraining, and known-solution SFT all use CE.
   - CE is appropriate for next-token imitation of known valid sequences.
   - Limitation: CE does not directly teach "this prefix remains completable."

2. Separate PatternBoost full solutions from known perfect solutions.
   - PatternBoost full-solution pretraining uses generated full boards from PatternBoost.
   - Known perfect-solution SFT uses Achim corpus solutions.
   - The Achim stage is the main perfect-solution training stage.

3. Add PatternBoost prefix pretraining.
   - Subagent finding: previous PatternBoost use was too weak because only rare full PatternBoost completions were used.
   - Decision: add `PartialPointSequence` prefix pretraining as a geometric warm-up stage.
   - Implemented in `experiments/generalization_pipeline.py`.

4. Keep broad augmentation off for now.
   - D4 plus A/B swap augmentation lowered CE loss but hurt beam generation.
   - Decision: default next serious runs should use `--no-augment-train`.

5. Use MPS where available.
   - Reason: local Mac acceleration.
   - Most measured No3LM runs used `--device mps`.

### RL Decisions

1. Start with lightweight masked REINFORCE rather than full PPO.
   - PPO exists in the earlier STRIDE/RL experiments, but No3LM needed an integrated final-stage refinement first.
   - Decision: implement a simple masked REINFORCE stage in `rl/reinforce_finetune.py`.

2. Add KL anchoring before serious RL.
   - Initial RL was unanchored and could damage SFT.
   - Decision: clone the pre-RL model as a frozen reference and add a masked KL term.

3. Add batch-normalized advantages.
   - Reason: small batches plus EMA baseline were noisy.
   - Implemented in `reinforce_finetune.py`.

4. Add conservative rollout filtering.
   - Reason: full legal categorical sampling explored too many low-probability moves.
   - Implemented top-k/top-p rollout filtering.

5. Add finite-mask KL and rollback guards.
   - MPS plus `-inf` masks caused NaN/non-finite update risk.
   - Decision: use finite `-1e9` masking for KL and restore parameters if an RL update corrupts the model.

### Evaluation Decisions

1. Track train/val/test/novel signature membership.
   - A valid generated board is not enough if it is just a training solution.
   - Implemented `signature_membership` in the generalization pipeline.

2. Track beam candidate counts and ranks.
   - Important because run 003 found held-out n=11 only at beam rank 11.

3. Keep strict size-holdout separate from held-out-solution generalization.
   - Strict holdout: train on `n=10,12`, hold out `n=11`.
   - Held-out-solution: train on some `n=11`, test on unseen `n=11` signatures.
   - Current best result is held-out-solution generalization, not strict unseen-size generalization.

4. Use n=10/n=12 regression checks.
   - A setting that improves n=11 but breaks n=10/n=12 is suspect.

## Main CLI

General experiment command:

```bash
uv run --with torch --with numpy --with typer --with rich --with pyyaml \
  python main.py generalize-test [options]
```

Useful options:

```text
--known-train-ns 10,11,12
--heldout-ns ''
--test-ns 11
--patternboost-train-ns 8,9,10,11,12
--patternboost-samples-per-n 40
--patternboost-prefixes
--patternboost-prefix-steps 150
--patternboost-min-k 4
--patternboost-prefix-stride 2
--pretrain-steps 150
--finetune-steps 800
--rl-steps 0
--eval-samples 100
--beam-width 1024
--beam-branching 1024
--no-augment-train
```

## Best Results So Far

### n=10 Memorization Test

Output:

```text
outputs/n10_single_solution_mps
```

Result:

- Trained on one n=10 known solution.
- Reproduced n=10 successfully.
- Did not generalize smoothly to other sizes.

Interpretation: proves the model can learn the sequence format, but this was memorization.

### Run 003: Best Pre-RL Evidence

Output:

```text
outputs/generalization_run_003_n11_train_split
outputs/generalization_run_003_n11_beam1024_top100
```

Setup:

- PatternBoost pretraining.
- Known perfect-solution SFT on `n=10,11,12`.
- `n=11` train/validation/test split.
- No RL.

Key metrics:

```text
val_loss  = 1.3527
test_loss = 1.3725
beam128 n=11 = 21/22, aborted
beam1024 n=11 = 14 valid candidates
beam1024 signature membership:
  train = 13
  test  = 1
  novel = 0
first held-out test signature rank = 11
stochastic n=11 valid rate = 4/200 = 2%, all train signatures
```

Interpretation:

- This is the first evidence of held-out n=11 solution generalization.
- It is weak because the held-out solution appears only in a wide beam tail.
- The top candidates remain memorization-heavy.

### Run 004: Augmentation Rejected

Output:

```text
outputs/generalization_run_004_n11_augmented
```

Setup:

- D4 symmetry + A/B swap augmentation.

Result:

```text
val_loss  = 1.1812
test_loss = 1.2004
beam256 n=11 = 21/22, aborted
beam256 n=12 = 23/24, aborted
```

Interpretation:

- Lower teacher-forced loss did not translate to better generation.
- Broad full-solution augmentation should stay off for now.

### Run 005: First Full Pipeline With Light RL

Output:

```text
outputs/generalization_run_005_full_pipeline_light_rl
```

Setup:

- PatternBoost pretraining.
- Known perfect-solution SFT.
- Conservative REINFORCE on `n=11`.
- Beam1024 evaluation.

Key metrics:

```text
val_loss  = 1.3585
test_loss = 1.3561
RL rollout valid_rate = 0.0
RL rollout abort_rate = 1.0
beam1024 n=11 valid candidates = 10
beam1024 n=11 train signatures = 8
beam1024 n=11 test signatures = 2
```

Interpretation:

- Slight held-out beam improvement over run 003.
- RL did not produce valid on-policy rollouts.
- Keep RL plumbing, but do not claim RL is solved.

### V2 Smoke: Prefix + KL-RL Plumbing

Output:

```text
outputs/generalization_pipeline_v2_smoke
```

Setup:

- PatternBoost prefix pretraining.
- Known perfect-solution CE.
- KL-anchored REINFORCE.

Result:

```text
finite val/test loss
RL updates applied = 2
RL skipped updates = 0
```

Interpretation:

- The new v2 plumbing is numerically safe after finite-mask KL and rollback guards.
- This was only a smoke test, not a quality result.

### Run 006: Prefix Pretraining Baseline Rejected

Output:

```text
outputs/generalization_run_006_prefix_no_rl_baseline
```

Command:

```bash
uv run --with torch --with numpy --with typer --with rich --with pyyaml \
  python main.py generalize-test \
  --out-dir outputs/generalization_run_006_prefix_no_rl_baseline \
  --device mps \
  --seed 1 \
  --known-train-ns 10,11,12 \
  --heldout-ns '' \
  --test-ns 11 \
  --patternboost-train-ns 8,9,10,11,12 \
  --patternboost-samples-per-n 40 \
  --patternboost-prefixes \
  --patternboost-prefix-steps 150 \
  --patternboost-min-k 4 \
  --patternboost-prefix-stride 2 \
  --pretrain-steps 150 \
  --finetune-steps 800 \
  --rl-steps 0 \
  --eval-samples 100 \
  --batch-size 32 \
  --learning-rate 3e-4 \
  --layers 3 \
  --d-model 192 \
  --heads 6 \
  --ffn-hidden 512 \
  --temperature 0.1 \
  --top-k 1 \
  --top-p 1.0 \
  --beam-width 1024 \
  --beam-branching 1024 \
  --no-augment-train
```

Purpose:

- Isolate whether PatternBoost prefix pretraining helps before adding RL back.
- Compare against run 003 and run 005.

Result:

```text
val_loss  = 1.2782
test_loss = 1.2121
PatternBoost records = 200
PatternBoost prefix sequences = 1583
PatternBoost full valid sequences = 7
beam1024 n=10 valid candidates = 12
beam1024 n=11 valid candidates = 3
beam1024 n=12 valid candidates = 9
n=11 signature membership:
  train = 3
  val   = 0
  test  = 0
  novel = 0
```

Decision:

- Rejected as a generalization improvement.
- It lowered teacher-forced validation/test loss but worsened held-out n=11 signature discovery compared with run 003.
- This reinforces the decision that loss alone is not the right metric.

## Subagent Findings

Three subagents inspected the pipeline. I still own integration and final decisions.

### PatternBoost/Data

Finding:

- Current PatternBoost pretraining was mostly using rare full PatternBoost completions.
- It was not really using PatternBoost as geometric prefix training.

Recommendations:

- Add PatternBoost partial-prefix pretraining.
- Keep broad D4/A-B augmentation off.
- Move PatternBoost sizes closer to target n=11, e.g. `8,9,10,11,12`.
- Expose PatternBoost heuristic knobs.

Implemented:

- PatternBoost prefix stage.
- CLI flags for prefix data and PatternBoost heuristic settings.

### SFT/Model/Decoding

Finding:

- Basic legality is solved by masks.
- Ranking/completability is weak.
- The held-out n=11 solution exists in beam tail, not top-ranked.
- Teacher-forced CE loss is not enough to predict search success.

Recommendations not yet implemented:

- Add search-aware SFT loss.
- Add value/reranker head for prefix completability.
- Add train-signature-filtered evaluation ranks.
- Consider row-pair representation instead of arbitrary A/B matching.

### RL/Environment

Finding:

- Initial REINFORCE was unanchored and risky.
- It rewarded long dead ends too much.
- It sampled too broadly for late-stage refinement.

Implemented:

- KL reference model.
- Batch-normalized advantages.
- Top-k/top-p rollout filtering.
- Dead-end penalty.
- Finite-mask KL.
- Rollback guard for non-finite updates.

Still weak:

- RL rollouts have not yet found valid n=11 on-policy solutions.

## Known Risks

1. Beam search can hide weak ranking.
   - A solution at beam rank 11 is useful evidence but not strong standalone generation.

2. Current A/B representation encourages memorization.
   - The decomposition is arbitrary.
   - A row-pair representation may be more natural.

3. CE loss can improve while generation worsens.
   - Run 004 is the example.

4. RL is not yet mature.
   - It is wired in and numerically guarded, but it has not produced valid on-policy samples yet.

5. Strict unseen-size generalization is not solved.
   - Training on n=10 and n=12 while holding out n=11 reached only about 20/22 under beam128.
   - The best n=11 result includes n=11 training examples with held-out n=11 test examples.

## What To Do Next

1. Wait for run 006 to finish.
2. Compare run 006 to run 003:
   - n=11 valid candidates.
   - n=11 train/val/test/novel signature membership.
   - n=10/n=12 regressions.
3. If run 006 improves held-out test signatures, run the same setup with conservative RL:

```bash
uv run --with torch --with numpy --with typer --with rich --with pyyaml \
  python main.py generalize-test \
  --out-dir outputs/generalization_run_007_prefix_kl_rl \
  --device mps \
  --seed 1 \
  --known-train-ns 10,11,12 \
  --heldout-ns '' \
  --test-ns 11 \
  --patternboost-train-ns 8,9,10,11,12 \
  --patternboost-samples-per-n 40 \
  --patternboost-prefixes \
  --patternboost-prefix-steps 150 \
  --patternboost-min-k 4 \
  --patternboost-prefix-stride 2 \
  --pretrain-steps 150 \
  --finetune-steps 800 \
  --rl-steps 100 \
  --rl-batch-size 16 \
  --rl-train-ns 11 \
  --rl-learning-rate 5e-7 \
  --rl-temperature 0.7 \
  --rl-entropy-coef 0.001 \
  --rl-kl-coef 0.02 \
  --rl-dead-end-penalty -0.2 \
  --eval-samples 100 \
  --batch-size 32 \
  --learning-rate 3e-4 \
  --layers 3 \
  --d-model 192 \
  --heads 6 \
  --ffn-hidden 512 \
  --temperature 0.1 \
  --top-k 1 \
  --top-p 1.0 \
  --beam-width 1024 \
  --beam-branching 1024 \
  --no-augment-train
```

4. If run 006 does not improve, prioritize model/ranking changes before more RL:
   - prefix completability value head,
   - train-signature-filtered reranker,
   - multi-positive prefix loss,
   - row-pair representation.

## Test Command

Use this after code changes:

```bash
uv run --with pytest --with torch --with numpy --with typer --with rich --with pyyaml --with gymnasium pytest -q
```

Latest known result:

```text
21 passed
```

## Current Bottom Line

No3LM now has a real end-to-end experimental pipeline:

```text
PatternBoost prefix/full warm-up -> known perfect-solution CE -> optional KL-anchored RL -> masked/beam decoding -> split-aware signature evaluation
```

Best scientific claim supported right now:

- The transformer can produce valid n=11 held-out test solutions, but currently only with wide beam search.
- The model is still memorization-heavy.
- The full pipeline exists, but the RL and ranking pieces need more work before claiming strong generalization.
