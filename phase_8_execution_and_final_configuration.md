# Phase 8: Execution Artifacts and Final Configuration

## 21. What to Put in the Paper

A clean paper story could be:

```text
We introduce a phage-style generative pipeline for the no-three-in-line problem.
Rather than using guided search, the model directly samples complete candidate configurations.
PatternBoost supplies a large corpus of valid partial and near-valid configurations for domain-specific geometric pretraining.
A two-permutation representation bakes in row and column constraints for complete solutions.
Constrained decoding enforces syntax and permutation validity.
An exact verifier filters generated candidates.
Synthetic pretraining, supervised fine-tuning, and optional verifier self-training improve the probability of valid direct generation.
```

Key experimental claims to test:

```text
1. Two-permutation representation dramatically improves raw candidate quality.
2. PatternBoost pretraining improves geometric validity and valid-prefix quality.
3. Synthetic pretraining improves coordinate coverage and extrapolation to unseen n.
4. Constrained decoding increases verifier retention rate.
5. Self-training/RL improves valid direct-generation rate.
6. The final model generates valid, novel solutions for unseen n under a fixed sample budget.
```

Important honesty point:

```text
Do not claim the model solves the problem by pure reasoning.
Claim that the model learns a useful generative distribution over candidate configurations,
and that exact filtering extracts valid solutions.
```

That is exactly the spirit of the phage analogy.

---

## 22. First Week Action Plan

### Day 1-2: Verifier and data loader

- Implement solution loader.
- Implement exact verifier.
- Validate all known solutions.
- Create point-set canonical signatures.

### Day 3: Representation conversion

- Implement row-pair conversion.
- Implement matching-based two-permutation conversion.
- Test reconstruction.

### Day 4: Tokenizer and masks

- Implement tokenizer.
- Implement grammar/range/permutation masks.
- Test random masked generation.

### Day 5: Small model smoke test

- Implement or adapt small LLaMA-style decoder.
- Train on a tiny subset.
- Generate candidates for small seen n.
- Run verifier and inspect failures.

### Weekend / next sprint

- Run PatternBoost corpus generation for a small n range.
- Label and convert PatternBoost partial boards.
- Add synthetic pretraining.
- Add immediate-collinearity mask.
- Run first ablation:

```text
SFT only vs PatternBoost pretraining+SFT vs synthetic pretraining+SFT
permutation mask vs permutation+collinearity mask
seen n vs unseen n
```

---

## 23. Minimal Pseudocode

### Sequence generation with masks

```python
def generate_candidate(model, tokenizer, n, symmetry, mask_mode, temperature):
    state = DecodeState(n=n, symmetry=symmetry)
    tokens = tokenizer.initial_prompt(n=n, symmetry=symmetry)

    while not state.finished:
        logits = model(tokens)
        next_logits = logits[-1]

        mask = build_mask(
            state=state,
            mode=mask_mode,
        )

        next_logits[~mask] = -float("inf")
        next_token = sample(next_logits, temperature=temperature)

        tokens.append(next_token)
        state.update(next_token)

        if state.aborted:
            return Candidate(tokens=tokens, status="aborted")

    return Candidate(tokens=tokens, status="complete")
```

### Candidate filtering

```python
def filter_candidate(candidate):
    parsed = parse_candidate(candidate.tokens)

    if parsed is None:
        return FilterResult(valid=False, reason="parse_error")

    points = reconstruct_points(parsed.A, parsed.B)

    if not verify_full_solution(parsed.n, points):
        return FilterResult(valid=False, reason="verifier_failed")

    signature = canonical_signature(parsed.n, points)
    novel = signature not in training_signatures

    return FilterResult(
        valid=True,
        novel=novel,
        signature=signature,
        points=points,
    )
```

### Self-training loop

```python
for round_id in range(num_rounds):
    candidates = sample_many(model, target_ns, samples_per_n)
    filtered = [filter_candidate(c) for c in candidates]

    selected = select_for_training(
        filtered,
        keep_valid=True,
        keep_near_misses=True,
        require_novel=True,
    )

    model = fine_tune(model, selected)
```

---

## 24. Recommended Default Configuration

Use this as the first serious configuration:

```yaml
project:
  name: n3l_direct_generation

representation:
  type: two_permutation
  n_max: 80
  symmetry_tokens: true

model:
  architecture: llama_style_decoder
  layers: 8
  d_model: 384
  heads: 6
  ffn_hidden: 1024
  norm: rmsnorm
  position: rope
  mlp: swiglu
  dropout: 0.05
  context_length: 512  # supports PatternBoost partial-coordinate pretraining for N_MAX=80

training:
  patternboost_pretrain: true
  synthetic_pretrain: true
  pretrain: true
  sft: true
  optimizer: adamw
  pretrain_lr: 3.0e-4
  sft_lr: 1.0e-4
  pretrain_mix:
    patternboost_valid_partial: 0.55
    patternboost_near_miss: 0.15
    random_permutation: 0.15
    legal_prefix: 0.15
  weight_decay: 0.05
  batch_size_effective: 512
  precision: bf16

sampling:
  temperatures: [0.5, 0.7, 0.9, 1.1]
  top_k: [16, 32, 64]
  top_p: [0.95, 1.0]
  mask_modes:
    - permutation
    - permutation_collinearity

patternboost:
  enabled: true
  n_values: [2, 80]
  strict_extrapolation_exclude_test_n: true
  keep_valid_partial: true
  keep_near_miss_max_violations: 8

experiment:
  train_n_max: 40
  test_ns: [41, 42, 43, 44]
  samples_per_setting: 10000
```

Final target configuration:

```yaml
representation:
  n_max: 128

model:
  layers: 12
  d_model: 512
  heads: 8
  ffn_hidden: 1536
  context_length: 1024  # if continuing to use PatternBoost partial-coordinate pretraining

experiment:
  train_n_max: 50
  test_ns: [52, 54, 56, 60]
  samples_per_setting: 100000
```

---

## 25. Bottom Line

The recommended project is:

```text
PatternBoost-assisted geometric pretraining
+ two-permutation representation for complete solutions
+ partial-coordinate representation for PatternBoost boards
+ custom small vocabulary
+ LLaMA-style decoder
+ synthetic pretraining
+ SFT on known complete solutions
+ single-pass constrained decoding
+ exact post-hoc verifier
+ optional verifier self-training or RL full-rollout optimization
```

The core scientific test is:

```text
Can this model assign enough probability mass to valid no-three-in-line configurations
that sampling plus filtering discovers novel valid solutions for unseen n?
```

That is the cleanest no-three-in-line analogue of the phage-paper workflow.
