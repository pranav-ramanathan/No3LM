# Phase 6: Improvement, Research Questions, and File Specs

## 12. Optional RL and Self-Improvement Tasks

Your existing RL environment can be used, but in this project it should improve the direct generator, not perform guided search.

### Recommended first approach: verifier self-training

This is simpler than PPO and closer to the phage-style loop.

Procedure:

```text
1. Sample K candidates from the current model.
2. Run exact verifier.
3. Keep valid candidates.
4. Also keep longest valid prefixes or lowest-violation near-misses.
5. Fine-tune the model on these selected samples.
6. Repeat.
```

This is similar to:

```text
sample -> filter -> retrain
```

Deliverable:

```text
src/selftrain/collect_samples.py
src/selftrain/retrain_on_selected.py
```

---

### Optional RL: PPO or GRPO over full rollouts

Use the model to sample a full candidate sequence.

Reward examples:

```text
+1.0    if full candidate passes exact verifier
+0.3    if syntax and permutation constraints pass but collinearity fails
+prefix_length / (2n) if generation aborts under collinearity mask
-0.2    if candidate is an exact training duplicate
+0.1    novelty bonus
```

Important:

```text
No MCTS.
No beam search.
No backtracking.
No solver completion.
```

The RL update should increase the probability that a single generation pass succeeds.

Deliverable:

```text
src/rl/reward.py
src/rl/ppo_finetune.py
```

---

### RL safety/stability notes

Start PPO from the SFT model, not random weights.

Use a KL penalty against the SFT policy:

```text
loss = PPO_loss + beta * KL(current_policy || sft_policy)
```

Otherwise PPO may destroy the syntax and structure learned during SFT.

---


## 13. Research Design and Ablations

The project should be structured around design questions.

### Research Question 1: Which representation works best?

Compare:

```text
1. full grid bitstring
2. single-cell coordinate sequence
3. row-pair sequence
4. two-permutation sequence
```

Metrics:

```text
- syntax validity
- exact verifier pass rate
- unique valid samples
- extrapolation to unseen n
```

Expected winner:

```text
two-permutation sequence
```

---

### Research Question 2: How much constrained decoding is needed?

Compare:

```text
A. grammar mask only
B. grammar + range mask
C. grammar + range + permutation mask
D. grammar + range + permutation + immediate-collinearity mask
```

Report both:

```text
- raw model capability under weak constraints
- practical hit rate under strong constraints
```

---

### Research Question 3: Does pretraining help extrapolation?

Compare:

```text
SFT only
synthetic pretraining + SFT
PatternBoost pretraining + SFT
PatternBoost + synthetic pretraining + SFT
PatternBoost + synthetic pretraining + SFT + self-training
PatternBoost + synthetic pretraining + SFT + RL
```

Metric:

```text
valid novel samples per 100,000 generations at unseen n
```

---

### Research Question 4: How should PatternBoost data be used?

Compare:

```text
A. no PatternBoost data
B. PatternBoost valid partial boards only
C. PatternBoost valid partial boards + near-misses
D. PatternBoost complete boards only, if available
E. PatternBoost pretraining followed by complete-solution-only SFT
```

Key metrics:

```text
- exact verifier pass rate
- premature-EOS / underfilled-output rate
- average generated density
- unseen-n valid rate
- distance from PatternBoost training examples
```

Expected result:

```text
PatternBoost pretraining helps geometry and extrapolation, but final SFT must be complete-solution-only to avoid underfilled generations.
```

---

### Research Question 5: Does model scale matter?

Compare:

```text
Small:  10M-25M parameters
Medium: 40M-80M parameters
Large:  150M-250M parameters
```

Use the same data and sampling budget.

Likely outcome:

```text
Representation and decoding matter more than raw scale.
```

But this should be tested.

---

### Research Question 6: Does symmetry prompting help?

Compare prompts:

```text
<N_52> <SYM=none>
<N_52> <SYM=rot2>
<N_52> <SYM=rot4>
<N_52> <SYM=reflect_h>
<N_52> <SYM=mixed>
```

Metrics:

```text
- hit rate
- diversity
- novelty
- distance from nearest training example
```

Symmetry may increase validity but reduce diversity.

---


## 14. Evaluation Protocol

### Main splits

Use size-based splits to measure extrapolation.

```text
Split A:
    train: n <= 30
    test:  n = 31, 32, 33

Split B:
    train: n <= 40
    test:  n = 41, 42, 43, 44

Split C:
    train: n <= 50
    test:  n = 52, 54, 56, 60
```

### Generation budget

For each model and target `n`, generate:

```text
1,000 samples for smoke tests
10,000 samples for preliminary evaluation
100,000+ samples for final evaluation
```

### Core metrics

```text
samples_generated
samples_parseable
samples_permutation_valid
samples_completed_under_mask
samples_passing_exact_verifier
unique_valid_samples
novel_valid_samples
valid_rate
novel_valid_rate
time_per_1k_samples
nearest_training_distance
symmetry_equivalence_class_count
```

### Example result table

| Model | Train n | Test n | Mask | Samples | Valid | Novel valid | Valid rate | Novel rate |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Small SFT | <=40 | 42 | permutation | 10,000 | 3 | 2 | 0.030% | 0.020% |
| Small SFT | <=40 | 42 | perm+collinearity | 10,000 | 120 | 80 | 1.20% | 0.80% |
| Medium SFT+selftrain | <=50 | 52 | perm+collinearity | 100,000 | 240 | 91 | 0.240% | 0.091% |

---


## 15. Candidate File Formats

### Raw generated candidate

Use JSONL:

```json
{
  "run_id": "sft_medium_splitB_temp07",
  "sample_id": 12345,
  "n": 52,
  "mode": "FULL",
  "target": "2N",
  "symmetry_prompt": "none",
  "temperature": 0.7,
  "top_k": 32,
  "top_p": 0.95,
  "mask_mode": "permutation_collinearity",
  "tokens": [1, 52, 10, 4, 17, 3],
  "A": [3, 17, 8, 44],
  "B": [41, 50, 29, 11],
  "status": "raw"
}
```

### Verified candidate

```json
{
  "run_id": "sft_medium_splitB_temp07",
  "sample_id": 12345,
  "n": 52,
  "A": [3, 17, 8],
  "B": [41, 50, 29],
  "points": [[0,3], [0,41], [1,17], [1,50]],
  "valid": true,
  "novel": true,
  "canonical_signature": "...",
  "nearest_train_distance": 38,
  "symmetry_class": "none"
}
```

---

