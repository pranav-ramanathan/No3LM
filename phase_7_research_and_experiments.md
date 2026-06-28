# Phase 7: Research Infrastructure, Milestones, and Risk Management

## 16. Suggested Repository Structure

```text
no-three-llm/

  README.md
  pyproject.toml
  configs/
    patternboost_corpus.yaml
    pretrain_small.yaml
    sft_small.yaml
    generate_sweep.yaml
    selftrain.yaml
    rl_ppo.yaml

  data/
    raw/
    patternboost/
      raw/
      labeled/
    processed/
    pretrain/
    splits/

  src/
    patternboost/
      run_patternboost_corpus.py
      export_outputs.py
      label_outputs.py
      to_pretrain_sequences.py

    data/
      load_solutions.py
      convert_to_permutations.py
      matching.py
      augment_symmetry.py
      canonicalize.py
      make_splits.py

    tokenizer/
      n3l_tokenizer.py

    verify/
      verifier.py
      lines.py
      incremental.py

    models/
      llama_small.py
      config.py

    training/
      datasets.py
      pretrain.py
      sft.py
      losses.py

    decode/
      grammar_mask.py
      range_mask.py
      permutation_mask.py
      collinearity_mask.py
      sampler.py

    generate/
      generate_candidates.py
      filter_candidates.py
      sweep.py

    eval/
      eval_generation.py
      novelty.py
      diversity.py
      reports.py

    selftrain/
      collect_samples.py
      retrain_on_selected.py

    rl/
      reward.py
      ppo_finetune.py

  tests/
    test_verifier.py
    test_matching.py
    test_tokenizer.py
    test_masks.py
    test_canonicalize.py
```

---

## 17. First Implementation Milestones

### Milestone 1: Verifier and representation

Goal:

```text
Convert known solutions into two-permutation sequences and verify round-trip correctness.
```

Tasks:

```text
- implement solution loader
- implement exact verifier
- implement matching decomposition
- implement tokenizer
- implement round-trip tests
```

Success criteria:

```text
Every known solution can be loaded, converted, reconstructed, and verified.
```

---

### Milestone 2: Constrained decoding without a trained model

Goal:

```text
Validate masks and sampling infrastructure.
```

Tasks:

```text
- implement grammar mask
- implement range mask
- implement permutation mask
- implement optional collinearity mask
- generate random samples using uniform logits
- verify outputs
```

Success criteria:

```text
Permutation mask always produces valid A/B permutations.
Collinearity mask never allows an immediate triple violation.
```

---

### Milestone 3: Train a tiny model on known solutions

Goal:

```text
Train a small model end-to-end and sample complete candidates.
```

Tasks:

```text
- implement dataset
- implement small transformer
- train on n <= 20
- sample on seen n
- filter generated candidates
```

Success criteria:

```text
The model generates syntactically valid candidates under masks.
Some samples pass the verifier for small seen n.
```

---

### Milestone 4: Add PatternBoost pretraining corpus

Goal:

```text
Use PatternBoost to create a large domain-specific corpus of valid partial and near-valid boards.
```

Tasks:

```text
- run PatternBoost for many n and seeds
- save intermediate and final boards
- verify and label each board
- convert valid partial boards to <MODE=PARTIAL> sequences
- create PatternBoost pretraining manifest
```

Success criteria:

```text
At least 100k-1M labeled PatternBoost sequences, with clear k/density/validity labels and no leakage into test n.
```

---

### Milestone 5: Add synthetic pretraining

Goal:

```text
Expose the model to all coordinates up to N_MAX and improve extrapolation.
```

Tasks:

```text
- generate random permutation pairs for n <= N_MAX
- generate legal prefixes
- mix synthetic data with PatternBoost data
- pretrain model
- fine-tune on complete solutions
```

Success criteria:

```text
Model can generate candidates for unseen n without coordinate-token collapse.
```

---

### Milestone 6: First extrapolation experiment

Goal:

```text
Test whether the model can generate valid candidates for unseen grid sizes.
```

Setup:

```text
train: n <= 30
test:  n = 31, 32, 33
samples: 10,000 per n per mask mode
```

Success criteria:

```text
At least one valid novel candidate for an unseen n.
Or measurable improvement in verifier pass rate from pretraining/SFT/self-training.
```

---

### Milestone 7: Self-training or RL boost

Goal:

```text
Increase valid-sample hit rate.
```

First try:

```text
verifier self-training
```

Then try:

```text
PPO/GRPO initialized from SFT
```

Success criteria:

```text
Valid samples per 100,000 generations improves over SFT-only baseline.
```

---

### Milestone 8: Larger extrapolation

Goal:

```text
Move toward the target regime.
```

Setup:

```text
train: n <= 50
test:  n = 52, 54, 56, 60
samples: 100,000+ per n
```

Success criteria:

```text
Valid, novel, non-training-equivalent solutions for at least one unseen n.
```

---

## 18. Coding Task Checklist

### Core infrastructure

- [ ] Create repository structure.
- [ ] Add configuration system.
- [ ] Add logging.
- [ ] Add deterministic random seed handling.
- [ ] Add experiment run IDs.
- [ ] Add JSONL output format.

### PatternBoost corpus

- [ ] Run PatternBoost across target n values and many seeds.
- [ ] Save intermediate boards, not only final outputs.
- [ ] Verify and label PatternBoost boards by k, validity, violation count, and density.
- [ ] Convert valid partial PatternBoost boards to pretraining sequences.
- [ ] Create PatternBoost manifest and train/test leakage checks.

### Data

- [ ] Load known solutions.
- [ ] Verify known solutions.
- [ ] Convert point sets to permutation format.
- [ ] Implement symmetry augmentation.
- [ ] Implement canonical signatures.
- [ ] Create train/test splits by `n`.
- [ ] Build PatternBoost pretraining datasets.
- [ ] Build synthetic pretraining datasets.

### Verifier

- [ ] Implement exact triple-check verifier.
- [ ] Implement fast canonical-line verifier.
- [ ] Implement incremental verifier.
- [ ] Add unit tests for edge cases.

### Tokenizer

- [ ] Implement vocabulary.
- [ ] Encode/decode structured sequences.
- [ ] Test round-trip correctness.
- [ ] Test invalid token rejection.

### Model

- [ ] Implement small LLaMA-style transformer.
- [ ] Add checkpoint save/load.
- [ ] Add generation API.
- [ ] Add mask-aware logits processing.

### Training

- [ ] Implement pretraining loop.
- [ ] Implement SFT loop.
- [ ] Implement validation sampling.
- [ ] Track generation metrics, not only loss.

### Decoding

- [ ] Grammar mask.
- [ ] Range mask.
- [ ] Permutation mask.
- [ ] Immediate-collinearity mask.
- [ ] Temperature/top-k/top-p sampling.
- [ ] Batch generation.

### Filtering and evaluation

- [ ] Parse generated sequences.
- [ ] Verify candidates.
- [ ] Compute novelty.
- [ ] Compute diversity.
- [ ] Export result tables.
- [ ] Generate experiment reports.

### Optional improvement

- [ ] Implement self-training data collection.
- [ ] Implement retraining on valid/near-valid samples.
- [ ] Integrate RL environment for full-rollout reward.
- [ ] Add PPO/GRPO fine-tuning from SFT checkpoint.

---

## 19. Initial Experiment Plan

### Experiment 0: Uniform masked sampler baseline

Purpose:

```text
Measure how hard the problem is without the model.
```

Setup:

```text
n: 10, 12, 16, 20
mask modes:
    permutation only
    permutation + immediate collinearity
samples:
    10,000 per setting
```

Record:

```text
completion rate
exact-valid rate
average abort length
```

---

### Experiment 1: SFT-only small model

Setup:

```text
train: n <= 20
test:  seen n and n = 21, 22
model: 6 layers, d_model 256
samples: 10,000 per target n
```

Questions:

```text
Can the model reproduce small seen-n solution structure?
Can it generate any unseen-n valid candidates?
```

---

### Experiment 2: PatternBoost pretraining + SFT

Setup:

```text
pretrain: PatternBoost valid partial boards and near-misses for n <= 80
fine-tune: known complete 2n solutions n <= 30
test: n = 31, 32, 33
```

Questions:

```text
Does PatternBoost pretraining improve unseen-n generation?
Does it reduce collinearity failures?
Does it accidentally increase underfilled or premature-stop behavior?
```

---

### Experiment 3: PatternBoost + synthetic pretraining + SFT

Setup:

```text
pretrain: PatternBoost data + synthetic permutation/legal-prefix data for n <= 80
fine-tune: known complete 2n solutions n <= 30
test: n = 31, 32, 33
```

Questions:

```text
Does adding synthetic data improve coordinate-token extrapolation beyond the PatternBoost corpus?
Does the combination outperform either PatternBoost-only or synthetic-only pretraining?
```

---

### Experiment 4: Mask ablation

Setup:

```text
same model
same target n
same sample count
vary only decoding mask
```

Mask modes:

```text
grammar only
range only
permutation only
permutation + collinearity
```

Question:

```text
How much validity comes from the model versus decoding constraints?
```

---

### Experiment 5: Model-size ablation

Setup:

```text
small:  10M-25M
medium: 40M-80M
large:  150M-250M, optional
```

Question:

```text
Does scaling improve valid-sample hit rate under the same sampling budget?
```

---

### Experiment 6: Self-training boost

Setup:

```text
1. Train pretrain+SFT model.
2. Sample 100,000 candidates.
3. Keep valid and near-valid candidates.
4. Fine-tune again.
5. Re-sample and compare hit rate.
```

Question:

```text
Does verifier feedback increase the probability of valid direct generation?
```

---

### Experiment 7: Target-regime test

Setup:

```text
train: n <= 50
test:  n = 52, 54, 56, 60
model: medium or large
samples: 100,000+ per n
mask: permutation + optional immediate-collinearity
```

Question:

```text
Can the system generate valid, novel, complete solutions in the target range?
```

---

## 20. Risks and Mitigations

### Risk 1: The model memorizes known solutions

Mitigation:

```text
- split by n
- symmetry-canonical novelty checks
- nearest-neighbor distance reporting
- test on unseen n
```

---

### Risk 2: The model cannot extrapolate coordinate tokens

Mitigation:

```text
- synthetic pretraining up to N_MAX
- use normalized n/position embeddings if needed
- test smaller extrapolations first
```

---

### Risk 3: Permutation format loses some solutions or introduces ambiguity

Mitigation:

```text
- implement exact matching decomposition
- verify reconstruction equals original point set
- compare against row-pair fallback
```

---

### Risk 4: Strong decoding mask does all the work

Mitigation:

```text
- report weak-mask and strong-mask results separately
- include uniform masked sampler baseline
- compare valid rate improvement over random constrained sampling
```

---

### Risk 5: PatternBoost teaches the model to prefer underfilled boards

Mitigation:

```text
- always label PatternBoost boards as <MODE=PARTIAL> unless they are full 2n solutions
- use <MODE=FULL> <TARGET=2N> during final SFT and inference
- grammar mask forbids early <EOS> in final mode
- final SFT should be complete-solution-only or heavily upweight complete 2n examples
- track generated density and premature-EOS rate
```

---

### Risk 6: PatternBoost leakage contaminates unseen-n tests

Mitigation:

```text
- do not include PatternBoost outputs for held-out test n in pretraining when testing extrapolation
- or clearly separate transductive and extrapolative settings
- store run_id/source_n metadata for every PatternBoost example
```

---

### Risk 7: Exact-valid hit rate is extremely low

Mitigation:

```text
- use self-training on near-misses
- add auxiliary loss predicting violation count
- add symmetry prompting
- increase sample budget
- train with legal-prefix data
```

---

### Risk 8: RL destabilizes the model

Mitigation:

```text
- start with verifier self-training before PPO
- initialize RL from SFT checkpoint
- use KL penalty to SFT model
- use small learning rate
- keep syntax/permutation masks always active
```

---

