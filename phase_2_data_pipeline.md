# Phase 2: Data Pipeline

## 6. Overall Pipeline

The full direct-generation pipeline is:

```text
1. Collect known valid no-three-in-line solutions.
2. Run PatternBoost across many n values and save all useful outputs, not only complete solutions.
3. Verify and label PatternBoost boards by k, validity, violation count, and density.
4. Convert complete 2n solutions to two-permutation format.
5. Convert PatternBoost partial boards to partial-coordinate pretraining format.
6. Generate additional synthetic pretraining data.
7. Pretrain model on PatternBoost + synthetic syntax/geometric-prefix data.
8. Fine-tune on complete valid 2n solutions only.
9. Prompt model with target n, <MODE=FULL>, <TARGET=2N>, and optional symmetry token.
10. Generate many complete candidate sequences.
11. Apply constrained decoding during generation.
12. Parse and verify every candidate exactly.
13. Keep valid, novel, diverse candidates.
14. Optionally use valid candidates and near-misses for self-training or RL.
```

---

## 7. Data Engineering Tasks

### Task DE-1: Build a canonical solution loader

Input formats may differ depending on your database. Normalize everything into:

```python
Solution = {
    "n": int,
    "points": list[tuple[int, int]],
    "source": str | None,
    "symmetry": str | None,
    "metadata": dict
}
```

Validation checks:

```text
- exactly 2n points
- all coordinates in range [0, n-1]
- no duplicates
- no three collinear
```

Deliverable:

```text
src/data/load_solutions.py
```

---

### Task DE-2: Convert points to two-permutation format

For each solution, create arrays:

```python
A: list[int]  # length n
B: list[int]  # length n
```

For each row `r`, find the two columns containing points.

Canonical rule:

```text
A[r] = smaller column in row r
B[r] = larger column in row r
```

But note:

If you always sort within rows, then `A` and `B` may not individually be permutations.

Therefore, use one of these approaches:

#### Approach 1: true two-permutation decomposition

Treat the selected points as a 2-regular bipartite graph between rows and columns. Decompose it into two perfect matchings.

Then:

```text
A is one perfect matching
B is the other perfect matching
```

This preserves the two-permutation property.

#### Approach 2: row-pair fallback

If decomposition is inconvenient initially, use row-pair format:

```text
row r: sorted pair (c1, c2)
```

This enforces row counts but not column-permutation syntax as strongly.

Recommended path:

```text
Prototype with row-pair format if needed.
Move to true two-permutation format for the main experiment.
```

Deliverable:

```text
src/data/convert_to_permutations.py
```

---

### Task DE-3: Implement perfect matching decomposition

A full `2n` solution has exactly two points per row and column, so the bipartite graph is 2-regular. A 2-regular bipartite graph decomposes into two perfect matchings.

Coding plan:

```text
1. Build graph with row nodes R_0...R_{n-1} and column nodes C_0...C_{n-1}.
2. Add an edge R_r -- C_c for every selected point (r, c).
3. Find one perfect matching.
4. Assign matched columns to A.
5. Assign remaining columns to B.
```

Implementation options:

```text
- networkx bipartite matching for first version
- custom alternating-cycle decomposition later
```

Deliverable:

```text
src/data/matching.py
```

Unit tests:

```text
- A is a permutation
- B is a permutation
- A[r] != B[r] for all rows
- reconstructed point set equals original point set
```

---

### Task DE-4: Symmetry augmentation

Generate up to eight square symmetries for each solution:

```text
identity
rotate 90
rotate 180
rotate 270
reflect horizontal
reflect vertical
reflect main diagonal
reflect anti-diagonal
```

For each transformed solution:

```text
1. Transform points.
2. Verify validity.
3. Convert to two-permutation representation.
4. Store symmetry metadata.
```

Important leakage rule:

```text
All symmetry variants of the same base solution must stay in the same train/test split.
```

Deliverable:

```text
src/data/augment_symmetry.py
```

---

### Task DE-5: Canonicalization and novelty signatures

Create canonical signatures so generated solutions can be compared to training solutions.

Suggested signatures:

```text
1. Sorted point-set signature.
2. Minimum signature over the eight square symmetries.
3. Permutation-pair signature.
4. Hamming distance between generated and nearest known A/B pair.
5. Point-set symmetric-difference distance.
```

Deliverable:

```text
src/data/canonicalize.py
src/eval/novelty.py
```

---

### Task DE-6: Train/test split by n

Create split files.

Recommended splits:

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

Also create interpolation split:

```text
Split D:
    train: subset of solutions for seen n
    test:  held-out solutions for same n
```

Deliverable:

```text
data/splits/split_A.json
src/data/make_splits.py
```

---

## 8. PatternBoost and Synthetic Pretraining Data Tasks

The purpose of pretraining is to teach syntax, permutation structure, coordinate usage, density control, and partial geometric constraints before fine-tuning on scarce complete solutions. PatternBoost should be used as the main domain-specific pretraining source because it can generate valid or near-valid no-three-in-line boards even when it does not reach the full `2n` target.

### Task PB-1: Run PatternBoost as a corpus generator

Run PatternBoost over a broad range of grid sizes and random seeds. Save every useful board, not just the best board per `n`.

Recommended run grid:

```text
n values:       2 ... N_MAX, or at least 2 ... 80 for the first project
seeds per n:    100-10,000 depending on compute
checkpoints:    save intermediate boards during generation, not only final outputs
outputs:        valid partial boards, complete boards, and low-violation near-misses
```

Store each raw PatternBoost output as JSONL:

```json
{
  "source": "patternboost",
  "run_id": "pb_n52_seed0042",
  "n": 52,
  "seed": 42,
  "points": [[0, 13], [0, 41], [1, 7]],
  "k": 87,
  "patternboost_score": 0.0,
  "iteration": 1200,
  "metadata": {}
}
```

Deliverables:

```text
src/patternboost/run_patternboost_corpus.py
src/patternboost/export_outputs.py
data/patternboost/raw/*.jsonl
```

---

### Task PB-2: Verify and label PatternBoost outputs

Every PatternBoost board should be run through the exact verifier or a partial-board verifier. Add labels:

```text
- n
- k = number of selected points
- density = k / (2n)
- valid_partial: no three collinear, no duplicates, within grid
- full_2n_valid: exact complete solution
- row_count_histogram
- column_count_histogram
- collinear_triple_count
- first_violation_prefix_length
- nearest known-solution distance, if available
```

Divide outputs into tiers:

```text
Tier 1: known complete 2n solutions
Tier 2: PatternBoost complete 2n solutions, if any
Tier 3: valid PatternBoost partial boards with k < 2n
Tier 4: near-valid PatternBoost boards with small violation count
Tier 5: low-quality invalid boards, usually discard or use only for contrastive tasks
```

Deliverables:

```text
src/patternboost/label_outputs.py
data/patternboost/labeled/patternboost_manifest.jsonl
```

---

### Task PB-3: Convert PatternBoost boards to pretraining sequences

Use a partial-coordinate format for boards with `k < 2n`:

```text
<BOS> <MODE=PARTIAL> <SOURCE=patternboost> <N_52> <K_87> <VALID=1>
<P> R00 C13
<P> R00 C41
<P> R01 C07
...
<EOS>
```

For near-valid boards:

```text
<BOS> <MODE=PARTIAL> <SOURCE=patternboost> <N_52> <K_93> <VALID=0> <VIOL_4>
...
<EOS>
```

Ordering choices to test:

```text
1. row-major order
2. PatternBoost generation order, if available
3. random order augmentation
4. canonical order after symmetry normalization
```

Deliverables:

```text
src/patternboost/to_pretrain_sequences.py
data/pretrain/patternboost_sequences.jsonl
```

---

### Task PB-4: Prevent partial-board leakage into final generation behavior

PatternBoost partial boards are useful, but they can teach the model to stop early unless clearly marked. Always include mode and target tokens:

```text
PatternBoost pretraining:
    <MODE=PARTIAL> <K_k> <SOURCE=patternboost>

Complete-solution SFT:
    <MODE=FULL> <TARGET=2N> <SOURCE=known>

Final generation prompt:
    <BOS> <MODE=FULL> <TARGET=2N> <N_52> <SYM=none>
```

During final generation, the grammar mask should not allow `<EOS>` until exactly `2n` coordinate tokens or a complete A/B pair has been emitted.

Deliverable:

```text
src/decode/mode_target_mask.py
```

---

### Task PB-5: PatternBoost split policy

PatternBoost can accidentally make extrapolation tests too easy if you generate PatternBoost data at the same `n` values used for testing. Define two evaluation regimes:

```text
Strict extrapolation:
    If test n = 52, no known solutions and no PatternBoost boards from n = 52 appear in training or pretraining.

Transductive generation:
    PatternBoost partial boards from n = 52 may be used, but complete 2n solutions from n = 52 are still excluded.
```

Both are useful, but they answer different questions. The strict setting tests generalization across `n`. The transductive setting tests whether PatternBoost partial geometry can help the LLM complete the same-size target distribution.

Deliverable:

```text
src/data/make_patternboost_splits.py
configs/splits/strict_extrapolation.yaml
configs/splits/transductive_partial.yaml
```

---

### Task PT-1: Random permutation-pair generator

Generate sequences where:

```text
A is a random permutation of 0...n-1
B is a random permutation of 0...n-1
A[i] != B[i] for every i
```

These are not necessarily no-three-in-line solutions.

They teach:

```text
- valid syntax
- sequence length control
- coordinate tokens up to N_MAX
- two-permutation structure
```

Deliverable:

```text
src/pretrain/random_permutation_pairs.py
```

---

### Task PT-2: Legal-prefix generator

Generate partial configurations that do not yet contain three collinear points.

Procedure:

```text
1. Choose n.
2. Start with empty A/B prefix.
3. Add rows one at a time using random legal choices.
4. Stop after a random prefix length or when no legal move remains.
```

Since this is not guided search for final evaluation, it is acceptable as a pretraining data generator.

Deliverable:

```text
src/pretrain/legal_prefixes.py
```

---

### Task PT-3: Near-miss generator

Generate complete permutation-pair boards that almost work.

For each candidate, compute:

```text
- number of collinear triples
- maximum number of points before first violation
- line-violation histogram
```

These can be used for auxiliary training or contrastive ranking later.

Deliverable:

```text
src/pretrain/near_misses.py
```

---

### Task PT-4: Pretraining dataset manifest

Create a manifest that records:

```text
- source type: patternboost_partial, patternboost_near_miss, random_perm, legal_prefix, known_solution_prefix, near_miss
- n
- sequence length
- validity status
- number of collinear triples
- original source id if applicable
```

Deliverable:

```text
data/pretrain/manifest.jsonl
```

---

