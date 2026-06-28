# Direct-Generation LLM Plan for the No-Three-in-Line Problem

## 0. Project Goal

The goal is to build a **phage-paper-style generative system** for the no-three-in-line problem.

The system should behave like this:

```text
Prompt: <N=52> <SYM=optional>
Model:  generates a complete candidate configuration
Filter: exact verifier checks whether it is valid
Output: valid, novel, diverse no-three-in-line solutions
```

This project is **not** primarily a guided-search project. The model should produce complete candidate solutions in a single generation pass, with optional constrained decoding and post-hoc filtering.

The closest analogy to the phage paper is:

```text
Phage paper:
    pretrained genome model
    -> fine-tune on related phage genomes
    -> sample many full genomes
    -> filter computationally
    -> validate experimentally

No-three-in-line version:
    PatternBoost-assisted geometric pretraining data
    + synthetic permutation/legal-prefix pretraining
    -> fine-tune on known complete 2n no-three-in-line solutions
    -> sample many full candidate boards
    -> filter with exact verifier
    -> keep valid/novel/diverse solutions
```

Your verifier is the equivalent of the wet lab, but cheaper, exact, and fast.

---

## 1. Scope and Non-Goals

### In scope

- Train an LLM-style generator for no-three-in-line configurations.
- Use PatternBoost outputs as a domain-specific pretraining corpus, especially valid but underfilled boards.
- Use a representation that bakes in as many constraints as possible.
- Use constrained decoding to prevent syntax errors, duplicate columns, and optionally immediate collinearity violations.
- Generate many independent complete candidates.
- Filter candidates using an exact verifier.
- Optionally improve the generator using verifier feedback, RL, or self-training.
- Evaluate whether the model generalizes from known `n` values to unseen `n` values.

### Out of scope for the first version

- Beam search.
- MCTS.
- Backtracking.
- CP-SAT / ILP completion in the loop.
- Search-based completion of partial boards.

Those methods may be useful later, but the first research question is:

> Can the model directly generate complete valid solutions, with decoding and filtering but without guided search?

---

## 2. Mathematical Target

For an `n x n` grid, the target is a set of `2n` points such that:

```text
1. All points lie in {0, ..., n-1} x {0, ..., n-1}.
2. There are exactly 2n selected points.
3. No duplicate points exist.
4. No three selected points are collinear.
```

For a full `2n` solution, two extra facts are useful:

```text
5. Each row must contain exactly 2 points.
6. Each column must contain exactly 2 points.
```

Reason:

- No row may contain 3 selected points.
- No column may contain 3 selected points.
- With `2n` points across `n` rows, every row must contain exactly 2.
- With `2n` points across `n` columns, every column must contain exactly 2.

This fact should drive the representation.

PatternBoost can produce useful legal or near-legal configurations even when they do **not** contain exactly `2n` points. These should be used as **pretraining examples**, not as final target examples. The final generator should still be conditioned to output complete `2n` configurations.

---

## 3. Recommended Representation

### Main recommendation: two-permutation format

Represent every candidate board using two permutations:

```text
A = a_0, a_1, ..., a_{n-1}
B = b_0, b_1, ..., b_{n-1}
```

The points are:

```text
(row 0, a_0), (row 0, b_0)
(row 1, a_1), (row 1, b_1)
...
(row n-1, a_{n-1}), (row n-1, b_{n-1})
```

Constraints:

```text
A is a permutation of 0, ..., n-1
B is a permutation of 0, ..., n-1
For every row i: a_i != b_i
```

This automatically enforces:

```text
- exactly 2 points per row
- exactly 2 points per column
- no duplicate points
- exactly 2n points
```

The only remaining hard constraint is:

```text
No three selected points are collinear.
```

This is exactly what the final verifier checks.

### Example serialized sequence

For `n = 10`:

```text
<BOS> <N> 10 <SYM=none>
<A> C02 C07 C01 C08 C04 C09 C00 C06 C03 C05
<B> C06 C00 C09 C03 C08 C01 C05 C02 C07 C04
<EOS>
```

This means:

```text
row 0: columns 2 and 6
row 1: columns 7 and 0
row 2: columns 1 and 9
...
```

### Why this representation is better than a full grid

A full binary grid for `n = 52` has:

```text
52 * 52 = 2704 cells
```

The two-permutation representation has:

```text
2 * 52 = 104 coordinate tokens
```

It is shorter, more structured, and easier to decode correctly.

### Why this representation is better than single-cell tokens

A single-cell sequence has to learn row and column balance from scratch.

The two-permutation sequence makes row and column balance almost automatic.

The model then focuses on the hard part:

```text
avoiding global collinearity patterns
```

### PatternBoost pretraining representation for partial boards

PatternBoost outputs may be valid no-three-in-line configurations with fewer than `2n` points. These cannot always be represented as two permutations, because rows and columns may not all have degree 2. Use a separate **partial coordinate sequence** for pretraining:

```text
<BOS> <MODE=PARTIAL> <SOURCE=patternboost> <N_52> <K_87> <VALID=1>
<P> R00 C13
<P> R00 C41
<P> R01 C07
...
<EOS>
```

For near-valid PatternBoost outputs, include violation metadata:

```text
<BOS> <MODE=PARTIAL> <SOURCE=patternboost> <N_52> <K_93> <VALID=0> <VIOL_4>
...
<EOS>
```

Use this format only for geometric pretraining. For final SFT and final generation, switch back to the complete two-permutation format:

```text
<BOS> <MODE=FULL> <TARGET=2N> <N_52> <SYM=none>
<A> ...
<B> ...
<EOS>
```

This prevents the model from learning that underfilled PatternBoost boards are acceptable final answers.

---

## 4. Tokenization and Vocabulary

Do **not** use GPT-2 BPE, SentencePiece, or natural-language tokenization.

Use a custom domain vocabulary.

### Recommended vocabulary for `N_MAX = 128`

```text
Column tokens:
    C000, C001, ..., C127

Number tokens:
    optional: 0, 1, ..., 128
    or use <N_2>, <N_3>, ..., <N_128>

Special tokens:
    <PAD>
    <BOS>
    <EOS>
    <N>
    <A>
    <B>
    <P>
    <SEP>
    <MASK>
    <MODE=FULL>
    <MODE=PARTIAL>
    <TARGET=2N>
    <SOURCE=known>
    <SOURCE=patternboost>
    <SOURCE=synthetic>
    <VALID=0>
    <VALID=1>

Row tokens for partial-board pretraining:
    R000, R001, ..., R127

Density / size tokens:
    <K_0>, <K_1>, ..., <K_256> or a compact numeric encoding
    <VIOL_0>, <VIOL_1>, ..., <VIOL_64> for near-miss metadata

Symmetry tokens:
    <SYM=none>
    <SYM=rot2>
    <SYM=rot4>
    <SYM=reflect_h>
    <SYM=reflect_v>
    <SYM=diag_main>
    <SYM=diag_anti>
    <SYM=mixed>
```

Approximate vocabulary size:

```text
128 column tokens
+ 128 row tokens for partial PatternBoost data
+ 127 or fewer n tokens
+ density / violation tokens if using explicit <K_k> and <VIOL_v>
+ 20-40 special/source/mode/symmetry tokens
= roughly 300-600 tokens, depending on how n, k, and violation counts are encoded
```

### Recommended first choice

Use explicit `N` tokens:

```text
<N_2>, <N_3>, ..., <N_128>
```

Then the beginning of a final-generation sequence is:

```text
<BOS> <MODE=FULL> <TARGET=2N> <N_52> <SYM=none> <A> ... <B> ... <EOS>
```

This avoids number-parsing complexity in the first implementation and makes it explicit that final inference should produce a full `2n` configuration, not a PatternBoost-style partial board.

### Extrapolation warning

If the model is trained only on complete boards for `n <= 50`, then tokens such as:

```text
C050, C051
```

may not appear in complete-solution contexts.

Therefore, include a pretraining phase with PatternBoost and/or synthetic data for all `n <= N_MAX` so every coordinate token is seen before extrapolation tests. For strict extrapolation experiments, do not include PatternBoost boards from held-out test `n` values unless you explicitly label the experiment as transductive.

---

## 5. Model Architecture

### Recommended model family

Use a small or medium **LLaMA-style decoder-only transformer**, not GPT-2.

Recommended components:

```text
- Causal self-attention
- RMSNorm
- RoPE positional embeddings
- SwiGLU feed-forward layers
- tied or untied token embeddings
- standard autoregressive next-token objective
```

This gives a modern architecture while keeping implementation simple.

### Debug model

Use this first to debug the data pipeline and decoding:

```text
N_MAX:        80
Layers:       6
Hidden size:  256 or 384
Heads:        4 or 6
FFN:          SwiGLU, hidden size 768-1024
Dropout:      0.05-0.10
Context:      2*N_MAX + 16 tokens for final two-permutation sequences
              6*N_MAX + 32 tokens if using full PatternBoost partial-coordinate sequences
Parameters:   roughly 10M-25M
```

### Main research model

Use this once the pipeline works:

```text
N_MAX:        128
Layers:       10-12
Hidden size:  512
Heads:        8
Head dim:     64
FFN:          SwiGLU, hidden size 1536-2048
Dropout:      0.05
Context:      2*N_MAX + 16 tokens for final generation
              6*N_MAX + 32 or 1024 tokens for PatternBoost pretraining
Parameters:   roughly 40M-80M
```

### Larger model, only if needed

```text
N_MAX:        128 or 160
Layers:       16
Hidden size:  768
Heads:        12
FFN:          SwiGLU, hidden size 2048-3072
Parameters:   roughly 150M-250M
```

Do not start here. First prove the representation, constrained decoding, and verifier loop work.

### Context-length note for PatternBoost data

Final complete-solution sequences are short:

```text
2n coordinate tokens + prompt/special tokens
```

PatternBoost partial-coordinate sequences can be longer because each point may require three tokens:

```text
<P> R_i C_j
```

For a partial board with up to `2n` points, this is roughly:

```text
6n + prompt/special tokens
```

So for `N_MAX = 80`, use at least `512` context tokens if pretraining on full PatternBoost partial boards. For `N_MAX = 128`, use `768-1024` context tokens, or train on sampled prefixes/chunks of PatternBoost boards. Final generation can still use the shorter two-permutation format.

---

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

## 9. Verifier and Filtering Tasks

The verifier is the most important non-neural component.

### Task VF-1: Exact full-board verifier

Given `n` and a list of points, verify:

```text
- exactly 2n points
- all points in range
- no duplicates
- each row has exactly 2 points
- each column has exactly 2 points
- no three points are collinear
```

Use exact integer arithmetic.

Three points `(x1, y1)`, `(x2, y2)`, `(x3, y3)` are collinear iff:

```text
(x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) == 0
```

Deliverable:

```text
src/verify/verifier.py
```

---

### Task VF-2: Fast line-based verifier

Naive checking of all triples is expensive for large `n`.

Better method:

```text
For each pair of selected points, compute the canonical line through them.
If a line is seen twice, then at least three selected points are collinear.
```

Canonical line representation:

For a line through `(x1, y1)` and `(x2, y2)`:

```text
A = y2 - y1
B = x1 - x2
C = -(A*x1 + B*y1)
```

Normalize `(A, B, C)` by:

```text
- divide by gcd(abs(A), abs(B), abs(C))
- force a unique sign convention
```

Then store:

```python
seen_lines: set[tuple[int, int, int]]
```

If a canonical line appears again from a different pair, reject.

Deliverable:

```text
src/verify/lines.py
```

---

### Task VF-3: Incremental verifier for constrained decoding

During decoding, you may want to mask a coordinate token if adding that point creates an immediate collinearity violation.

Maintain:

```text
selected points so far
line_counts or seen_lines from all existing point pairs
```

When considering new point `p`:

```text
For every existing point q:
    compute canonical line L(p, q)
    if L already exists among previous pairs:
        adding p creates a collinear triple
        reject p
```

Deliverable:

```text
src/verify/incremental.py
```

---

### Task VF-4: Candidate filter pipeline

After generation, every candidate goes through:

```text
1. parse sequence
2. check syntax
3. reconstruct points
4. run exact verifier
5. compute novelty signature
6. compute diversity cluster id
7. save if valid and novel
```

Deliverable:

```text
src/generate/filter_candidates.py
```

Output files:

```text
outputs/candidates_raw.jsonl
outputs/candidates_valid.jsonl
outputs/candidates_novel.jsonl
outputs/candidates_summary.csv
```

---

## 10. Decoding Tasks

Constrained decoding is allowed because the goal is still direct generation, not guided search.

The model generates one sequence in one pass. If a partial sequence becomes impossible, the sample is aborted and restarted.

### Task DC-1: Grammar mask

Enforce sequence structure:

```text
<BOS> <MODE=FULL> <TARGET=2N> <N_n> <SYM_s> <A> A_0 A_1 ... A_{n-1} <B> B_0 B_1 ... B_{n-1} <EOS>
```

At each position, allow only valid token types.

Deliverable:

```text
src/decode/grammar_mask.py
```

---

### Task DC-2: Range mask

For a target `n`, only allow coordinate tokens:

```text
C000 ... C(n-1)
```

Mask:

```text
C_n, C_{n+1}, ..., C_{N_MAX-1}
```

Deliverable:

```text
src/decode/range_mask.py
```

---

### Task DC-3: Permutation mask

Within the `<A>` section:

```text
do not repeat a coordinate token already used in A
```

Within the `<B>` section:

```text
do not repeat a coordinate token already used in B
```

At row `i` in `<B>`:

```text
forbid B_i = A_i
```

This ensures:

```text
A is a permutation
B is a permutation
A[i] != B[i]
```

Deliverable:

```text
src/decode/permutation_mask.py
```

---

### Task DC-4: Optional immediate-collinearity mask

When generating a coordinate for row `r`, adding point `(r, c)` should be rejected if it immediately creates three collinear selected points.

This is stronger than the phage paper’s filtering but still single-pass generation.

Run experiments with and without this mask.

Deliverable:

```text
src/decode/collinearity_mask.py
```

---

### Task DC-5: Sampling controls

Implement:

```text
temperature
top-k
top-p
repetition constraints
random seed control
batch generation
```

Recommended sweeps:

```text
temperature: 0.3, 0.5, 0.7, 0.9, 1.1
top_p:       0.90, 0.95, 1.00
top_k:       8, 16, 32, 64
mask mode:   grammar only, permutation, permutation+collinearity
symmetry:    none, rot2, rot4, reflect, mixed
```

Deliverable:

```text
src/decode/sampler.py
```

---

## 11. Training Tasks

### Task TR-1: Tokenizer implementation

Implement a deterministic tokenizer.

Functions:

```python
encode(sequence: str | StructuredSequence) -> list[int]
decode(tokens: list[int]) -> StructuredSequence
```

Avoid lossy text parsing internally. Prefer a structured object such as:

```python
@dataclass
class PermutationSequence:
    n: int
    symmetry: str
    mode: str  # usually "FULL"
    target: str  # usually "2N"
    A: list[int]
    B: list[int]

@dataclass
class PartialPointSequence:
    n: int
    k: int
    source: str  # usually "patternboost"
    valid: bool
    violation_count: int | None
    points: list[tuple[int, int]]
```

Deliverable:

```text
src/tokenizer/n3l_tokenizer.py
```

---

### Task TR-2: Dataset classes

Implement PyTorch datasets for:

```text
- complete known solutions
- symmetry-augmented solutions
- PatternBoost valid partial boards
- PatternBoost near-misses
- synthetic random permutation pairs
- legal prefixes
- near-misses
```

Deliverable:

```text
src/training/datasets.py
```

---

### Task TR-3: Model implementation

Implement a LLaMA-style decoder-only transformer.

Minimum components:

```text
- token embedding
- RoPE positional embeddings
- causal attention mask
- RMSNorm
- SwiGLU MLP
- output LM head
```

Deliverable:

```text
src/models/llama_small.py
```

Optional starting shortcut:

```text
Use a small HuggingFace-compatible LLaMA/GPT-NeoX style config,
but with your custom tokenizer and small vocab.
```

---

### Task TR-4: Pretraining loop

Train on PatternBoost and synthetic data first. A good initial mixing ratio is:

```text
50-70% PatternBoost valid partial boards
10-20% PatternBoost near-misses or low-violation boards
10-20% random permutation pairs
10-20% legal prefixes from known solutions or synthetic generators
```

Then reduce partial-board data and increase complete-solution data during SFT.

Objective:

```text
next-token cross-entropy
```

Suggested initial hyperparameters:

```text
optimizer:      AdamW
learning rate:  3e-4 for small model, 1e-4 for larger model
weight decay:   0.05
batch size:     as large as fits, target 256-1024 sequences effective
warmup:         1,000-5,000 steps
schedule:       cosine decay
precision:      bf16 or fp16
```

Deliverable:

```text
src/training/pretrain.py
configs/pretrain_small.yaml
```

---

### Task TR-5: Supervised fine-tuning loop

Fine-tune on complete valid solutions.

Objective:

```text
next-token cross-entropy
```

You may upweight important tokens:

```text
- coordinate tokens in A/B
- tokens near the end of the sequence
```

But start with uniform loss.

Deliverable:

```text
src/training/sft.py
configs/sft_small.yaml
```

---

### Task TR-6: Evaluation during training

Track:

```text
validation loss
syntax validity under sampling
permutation validity under sampling
full verifier pass rate
unique valid samples per 1,000 generations
novel valid samples per 1,000 generations
```

Do not rely on loss alone. The main metric is generation quality after filtering.

Deliverable:

```text
src/eval/eval_generation.py
```

---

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
