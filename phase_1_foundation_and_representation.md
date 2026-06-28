# Phase 1: Foundation and Representation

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

