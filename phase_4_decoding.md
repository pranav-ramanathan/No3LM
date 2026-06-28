# Phase 4: Constrained Decoding and Sampling Controls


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

