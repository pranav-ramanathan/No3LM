# Phase 3: Verifier and Candidate Filtering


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

