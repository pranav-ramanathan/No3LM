# Phase 5: Training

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

