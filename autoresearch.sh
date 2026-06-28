#!/usr/bin/env bash
set -euo pipefail

uv run --with torch --with numpy --with typer --with rich --with pyyaml \
  python main.py generalize-test \
  --out-dir outputs/generalization_run \
  --device mps \
  --seed 0 \
  --patternboost-samples-per-n 20 \
  --pretrain-steps 200 \
  --finetune-steps 500 \
  --eval-samples 50
