#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m dogbreed.train \
  --data-dir ../mycode/4.1 \
  --output-dir outputs/resnet50 \
  --batch-size 32 \
  --epochs 10 \
  --lr 0.001
