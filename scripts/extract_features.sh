#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m dogbreed.extract_features \
  --data-dir ../mycode/4.1 \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --split valid \
  --layer avgpool_output \
  --output-dir outputs/features
