#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: bash scripts/explain.sh path/to/image.jpg"
  exit 1
fi

PYTHONPATH=src python -m dogbreed.explain \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --image "$1" \
  --output-dir outputs/explanations
