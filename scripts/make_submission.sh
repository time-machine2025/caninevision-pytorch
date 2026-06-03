#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m dogbreed.make_submission \
  --data-dir ../mycode/4.1 \
  --checkpoint outputs/resnet50/checkpoints/best.pt \
  --output-csv outputs/submission.csv
