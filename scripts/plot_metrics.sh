#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m dogbreed.plot_metrics \
  --metrics-json outputs/resnet50/metrics.json \
  --output-png docs/assets/training_curves.png
