#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m dogbreed.inspect_data \
  --data-dir ../mycode/4.1 \
  --output-json outputs/data_report.json
