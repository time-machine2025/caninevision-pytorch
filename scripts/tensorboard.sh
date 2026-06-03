#!/usr/bin/env bash
set -euo pipefail

tensorboard --logdir outputs/resnet50/tensorboard --port 6006
