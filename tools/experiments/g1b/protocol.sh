#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs g1b-prereg-1 (docs/experiments/G1B.md) with its registered model and optimizer.
#   tools/experiments/g1b/protocol.sh PRIVATE_ROOT
set -eu
exec "$(dirname "$0")/../g1/protocol.sh" "${1:?usage: tools/experiments/g1b/protocol.sh PRIVATE_ROOT}" g1b 8000 \
  "--ctx 128 --d-model 384 --layers 6 --heads 6 --d-ff 1536" \
  "--batch 128 --lr 6e-4 --min-lr 6e-5 --warmup 500 --weight-decay 0.1 --grad-clip 1.0 --eval-every 1000 --checkpoint-every 1000"
