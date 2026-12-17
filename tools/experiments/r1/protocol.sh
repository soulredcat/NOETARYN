#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Trains the R1 candidates (docs/experiments/R1.md): the G1b model and optimizer on the
# R1 data (chain answers written as lookup traces). Candidate-side exam
# results are a development cross-check only; the R1 decision is the
# independent evaluator's (tools/experiments/r1/evaluate.sh).
#   tools/experiments/r1/protocol.sh PRIVATE_ROOT
set -eu
exec "$(dirname "$0")/../g1/protocol.sh" "${1:?usage: tools/experiments/r1/protocol.sh PRIVATE_ROOT}" r1 8000 \
  "--ctx 128 --d-model 384 --layers 6 --heads 6 --d-ff 1536" \
  "--batch 128 --lr 6e-4 --min-lr 6e-5 --warmup 500 --weight-decay 0.1 --grad-clip 1.0 --eval-every 1000 --checkpoint-every 1000"
