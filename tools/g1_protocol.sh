#!/bin/sh
# Runs the pre-registered G1 protocol (docs/G1.md, g1-prereg-1) end to end.
# Restartable: finished stages are skipped, interrupted training resumes from
# its last checkpoint. Data, runs and reports are written under the private
# workspace only (ADR-017).
#
#   tools/g1_protocol.sh PRIVATE_ROOT
#
# PRIVATE_ROOT must hold data/private/g1/train (from `noetaryn-learn
# generate`) and restricted/g1/exam. Training runs on the CUDA backend: the
# CUDA driver, NVRTC and cuBLAS must be loadable (docs/ACCELERATION.md).
# NOETARYN_LEARN overrides the binary (default: the native release build);
# NOETARYN_THREADS sets the CPU threads used for scoring.
set -eu
priv=${1:?usage: tools/g1_protocol.sh PRIVATE_ROOT}
bin=${NOETARYN_LEARN:-target/native/release/noetaryn-learn}
data=$priv/data/private/g1/train
exam=$priv/restricted/g1/exam
runs=$priv/data/private/g1/runs
steps=4000
threads_arg=""
[ -n "${NOETARYN_THREADS:-}" ] && threads_arg="--threads $NOETARYN_THREADS"
umask 077
mkdir -p "$runs"

train() { # name seed [--control]
  out=$runs/$1
  if [ -f "$out/summary-$steps.json" ]; then
    echo "g1: $1 already trained" >&2
    return
  fi
  resume=""
  [ -f "$out/checkpoint.safetensors" ] && resume="--resume"
  echo "g1: training $1" >&2
  # shellcheck disable=SC2086
  "$bin" train --data "$data" --out "$out" --seed "$2" --steps "$steps" $resume $threads_arg ${3:-} > /dev/null
}

evaluate() { # name
  [ -f "$runs/$1/eval.json" ] && return
  echo "g1: evaluating $1" >&2
  # shellcheck disable=SC2086
  "$bin" evaluate --exam "$exam" --checkpoint "$runs/$1/checkpoint.safetensors" --out "$runs/$1/eval.json" $threads_arg > /dev/null
}

train seed1 1
train seed2 2
train seed3 3
train control1 1 --control
for r in seed1 seed2 seed3 control1; do evaluate "$r"; done
if [ ! -f "$runs/random-init-eval.json" ]; then
  echo "g1: evaluating random initialization" >&2
  # shellcheck disable=SC2086
  "$bin" evaluate --exam "$exam" --init-seed 1 --out "$runs/random-init-eval.json" $threads_arg > /dev/null
fi
if [ ! -f "$runs/baselines.json" ]; then
  echo "g1: baselines" >&2
  # shellcheck disable=SC2086
  "$bin" baselines --data "$data" --exam "$exam" --orders 3,6 --out "$runs/baselines.json" $threads_arg > /dev/null
fi
"$bin" summarize --eval "$runs/seed1/eval.json" --eval "$runs/seed2/eval.json" --eval "$runs/seed3/eval.json" \
  --out "$runs/summary-candidates.json"
echo "g1: protocol complete; reports in $runs" >&2
