#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs a registered G1-family protocol end to end: three seeds and a
# label-shuffled control, exam evaluation, random-initialization and n-gram
# baselines, summary. Restartable: finished stages are skipped, interrupted
# training resumes from its last checkpoint. Data, runs and reports are
# written under the private workspace only (ADR-017).
#
#   tools/experiments/g1/protocol.sh PRIVATE_ROOT [NAME STEPS "MODEL OPTIONS" "TRAIN OPTIONS"]
#
# Defaults run g1-prereg-1 (docs/experiments/G1.md): NAME g1, 4000 steps, the default
# model and optimizer. Other protocols call this with their registered values
# (tools/experiments/g1b/protocol.sh). PRIVATE_ROOT must hold data/private/NAME/train
# (from `noetaryn-learn generate`) and restricted/NAME/exam. Training runs on
# the CUDA backend: the CUDA driver, NVRTC and cuBLASLt must be loadable
# (docs/architecture/ACCELERATION.md). NOETARYN_LEARN overrides the binary (default: the
# native release build); NOETARYN_THREADS sets the CPU threads used for scoring.
set -eu
priv=${1:?usage: tools/experiments/g1/protocol.sh PRIVATE_ROOT [NAME STEPS "MODEL OPTIONS" "TRAIN OPTIONS"]}
name=${2:-g1}
steps=${3:-4000}
model_opts=${4:-}
train_opts=${5:-}
bin=${NOETARYN_LEARN:-target/native/release/noetaryn-learn}
data=$priv/data/private/$name/train
exam=$priv/restricted/$name/exam
runs=$priv/data/private/$name/runs
threads_arg=""
[ -n "${NOETARYN_THREADS:-}" ] && threads_arg="--threads $NOETARYN_THREADS"
umask 077
mkdir -p "$runs"

# The commit the runs are trained with, recorded when the protocol first
# starts; tools/experiments/g1/publish.sh puts it in the lineage. Starting needs a tree
# without uncommitted changes to tracked files, and the binary must be built
# from that commit.
repo=$(cd "$(dirname "$0")/../../.." && pwd)
if [ ! -f "$runs/source-revision" ]; then
  if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
    echo "$name: commit the source before starting the protocol" >&2
    exit 1
  fi
  git -C "$repo" rev-parse HEAD > "$runs/source-revision"
fi

train() { # name seed [--control]
  out=$runs/$1
  if [ -f "$out/summary-$steps.json" ]; then
    echo "$name: $1 already trained" >&2
    return
  fi
  resume=""
  [ -f "$out/checkpoint.safetensors" ] && resume="--resume"
  echo "$name: training $1" >&2
  # shellcheck disable=SC2086
  "$bin" train --data "$data" --out "$out" --seed "$2" --steps "$steps" $model_opts $train_opts $resume $threads_arg ${3:-} > /dev/null
}

evaluate() { # name
  [ -f "$runs/$1/eval.json" ] && return
  echo "$name: evaluating $1" >&2
  # shellcheck disable=SC2086
  "$bin" evaluate --exam "$exam" --checkpoint "$runs/$1/checkpoint.safetensors" --out "$runs/$1/eval.json" $threads_arg > /dev/null
}

train seed1 1
train seed2 2
train seed3 3
train control1 1 --control
for r in seed1 seed2 seed3 control1; do evaluate "$r"; done
if [ ! -f "$runs/random-init-eval.json" ]; then
  echo "$name: evaluating random initialization" >&2
  # shellcheck disable=SC2086
  "$bin" evaluate --exam "$exam" --init-seed 1 $model_opts --out "$runs/random-init-eval.json" $threads_arg > /dev/null
fi
if [ ! -f "$runs/baselines.json" ]; then
  echo "$name: baselines" >&2
  # shellcheck disable=SC2086
  "$bin" baselines --data "$data" --exam "$exam" --orders 3,6 --out "$runs/baselines.json" $threads_arg > /dev/null
fi
"$bin" summarize --eval "$runs/seed1/eval.json" --eval "$runs/seed2/eval.json" --eval "$runs/seed3/eval.json" \
  --out "$runs/summary-candidates.json"
echo "$name: protocol complete; reports in $runs" >&2
