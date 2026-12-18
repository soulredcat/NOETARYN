#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs the R4 training protocol (docs/experiments/R4.md) on the maximal engine:
#   1. builds the learn binary from the committed source (target/r4);
#   2. creates the private data seeds once (restricted/r4/seeds.json) and
#      generates the R4 data with R2's configuration;
#   3. trains seeds 1-3 and the label-shuffled control with R2's model,
#      optimizer and schedule and isolated trace steps, runs the
#      candidate-side cross-check, and probes the seeds' chain lookup.
# Candidate-side results are a development cross-check only; the R4 decision
# is the independent evaluator's (tools/experiments/r4/evaluate.sh).
# Restartable: finished stages are skipped.
#   tools/experiments/r4/protocol.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/experiments/r4/protocol.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
bin=$repo/target/r4/release/noetaryn-learn
umask 077
(cd "$repo" && CARGO_TARGET_DIR=target/r4 RUSTFLAGS="-C target-cpu=native" cargo build --offline --locked --release -p noetaryn-learn)

seeds=$priv/restricted/r4/seeds.json
data=$priv/data/private/r4
mkdir -p "$priv/restricted/r4" "$data"
if [ ! -f "$seeds" ]; then
  python3 -I -c 'import json, secrets; print(json.dumps({k: secrets.randbits(63) for k in ("train", "valid", "test", "control")}))' > "$seeds"
fi
if [ ! -f "$data/train/dataset.json" ]; then
  cat > "$data/synth-config.json" <<'JSON'
{
 "english_train_bytes": 60000000,
 "english_valid_documents": 300,
 "english_test_documents": 1000,
 "reasoning_train_per_family": 200000,
 "reasoning_test_per_family": 1000,
 "reasoning_ood_per_family": 500,
 "agreement_pairs_per_condition": 1000,
 "add_answer_lsd_first": true,
 "chain_answer_trace": true
}
JSON
  echo "r4: generating data" >&2
  "$bin" generate --seeds "$seeds" --config "$data/synth-config.json" --train-out "$data/train" --exam-out "$priv/restricted/r4/exam" > "$data/generate.json"
fi

NOETARYN_LEARN=$bin "$repo/tools/experiments/g1/protocol.sh" "$priv" r4 8000 \
  "--ctx 128 --d-model 384 --layers 6 --heads 6 --d-ff 1536 --trace-steps isolated" \
  "--batch 128 --lr 6e-4 --min-lr 6e-5 --warmup 500 --weight-decay 0.1 --grad-clip 1.0 --eval-every 1000 --checkpoint-every 1000"

for seed in seed1 seed2 seed3; do
  run=$data/runs/$seed
  [ -f "$run/probe.json" ] && continue
  echo "r4: probing $seed" >&2
  "$bin" probe-chains --checkpoint "$run/checkpoint.safetensors" --answer trace --items 400 --seed 1 --out "$run/probe.json" > /dev/null
done
echo "r4: protocol complete; probes in $data/runs" >&2
