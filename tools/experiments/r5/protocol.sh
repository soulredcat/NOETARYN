#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs the R5 training protocol (docs/experiments/backbone/R5.md): the
# backbone against R4's Transformer on R4's data.
#   1. records the committed revision once and builds the learn binary from
#      an export of exactly that revision, so later commits cannot reach a
#      resumed run;
#   2. qualifies the engine at that revision: backbone-check with the device
#      on the qualification shape, isolated and shared steps, noise 0, 0.02
#      and 0.1;
#   3. trains at the pilot's learning rate and outer steps
#      (backbone-pilot/pilot-choice.json): seeds 1-3 and the label-shuffled
#      control for R4's 8,000 steps of 128 sequences, then seeds 1-3 for the
#      steps whose training FLOPs match R4's;
#   4. runs the candidate-side cross-check on R4's exam and the chain probes.
# Micro-batches hold 32 sequences at one outer step, which the profile of
# R5's shape found faster than the pilot's 16 and within memory, 16 at two
# and 8 beyond; the batch and its gradient are the same, summed in another
# order.
# Candidate-side results are a development cross-check only; the decision
# is the independent evaluator's (tools/experiments/r5/evaluate.sh).
# Restartable: finished stages are skipped.
#   tools/experiments/r5/protocol.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/experiments/r5/protocol.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
data=$priv/data/private/r5
runs=$data/runs
r4=$priv/data/private/r4
choice=$priv/data/private/backbone-pilot/pilot-choice.json
umask 077
if [ ! -f "$choice" ]; then
  echo "r5: the backbone pilot has not chosen its learning rate and depth ($choice)" >&2
  exit 1
fi
mkdir -p "$runs/qualify"
[ -f "$runs/source-revision" ] || git -C "$repo" rev-parse HEAD > "$runs/source-revision"
src=$data/source
bin=$src/target/release/noetaryn-learn
if [ ! -x "$bin" ]; then
  rm -rf "${src:?}"
  mkdir -p "$src"
  git -C "$repo" archive "$(cat "$runs/source-revision")" | tar -x -C "$src"
  (cd "$src" && CARGO_TARGET_DIR=target RUSTFLAGS="-C target-cpu=native" cargo build --offline --locked --release -p noetaryn-learn)
fi

cat > "$runs/qualify/shape.json" <<'JSON'
{"vocab": 257, "ctx": 24, "d_model": 32, "prelude": "G", "core": "GGGA", "coda": "G",
 "attention": {"heads": 4, "kv_heads": 2, "head_dim": 8, "window": 8, "rope_base": 10000.0},
 "delta": {"heads": 2, "key_dim": 8, "value_dim": 8, "conv": 4},
 "d_ff": 64, "recursion": {"inner": 1, "outer": 2, "halt_threshold": 0.5}, "steps": "isolated"}
JSON
sed 's/"steps": "isolated"/"steps": "shared"/' "$runs/qualify/shape.json" > "$runs/qualify/shape-shared.json"
for shape in shape shape-shared; do
  for noise in 0 0.02 0.1; do
    out=$runs/qualify/check-$shape-$noise.json
    [ -f "$out" ] && continue
    echo "r5: qualifying the engine ($shape, noise $noise)" >&2
    "$bin" backbone-check --config "$runs/qualify/$shape.json" --noise "$noise" --device 0 --out "$out.tmp" > /dev/null
    mv "$out.tmp" "$out"
  done
done

lr=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["learning_rate"])' "$choice")
outer=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["outer_steps"])' "$choice")

# train NAME SEED STEPS [--control]: trains one run to its final summary.
train() {
  dir=$runs/$1
  [ -f "$dir/summary-$3.json" ] && return 0
  mkdir -p "$dir"
  if [ -f "$dir/checkpoint.safetensors" ]; then
    # shellcheck disable=SC2086
    "$bin" backbone-train --resume --data "$r4/train" --out "$dir" ${4:-} > /dev/null
  else
    python3 -I - "$lr" "$outer" "$2" "$3" > "$dir/config.json" <<'PY'
import json, sys
lr, outer, seed, steps = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
print(json.dumps({
    "backbone": {"vocab": 257, "ctx": 128, "d_model": 384, "prelude": "G", "core": "GGGA", "coda": "G",
                 "attention": {"heads": 6, "kv_heads": 2, "head_dim": 64, "window": 64, "rope_base": 10000.0},
                 "delta": {"heads": 6, "key_dim": 64, "value_dim": 64, "conv": 4}, "d_ff": 608,
                 "recursion": {"inner": 1, "outer": outer, "halt_threshold": 0.5}, "steps": "isolated"},
    "optimizer": {"momentum": 0.95, "newton_schulz_steps": 5, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1, "grad_clip": 1.0},
    "objective": {"entropy": 0.01, "deep_supervision": 0.3},
    "seed": seed, "steps": steps, "batch_sequences": 128, "micro_batch": 32 if outer == 1 else 16 if outer == 2 else 8,
    "lr": lr, "min_lr": lr / 10, "warmup_steps": round(500 * steps / 8000),
    "log_every": 50, "eval_every": 1000, "checkpoint_every": 500}, indent=1))
PY
    echo "r5: training $1" >&2
    # shellcheck disable=SC2086
    "$bin" backbone-train --config "$dir/config.json" --data "$r4/train" --out "$dir" ${4:-} > /dev/null
  fi
  [ -f "$dir/summary-$3.json" ] || { echo "r5: $1 ended without its final summary" >&2; exit 1; }
}
# check NAME: the candidate-side cross-check and the chain probes.
check() {
  dir=$runs/$1
  [ -f "$dir/probe.json" ] || "$bin" probe-chains --checkpoint "$dir/checkpoint.safetensors" --answer trace --items 400 --seed 1 --out "$dir/probe.json" > /dev/null
  [ -f "$dir/eval.json" ] || "$bin" evaluate --exam "$priv/restricted/r4/exam" --checkpoint "$dir/checkpoint.safetensors" --out "$dir/eval.json" > /dev/null
}

for seed in 1 2 3; do train "seed$seed" "$seed" 8000; done
train control1 1 8000 --control
if [ ! -f "$runs/compute-steps.json" ]; then
  python3 -I - "$r4/runs/seed1/summary-8000.json" "$runs/seed1/summary-8000.json" > "$runs/compute-steps.json" <<'PY'
import json, sys
t, b = (json.load(open(p)) for p in sys.argv[1:])
per_token = [s["approx_train_flops"] / s["tokens_trained"] for s in (t, b)]
print(json.dumps({"r4_flops_per_token": per_token[0], "r5_flops_per_token": per_token[1],
                  "steps": int(8000 * per_token[0] / per_token[1])}))
PY
fi
compute=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["steps"])' "$runs/compute-steps.json")
for seed in 1 2 3; do train "compute-seed$seed" "$seed" "$compute"; done
for name in seed1 seed2 seed3 control1 compute-seed1 compute-seed2 compute-seed3; do check "$name"; done
echo "r5: protocol complete at $(cat "$runs/source-revision"); runs in $runs" >&2
