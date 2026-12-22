#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs the backbone's disclosed three-seed pilot on the CUDA engine
# (docs/architecture/BACKBONE.md, "Pilot"; ADR-028):
#   1. records the committed revision once and builds the learn binary from
#      an export of exactly that revision, so a resumed pilot cannot mix
#      binaries;
#   2. creates fresh private data seeds once, and generates training data
#      with R4's generator configuration and an exam that only this pilot
#      uses (candidate-side; the experiment's exam is the evaluator's);
#   3. stage A: learning rates 6e-4, 1.2e-3 and 2.4e-3 at two outer steps,
#      seed 1; the lowest final validation bits per byte wins;
#   4. stage B: one and three outer steps at that rate, seed 1; the depth
#      with the highest mean reasoning accuracy on the pilot's exam wins,
#      and within 0.01 of it the fewest outer steps;
#   5. stage C: seeds 2 and 3 at the chosen rate and depth.
# Every run trains 2,000 steps of 128 sequences, then is probed and scored
# candidate-side. Micro-batches hold 16 sequences up to two outer steps and
# 8 beyond, so the deeper recursion's activations fit the device; the batch
# and its gradient are the same. Restartable: finished runs are skipped, interrupted runs
# resume from their checkpoints.
#   tools/experiments/backbone/pilot.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/experiments/backbone/pilot.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
seeds=$priv/restricted/backbone-pilot/seeds.json
exam=$priv/restricted/backbone-pilot/exam
data=$priv/data/private/backbone-pilot
umask 077
mkdir -p "$priv/restricted/backbone-pilot" "$data/runs"
[ -f "$data/source-revision" ] || git -C "$repo" rev-parse HEAD > "$data/source-revision"
src=$data/source
bin=$src/target/release/noetaryn-learn
if [ ! -x "$bin" ]; then
  rm -rf "${src:?}"
  mkdir -p "$src"
  git -C "$repo" archive "$(cat "$data/source-revision")" | tar -x -C "$src"
  (cd "$src" && CARGO_TARGET_DIR=target RUSTFLAGS="-C target-cpu=native" cargo build --offline --locked --release -p noetaryn-learn)
fi
if [ ! -f "$seeds" ]; then
  python3 -I -c 'import json, secrets; print(json.dumps({k: secrets.randbits(63) for k in ("train", "valid", "test", "control")}))' > "$seeds"
fi
if [ ! -f "$data/train/dataset.json" ]; then
  cp "$priv/data/private/r4/synth-config.json" "$data/synth-config.json"
  echo "pilot: generating data" >&2
  "$bin" generate --seeds "$seeds" --config "$data/synth-config.json" --train-out "$data/train" --exam-out "$exam" > "$data/generate.json"
fi

# run NAME LR OUTER SEED: trains, probes and scores one run.
run() {
  dir=$data/runs/$1
  [ -f "$dir/eval.json" ] && return 0
  mkdir -p "$dir"
  if [ -f "$dir/checkpoint.safetensors" ]; then
    "$bin" backbone-train --resume --data "$data/train" --out "$dir" > /dev/null
  else
    python3 -I - "$2" "$3" "$4" > "$dir/config.json" <<'PY'
import json, sys
lr, outer, seed = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
print(json.dumps({
    "backbone": {"vocab": 257, "ctx": 128, "d_model": 384, "prelude": "G", "core": "GGGA", "coda": "G",
                 "attention": {"heads": 6, "kv_heads": 2, "head_dim": 64, "window": 64, "rope_base": 10000.0},
                 "delta": {"heads": 6, "key_dim": 64, "value_dim": 64, "conv": 4}, "d_ff": 608,
                 "recursion": {"inner": 1, "outer": outer, "halt_threshold": 0.5}, "steps": "isolated"},
    "optimizer": {"momentum": 0.95, "newton_schulz_steps": 5, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1, "grad_clip": 1.0},
    "objective": {"entropy": 0.01, "deep_supervision": 0.3},
    "seed": seed, "steps": 2000, "batch_sequences": 128, "micro_batch": 16 if outer <= 2 else 8,
    "lr": lr, "min_lr": lr / 10, "warmup_steps": 125,
    "log_every": 50, "eval_every": 500, "checkpoint_every": 250}, indent=1))
PY
    echo "pilot: training $1" >&2
    "$bin" backbone-train --config "$dir/config.json" --data "$data/train" --out "$dir" > /dev/null
  fi
  [ -f "$dir/probe.json" ] || "$bin" probe-chains --checkpoint "$dir/checkpoint.safetensors" --answer trace --items 400 --seed 1 --out "$dir/probe.json" > /dev/null
  "$bin" evaluate --exam "$exam" --checkpoint "$dir/checkpoint.safetensors" --out "$dir/eval.json" > /dev/null
}
# pick KIND RUN...: the stage's winner by its fixed rule.
pick() {
  python3 -I - "$data/runs" "$@" <<'PY'
import glob, json, sys
root, kind, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
def valid_bpb(r):
    s = max((json.load(open(p)) for p in glob.glob(f"{root}/{r}/summary-*.json")), key=lambda s: s["final_step"])
    return s["final_valid"]["bits_per_byte"]
def reasoning(r):
    m = json.load(open(f"{root}/{r}/eval.json"))["metrics"]
    rates = [p["rate"] for split in ("reasoning_iid", "reasoning_ood") for k, p in m[split].items() if k != "all"]
    return sum(rates) / len(rates)
if kind == "lr":
    print(min(runs, key=valid_bpb))
else:
    best = max(reasoning(r) for r in runs)
    print(min((r for r in runs if reasoning(r) >= best - 0.01 - 1e-12), key=lambda r: int(r.split("-o")[1].split("-")[0])))
PY
}
lr_of() { echo "$1" | sed 's/^lr\(.*\)-o[0-9]*-s[0-9]*$/\1/'; }

for lr in 6e-4 1.2e-3 2.4e-3; do run "lr$lr-o2-s1" "$lr" 2 1; done
best=$(pick lr lr6e-4-o2-s1 lr1.2e-3-o2-s1 lr2.4e-3-o2-s1)
lr=$(lr_of "$best")
for outer in 1 3; do run "lr$lr-o$outer-s1" "$lr" "$outer" 1; done
chosen=$(pick depth "lr$lr-o1-s1" "lr$lr-o2-s1" "lr$lr-o3-s1")
outer=$(echo "$chosen" | sed 's/.*-o\([0-9]*\)-s1$/\1/')
for seed in 2 3; do run "lr$lr-o$outer-s$seed" "$lr" "$outer" "$seed"; done
printf '{"revision": "%s", "learning_rate": "%s", "outer_steps": %s, "seeds": ["lr%s-o%s-s1", "lr%s-o%s-s2", "lr%s-o%s-s3"]}\n' \
  "$(cat "$data/source-revision")" "$lr" "$outer" "$lr" "$outer" "$lr" "$outer" "$lr" "$outer" > "$data/pilot-choice.json"
echo "pilot: chose learning rate $lr and $outer outer steps; runs in $data/runs" >&2
