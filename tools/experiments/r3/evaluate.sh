#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs the R3 evaluation (docs/experiments/R3.md) through the installed independent
# evaluator: declare, exclude every training shard, seal, score all ten
# candidates, decide. Restartable: steps already done are skipped. Signed
# statements are written to PRIVATE_ROOT/data/private/r3/evaluation and the
# whole log is checked against the evaluator's key at the end.
#   tools/experiments/r3/evaluate.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/experiments/r3/evaluate.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
ev="$repo/tools/evaluator/run.sh"
data=$priv/data/private
out=$data/r3/evaluation
umask 077
mkdir -p "$out"

step() { # name command...: runs once, keeping its signed statement
  name=$1
  shift
  [ -f "$out/$name.json" ] && return
  echo "r3-evaluate: $name" >&2
  "$@" > "$out/$name.json.tmp"
  mv "$out/$name.json.tmp" "$out/$name.json"
}

step declare sh -c "\"$ev\" declare --protocol r3 < \"$repo/contracts/evaluation/r3.json\""
for s in g1b/train/train.ntks r2/train/train.ntks r3/train/train.ntks r3/train/control-train.ntks; do
  step "exclude-$(echo "$s" | tr '/' '-')" sh -c "\"$ev\" exclude --protocol r3 < \"$data/$s\""
done
step seal "$ev" seal --protocol r3

score() { # role label run: scores a run once its training has finished
  [ -f "$out/score-$1-$3.json" ] && return
  # A run is final once training wrote its summary; an intermediate
  # checkpoint would use up one of the role's fixed slots.
  if ! ls "$data/$4/runs/$3"/summary-*.json > /dev/null 2>&1; then
    echo "r3-evaluate: $4/$3 has not finished training; rerun when it has" >&2
    exit 2
  fi
  step "score-$1-$3" sh -c "\"$ev\" score --protocol r3 --role $1 --label $2 < \"$data/$4/runs/$3/checkpoint.safetensors\""
}

for role in g1b r2 r3; do
  for seed in seed1 seed2 seed3; do
    score "$role" "$role-$seed" "$seed" "$role"
  done
done
score r3_control r3-control1 control1 r3
step decision "$ev" decide --protocol r3
"$ev" log --protocol r3 > "$out/log.jsonl"
"$ev" public-key > "$out/allowed_signers"
/usr/local/libexec/noetaryn/noetaryn-evaluator verify --allowed-signers "$out/allowed_signers" "$out/log.jsonl" > "$out/verified.json"
echo "r3-evaluate: decision and $(grep -c . "$out/log.jsonl") verified statements in $out" >&2
