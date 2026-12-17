#!/bin/sh
# Runs the R1 evaluation (docs/R1.md) through the installed independent
# evaluator: declare, exclude every training shard, seal, score all ten
# candidates, decide. Restartable: steps already done are skipped. Signed
# statements are written to PRIVATE_ROOT/data/private/r1/evaluation and the
# whole log is checked against the evaluator's key at the end.
#   tools/r1_evaluate.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/r1_evaluate.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/.." && pwd)
ev="$repo/tools/evaluator.sh"
data=$priv/data/private
out=$data/r1/evaluation
umask 077
mkdir -p "$out"

step() { # name command...: runs once, keeping its signed statement
  name=$1
  shift
  [ -f "$out/$name.json" ] && return
  echo "r1-evaluate: $name" >&2
  "$@" > "$out/$name.json.tmp"
  mv "$out/$name.json.tmp" "$out/$name.json"
}

step declare sh -c "\"$ev\" declare --protocol r1 < \"$repo/contracts/evaluation/r1.json\""
for s in g1/train/train.ntks g1b/train/train.ntks r1/train/train.ntks r1/train/control-train.ntks; do
  step "exclude-$(echo "$s" | tr '/' '-')" sh -c "\"$ev\" exclude --protocol r1 < \"$data/$s\""
done
step seal "$ev" seal --protocol r1
for role in g1 g1b r1; do
  for seed in seed1 seed2 seed3; do
    step "score-$role-$seed" sh -c "\"$ev\" score --protocol r1 --role $role --label $role-$seed < \"$data/$role/runs/$seed/checkpoint.safetensors\""
  done
done
step score-r1_control-control1 sh -c "\"$ev\" score --protocol r1 --role r1_control --label r1-control1 < \"$data/r1/runs/control1/checkpoint.safetensors\""
step decision "$ev" decide --protocol r1
"$ev" log --protocol r1 > "$out/log.jsonl"
"$ev" public-key > "$out/allowed_signers"
/usr/local/libexec/noetaryn/noetaryn-evaluator verify --allowed-signers "$out/allowed_signers" "$out/log.jsonl" > "$out/verified.json"
echo "r1-evaluate: decision and $(grep -c . "$out/log.jsonl") verified statements in $out" >&2
