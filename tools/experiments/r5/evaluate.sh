#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs R5 (docs/experiments/backbone/R5.md) through the installed independent
# evaluator, preserving the fixed declaration, exclusions, exam, candidate
# slots and decision. Resume from the verified evaluator log even if an
# invocation lost its local output.
#   tools/experiments/r5/evaluate.sh PRIVATE_ROOT
set -eu
priv=${1:?usage: tools/experiments/r5/evaluate.sh PRIVATE_ROOT}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
ev="$repo/tools/evaluator/run.sh"
verify=/usr/local/libexec/noetaryn/noetaryn-evaluator
selector="$repo/tools/evaluator/receipts.py"
contract="$repo/contracts/evaluation/r5.json"
contract_sha=$(sha256sum "$contract" | cut -d' ' -f1)
binary_sha=$(sha256sum "$verify" | cut -d' ' -f1)
if ! grep -Fq "| $binary_sha |" "$repo/contracts/evaluator/installs.md"; then
  echo 'r5-evaluate: the installed binary has no installation record' >&2
  exit 1
fi
data=$priv/data/private
out=$data/r5/evaluation
umask 077
mkdir -p "$out"
"$ev" public-key > "$out/allowed_signers.tmp"
cmp "$out/allowed_signers.tmp" "$repo/contracts/evaluator/allowed_signers"
mv "$out/allowed_signers.tmp" "$out/allowed_signers"

refresh_log() {
  if "$ev" log --protocol r5 > "$out/log.jsonl.tmp" 2> "$out/log.error"; then
    "$verify" verify --allowed-signers "$out/allowed_signers" "$out/log.jsonl.tmp" > "$out/verified.json.tmp"
    python3 "$selector" "$out/log.jsonl.tmp" --field "protocol.name=r5" \
      --field "protocol.sha256=$contract_sha" --field "evaluator.binary_sha256=$binary_sha"
    mv "$out/verified.json.tmp" "$out/verified.json"
  elif [ "${1:-}" = initial ] && [ "$(cat "$out/log.error")" = 'noetaryn-evaluator: protocol r5 is not declared' ]; then
    : > "$out/log.jsonl.tmp"
  else
    cat "$out/log.error" >&2
    exit 1
  fi
  mv "$out/log.jsonl.tmp" "$out/log.jsonl"
}

receipt() { # local filename, kind, optional field filters
  name=$1
  shift
  if python3 "$selector" "$out/log.jsonl" "$@" --field "protocol.name=r5" --field "protocol.sha256=$contract_sha" > "$out/$name.json.tmp"; then
    mv "$out/$name.json.tmp" "$out/$name.json"
    return 0
  else
    status=$?
    [ "$status" -eq 1 ] || exit "$status"
    return 1
  fi
}

refresh_log initial
if ! receipt declare declare; then
  echo 'r5-evaluate: declare' >&2
  "$ev" declare --protocol r5 < "$contract" > /dev/null
  refresh_log
  receipt declare declare
fi
for s in r4/train/train.ntks r4/train/control-train.ntks; do
  name=exclude-$(echo "$s" | tr '/' '-')
  shard_sha=$(sha256sum "$data/$s" | cut -d' ' -f1)
  if ! receipt "$name" exclude --field "exposure.shard_sha256=$shard_sha"; then
    echo "r5-evaluate: $name" >&2
    "$ev" exclude --protocol r5 < "$data/$s" > /dev/null
    refresh_log
    receipt "$name" exclude --field "exposure.shard_sha256=$shard_sha"
  fi
done
if ! receipt seal seal; then
  echo 'r5-evaluate: seal' >&2
  "$ev" seal --protocol r5 > /dev/null
  refresh_log
  receipt seal seal
fi

score() { # role label run experiment
  run=$data/$4/runs/$3
  # A run is final once training wrote its summary; an intermediate
  # checkpoint would consume one of the role's fixed slots.
  if ! ls "$run"/summary-*.json > /dev/null 2>&1; then
    echo "r5-evaluate: $4/$3 has not finished training; rerun when it has" >&2
    exit 2
  fi
  candidate=$(sha256sum "$run/checkpoint.safetensors" | cut -d' ' -f1)
  if ! receipt "score-$1-$3" score --field "role=$1" --field "label=$2" --field "candidate.sha256=$candidate"; then
    echo "r5-evaluate: score $2" >&2
    "$ev" score --protocol r5 --role "$1" --label "$2" < "$run/checkpoint.safetensors" > /dev/null
    refresh_log
    receipt "score-$1-$3" score --field "role=$1" --field "label=$2" --field "candidate.sha256=$candidate"
  fi
}

for seed in seed1 seed2 seed3; do
  score r4 "r4-$seed" "$seed" r4
  score r5 "r5-$seed" "$seed" r5
  score r5_compute "r5-compute-$seed" "compute-$seed" r5
done
score r5_control r5-control1 control1 r5
if ! receipt decision decision; then
  echo 'r5-evaluate: decision' >&2
  "$ev" decide --protocol r5 > /dev/null
  refresh_log
  receipt decision decision
fi
echo "r5-evaluate: decision and $(grep -c . "$out/log.jsonl") verified statements in $out" >&2
