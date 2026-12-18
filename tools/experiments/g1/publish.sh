#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Records the lineage of an experiment on the synthetic data (G1, G1b, R1,
# R2, R3, R4) in the PostgreSQL catalog after its protocol script:
#   dataset -> tokens -> experiment (per run) -> checkpoint -> evaluation
# and, when the independent evaluator decided it, one evaluation of its
# records (DATA/evaluation) under the dataset and the run checkpoints. The
# evaluator's scores of earlier experiments' checkpoints name them by SHA-256.
# Objects go into the private CAS; manifests are published with full
# verification; dataset objects get a rights record (generated locally, no
# third-party content). Idempotent: re-running republishes nothing new.
#
#   tools/experiments/g1/publish.sh PRIVATE_ROOT [NAME PROTOCOL]
#
# Defaults: NAME g1, PROTOCOL g1-prereg-1 (R1-R4: use the protocol name twice).
# The catalog connection is read by noetaryn-store from PRIVATE_ROOT/.env.
set -eu
repo=$(cd "$(dirname "$0")/../../.." && pwd)
priv=$(cd "${1:?usage: tools/experiments/g1/publish.sh PRIVATE_ROOT [NAME PROTOCOL]}" && pwd)
name=${2:-g1}
protocol=${3:-g1-prereg-1}
store=${NOETARYN_STORE:-$repo/target/release/noetaryn-store}
cas=$priv/data/private/cas
g1=$priv/data/private/$name
exam=$priv/restricted/$name/exam
runs=$g1/runs
[ -f "$runs/source-revision" ] || { echo "$runs/source-revision missing (written by tools/experiments/g1/protocol.sh)" >&2; exit 1; }
rev=$(cat "$runs/source-revision")
cd "$priv"

field() { python3 -I -c 'import json,sys; v=json.load(sys.stdin)
for k in sys.argv[1].split("."): v=v[k]
print(v)' "$1"; }
build() { "$store" manifest build --cas "$cas" "$@" | field manifest; }
publish() { "$store" catalog publish --cas "$cas" "$1" > /dev/null; }
entries() { # dir files...: role=path for files that exist
  d=$1; shift
  for f in "$@"; do [ -f "$d/$f" ] && printf '%s=%s\n' "$f" "$d/$f"; done
}

tok_sha=$(field tokenizer_sha256 < "$g1/train/dataset.json")
generator=$(field generator_version < "$g1/train/dataset.json")
# shellcheck disable=SC2046
dataset=$(build --kind dataset --attr protocol="$protocol" --attr language=en --attr generator="$generator" \
  $(entries "$g1/train" dataset.json english-valid.txt reasoning-train.jsonl | sed 's/^/train\//') \
  $(entries "$exam" exam.json english-test.txt agreement.jsonl reasoning-test.jsonl reasoning-ood.jsonl | sed 's/^/exam\//'))
for f in "$g1/train/dataset.json" "$g1/train/english-valid.txt" "$g1/train/reasoning-train.jsonl" \
         "$exam/exam.json" "$exam/english-test.txt" "$exam/agreement.jsonl" "$exam/reasoning-test.jsonl" "$exam/reasoning-ood.jsonl"; do
  obj=$(sha256sum "$f" | cut -d' ' -f1)
  "$store" catalog register --cas "$cas" "$obj" > /dev/null
  "$store" catalog provenance --object "$obj" --source "$generator:$name" --status approved --unless-recorded \
    --evidence "generated locally by $generator from private seeds; contains no third-party content" \
    --transform "$generator" > /dev/null
done
publish "$dataset"
# shellcheck disable=SC2046
tokens=$(build --kind tokens --parent "$dataset" --attr tokenizer=bytes-v1 --attr tokenizer_sha256="$tok_sha" \
  $(entries "$g1/train" train.ntks control-train.ntks))
publish "$tokens"

checkpoints=""
for r in seed1 seed2 seed3 control1; do
  d=$runs/$r
  [ -f "$d/checkpoint.safetensors" ] || continue
  # shellcheck disable=SC2046
  exp=$(build --kind experiment --parent "$tokens" --attr protocol="$protocol" --attr run="$r" --attr source_revision="$rev" \
    $(cd "$d" && for f in run-from-*.json summary-*.json log.jsonl; do [ -f "$f" ] && printf '%s=%s\n' "$f" "$d/$f"; done))
  publish "$exp"
  ck=$(build --kind checkpoint --parent "$exp" --attr run="$r" "checkpoint.safetensors=$d/checkpoint.safetensors")
  publish "$ck"
  checkpoints="$checkpoints --parent $ck"
  if [ -f "$d/eval.json" ]; then
    ev=$(build --kind evaluation --parent "$ck" --parent "$dataset" --attr protocol="$protocol" --attr run="$r" "eval.json=$d/eval.json")
    publish "$ev"
    echo "$r evaluation $ev"
  fi
done
echo "dataset $dataset"
echo "tokens $tokens"
if [ -n "$(entries "$runs" baselines.json random-init-eval.json summary-candidates.json)" ]; then
  # shellcheck disable=SC2046
  base=$(build --kind evaluation --parent "$tokens" --parent "$dataset" --attr protocol="$protocol" --attr run=baselines \
    $(entries "$runs" baselines.json random-init-eval.json summary-candidates.json))
  publish "$base"
  echo "baselines $base"
fi
if [ "$name" = r4 ]; then
  # Training lineage can be published while independent scoring is in progress.
  [ -f "$g1/evaluation/decision.json" ] || exit 0
  cmp "$g1/evaluation/allowed_signers" "$repo/contracts/evaluator/allowed_signers"
  /usr/local/libexec/noetaryn/noetaryn-evaluator verify --allowed-signers "$repo/contracts/evaluator/allowed_signers" "$g1/evaluation/log.jsonl" > /dev/null
  contract_sha=$(sha256sum "$repo/contracts/evaluation/r4.json" | cut -d' ' -f1)
  eval_sha=$(python3 -I -c 'import json,sys; print(json.loads(json.loads(open(sys.argv[1]).readline())["statement"])["evaluator"]["binary_sha256"])' "$g1/evaluation/log.jsonl")
  grep -Fq "| $eval_sha |" "$repo/contracts/evaluator/installs.md"
  python3 "$repo/tools/evaluator/receipts.py" "$g1/evaluation/log.jsonl" --field "protocol.name=r4" \
    --field "protocol.sha256=$contract_sha" --field "evaluator.binary_sha256=$eval_sha"
  python3 "$repo/tools/evaluator/receipts.py" "$g1/evaluation/log.jsonl" decision --field "protocol.sha256=$contract_sha" | cmp - "$g1/evaluation/decision.json"
fi
if [ -d "$g1/evaluation" ]; then
  # shellcheck disable=SC2046,SC2086
  independent=$(build --kind evaluation --parent "$dataset" $checkpoints --attr protocol="$protocol" --attr evaluator=independent \
    $(cd "$g1/evaluation" && for f in *; do
      case "$f" in *.json|*.jsonl|allowed_signers) [ -f "$f" ] && printf 'evaluation/%s=%s\n' "$f" "$g1/evaluation/$f";; esac
    done))
  publish "$independent"
  echo "independent evaluation $independent"
fi
