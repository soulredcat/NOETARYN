#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Prints the R2 evaluation protocol (docs/experiments/R2.md) as declared to the
# independent evaluator, with the SHA-256 of every training shard read from
# the dataset records in PRIVATE_ROOT. Run once the R2 data exists:
#   tools/experiments/r2/contract.sh PRIVATE_ROOT > contracts/evaluation/r2.json
set -eu
priv=${1:?usage: tools/experiments/r2/contract.sh PRIVATE_ROOT}
exec python3 -I - "$priv" <<'PY'
import json, sys
priv = sys.argv[1]
def shard(name, file):
    rec = json.load(open(f"{priv}/data/private/{name}/train/dataset.json"))
    return rec["files"][file]["sha256"]
msd = {"add_answer_order": "most_significant_first", "answer_after": None}
lsd = {"add_answer_order": "least_significant_first", "answer_after": None}
trace = {"add_answer_order": "least_significant_first", "answer_after": ","}
def difficulty(rev, add, chain):
    return {"reverse_length": rev, "add_digits": add, "chain_hops": chain}
def exceeds(rule_id, metric, reference):
    return {"kind": "exceeds", "id": rule_id, "purpose": "hypothesis", "metric": metric,
            "candidates": "r2", "reference": reference, "min_passing": 2}
def floor(rule_id, purpose, metric, candidates, threshold):
    return {"kind": "at_least", "id": rule_id, "purpose": purpose, "metric": metric,
            "candidates": candidates, "threshold": threshold}
def ceiling(rule_id, metric, threshold):
    return {"kind": "at_most", "id": rule_id, "purpose": "validity", "metric": metric,
            "candidates": "r2_control", "threshold": threshold}
protocol = {
    "format": "noetaryn.evaluation-protocol",
    "format_version": 1,
    "name": "r2",
    "description": "R2 (docs/experiments/R2.md): chain answers written as lookup traces, trained on the maximal engine; reasoning and hop generalization against the frozen G1 and G1b candidates, with retention checks; scored on the GPU.",
    "exam": {
        "english_test_documents": 1000,
        "agreement_pairs_per_condition": 1000,
        "max_answer_tokens": 24,
        "scoring": "cuda",
        "reasoning": [
            {"split": "iid", "per_family": 1000, "difficulty": difficulty([3, 8], [1, 3], [1, 3])},
            {"split": "ood_1", "per_family": 500, "difficulty": difficulty([9, 10], [4, 4], [4, 4])},
            {"split": "ood_2", "per_family": 500, "difficulty": difficulty([11, 12], [5, 6], [5, 6])},
        ],
    },
    "roles": {
        "g1": {"description": "G1 seeds 1-3 (EXPERIMENTS.md E002), frozen prior baseline", "slots": 3, "interface": msd,
               "training_shards": [shard("g1", "train.ntks")]},
        "g1b": {"description": "G1b seeds 1-3 (EXPERIMENTS.md E003), frozen prior baseline", "slots": 3, "interface": lsd,
                "training_shards": [shard("g1b", "train.ntks")]},
        "r2": {"description": "R2 seeds 1-3: G1b setup with chain answers as lookup traces, on the maximal engine", "slots": 3, "interface": trace,
               "training_shards": [shard("r2", "train.ntks")]},
        "r2_control": {"description": "R2 label-shuffled control, seed 1", "slots": 1, "interface": trace,
                       "training_shards": [shard("r2", "control-train.ntks")]},
    },
    "rules": [
        exceeds("H1", "reasoning.iid.chain", ["g1", "g1b"]),
        exceeds("H2", "reasoning.ood_1.chain", ["g1", "g1b"]),
        exceeds("H3", "reasoning.ood_2.chain", ["g1", "g1b"]),
        exceeds("H4", "reasoning.iid.all", ["g1"]),
        floor("K1", "hypothesis", "reasoning.iid.add", "r2", 0.99),
        floor("K2", "hypothesis", "reasoning.iid.reverse", "r2", 0.99),
        floor("K3", "hypothesis", "agreement.all", "r2", 0.99),
        {"kind": "not_worse", "id": "K4", "purpose": "hypothesis", "metric": "english_test.bits_per_byte",
         "candidates": "r2", "reference": ["g1b"], "margin": 0.01, "min_passing": 3},
        ceiling("V1", "reasoning.iid.reverse", 0.05),
        ceiling("V2", "reasoning.iid.add", 0.05),
        ceiling("V3", "reasoning.iid.chain", 0.15),
        floor("V4", "validity", "reasoning.iid.add", "g1b", 0.95),
    ],
}
json.dump(protocol, sys.stdout, indent=1)
sys.stdout.write("\n")
PY
