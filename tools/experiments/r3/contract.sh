#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Prints the R3 evaluation protocol (docs/experiments/R3.md) as declared to the
# independent evaluator, with the SHA-256 of every training shard read from
# the dataset records in PRIVATE_ROOT. Run once the R3 data exists:
#   tools/experiments/r3/contract.sh PRIVATE_ROOT > contracts/evaluation/r3.json
set -eu
priv=${1:?usage: tools/experiments/r3/contract.sh PRIVATE_ROOT}
exec python3 -I - "$priv" <<'PY'
import json, sys
priv = sys.argv[1]
def shard(name, file):
    rec = json.load(open(f"{priv}/data/private/{name}/train/dataset.json"))
    return rec["files"][file]["sha256"]
lsd = {"add_answer_order": "least_significant_first", "answer_after": None}
trace = {"add_answer_order": "least_significant_first", "answer_after": ","}
def difficulty(rev, add, chain):
    return {"reverse_length": rev, "add_digits": add, "chain_hops": chain}
def exceeds(rule_id, metric, reference):
    return {"kind": "exceeds", "id": rule_id, "purpose": "hypothesis", "metric": metric,
            "candidates": "r3", "reference": reference, "min_passing": 2}
def floor(rule_id, purpose, metric, candidates, threshold):
    return {"kind": "at_least", "id": rule_id, "purpose": purpose, "metric": metric,
            "candidates": candidates, "threshold": threshold}
def ceiling(rule_id, metric, threshold):
    return {"kind": "at_most", "id": rule_id, "purpose": "validity", "metric": metric,
            "candidates": "r3_control", "threshold": threshold}
protocol = {
    "format": "noetaryn.evaluation-protocol",
    "format_version": 1,
    "name": "r3",
    "description": "R3 (docs/experiments/R3.md): training chain items that query one to three chains at once, answered as consecutive lookup traces; generalization to chains of 5-8 hops against the frozen G1b and R2 candidates, with retention checks; scored on the GPU.",
    "exam": {
        "english_test_documents": 1000,
        "agreement_pairs_per_condition": 1000,
        "max_answer_tokens": 24,
        "scoring": "cuda",
        "reasoning": [
            {"split": "iid", "per_family": 1000, "difficulty": difficulty([3, 8], [1, 3], [1, 3])},
            {"split": "ood_1", "per_family": 500, "difficulty": difficulty([9, 10], [4, 4], [4, 4])},
            {"split": "ood_2", "per_family": 500, "difficulty": difficulty([11, 12], [5, 6], [5, 6])},
            {"split": "ood_3", "per_family": 500, "difficulty": difficulty([13, 14], [7, 8], [7, 8])},
        ],
    },
    "roles": {
        "g1b": {"description": "G1b seeds 1-3 (EXPERIMENTS.md E003), frozen prior baseline", "slots": 3, "interface": lsd,
                "training_shards": [shard("g1b", "train.ntks")]},
        "r2": {"description": "R2 seeds 1-3 (EXPERIMENTS.md E005), frozen prior baseline", "slots": 3, "interface": trace,
               "training_shards": [shard("r2", "train.ntks")]},
        "r3": {"description": "R3 seeds 1-3: R2 setup with training chain items querying one to three chains at once", "slots": 3, "interface": trace,
               "training_shards": [shard("r3", "train.ntks")]},
        "r3_control": {"description": "R3 label-shuffled control, seed 1", "slots": 1, "interface": trace,
                       "training_shards": [shard("r3", "control-train.ntks")]},
    },
    "rules": [
        exceeds("H1", "reasoning.ood_2.chain", ["g1b", "r2"]),
        exceeds("H2", "reasoning.ood_3.chain", ["g1b", "r2"]),
        floor("K1", "hypothesis", "reasoning.iid.chain", "r3", 0.99),
        floor("K2", "hypothesis", "reasoning.iid.add", "r3", 0.99),
        floor("K3", "hypothesis", "reasoning.iid.reverse", "r3", 0.99),
        floor("K4", "hypothesis", "agreement.all", "r3", 0.99),
        {"kind": "not_worse", "id": "K5", "purpose": "hypothesis", "metric": "english_test.bits_per_byte",
         "candidates": "r3", "reference": ["g1b"], "margin": 0.01, "min_passing": 3},
        ceiling("V1", "reasoning.iid.reverse", 0.05),
        ceiling("V2", "reasoning.iid.add", 0.05),
        ceiling("V3", "reasoning.iid.chain", 0.15),
        floor("V4", "validity", "reasoning.iid.add", "g1b", 0.95),
    ],
}
json.dump(protocol, sys.stdout, indent=1)
sys.stdout.write("\n")
PY
