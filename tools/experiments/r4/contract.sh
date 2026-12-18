#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Prints the R4 evaluation protocol (docs/experiments/R4.md) as declared to the
# independent evaluator, with the SHA-256 of every training shard read from
# the dataset records in PRIVATE_ROOT. Run once the R4 data exists:
#   tools/experiments/r4/contract.sh PRIVATE_ROOT > contracts/evaluation/r4.json
set -eu
priv=${1:?usage: tools/experiments/r4/contract.sh PRIVATE_ROOT}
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
            "candidates": "r4", "reference": reference, "min_passing": 2}
def floor(rule_id, purpose, metric, candidates, threshold):
    return {"kind": "at_least", "id": rule_id, "purpose": purpose, "metric": metric,
            "candidates": candidates, "threshold": threshold}
def ceiling(rule_id, metric, threshold):
    return {"kind": "at_most", "id": rule_id, "purpose": "validity", "metric": metric,
            "candidates": "r4_control", "threshold": threshold}
protocol = {
    "format": "noetaryn.evaluation-protocol",
    "format_version": 1,
    "name": "r4",
    "description": "R4 (docs/experiments/R4.md): isolated trace steps, each step of a lookup trace attending only to the prompt and its own tokens at the positions of the first step, trained on R2's data configuration; generalization to chains of 5-8 hops against the frozen G1b, R2 and R3 candidates, with retention checks; scored on the GPU.",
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
        "r3": {"description": "R3 seeds 1-3 (EXPERIMENTS.md E007), frozen prior baseline", "slots": 3, "interface": trace,
               "training_shards": [shard("r3", "train.ntks")]},
        "r4": {"description": "R4 seeds 1-3: R2 setup with isolated trace steps", "slots": 3, "interface": trace,
               "training_shards": [shard("r4", "train.ntks")]},
        "r4_control": {"description": "R4 label-shuffled control, seed 1, isolated trace steps", "slots": 1, "interface": trace,
                       "training_shards": [shard("r4", "control-train.ntks")]},
    },
    "rules": [
        exceeds("H1", "reasoning.ood_2.chain", ["g1b", "r2", "r3"]),
        exceeds("H2", "reasoning.ood_3.chain", ["g1b", "r2", "r3"]),
        floor("K1", "hypothesis", "reasoning.iid.chain", "r4", 0.99),
        floor("K2", "hypothesis", "reasoning.iid.add", "r4", 0.99),
        floor("K3", "hypothesis", "reasoning.iid.reverse", "r4", 0.99),
        floor("K4", "hypothesis", "agreement.all", "r4", 0.99),
        {"kind": "not_worse", "id": "K5", "purpose": "hypothesis", "metric": "english_test.bits_per_byte",
         "candidates": "r4", "reference": ["g1b"], "margin": 0.01, "min_passing": 3},
        ceiling("V1", "reasoning.iid.reverse", 0.05),
        ceiling("V2", "reasoning.iid.add", 0.05),
        ceiling("V3", "reasoning.iid.chain", 0.15),
        floor("V4", "validity", "reasoning.iid.add", "g1b", 0.95),
    ],
}
json.dump(protocol, sys.stdout, indent=1)
sys.stdout.write("\n")
PY
