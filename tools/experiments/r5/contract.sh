#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Prints the R5 evaluation protocol (docs/experiments/backbone/R5.md) as
# declared to the independent evaluator, with the SHA-256 of every training
# shard read from R4's dataset record in PRIVATE_ROOT:
#   tools/experiments/r5/contract.sh PRIVATE_ROOT > contracts/evaluation/r5.json
set -eu
priv=${1:?usage: tools/experiments/r5/contract.sh PRIVATE_ROOT}
exec python3 -I - "$priv" <<'PY'
import json, sys
priv = sys.argv[1]
def shard(file):
    rec = json.load(open(f"{priv}/data/private/r4/train/dataset.json"))
    return rec["files"][file]["sha256"]
trace = {"add_answer_order": "least_significant_first", "answer_after": ","}
def difficulty(rev, add, chain):
    return {"reverse_length": rev, "add_digits": add, "chain_hops": chain}
def exceeds(rule_id, metric, candidates):
    return {"kind": "exceeds", "id": rule_id, "purpose": "hypothesis", "metric": metric,
            "candidates": candidates, "reference": ["r4"], "min_passing": 2}
def floor(rule_id, purpose, metric, candidates, threshold):
    return {"kind": "at_least", "id": rule_id, "purpose": purpose, "metric": metric,
            "candidates": candidates, "threshold": threshold}
def ceiling(rule_id, metric, threshold):
    return {"kind": "at_most", "id": rule_id, "purpose": "validity", "metric": metric,
            "candidates": "r5_control", "threshold": threshold}
def retention(prefix, candidates):
    return [
        floor(f"{prefix}1", "hypothesis", "reasoning.iid.chain", candidates, 0.99),
        floor(f"{prefix}2", "hypothesis", "reasoning.iid.add", candidates, 0.99),
        floor(f"{prefix}3", "hypothesis", "reasoning.iid.reverse", candidates, 0.99),
        floor(f"{prefix}4", "hypothesis", "agreement.all", candidates, 0.99),
        {"kind": "not_worse", "id": f"{prefix}5", "purpose": "hypothesis", "metric": "english_test.bits_per_byte",
         "candidates": candidates, "reference": ["r4"], "margin": 0.01, "min_passing": 3},
    ]
protocol = {
    "format": "noetaryn.evaluation-protocol",
    "format_version": 1,
    "name": "r5",
    "description": "R5 (docs/experiments/backbone/R5.md): the hybrid backbone (Gated DeltaNet-2 and gated grouped-query attention, hierarchical recursion with learned halting, Attention Residuals, adaptive SwiGLU, Muon/AdamW) against R4's Transformer at matched parameters on R4's data, at R4's tokens and at R4's training FLOPs; length generalization of chains, reversal and addition, with retention checks; scored on the GPU.",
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
        "r4": {"description": "R4 seeds 1-3 (EXPERIMENTS.md E008), frozen Transformer with isolated trace steps", "slots": 3,
               "interface": trace, "training_shards": [shard("train.ntks")]},
        "r5": {"description": "R5 backbone seeds 1-3, R4's 8,000 steps of 128 sequences (matched parameters and tokens)", "slots": 3,
               "interface": trace, "training_shards": [shard("train.ntks")]},
        "r5_compute": {"description": "R5 backbone seeds 1-3, trained for R4's training FLOPs (matched parameters and compute)", "slots": 3,
                       "interface": trace, "training_shards": [shard("train.ntks")]},
        "r5_control": {"description": "R5 backbone label-shuffled control, seed 1, R4's 8,000 steps", "slots": 1,
                       "interface": trace, "training_shards": [shard("control-train.ntks")]},
    },
    "rules": [
        exceeds("H1", "reasoning.ood_3.chain", "r5"),
        exceeds("H2", "reasoning.ood_1.reverse", "r5"),
        exceeds("H3", "reasoning.ood_1.add", "r5"),
        exceeds("C1", "reasoning.ood_3.chain", "r5_compute"),
        exceeds("C2", "reasoning.ood_1.reverse", "r5_compute"),
        exceeds("C3", "reasoning.ood_1.add", "r5_compute"),
        *retention("K", "r5"),
        *retention("KC", "r5_compute"),
        ceiling("V1", "reasoning.iid.reverse", 0.05),
        ceiling("V2", "reasoning.iid.add", 0.05),
        ceiling("V3", "reasoning.iid.chain", 0.15),
        floor("V4", "validity", "reasoning.iid.chain", "r4", 0.99),
    ],
}
json.dump(protocol, sys.stdout, indent=1)
sys.stdout.write("\n")
PY
