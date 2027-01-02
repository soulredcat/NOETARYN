# SPDX-License-Identifier: Apache-2.0
"""The registered decision rules of MIXTURE-1 and TIERS-1.

Reads one JSON file of the finished runs' scores and prints every rule's
result and the outcome. The rules are those of
docs/experiments/training/MIXTURE-1.md and TIERS-1.md, fixed here before any
run. "Beats" is complete separation: the worst of one arm's three seeds is
better (lower bits per byte) than the best of the other's.

Scores: {"runs": [{"arm", "seed", "steps", "windows", "tokens", ...}]}, with
- MIXTURE-1: "branches" {name: {"documents", "bits_per_byte"}} and
  "untrained" {name: bits per byte} of the untrained model of that seed;
- TIERS-1: "whole" and "tiers" {"standard", "high", "top"} in bits per byte,
  and "epochs", the most epochs it repeated of its selection.

Exits 0 with the verdict, or 2 when the scores do not describe the runs.
"""

import json
import sys

SEEDS = [1, 2, 3]
MIN_DOCUMENTS = 200
MIXTURE_ARMS = ["natural", "stratified", "progress"]
MIXTURE_STEPS, MIXTURE_WINDOWS = 8000, 8000 * 32
TIER_ARMS = ["all", "high", "top"]
MAX_EPOCHS = 4.0


class ScoresError(Exception):
    """The scores are not the complete, consistent runs of the comparison."""


def beats(a, b):
    return max(a) < min(b)


def mean(values):
    return sum(values) / len(values)


def spread(values):
    return max(values) - min(values)


def by_arm(scores, arms, seeds=SEEDS):
    runs = scores.get("runs")
    if not isinstance(runs, list):
        raise ScoresError("scores need a list of runs")
    grouped = {arm: {} for arm in arms}
    for run in runs:
        arm, seed = run.get("arm"), run.get("seed")
        if arm not in grouped or seed not in seeds or seed in grouped[arm]:
            raise ScoresError(f"unexpected or repeated run {arm!r} seed {seed!r}")
        grouped[arm][seed] = run
    if any(sorted(found) != seeds for found in grouped.values()):
        raise ScoresError(f"every arm needs seeds {seeds}")
    return {arm: [grouped[arm][s] for s in seeds] for arm in arms}


def mixture(scores):
    arms = by_arm(scores, MIXTURE_ARMS)
    runs = [r for arm in MIXTURE_ARMS for r in arms[arm]]
    names = sorted(runs[0]["branches"])
    if any(sorted(r["branches"]) != names for r in runs):
        raise ScoresError("every run is scored on the same branches")
    counts = {n: runs[0]["branches"][n]["documents"] for n in names}
    if any(r["branches"][n]["documents"] != counts[n] for r in runs for n in names):
        raise ScoresError("every run is scored on the same documents")
    kept = [n for n in names if counts[n] >= MIN_DOCUMENTS]
    if not kept:
        raise ScoresError(f"no branch has {MIN_DOCUMENTS} documents")

    def branch(arm, name):
        return [r["branches"][name]["bits_per_byte"] for r in arms[arm]]

    def overall(arm):
        return [mean([r["branches"][n]["bits_per_byte"] for n in kept]) for r in arms[arm]]

    retained = {n: mean(branch("progress", n)) <= mean(branch("stratified", n)) + spread(branch("stratified", n)) for n in kept}
    rules = {
        "P1": beats(overall("progress"), overall("stratified")),
        "P2": beats(overall("progress"), overall("natural")),
        "R": all(retained.values()),
        "S1": beats(overall("stratified"), overall("natural")),
        "V1": all(r["steps"] == MIXTURE_STEPS and r["windows"] == MIXTURE_WINDOWS for r in runs),
        "V2": len({r["tokens"] for r in runs}) == 1,
        "V3": all(m < mean([r["untrained"][n] for n in kept]) for m, r in zip(overall("natural"), arms["natural"])),
    }
    valid = rules["V1"] and rules["V2"] and rules["V3"]
    if valid and rules["P1"] and rules["P2"] and rules["R"]:
        outcome = "progress"
    elif valid and rules["S1"]:
        outcome = "stratified"
    else:
        outcome = "none"
    means = {arm: overall(arm) for arm in MIXTURE_ARMS}
    excluded = [n for n in names if n not in kept]
    return {"comparison": "MIXTURE-1", "valid": valid, "rules": rules, "retained": retained, "branches": kept,
            "excluded": excluded, "mean_over_branches": means, "outcome": outcome}


def tiers(scores):
    arms = by_arm(scores, TIER_ARMS)
    runs = [r for arm in TIER_ARMS for r in arms[arm]]

    def whole(arm):
        return [r["whole"] for r in arms[arm]]

    def standard(arm):
        return [r["tiers"]["standard"] for r in arms[arm]]

    def kept(arm):
        return mean(standard(arm)) <= mean(standard("all")) + spread(standard("all"))

    rules = {
        "T1": beats(whole("top"), whole("all")),
        "T2": beats(whole("high"), whole("all")),
        "T3": beats(whole("top"), whole("high")),
        "K_top": kept("top"),
        "K_high": kept("high"),
        "V1": len({(r["steps"], r["tokens"]) for r in runs}) == 1,
        "V2": all(r["epochs"] <= MAX_EPOCHS for r in runs),
    }
    valid = rules["V1"] and rules["V2"]
    if valid and rules["T1"] and rules["T3"] and rules["K_top"]:
        outcome = "tier=top"
    elif valid and rules["T2"] and rules["K_high"]:
        outcome = "tier=high,top"
    else:
        outcome = "whole tree"
    return {"comparison": "TIERS-1", "valid": valid, "rules": rules,
            "whole": {arm: whole(arm) for arm in TIER_ARMS}, "outcome": outcome}


COMPARISONS = {"mixture-1": mixture, "tiers-1": tiers}


def main(argv):
    if len(argv) != 3 or argv[1] not in COMPARISONS:
        print(f"usage: verdict.py {{{','.join(COMPARISONS)}}} SCORES.json", file=sys.stderr)
        return 2
    try:
        with open(argv[2], encoding="utf-8") as f:
            verdict = COMPARISONS[argv[1]](json.load(f))
    except (ScoresError, KeyError, TypeError, ValueError, OSError) as e:
        print(f"verdict: {e}", file=sys.stderr)
        return 2
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
