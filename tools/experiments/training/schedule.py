# SPDX-License-Identifier: Apache-2.0
"""The registered decision rules of SCHEDULE-1, both parts.

Reads one JSON file of the finished runs' scores and prints every rule's
result and the outcome, as docs/experiments/training/SCHEDULE-1.md fixes them
before any run.

Scores:
- part1: {"runs": [{"arm": "cosine" or "wsd", "seed", "steps", "tokens",
  "bits_per_byte", "losses": {step: training loss} of the shared warmup}]},
  seeds 17 to 26;
- part2: {"stable": whole hold-out bits per byte of the stable checkpoint,
  "runs": [{"arm": "control" or a candidate branch, "seed", "steps",
  "tokens", "whole", "branches": {name: {"documents", "bits_per_byte"}}}]},
  seeds 1 to 3.

Exits 0 with the verdict, or 2 when the scores do not describe the runs.
"""

import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verdict import MIN_DOCUMENTS, ScoresError, beats, by_arm, mean, spread

SCHEDULE_SEEDS = list(range(17, 27))
SCHEDULE_STEPS = 1500
MARGIN = 0.000618
# The one-sided 99% quantile of Student's t with 9 degrees of freedom.
T_99 = 2.821
ANNEAL_SEEDS = [1, 2, 3]
ANNEAL_SHARE = 0.30


def part1(scores):
    arms = by_arm(scores, ["cosine", "wsd"], SCHEDULE_SEEDS)
    runs = arms["cosine"] + arms["wsd"]
    d = [w["bits_per_byte"] - c["bits_per_byte"] for c, w in zip(arms["cosine"], arms["wsd"])]
    m = mean(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
    upper = m + T_99 * sd / math.sqrt(len(d))
    rules = {
        "W1": upper < MARGIN,
        "V1": all(r["steps"] == SCHEDULE_STEPS for r in runs) and len({r["tokens"] for r in runs}) == 1,
        "V2": all(c["losses"] == w["losses"] and c["losses"] for c, w in zip(arms["cosine"], arms["wsd"])),
    }
    rules["W2"] = rules["W1"] and upper < 0
    valid = rules["V1"] and rules["V2"]
    outcome = "wsd" if valid and rules["W1"] else "cosine"
    return {"comparison": "SCHEDULE-1 part 1", "valid": valid, "rules": rules, "differences": d,
            "mean": m, "upper_bound": upper, "margin": MARGIN, "outcome": outcome}


def part2(scores):
    names = sorted({r.get("arm") for r in scores.get("runs", [])} - {"control"})
    arms = by_arm(scores, ["control", *names], ANNEAL_SEEDS)
    runs = [r for arm in arms.values() for r in arm]
    branches = sorted(runs[0]["branches"])
    if any(sorted(r["branches"]) != branches for r in runs):
        raise ScoresError("every anneal is scored on the same branches")
    kept = [n for n in branches if runs[0]["branches"][n]["documents"] >= MIN_DOCUMENTS]

    def whole(arm):
        return [r["whole"] for r in arms[arm]]

    def branch(arm, name):
        return [r["branches"][name]["bits_per_byte"] for r in arms[arm]]

    def retained(arm):
        return all(mean(branch(arm, n)) <= mean(branch("control", n)) + spread(branch("control", n)) for n in kept)

    valid = len({(r["steps"], r["tokens"]) for r in runs}) == 1 and all(w < scores["stable"] for w in whole("control"))
    candidates = {c: {"A1": beats(whole(c), whole("control")), "K": retained(c)} for c in names}
    adopted = [c for c, rules in candidates.items() if valid and rules["A1"] and rules["K"]]
    shares = {c: ANNEAL_SHARE / len(adopted) for c in adopted}
    return {"comparison": "SCHEDULE-1 part 2", "valid": valid, "candidates": candidates, "branches": kept,
            "outcome": {"adopted": adopted, "shares": shares}}


PARTS = {"part1": part1, "part2": part2}


def main(argv):
    if len(argv) != 3 or argv[1] not in PARTS:
        print(f"usage: schedule.py {{{','.join(PARTS)}}} SCORES.json", file=sys.stderr)
        return 2
    try:
        with open(argv[2], encoding="utf-8") as f:
            verdict = PARTS[argv[1]](json.load(f))
    except (ScoresError, KeyError, TypeError, ValueError, OSError) as e:
        print(f"schedule: {e}", file=sys.stderr)
        return 2
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
