# SPDX-License-Identifier: Apache-2.0
"""The registered decision rules of MIXTURE-1, TIERS-1 and SCHEDULE-1 on generated scores."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/experiments/training"))
from verdict import ScoresError, beats, mixture, tiers
from schedule import part1, part2

BRANCHES = {"subject=physics": 800, "subject=chemistry": 400, "subject=tiny": 50}


def mixture_runs(means, steps=8000, untrained=9.0, physics=None):
    """Runs whose every branch scores the arm's value plus a seed offset."""
    runs = []
    for arm, value in means.items():
        for seed in (1, 2, 3):
            offset = 0.01 * seed
            branches = {n: {"documents": d, "bits_per_byte": value + offset} for n, d in BRANCHES.items()}
            if physics and arm in physics:
                branches["subject=physics"]["bits_per_byte"] = physics[arm] + offset
            runs.append({"arm": arm, "seed": seed, "steps": steps, "windows": 8000 * 32, "tokens": 131072000,
                         "branches": branches, "untrained": {n: untrained for n in BRANCHES}})
    return {"runs": runs}


def tier_runs(whole, standard, epochs=1.0):
    runs = []
    for arm in ("all", "high", "top"):
        for seed in (1, 2, 3):
            offset = 0.01 * seed
            runs.append({"arm": arm, "seed": seed, "steps": 8000, "windows": 256000, "tokens": 131072000, "epochs": epochs,
                         "whole": whole[arm] + offset, "tiers": {"standard": standard[arm] + offset, "high": 1.0, "top": 1.0}})
    return {"runs": runs}


class VerdictTests(unittest.TestCase):
    def test_beats_is_complete_separation(self):
        self.assertTrue(beats([1.0, 1.1, 1.2], [1.3, 1.4, 1.5]))
        self.assertFalse(beats([1.0, 1.1, 1.3], [1.3, 1.4, 1.5]))

    def test_progress_becomes_the_default_only_when_it_wins_and_keeps_every_field(self):
        verdict = mixture(mixture_runs({"natural": 1.5, "stratified": 1.4, "progress": 1.2}))
        self.assertEqual(verdict["outcome"], "progress")
        self.assertEqual(verdict["excluded"], ["subject=tiny"], "a branch under 200 documents is left out")
        worse_physics = mixture_runs({"natural": 1.5, "stratified": 1.4, "progress": 1.2}, physics={"progress": 1.6})
        verdict = mixture(worse_physics)
        self.assertFalse(verdict["rules"]["R"])
        self.assertEqual(verdict["outcome"], "stratified", "retention fails, and stratified beats natural")

    def test_overlapping_seeds_decide_nothing(self):
        verdict = mixture(mixture_runs({"natural": 1.40, "stratified": 1.39, "progress": 1.38}))
        self.assertTrue(verdict["valid"])
        self.assertEqual(verdict["outcome"], "none")

    def test_an_invalid_comparison_accepts_no_rule(self):
        self.assertEqual(mixture(mixture_runs({"natural": 1.5, "stratified": 1.4, "progress": 1.2}, steps=7999))["outcome"], "none")
        self.assertEqual(mixture(mixture_runs({"natural": 1.5, "stratified": 1.4, "progress": 1.2}, untrained=1.0))["outcome"], "none")

    def test_incomplete_or_inconsistent_scores_are_refused(self):
        scores = mixture_runs({"natural": 1.5, "stratified": 1.4, "progress": 1.2})
        with self.assertRaises(ScoresError):
            mixture({"runs": scores["runs"][:-1]})
        scores["runs"][0]["branches"]["subject=physics"]["documents"] = 799
        with self.assertRaises(ScoresError):
            mixture(scores)

    def test_the_top_tier_needs_to_beat_both_and_keep_ordinary_text(self):
        self.assertEqual(tiers(tier_runs({"all": 1.5, "high": 1.4, "top": 1.2}, {"all": 1.6, "high": 1.6, "top": 1.6}))["outcome"], "tier=top")
        verdict = tiers(tier_runs({"all": 1.5, "high": 1.4, "top": 1.2}, {"all": 1.6, "high": 1.6, "top": 1.9}))
        self.assertFalse(verdict["rules"]["K_top"])
        self.assertEqual(verdict["outcome"], "tier=high,top")
        self.assertEqual(tiers(tier_runs({"all": 1.5, "high": 1.4, "top": 1.2}, {"all": 1.6, "high": 1.6, "top": 1.6}, epochs=4.5))["outcome"], "whole tree")

    def test_wsd_becomes_the_default_only_within_the_margin(self):
        def runs(shift, losses=None):
            out = []
            for i, seed in enumerate(range(17, 27)):
                base = 0.7620 + 0.0005 * (i % 3)
                for arm, value in (("cosine", base), ("wsd", base + shift + 0.0002 * (i % 2))):
                    out.append({"arm": arm, "seed": seed, "steps": 1500, "tokens": 24576000, "bits_per_byte": value,
                                "losses": (losses or {}).get(arm, {"0": 5.6, "50": 3.1})})
            return {"runs": out}

        verdict = part1(runs(0.0))
        self.assertEqual((verdict["outcome"], verdict["rules"]["W2"]), ("wsd", False))
        self.assertTrue(part1(runs(-0.001))["rules"]["W2"], "a clearly better schedule is superior")
        self.assertEqual(part1(runs(0.0008))["outcome"], "cosine", "beyond the margin")
        verdict = part1(runs(0.0, losses={"wsd": {"0": 5.6, "50": 3.2}}))
        self.assertEqual((verdict["valid"], verdict["outcome"]), (False, "cosine"), "the warmups differ")
        with self.assertRaises(ScoresError):
            part1({"runs": runs(0.0)["runs"][:-1]})

    def test_a_decay_phase_candidate_needs_to_beat_the_control_and_keep_every_branch(self):
        def anneals(values, stable=1.5, physics=None):
            out = []
            for arm, value in values.items():
                for seed in (1, 2, 3):
                    offset = 0.01 * seed
                    branches = {n: {"documents": d, "bits_per_byte": value + offset} for n, d in BRANCHES.items()}
                    if physics and arm in physics:
                        branches["subject=physics"]["bits_per_byte"] = physics[arm] + offset
                    out.append({"arm": arm, "seed": seed, "steps": 400, "tokens": 6553600, "whole": value + offset, "branches": branches})
            return {"stable": stable, "runs": out}

        verdict = part2(anneals({"control": 1.40, "tier=top": 1.30, "subject=physics": 1.39}))
        self.assertEqual(verdict["outcome"], {"adopted": ["tier=top"], "shares": {"tier=top": 0.30}})
        verdict = part2(anneals({"control": 1.40, "tier=top": 1.30}, physics={"tier=top": 1.60}))
        self.assertEqual(verdict["outcome"]["adopted"], [], "a candidate that worsens a branch")
        self.assertEqual(part2(anneals({"control": 1.40, "tier=top": 1.30}, stable=1.40))["outcome"]["adopted"], [], "the control did not decay")


if __name__ == "__main__":
    unittest.main()
