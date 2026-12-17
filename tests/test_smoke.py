# SPDX-License-Identifier: Apache-2.0
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from noetaryn.learner import AffineRule, TaskBank
from noetaryn.evaluation import digest, make_tasks, run_smoke

class ReferenceTests(unittest.TestCase):
    def test_fit(self):
        self.assertEqual(AffineRule.fit([(0, 3), (2, 7)]).predict(20), 43)

    def test_fractional(self):
        self.assertEqual(AffineRule.fit([(0, 0), (2, 1)]).predict(3), Fraction(3, 2))

    def test_invalid_examples(self):
        for rows in ([], [(0, 0)], [(1, 1), (1, 2)], [(0, 0), (1, 1), (2, 3)], [(True, 2), (1, 3)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                AffineRule.fit(rows)

    def test_task_retention(self):
        bank = TaskBank()
        bank.learn("a", [(1, 2), (2, 4)])
        bank.learn("b", [(1, 0), (2, -1)])
        self.assertEqual(bank.predict("a", 5), 10)
        self.assertEqual(bank.predict("b", 5), -4)
        with self.assertRaises(ValueError):
            bank.learn("a", [(0, 0), (1, 1)])
        with self.assertRaises(KeyError):
            bank.predict("unknown", 1)

    def test_split_disjoint(self):
        for task in make_tasks(42):
            self.assertFalse({x for x, _ in task.train} & {x for x, _ in task.test})

    def test_seeded_smoke(self):
        for seed in (0, 42, 97):
            with self.subTest(seed=seed):
                r = run_smoke(seed)
                self.assertTrue(r["passed"])
                self.assertEqual(r["candidate_correct"], r["test_count"])
                self.assertLess(r["control_correct"], r["candidate_correct"])
                self.assertTrue(r["retention_storage_check"])
                self.assertTrue(r["inconsistent_examples_rejected"])

    def test_deterministic_digest(self):
        r = run_smoke(42)
        self.assertEqual(r, run_smoke(42))
        self.assertNotEqual(r["sha256"], run_smoke(43)["sha256"])
        recorded = r.pop("sha256")
        self.assertEqual(recorded, digest(r))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "report.json"
            proc = subprocess.run([sys.executable, "-m", "noetaryn", "smoke", "--out", str(out)],
                                  capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(proc.stdout), json.loads(out.read_text()))
            self.assertEqual(json.loads(out.read_text()), run_smoke())
            self.assertEqual(list(out.parent.iterdir()), [out])

if __name__ == "__main__":
    unittest.main()
