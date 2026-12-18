# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from tools.evaluator.receipts import select_receipt, validate_log


def envelope(kind, **body):
    statement = json.dumps({"kind": kind, **body})
    return json.dumps({"statement": statement, "signature": "fixture"}).encode() + b"\n"


class ReceiptSelection(unittest.TestCase):
    def test_selects_exact_operation(self):
        first = envelope("exclude", exposure={"shard_sha256": "first"})
        second = envelope("exclude", exposure={"shard_sha256": "second"})
        score = envelope("score", role="r4", label="r4-seed1")
        log = first + second + score
        self.assertEqual(select_receipt(log, "exclude", [("exposure.shard_sha256", "second")]), second)
        self.assertEqual(select_receipt(log, "score", [("role", "r4"), ("label", "r4-seed1")]), score)
        self.assertIsNone(select_receipt(log, "score", [("role", "r3")]))
        self.assertIsNone(select_receipt(log, "decision"))

    def test_duplicate_single_use_operation_refused(self):
        receipt = envelope("seal")
        with self.assertRaises(ValueError):
            select_receipt(receipt + receipt, "seal")

    def test_log_requires_one_subject_and_contiguous_sequence(self):
        first = envelope("declare", sequence=1, evaluator={"binary_sha256": "installed"})
        second = envelope("seal", sequence=2, evaluator={"binary_sha256": "installed"})
        wrong = envelope("seal", sequence=2, evaluator={"binary_sha256": "different"})
        fields = [("evaluator.binary_sha256", "installed")]
        validate_log(first + second, fields)
        with self.assertRaises(ValueError):
            validate_log(first + wrong, fields)
        with self.assertRaises(ValueError):
            validate_log(second, fields)

    def test_latest_pool_check(self):
        first = envelope("training-pool", sequence=1, training_pool={"training_pool_sha256": "pool"})
        second = envelope("training-pool", sequence=2, training_pool={"training_pool_sha256": "pool"})
        fields = [("training_pool.training_pool_sha256", "pool")]
        self.assertEqual(select_receipt(first + second, "training-pool", fields, latest=True), second)


if __name__ == "__main__":
    unittest.main()
