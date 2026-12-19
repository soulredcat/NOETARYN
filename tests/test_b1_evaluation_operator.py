# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/evaluator'))
from b1_evaluate import submissions


class ConversationSubmissions(unittest.TestCase):
    def test_fixed_slots_base_lineage_and_unique_checkpoints(self):
        protocol = {'roles': {'base': {'slots': 1}, 'dialogue': {'slots': 1, 'base_role': 'base'}}}
        with tempfile.TemporaryDirectory() as root:
            private = Path(root)
            (private / 'base.safetensors').write_bytes(b'base fixture')
            (private / 'tuned.safetensors').write_bytes(b'tuned fixture')
            base = {'role': 'base', 'label': 'base-1', 'checkpoint': 'base.safetensors'}
            tuned = {'role': 'dialogue', 'label': 'tuned-1', 'checkpoint': 'tuned.safetensors'}
            result = submissions(private, protocol, [base, tuned])
            self.assertEqual([r[0] for r in result], ['base', 'dialogue'])
            self.assertNotEqual(result[0][3], result[1][3])
            with self.assertRaises(ValueError):
                submissions(private, protocol, [base])
            with self.assertRaises(ValueError):
                submissions(private, protocol, [tuned, base])
            with self.assertRaises(ValueError):
                submissions(private, protocol, [base, {**tuned, 'label': 'base-1'}])
            with self.assertRaises(ValueError):
                submissions(private, protocol, [base, {**tuned, 'checkpoint': 'base.safetensors'}])

    def test_refuses_checkpoint_outside_private_root(self):
        protocol = {'roles': {'base': {'slots': 1}}}
        with tempfile.TemporaryDirectory() as root:
            outer = Path(root)
            private = outer / 'private'
            private.mkdir()
            (outer / 'outside.safetensors').write_bytes(b'outside')
            with self.assertRaises(ValueError):
                submissions(private, protocol, [{'role': 'base', 'label': 'base-1', 'checkpoint': '../outside.safetensors'}])


if __name__ == '__main__':
    unittest.main()
