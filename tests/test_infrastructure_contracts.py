# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools.hardware_inventory import inventory

ROOT = Path(__file__).resolve().parents[1]

class InfrastructureContracts(unittest.TestCase):
    def test_storage_contract(self):
        contract = json.loads((ROOT / 'contracts/storage-v1.json').read_text())
        self.assertEqual(contract['catalog'], 'postgresql')
        self.assertEqual(contract['logical_object_identity']['algorithm'], 'sha256')
        self.assertTrue(contract['logical_object_identity']['immutable'])
        self.assertEqual(contract['checkpoint']['weights'], 'safetensors')

    def test_owner_budget_is_not_unlimited(self):
        config = json.loads((ROOT / 'OWNER_INPUTS.template.json').read_text())
        self.assertIsNone(config['owner_approval_reference'])
        self.assertIsNone(config['job_budget']['gpu_hours'])
        self.assertFalse(config['network_allowed'])
        self.assertFalse(config['publication_allowed'])

    def test_inventory_without_gpu_tool(self):
        with tempfile.TemporaryDirectory() as root, patch('tools.hardware_inventory.shutil.which', return_value=None):
            report = inventory(root)
            self.assertEqual(report['schema_version'], 1)
            self.assertGreater(report['filesystem']['total_bytes'], 0)
            self.assertEqual(report['gpu']['rows'], [])
            self.assertTrue(report['limitations'])

if __name__ == '__main__':
    unittest.main()
