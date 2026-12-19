# SPDX-License-Identifier: Apache-2.0
"""Test B1 recovery and hardware limits without private training artifacts."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/experiments/b1"))
from job import Job, JobError
from monitor import get_events, limit_violation
from recovery import State, recover_checkpoint, verify_receipt


class BaseSupervisorTests(unittest.TestCase):
    def test_resource_limits(self):
        limits = {"max_temperature_c": 93, "min_host_available_bytes": 10, "min_disk_available_bytes": 20}
        sample = {"temperature_c": 70, "thermal_slowdown": "Not Active", "power_brake": "Not Active",
                  "gpu_recovery_action": "None", "host_available_bytes": 100, "disk_available_bytes": 100}
        self.assertIsNone(limit_violation(sample, limits))
        for key, value in {"temperature_c": 93, "thermal_slowdown": "Active", "power_brake": "Active",
                           "gpu_recovery_action": "Reset", "host_available_bytes": 9, "disk_available_bytes": 19}.items():
            with self.subTest(key=key):
                self.assertIsNotNone(limit_violation({**sample, key: value}, limits))

    def test_partial_log_recovery_preserves_completed_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job = SimpleNamespace(log=root / "log.jsonl", artifacts=root, steps=3)
            event = {"event": "step", "step": 1, "loss": 2.0, "grad_norm": 1.0, "lr": 0.001, "tokens_per_second": 42}
            complete = json.dumps(event).encode() + b"\n"
            partial = b'{"event":"checkpoint"'
            job.log.write_bytes(complete + partial)
            self.assertEqual(get_events(job), [event])
            self.assertEqual(job.log.read_bytes(), complete + partial)
            self.assertEqual(get_events(job, recover=True), [event])
            self.assertEqual(job.log.read_bytes(), complete)
            self.assertEqual((root / "partial-log-tails.bin").read_bytes(), partial + b"\n")
            job.log.write_text(json.dumps({**event, "loss": None}) + "\n")
            with self.assertRaises(JobError):
                get_events(job)

    def test_checkpoint_identity_and_orphan_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job = Job.__new__(Job)
            job.artifacts, job.log, job.checkpoint = root, root / "log.jsonl", root / "checkpoint.safetensors"
            job.digest, job.steps = "plan", 5000
            job.limits = {"max_seconds": 100, "max_attempts": 2}
            job.verify_config, job.inspect_checkpoint = Mock(), Mock()
            metadata = {"format": "noetaryn.g1-checkpoint", "format_version": "3", "step": "2500", "train_config": "{}"}
            header = json.dumps({"__metadata__": metadata}).encode()
            raw = len(header).to_bytes(8, "little") + header + b"generated fixture"
            job.checkpoint.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            state = State(job)
            info = recover_checkpoint(job, state)
            self.assertEqual(info, {"step": 2500, "sha256": digest, "bytes": len(raw)})
            job.inspect_checkpoint.assert_called_once_with(info)
            self.assertEqual(State(job).data["verified_checkpoint"], info)
            receipt = {"event": "checkpoint", "step": 2500, "sha256": digest}
            verify_receipt(job, state, receipt)
            with self.assertRaises(JobError):
                verify_receipt(job, state, {**receipt, "sha256": "0" * 64})
            job.checkpoint.write_bytes(raw + b"changed")
            with self.assertRaises(JobError):
                recover_checkpoint(job, state)

    def test_budget_persists_across_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            job = SimpleNamespace(artifacts=Path(folder), digest="plan", limits={"max_seconds": 60, "max_attempts": 2})
            state = State(job)
            deadline = state.data["deadline_unix"]
            state.begin_attempt(None)
            restarted = State(job)
            self.assertEqual(restarted.data["deadline_unix"], deadline)
            self.assertLessEqual(restarted.remaining(), 60)
            restarted.begin_attempt(None)
            with self.assertRaises(JobError):
                restarted.begin_attempt(None)
            with self.assertRaises(JobError):
                State(SimpleNamespace(**{**vars(job), "digest": "changed"}))


if __name__ == "__main__":
    unittest.main()
