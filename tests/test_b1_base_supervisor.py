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
from dialogue_job import DialogueJob
from monitor import get_events, limit_violation
from recovery import State, recover_checkpoint, verify_receipt
from report_base import telemetry
from run_dialogue import supervised_positions


class BaseSupervisorTests(unittest.TestCase):
    def test_dialogue_exact_supervision_with_replay(self):
        job = SimpleNamespace(training={"batch": 2}, model={"ctx": 32})
        first = {"event": "step", "step": 1, "supervised_tokens": 23}
        second = {"event": "step", "step": 2, "supervised_tokens": 31}
        self.assertEqual(supervised_positions(job, [first, second, first, second], 2), 54)
        self.assertEqual(supervised_positions(job, [first, second], 1), 23)
        self.assertEqual(supervised_positions(job, [first, second], 0), 0)
        for events in ([first], [first, second, {**second, "supervised_tokens": 30}],
                       [first, {**second, "supervised_tokens": 65}]):
            with self.assertRaises(JobError):
                supervised_positions(job, events, 2)

    def test_dialogue_checkpoint_binds_frozen_parent_and_packing(self):
        with tempfile.TemporaryDirectory() as folder:
            job = DialogueJob.__new__(DialogueJob)
            job.checkpoint = Path(folder) / "checkpoint.safetensors"
            job.model, job.steps = {"ctx": 32}, 8
            job.training = {"batch": 4, "micro_batch": 2, "validation_sequences": 1, "warmup": 1,
                            "log_every": 1, "eval_every": 2, "checkpoint_every": 2, "valid_per_million": 1000,
                            "lr": 0.00003, "min_lr": 0.000003, "weight_decay": 0.1, "grad_clip": 1.0}
            job.plan = {"seed": 14, "tokenizer": "tokenizer", "token_manifest": "tokens", "base_checkpoint_sha256": "base"}
            config = {"model": job.model, "seed": 14, "steps": 8, "batch_sequences": 4, "micro_batch": 2,
                      "validation_sequences": 1, "warmup_steps": 1, "log_every": 1, "eval_every": 2,
                      "checkpoint_every": 2, "tokenizer": "tokenizer", "corpus": {"token_manifest": "tokens", "valid_per_million": 1000},
                      "dialogue_base": "base", "dialogue_packing": "best_fit_v1", "lr": 0.00003, "min_lr": 0.000003,
                      "weight_decay": 0.1, "grad_clip": 1.0, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8}
            def checkpoint(config, version):
                header = json.dumps({"__metadata__": {"format": "noetaryn.g1-checkpoint", "format_version": version,
                                    "step": "2", "train_config": json.dumps(config)}}).encode()
                job.checkpoint.write_bytes(len(header).to_bytes(8, "little") + header + b"fixture")
            checkpoint(config, "4")
            self.assertEqual(job.checkpoint_info()["step"], 2)
            for changed, version in (({**config, "dialogue_base": "wrong"}, "4"), (config, "3"),
                                     ({**config, "dialogue_packing": None}, "4")):
                checkpoint(changed, version)
                with self.assertRaises(JobError):
                    job.checkpoint_info()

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

    def test_resource_aggregate_keeps_attempts_and_excludes_gaps(self):
        with tempfile.TemporaryDirectory() as folder:
            job = SimpleNamespace(artifacts=Path(folder), limits={"sample_seconds": 10})
            sample = {"attempt": 1, "unix_time": 10, "process_cpu_seconds": 1, "power_watts": 100,
                      "process_vram_bytes": 1000, "peak_rss_bytes": 2000, "gpu_utilization_percent": 90,
                      "temperature_c": 65, "host_available_bytes": 3000, "disk_available_bytes": 4000}
            records = [sample, {**sample, "unix_time": 20, "process_cpu_seconds": 5, "process_vram_bytes": 1100},
                       {**sample, "attempt": 2, "unix_time": 90, "process_cpu_seconds": 2, "peak_rss_bytes": 2100},
                       {**sample, "attempt": 2, "unix_time": 100, "process_cpu_seconds": 4}]
            (job.artifacts / "resources.jsonl").write_text("".join(json.dumps(s) + "\n" for s in records))
            result = telemetry(job)
            self.assertEqual(result["samples"], 4)
            self.assertEqual(result["sampled_peak_process_vram_bytes"], 1100)
            self.assertEqual(result["observed_peak_process_rss_bytes"], 2100)
            self.assertEqual(result["sampled_process_cpu_seconds"], 9)
            self.assertEqual(result["observed_device_power_seconds"], 20)
            self.assertAlmostEqual(result["observed_device_energy_kwh"], 2000 / 3600000)


if __name__ == "__main__":
    unittest.main()
