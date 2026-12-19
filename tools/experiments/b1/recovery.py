# SPDX-License-Identifier: Apache-2.0
"""Reconcile checkpoint receipts and the durable B1 supervisor state."""

import time

from job import JobError, read_json, write_json
from monitor import append_json, get_events, last_event


class State:
    def __init__(self, job):
        self.job = job
        self.path = job.artifacts / "state.json"
        self.journal = job.artifacts / "supervisor.jsonl"
        now = time.time()
        self.data = read_json(self.path) if self.path.exists() else {
            "plan_sha256": job.digest, "started_unix": now,
            "deadline_unix": now + job.limits["max_seconds"], "attempts": 0,
            "elapsed_seconds": 0.0, "verified_checkpoint": None, "status": "registered"}
        if self.data["plan_sha256"] != job.digest:
            raise JobError("durable state was created for another plan")
        self.base_elapsed = self.data["elapsed_seconds"]
        self.started = time.monotonic()
        self.save()

    def remaining(self):
        elapsed = self.base_elapsed + time.monotonic() - self.started
        self.data["elapsed_seconds"] = elapsed
        return min(self.data["deadline_unix"] - time.time(), self.job.limits["max_seconds"] - elapsed)

    def save(self):
        self.remaining()
        write_json(self.path, self.data)

    def event(self, kind, **fields):
        append_json(self.journal, {"event": kind, "unix_time": time.time(), **fields})
        self.save()

    def begin_attempt(self, info):
        if self.remaining() <= 0:
            raise JobError("registered time budget exhausted")
        if self.data["attempts"] >= self.job.limits["max_attempts"]:
            raise JobError("registered recovery attempt budget exhausted")
        self.data["attempts"] += 1
        self.data["status"] = "running"
        self.event("attempt", attempt=self.data["attempts"], checkpoint=info)


def recover_checkpoint(job, state):
    events = get_events(job, recover=True)
    logged = last_event(events, "checkpoint")
    previous = state.data["verified_checkpoint"]
    if not job.checkpoint.exists():
        if logged is not None or previous is not None:
            raise JobError("a previously verified checkpoint is missing")
        return None
    info = job.checkpoint_info()
    for receipt in [logged, previous]:
        if receipt is not None and (info["step"] < receipt["step"] or
                                    (info["step"] == receipt["step"] and info["sha256"] != receipt["sha256"])):
            raise JobError("checkpoint regressed or differs from its verified receipt")
    if logged is None or info["step"] > logged["step"]:
        # Atomic replacement can precede emission of its receipt. The native
        # loader verifies every tensor, optimizer moment and config in that case.
        job.inspect_checkpoint(info)
        state.event("recovered_unlogged_checkpoint", checkpoint=info)
    state.data["verified_checkpoint"] = info
    state.save()
    return info


def verify_receipt(job, state, event):
    if event is None:
        return
    previous = state.data["verified_checkpoint"]
    if previous is not None:
        if event["step"] < previous["step"]:
            return  # A recovered checkpoint may be newer than the last emitted receipt.
        if event["step"] == previous["step"]:
            if event["sha256"] != previous["sha256"]:
                raise JobError("checkpoint receipt differs at an already verified step")
            return
    info = job.checkpoint_info(event)
    state.data["verified_checkpoint"] = info
    state.event("verified_checkpoint", checkpoint=info)


def complete(job, state, info):
    if info is None or info["step"] != job.steps:
        return False
    events = get_events(job, recover=True)
    loss = last_event(events, "step")
    valid = last_event(events, "valid")
    if loss is None or valid is None or loss["step"] != job.steps or valid["step"] != job.steps:
        raise JobError("the final checkpoint lacks complete final metrics")
    job.inspect_checkpoint(info)
    if job.summary.exists():
        summary = read_json(job.summary)
        job.verify_config(summary["run"]["train_config"])
        if (summary["final_step"] != job.steps or summary["parameters"] != job.plan["parameters"] or
                summary["checkpoint_sha256"] != info["sha256"] or summary["final_valid"] != valid["english_valid"] or
                summary["final_train_loss"] != loss["loss"]):
            raise JobError("final training summary differs from checkpoint and logged metrics")
    result = {"format": "noetaryn.b1-base-completion", "format_version": 1,
              "plan_sha256": job.digest, "checkpoint": info, "positions": job.positions,
              "final_train_loss": loss["loss"], "final_valid": valid["english_valid"],
              "summary_present": job.summary.exists(), "attempts": state.data["attempts"],
              "elapsed_seconds": state.data["elapsed_seconds"], "finished_unix": time.time()}
    write_json(job.artifacts / "completion.json", result)
    state.data["status"] = "complete"
    state.event("complete", checkpoint=info)
    return True
