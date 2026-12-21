#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the owner-approved, pre-registered B1 packed dialogue experiment."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from dialogue_job import DialogueJob
from job import JobError, read_json, write_json
from monitor import get_events, last_event
from recovery import State, recover_checkpoint
from run_base import Supervisor


def supervised_positions(job, events, through):
    counts = {}
    for event in events:
        if event["event"] != "step" or event["step"] > through:
            continue
        step, count = event["step"], event.get("supervised_tokens")
        if not isinstance(count, int) or not 0 < count <= job.training["batch"] * job.model["ctx"]:
            raise JobError("invalid assistant-target count in dialogue log")
        if step in counts and counts[step] != count:
            raise JobError("replayed dialogue step has different supervision")
        counts[step] = count
    if len(counts) != through:
        raise JobError("dialogue checkpoint lacks complete per-step target accounting")
    return sum(counts.values())


def complete_dialogue(job, state, info):
    if info is None or info["step"] != job.steps:
        return False
    events = get_events(job, recover=True)
    loss, valid = (last_event(events, kind) for kind in ("step", "valid"))
    if loss is None or valid is None or loss["step"] != job.steps or valid["step"] != job.steps:
        raise JobError("the dialogue checkpoint lacks complete final metrics")
    metrics = valid["english_valid"]
    baseline = job.plan["base_assistant_validation"]
    if any(metrics[key] != baseline[key] for key in ("documents", "bytes")):
        raise JobError("the dialogue validation split differs from the frozen base")
    job.inspect_checkpoint(info)
    supervised = supervised_positions(job, events, job.steps)
    if job.summary.exists():
        summary = read_json(job.summary)
        job.verify_config(summary["run"]["train_config"])
        if (summary["final_step"] != job.steps or summary["parameters"] != job.plan["parameters"] or
                summary["checkpoint_sha256"] != info["sha256"] or summary["final_valid"] != metrics or
                summary["final_train_loss"] != loss["loss"] or
                summary["supervised_tokens"] != supervised - supervised_positions(job, events, summary["start_step"])):
            raise JobError("final dialogue summary differs from the checkpoint or log")
    result = {"format": "noetaryn.b1-dialogue-completion", "format_version": 1, "plan_sha256": job.digest,
              "checkpoint": info, "positions": job.positions, "supervised_positions": supervised,
              "final_train_loss": loss["loss"], "final_valid": metrics, "summary_present": job.summary.exists(),
              "attempts": state.data["attempts"], "elapsed_seconds": state.data["elapsed_seconds"], "finished_unix": time.time()}
    write_json(job.artifacts / "completion.json", result)
    state.data["status"] = "complete"
    state.event("complete", checkpoint=info)
    return True


class DialogueSupervisor(Supervisor):
    def run(self):
        job, state = self.job, self.state
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, self.interrupt)
        while not self.interrupted:
            job.preflight()
            info = recover_checkpoint(job, state)
            if complete_dialogue(job, state, info):
                return 0
            if not self.await_capacity():
                break
            status = self.watch(info)
            info = recover_checkpoint(job, state)
            if complete_dialogue(job, state, info):
                return 0
            if self.interrupted:
                break
            start = info["step"] if info else 0
            err = job.artifacts / f"attempt-{state.data['attempts']}.stderr"
            if (status > 0 and not (job.run_dir / f"run-from-{start}.json").exists() and
                    b"CUDA_ERROR_OUT_OF_MEMORY" in err.read_bytes()):
                state.event("startup_capacity_refusal", resume_step=start)
                time.sleep(min(30, max(0, state.remaining() - 20)))
                continue
            if status not in (-signal.SIGTERM, -signal.SIGINT, -signal.SIGHUP):
                raise JobError(f"dialogue training exited without the final checkpoint (status {status})")
            state.event("recoverable_interruption", resume_step=start)
            time.sleep(min(5, max(0, state.remaining())))
        state.data["status"] = "interrupted"
        state.event("supervisor_interrupted")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("--check", action="store_true", help="verify the registered inputs without starting training")
    args = parser.parse_args()
    os.umask(0o077)
    job = DialogueJob(args.private_root)
    with (job.artifacts / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("B1 dialogue supervisor already owns the job lock", file=sys.stderr)
            return 78
        if (job.artifacts / "completion.json").exists() or (job.artifacts / "terminal-stop.json").exists():
            return 0
        if args.check:
            job.preflight()
            return 0
        state = State(job)
        supervisor = DialogueSupervisor(job, state)
        try:
            return supervisor.run()
        except (JobError, KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
            supervisor.stop_child()
            state.data["status"] = "terminal_stop"
            write_json(job.artifacts / "terminal-stop.json", {"plan_sha256": job.digest, "unix_time": time.time(),
                       "reason": str(error), "attempts": state.data["attempts"], "checkpoint": state.data["verified_checkpoint"]})
            state.event("terminal_stop", reason=str(error))
            print(f"B1 dialogue terminal stop: {error}", file=sys.stderr)
            return 78


if __name__ == "__main__":
    sys.exit(main())
