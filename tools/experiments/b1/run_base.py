#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a pre-registered local B1 base job with bounded automatic recovery."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from job import Job, JobError, read_json, write_json
from monitor import append_json, get_events, last_event, limit_violation, resource_sample
from recovery import State, complete, recover_checkpoint, verify_receipt


class Supervisor:
    def __init__(self, job, state):
        self.job = job
        self.state = state
        self.interrupted = False
        self.child = None

    def interrupt(self, _signum, _frame):
        self.interrupted = True

    def stop_child(self):
        if self.child is None or self.child.poll() is not None:
            return
        self.child.terminate()
        try:
            self.child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()

    def await_capacity(self):
        job, state = self.job, self.state
        while not self.interrupted:
            if state.remaining() <= 20:
                raise JobError("registered time budget exhausted while waiting for device memory")
            sample = resource_sample(job, os.getpid())
            reason = limit_violation(sample, job.limits)
            if reason:
                raise JobError(reason)
            if sample["device_vram_free_bytes"] >= job.limits["min_start_vram_free_bytes"]:
                state.event("device_capacity_ready", free_bytes=sample["device_vram_free_bytes"])
                return True
            state.event("waiting_for_device_capacity", free_bytes=sample["device_vram_free_bytes"])
            time.sleep(min(30, max(0, state.remaining() - 20)))
        return False

    def watch(self, info):
        job, state = self.job, self.state
        start_step = info["step"] if info is not None else 0
        state.begin_attempt(info)
        attempt = state.data["attempts"]
        run_record = job.run_dir / f"run-from-{start_step}.json"
        checked_run = False
        failures = 0
        stdout = job.artifacts / f"attempt-{attempt}.stdout"
        stderr = job.artifacts / f"attempt-{attempt}.stderr"
        with stdout.open("xb") as out, stderr.open("xb") as err:
            self.child = subprocess.Popen(job.args(info is not None), cwd=job.private, env=job.env,
                                          stdout=out, stderr=err)
            try:
                while self.child.poll() is None:
                    if self.interrupted:
                        break
                    remaining = state.remaining()
                    if remaining <= 20:
                        raise JobError("registered time budget exhausted")
                    if not checked_run and run_record.exists():
                        run = read_json(run_record)
                        job.verify_config(run["train_config"])
                        if run["parameters"] != job.plan["parameters"] or run["resumed_from_step"] != start_step:
                            raise JobError("training run differs from its registered shape or resume step")
                        checked_run = True
                    events = get_events(job)
                    step = last_event(events, "step")
                    verify_receipt(job, state, last_event(events, "checkpoint"))
                    try:
                        record = resource_sample(job, self.child.pid)
                    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                        if self.child.poll() is not None:
                            break
                        failures += 1
                        state.event("resource_sample_failure", attempt=attempt, error=str(error))
                        if failures >= 3:
                            raise JobError("resource monitoring failed three consecutive times") from error
                    else:
                        failures = 0
                        record.update(attempt=attempt, last_logged_step=step["step"] if step else start_step,
                                      budget_remaining_seconds=remaining)
                        append_json(job.artifacts / "resources.jsonl", record)
                        reason = limit_violation(record, job.limits)
                        if reason:
                            raise JobError(reason)
                    state.save()
                    time.sleep(max(0, min(job.limits["sample_seconds"], state.remaining())))
            finally:
                self.stop_child()
            status = self.child.returncode
        state.event("child_exit", attempt=attempt, returncode=status, interrupted=self.interrupted)
        return status

    def run(self):
        job, state = self.job, self.state
        signal.signal(signal.SIGTERM, self.interrupt)
        signal.signal(signal.SIGINT, self.interrupt)
        signal.signal(signal.SIGHUP, self.interrupt)
        while not self.interrupted:
            job.preflight()
            info = recover_checkpoint(job, state)
            if complete(job, state, info):
                return 0
            if not self.await_capacity():
                break
            status = self.watch(info)
            info = recover_checkpoint(job, state)
            if complete(job, state, info):
                return 0
            if self.interrupted:
                break
            # An allocation failure before the run record and first update
            # is a capacity refusal. Retry the identical configuration after
            # waiting for free device memory, within the recovery budget.
            start = info["step"] if info else 0
            err = job.artifacts / f"attempt-{state.data['attempts']}.stderr"
            if (status > 0 and not (job.run_dir / f"run-from-{start}.json").exists() and
                    b"CUDA_ERROR_OUT_OF_MEMORY" in err.read_bytes()):
                state.event("startup_capacity_refusal", resume_step=start)
                time.sleep(min(30, max(0, state.remaining() - 20)))
                continue
            if status not in (-signal.SIGTERM, -signal.SIGINT, -signal.SIGHUP):
                raise JobError(f"training exited without the registered final checkpoint (status {status})")
            state.event("recoverable_interruption", resume_step=info["step"] if info else 0)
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
    job = Job(args.private_root)
    with (job.artifacts / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("B1 supervisor already owns the job lock", file=sys.stderr)
            return 78
        if (job.artifacts / "completion.json").exists() or (job.artifacts / "terminal-stop.json").exists():
            return 0
        if args.check:
            job.preflight()
            return 0
        state = State(job)
        supervisor = Supervisor(job, state)
        try:
            return supervisor.run()
        except (JobError, KeyError, ValueError, OSError, subprocess.SubprocessError) as error:
            supervisor.stop_child()
            state.data["status"] = "terminal_stop"
            record = {"plan_sha256": job.digest, "unix_time": time.time(), "reason": str(error),
                      "attempts": state.data["attempts"], "checkpoint": state.data["verified_checkpoint"]}
            write_json(job.artifacts / "terminal-stop.json", record)
            state.event("terminal_stop", reason=str(error))
            print(f"B1 terminal stop: {error}", file=sys.stderr)
            return 78


if __name__ == "__main__":
    sys.exit(main())
