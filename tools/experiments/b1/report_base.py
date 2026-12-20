#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize and publish the completed or stopped B1 base job to its private catalog."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess

from job import Job, JobError, file_sha256, read_json, write_json
from monitor import get_events, last_event


def telemetry(job):
    path = job.artifacts / "resources.jsonl"
    if not path.exists():
        return {"samples": 0}
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw = raw[:raw.rfind(b"\n") + 1]
    samples = [json.loads(line) for line in raw.splitlines()]
    if not samples:
        return {"samples": 0}
    cpu = {}
    watt_seconds = 0.0
    measured_seconds = 0.0
    for sample in samples:
        attempt = sample["attempt"]
        cpu[attempt] = max(cpu.get(attempt, 0), sample["process_cpu_seconds"])
    for first, second in zip(samples, samples[1:]):
        gap = second["unix_time"] - first["unix_time"]
        if first["attempt"] == second["attempt"] and 0 < gap <= 3 * job.limits["sample_seconds"]:
            watt_seconds += (first["power_watts"] + second["power_watts"]) / 2 * gap
            measured_seconds += gap
    return {"samples": len(samples), "sampled_peak_process_vram_bytes": max(s["process_vram_bytes"] for s in samples),
            "observed_peak_process_rss_bytes": max(s["peak_rss_bytes"] for s in samples),
            "mean_device_utilization_percent": statistics.mean(s["gpu_utilization_percent"] for s in samples),
            "max_temperature_c": max(s["temperature_c"] for s in samples),
            "min_host_available_bytes": min(s["host_available_bytes"] for s in samples),
            "min_disk_available_bytes": min(s["disk_available_bytes"] for s in samples),
            "sampled_process_cpu_seconds": sum(cpu.values()), "observed_device_power_seconds": measured_seconds,
            "observed_device_energy_kwh": watt_seconds / 3600000}


def aggregate(job, state, result, info, checkpoint_issue=None, prior_status=None):
    events = get_events(job)
    steps = [e for e in events if e["event"] == "step"]
    valid = [e for e in events if e["event"] == "valid"]
    final_step = info["step"] if info else 0
    positions = final_step * job.training["batch"] * job.model["ctx"]
    elapsed = state["elapsed_seconds"]
    resources = telemetry(job)
    summaries = [read_json(p) for p in job.run_dir.glob("summary-*.json")]
    exact_rss = [s["peak_rss_bytes"] for s in summaries if s.get("peak_rss_bytes") is not None]
    if exact_rss:
        resources["observed_peak_process_rss_bytes"] = max([resources.get("observed_peak_process_rss_bytes", 0), *exact_rss])
    return {"format": "noetaryn.b1-base-result", "format_version": 1, "plan_sha256": job.digest,
            "status": state["status"], "reconciled_supervisor_status": prior_status,
            "parameters": job.plan["parameters"], "registered_positions": job.positions,
            "checkpointed_positions": positions, "checkpoint": info, "checkpoint_issue": checkpoint_issue,
            "attempts": state["attempts"],
            "elapsed_seconds": elapsed, "effective_positions_per_second": positions / elapsed if elapsed else 0,
            "latest_logged_step": steps[-1] if steps else None,
            "median_logged_positions_per_second": statistics.median(e["tokens_per_second"] for e in steps) if steps else None,
            "validation_curve": valid, "checkpoint_receipts": [e for e in events if e["event"] == "checkpoint"],
            "resources": resources, "end_record": result}


def publish(job, kind, parents, files, attributes):
    args = [job.store, "manifest", "build", "--cas", job.cas, "--kind", kind]
    for parent in parents:
        args.extend(["--parent", parent])
    for name, value in attributes.items():
        args.extend(["--attr", f"{name}={value}"])
    for role, path in sorted(files.items()):
        if path.exists():
            args.append(f"{role}={path}")
    result = json.loads(job.command(*args))
    digest = result["manifest"]
    job.command(job.store, "catalog", "publish", "--cas", job.cas, digest)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    job = Job(args.private_root)
    stored_catalog = job.artifacts / "bin/noetaryn-store-v2"
    catalog_identity = job.artifacts / "catalog-binary-sha256"
    if file_sha256(stored_catalog) != catalog_identity.read_text().strip():
        raise JobError("preserved catalog binary differs from its recorded identity")
    job.store = stored_catalog
    state = read_json(job.artifacts / "state.json")
    completed = job.artifacts / "completion.json"
    stopped = job.artifacts / "terminal-stop.json"
    if completed.exists() == stopped.exists():
        raise JobError("the base job has not finished or reached a terminal stop")
    result_path, status = (completed, "complete") if completed.exists() else (stopped, "terminal_stop")
    result = read_json(result_path)
    if result["plan_sha256"] != job.digest or state["plan_sha256"] != job.digest:
        raise JobError("result does not bind the registered plan")
    # A durable end marker can precede the final supervisor state update.
    # Recover the reporting status without rewriting the original journal.
    prior_status = state["status"] if state["status"] != status else None
    state = {**state, "status": status, "elapsed_seconds": max(state["elapsed_seconds"], result.get("elapsed_seconds", 0))}
    prior = state["verified_checkpoint"]
    info, checkpoint_issue = None, None
    if prior is not None or job.checkpoint.exists():
        try:
            info = job.checkpoint_info()
            if prior is not None and (info["step"] < prior["step"] or
                                      (info["step"] == prior["step"] and info["sha256"] != prior["sha256"])):
                raise JobError("the retained checkpoint differs from its verified receipt")
            logged = last_event(get_events(job), "checkpoint")
            if logged is not None and (info["step"] < logged["step"] or
                                       (info["step"] == logged["step"] and info["sha256"] != logged["sha256"])):
                raise JobError("the retained checkpoint differs from its logged receipt")
            job.inspect_checkpoint(info)
        except (JobError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            if state["status"] == "complete":
                raise
            checkpoint_issue = str(error)
            info = None
    if state["status"] == "complete" and (info is None or info["step"] != job.steps or info != result["checkpoint"] or
                                           result["positions"] != job.positions):
        raise JobError("the completed final checkpoint does not bind the supervisor result")
    if state["status"] == "complete":
        job.preflight()
        last_valid = last_event(get_events(job), "valid")
        last_step = last_event(get_events(job), "step")
        if (last_valid is None or last_valid["step"] != job.steps or last_valid["english_valid"] != result["final_valid"] or
                last_step is None or last_step["step"] != job.steps or last_step["loss"] != result["final_train_loss"]):
            raise JobError("the completed final metrics do not bind the training event log")
    metrics = job.artifacts / "metrics.json"
    write_json(metrics, aggregate(job, state, result, info, checkpoint_issue, prior_status))
    names = ("plan.json", "state.json", "completion.json", "terminal-stop.json", "metrics.json", "catalog-verify.json",
             "supervisor.jsonl", "resources.jsonl", "partial-log-tails.bin", "source-revision", "binary-sha256", "catalog-binary-sha256",
             "first-checkpoint-native.json", "noetaryn-b1-base.service")
    files = {name: job.artifacts / name for name in names}
    files.update({f.name: f for f in job.artifacts.glob("attempt-*.*") if f.suffix in (".stderr", ".stdout")})
    files.update({f"run/{f.name}": f for f in job.run_dir.iterdir() if f.is_file() and f.suffix in (".json", ".jsonl")})
    attrs = {"protocol": "b1-base-125m", "source_revision": job.plan["source_revision"], "status": state["status"]}
    experiment = publish(job, "experiment", [job.plan["token_manifest"]], files, attrs)
    lineage = {"experiment": experiment}
    if info is not None:
        checkpoint = publish(job, "checkpoint", [experiment], {"checkpoint.safetensors": job.checkpoint}, attrs)
        lineage["checkpoint"] = checkpoint
        valid = last_event(get_events(job), "valid")
        if valid is not None and valid["step"] == info["step"]:
            lineage["evaluation"] = publish(job, "evaluation", [checkpoint, job.plan["token_manifest"]],
                                            {"metrics.json": metrics}, {**attrs, "evaluator": "candidate_internal_validation"})
    write_json(job.artifacts / "lineage.json", lineage)
    integrity = json.loads(job.command(job.store, "catalog", "verify", "--cas", job.cas))
    write_json(job.artifacts / "catalog-final-verify.json", integrity)
    if integrity.get("clean") is not True:
        raise JobError("final catalog integrity verification failed")
    print(json.dumps(lineage, indent=2))


if __name__ == "__main__":
    main()
