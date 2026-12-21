#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify, summarize and publish the terminal B1 dialogue experiment privately."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from dialogue_job import DialogueJob
from job import JobError, read_json, write_json
from monitor import get_events, last_event
from report_base import aggregate, publish
from run_dialogue import supervised_positions


def verify_validation(job, path, info, assistant_only):
    record = read_json(path)
    if (record["format"] != "noetaryn.internal-corpus-validation" or record["checkpoint_sha256"] != info["sha256"] or
            record["step"] != info["step"] or record["parameters"] != job.plan["parameters"] or
            record["assistant_only"] is not assistant_only or record["tokenizer"] != job.plan["tokenizer"] or
            record["corpus"] != {"token_manifest": job.plan["token_manifest"],
                                 "valid_per_million": job.training["valid_per_million"]}):
        raise JobError("frozen validation does not bind the retained checkpoint and split")
    metrics = record["metrics"]
    if not math.isfinite(metrics["bits_per_byte"]) or metrics["bits_per_byte"] < 0:
        raise JobError("nonfinite frozen validation metric")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    job = DialogueJob(args.private_root)
    state = read_json(job.artifacts / "state.json")
    completed, stopped = (job.artifacts / name for name in ("completion.json", "terminal-stop.json"))
    if completed.exists() == stopped.exists():
        raise JobError("dialogue job is not terminal")
    path, status = (completed, "complete") if completed.exists() else (stopped, "terminal_stop")
    result = read_json(path)
    if state["plan_sha256"] != job.digest or result["plan_sha256"] != job.digest:
        raise JobError("dialogue result does not bind the registered plan")
    previous_status = state["status"] if state["status"] != status else None
    state = {**state, "status": status, "elapsed_seconds": max(state["elapsed_seconds"], result.get("elapsed_seconds", 0))}
    events = get_events(job)
    info, issue = None, None
    if job.checkpoint.exists() or state["verified_checkpoint"] is not None:
        try:
            info = job.checkpoint_info()
            for prior in (state["verified_checkpoint"], last_event(events, "checkpoint")):
                if prior is not None and (info["step"] < prior["step"] or
                                         (info["step"] == prior["step"] and info["sha256"] != prior["sha256"])):
                    raise JobError("retained dialogue checkpoint differs from its receipt")
            job.inspect_checkpoint(info)
        except (JobError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            if status == "complete":
                raise
            issue, info = str(error), None
    metrics = aggregate(job, state, result, info, issue, previous_status)
    metrics["format"] = "noetaryn.b1-dialogue-result"
    metrics["base_assistant_validation"] = job.plan["base_assistant_validation"]
    metrics["base_general_validation"] = job.plan["base_general_validation"]
    if info is not None:
        try:
            metrics["checkpointed_supervised_positions"] = supervised_positions(job, events, info["step"])
        except JobError as error:
            if status == "complete":
                raise
            metrics["supervision_accounting_issue"] = str(error)
    if status == "complete":
        job.preflight()
        if (info is None or info != result["checkpoint"] or info["step"] != job.steps or
                result["positions"] != job.positions or result["supervised_positions"] != metrics["checkpointed_supervised_positions"]):
            raise JobError("completed dialogue result differs from the registered schedule")
        loss, valid = (last_event(events, kind) for kind in ("step", "valid"))
        if (loss is None or valid is None or loss["step"] != job.steps or valid["step"] != job.steps or
                loss["loss"] != result["final_train_loss"] or valid["english_valid"] != result["final_valid"]):
            raise JobError("final dialogue result differs from the training log")
        assistant = verify_validation(job, job.artifacts / "final-assistant-validation.json", info, True)
        general = verify_validation(job, job.artifacts / "final-general-validation.json", info, False)
        for frozen, original in [(assistant, result["final_valid"]), (general, job.plan["base_general_validation"])]:
            if any(frozen[key] != original[key] for key in ("documents", "bytes")):
                raise JobError("frozen validation changed its split")
        if not math.isclose(assistant["bits_per_byte"], result["final_valid"]["bits_per_byte"], rel_tol=1e-5):
            raise JobError("frozen assistant score differs from the training validator")
        metrics.update(final_assistant_validation=assistant, final_general_validation=general)
    report = job.artifacts / "metrics.json"
    write_json(report, metrics)
    names = ("plan.json", "state.json", "completion.json", "terminal-stop.json", "metrics.json", "catalog-verify.json",
             "catalog-v2-snapshot-receipt.json", "catalog-v3-migration-receipt.json", "base-assistant-validation.json",
             "final-assistant-validation.json", "final-general-validation.json", "supervisor.jsonl", "resources.jsonl",
             "partial-log-tails.bin", "source-revision", "binary-sha256", "catalog-binary-sha256", "noetaryn-b1-dialogue.service",
             "engine-check.json", "accounting.json")
    files = {name: job.artifacts / name for name in names}
    files.update({f.name: f for f in job.artifacts.glob("attempt-*.*") if f.suffix in (".stderr", ".stdout")})
    files.update({f"run/{f.name}": f for f in job.run_dir.iterdir() if f.is_file() and f.suffix in (".json", ".jsonl")})
    attrs = {"protocol": "b1-dialogue-packed", "source_revision": job.plan["source_revision"], "status": status}
    experiment = publish(job, "experiment", [job.plan["base_checkpoint_manifest"], job.plan["token_manifest"]], files, attrs)
    lineage = {"experiment": experiment}
    if info is not None:
        checkpoint = publish(job, "checkpoint", [experiment], {"checkpoint.safetensors": job.checkpoint}, attrs)
        lineage["checkpoint"] = checkpoint
        if status == "complete":
            lineage["evaluation"] = publish(job, "evaluation", [checkpoint, job.plan["token_manifest"]],
                                             {"metrics.json": report}, {**attrs, "evaluator": "candidate_internal_validation"})
    write_json(job.artifacts / "lineage.json", lineage)
    integrity = json.loads(job.command(job.store, "catalog", "verify", "--cas", job.cas))
    write_json(job.artifacts / "catalog-final-verify.json", integrity)
    if integrity.get("clean") is not True:
        raise JobError("final dialogue catalog integrity verification failed")
    print(json.dumps(lineage, indent=2))


if __name__ == "__main__":
    main()
