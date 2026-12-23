#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Immutable inputs and checkpoint verification for the registered B1 dialogue job."""

import hashlib
import json
import math
import os

from job import Job, JobError, ROOT, file_sha256, read_json, read_manifest
from b1_holdout import catalog_environment, statement
from receipts import select_receipt, validate_log


class DialogueJob(Job):
    def __init__(self, private):
        self.private = private.resolve()
        self.artifacts = self.private / "artifacts/b1-dialogue"
        self.run_dir = self.private / "data/private/b1/dialogue"
        self.plan_path = self.artifacts / "plan.json"
        self.plan = read_json(self.plan_path)
        self.digest = file_sha256(self.plan_path)
        self.learn = self.artifacts / "bin/noetaryn-learn"
        self.store = self.artifacts / "bin/noetaryn-store"
        self.cas = self.private / "data/private/cas"
        self.base = self.private / "data/private/b1/base/checkpoint.safetensors"
        self.checkpoint = self.run_dir / "checkpoint.safetensors"
        self.log = self.run_dir / "log.jsonl"
        self.env = catalog_environment(self.private)
        self.env["XDG_CACHE_HOME"] = str(self.artifacts / "cache")
        self.training, self.model, self.limits = (self.plan[k] for k in ("training", "model", "limits"))
        self.steps = self.training["steps"]
        self.positions = self.steps * self.training["batch"] * self.model["ctx"]
        self.summary = self.run_dir / f"summary-{self.steps}.json"
        self.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def preflight(self):
        p, t = self.plan, self.training
        if (p["format"] != "noetaryn.b1-dialogue-plan" or p["format_version"] != 1 or
                p["parameters"] != 125_184_000 or self.model != {"vocab": 32768, "ctx": 1024, "d_model": 768,
                "n_layer": 14, "n_head": 12, "d_ff": 3072} or
                (self.steps, t["batch"], t["micro_batch"], t["validation_sequences"], t["log_every"]) != (15447, 4, 2, 1, 1) or
                self.positions != 63_270_912 or not 0 < self.limits["max_seconds"] <= 7200):
            raise JobError("dialogue plan differs from the owner-authorized shape or budget")
        if p["training_positions"] != self.positions:
            raise JobError("dialogue plan position count differs")
        registered = self.command("git", "-C", ROOT, "show", "HEAD:docs/experiments/b1/B1-DIALOGUE.md")
        if self.digest.encode() not in registered:
            raise JobError("the exact dialogue plan has not been committed")
        for path, digest in [(self.learn, p["learn_binary_sha256"]), (self.store, p["store_binary_sha256"]),
                             (self.base, p["base_checkpoint_sha256"])]:
            if file_sha256(path) != digest:
                raise JobError(f"registered binary or base checkpoint differs: {path.name}")
        for name, digest in p["runner_sha256"].items():
            if file_sha256(ROOT / name) != digest:
                raise JobError("registered dialogue supervisor source differs")
        for name, digest in p["receipt_sha256"].items():
            if file_sha256(self.artifacts / name) != digest:
                raise JobError(f"registered receipt differs: {name}")
        tables = self.artifacts / "cache/noetaryn"
        if {path.name: file_sha256(path) for path in tables.glob("*.txt")} != p["algorithm_tables"]:
            raise JobError("registered cuBLASLt algorithm table differs")
        self.check_admission()
        if read_json(self.artifacts / "catalog-verify.json").get("clean") is not True:
            raise JobError("dialogue input integrity receipt failed")
        base = read_manifest(self, p["base_checkpoint_manifest"])
        if base["kind"] != "checkpoint" or not any(ref["sha256"] == p["base_checkpoint_sha256"]
                for ref in base["object_references"]):
            raise JobError("the frozen base is absent from its catalog checkpoint manifest")
        completed = read_json(self.private / "artifacts/b1-base/completion.json")
        if completed["checkpoint"]["sha256"] != p["base_checkpoint_sha256"] or completed["checkpoint"]["step"] != 152812:
            raise JobError("the parent is not the completed registered base checkpoint")
        baseline = read_json(self.artifacts / "base-assistant-validation.json")
        if (baseline["checkpoint_sha256"] != p["base_checkpoint_sha256"] or baseline["assistant_only"] is not True or
                baseline["corpus"] != {"token_manifest": p["token_manifest"], "valid_per_million": t["valid_per_million"]} or
                baseline["tokenizer"] != p["tokenizer"] or baseline["metrics"] != p["base_assistant_validation"]):
            raise JobError("frozen base validation does not bind the registered dialogue split")
        log = self.private / "data/private/b1/holdout-b1/receipts.jsonl"
        if file_sha256(log) != p["holdout_log_sha256"]:
            raise JobError("independent pool receipts differ from the registered plan")
        self.command("/usr/local/libexec/noetaryn/noetaryn-evaluator", "verify", "--allowed-signers",
                     ROOT / "contracts/evaluator/allowed_signers", log)
        signed = log.read_bytes()
        validate_log(signed, [("pool.name", "b1"), ("pool.sha256", p["unsplit_pool"])])
        receipt = select_receipt(signed, "training-pool", [("training_pool.training_pool_sha256", p["training_pool"])], latest=True)
        if receipt is None or statement(receipt)["training_pool"]["excluded"] is not True:
            raise JobError("dialogue corpus lacks a clean independent exclusion receipt")

    def verify_config(self, config):
        t, p = self.training, self.plan
        expected = {"model": self.model, "seed": p["seed"], "steps": self.steps, "batch_sequences": t["batch"],
                    "micro_batch": t["micro_batch"], "validation_sequences": t["validation_sequences"],
                    "warmup_steps": t["warmup"], "log_every": t["log_every"], "eval_every": t["eval_every"],
                    "checkpoint_every": t["checkpoint_every"], "tokenizer": p["tokenizer"],
                    "corpus": {"token_manifest": p["token_manifest"], "valid_per_million": t["valid_per_million"]},
                    "dialogue_base": p["base_checkpoint_sha256"], "dialogue_packing": "best_fit_v1"}
        floats = {"lr": t["lr"], "min_lr": t["min_lr"], "weight_decay": t["weight_decay"], "grad_clip": t["grad_clip"],
                  "beta1": 0.9, "beta2": 0.95, "eps": 1e-8}
        if (any(config.get(k) != v for k, v in expected.items()) or
                any(not math.isclose(config[k], v, rel_tol=1e-6) for k, v in floats.items())):
            raise JobError("dialogue checkpoint configuration differs from the registered plan")

    def checkpoint_info(self, expected=None):
        with self.checkpoint.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            header_size = int.from_bytes(f.read(8), "little")
            if not 0 < header_size <= 100_000_000 or header_size + 8 >= size:
                raise JobError("invalid dialogue checkpoint header size")
            meta = json.loads(f.read(header_size))["__metadata__"]
            if meta["format"] != "noetaryn.g1-checkpoint" or meta["format_version"] != "4":
                raise JobError("expected packed dialogue checkpoint format 4")
            self.verify_config(json.loads(meta["train_config"]))
            step = int(meta["step"])
            if not 0 <= step <= self.steps:
                raise JobError("dialogue checkpoint step exceeds registered schedule")
            f.seek(0)
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            if f.tell() != size:
                raise JobError("dialogue checkpoint changed during verification")
        info = {"step": step, "sha256": digest, "bytes": size}
        if expected is not None and (step != expected["step"] or digest != expected["sha256"]):
            raise JobError("dialogue checkpoint differs from its receipt")
        return info

    def args(self, resume):
        command = super().args(resume)
        if not resume:
            command.extend(["--assistant-only", "--pack-dialogue", "--init-from", str(self.base)])
        return command
