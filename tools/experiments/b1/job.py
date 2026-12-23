#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The registered B1 base job, its immutable input and checkpoint checks."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/evaluator"))
from b1_holdout import atomic_write, catalog_environment, statement
from receipts import select_receipt, validate_log


class JobError(RuntimeError):
    pass


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    atomic_write(path, (json.dumps(value, indent=2) + "\n").encode())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class Job:
    def __init__(self, private):
        self.private = private.resolve()
        self.artifacts = self.private / "artifacts/b1-base"
        self.run_dir = self.private / "data/private/b1/base"
        self.plan_path = self.artifacts / "plan.json"
        self.plan = read_json(self.plan_path)
        self.digest = file_sha256(self.plan_path)
        self.learn = self.artifacts / "bin/noetaryn-learn"
        self.store = ROOT / "target/release/noetaryn-store"
        self.cas = self.private / "data/private/cas"
        self.checkpoint = self.run_dir / "checkpoint.safetensors"
        self.log = self.run_dir / "log.jsonl"
        self.env = catalog_environment(self.private)
        self.env["XDG_CACHE_HOME"] = str(self.artifacts / "cache")
        self.training = self.plan["training"]
        self.model = self.plan["model"]
        self.limits = self.plan["limits"]
        self.steps = self.training["steps"]
        self.positions = self.steps * self.training["batch"] * self.model["ctx"]
        self.summary = self.run_dir / f"summary-{self.steps}.json"
        self.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def command(self, *args, **kwargs):
        return subprocess.run([str(a) for a in args], cwd=self.private, env=self.env,
                              check=True, stdout=subprocess.PIPE, **kwargs).stdout

    def check_admission(self):
        value = json.loads(self.command(self.store, "catalog", "admitted", self.plan["token_manifest"]))
        if value.get("admitted") is not True or value["manifest"] != self.plan["token_manifest"]:
            raise JobError("the pinned token corpus is no longer admitted")
        token = read_manifest(self, self.plan["token_manifest"])
        tokenizer = read_manifest(self, self.plan["tokenizer_manifest"])
        pool = self.plan["training_pool"]
        if (token["kind"] != "tokens" or set(token["parent_digests"]) != {pool, self.plan["tokenizer_manifest"]} or
                tokenizer["kind"] != "tokenizer" or tokenizer["parent_digests"] != [pool] or
                token["attributes"]["tokenizer"] != self.plan["tokenizer"] or
                tokenizer["attributes"]["tokenizer"] != self.plan["tokenizer"]):
            raise JobError("token data or tokenizer lineage differs from the signed training pool")

    def preflight(self):
        p = self.plan
        if p["format"] != "noetaryn.b1-base-plan" or p["format_version"] != 1 or p["parameters"] != 125_184_000:
            raise JobError("unexpected base job plan")
        if self.model != {"vocab": 32768, "ctx": 1024, "d_model": 768, "n_layer": 14, "n_head": 12, "d_ff": 3072}:
            raise JobError("base shape differs from the owner-approved shape")
        if not 2_503_000_000 <= self.positions <= 2_504_000_000 or not 0 < self.limits["max_seconds"] <= 48 * 3600:
            raise JobError("base plan exceeds the owner-approved position or time budget")
        registered = self.command("git", "-C", ROOT, "show", "HEAD:docs/experiments/b1/B1-BASE.md")
        if self.digest.encode() not in registered:
            raise JobError("the exact private base plan has not been committed")
        if file_sha256(self.learn) != p["learn_binary_sha256"]:
            raise JobError("registered training binary differs")
        for name, digest in p["runner_sha256"].items():
            if file_sha256(ROOT / name) != digest:
                raise JobError("registered supervisor source differs")
        tables = self.artifacts / "cache/noetaryn"
        if {path.name: file_sha256(path) for path in tables.glob("*.txt")} != p["algorithm_tables"]:
            raise JobError("registered cuBLASLt algorithm table differs")
        self.check_admission()
        verification = self.artifacts / "catalog-verify.json"
        if file_sha256(verification) != p["integrity_receipt_sha256"] or read_json(verification).get("clean") is not True:
            raise JobError("the registered data-integrity receipt is missing or invalid")
        log_path = self.private / "data/private/b1/holdout-b1/receipts.jsonl"
        if file_sha256(log_path) != p["holdout_log_sha256"]:
            raise JobError("independent pool receipts differ from the registered plan")
        self.command("/usr/local/libexec/noetaryn/noetaryn-evaluator", "verify", "--allowed-signers",
                     ROOT / "contracts/evaluator/allowed_signers", log_path)
        signed = log_path.read_bytes()
        validate_log(signed, [("pool.name", "b1"), ("pool.sha256", p["unsplit_pool"])])
        receipt = select_receipt(signed, "training-pool", [("training_pool.training_pool_sha256", p["training_pool"])], latest=True)
        if receipt is None or statement(receipt)["training_pool"]["excluded"] is not True:
            raise JobError("the training pool lacks a clean signed exclusion check")

    def verify_config(self, config):
        t, p = self.training, self.plan
        expected = {"model": self.model, "seed": p["seed"], "steps": self.steps, "batch_sequences": t["batch"],
                    "micro_batch": t["micro_batch"], "validation_sequences": t["validation_sequences"],
                    "warmup_steps": t["warmup"], "log_every": t["log_every"],
                    "eval_every": t["eval_every"], "checkpoint_every": t["checkpoint_every"], "tokenizer": p["tokenizer"],
                    "corpus": {"token_manifest": p["token_manifest"], "valid_per_million": t["valid_per_million"]}}
        floats = {"lr": t["lr"], "min_lr": t["min_lr"], "weight_decay": t["weight_decay"], "grad_clip": t["grad_clip"],
                  "beta1": 0.9, "beta2": 0.95, "eps": 1e-8}
        if (any(config.get(k) != v for k, v in expected.items()) or config.get("dialogue_base") is not None or
                any(not math.isclose(config[k], v, rel_tol=1e-6) for k, v in floats.items())):
            raise JobError("checkpoint training configuration differs from the registered plan")

    def checkpoint_info(self, expected=None):
        with self.checkpoint.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            header_size = int.from_bytes(f.read(8), "little")
            if not 0 < header_size <= 100_000_000 or header_size + 8 >= size:
                raise JobError("invalid checkpoint header size")
            header = json.loads(f.read(header_size))
            meta = header["__metadata__"]
            if meta["format"] != "noetaryn.g1-checkpoint" or meta["format_version"] != "3":
                raise JobError("unexpected checkpoint format")
            self.verify_config(json.loads(meta["train_config"]))
            step = int(meta["step"])
            if not 0 <= step <= self.steps:
                raise JobError("checkpoint step exceeds registered schedule")
            f.seek(0)
            digest = hashlib.file_digest(f, "sha256").hexdigest()
            if f.tell() != size:
                raise JobError("checkpoint changed during verification")
        info = {"step": step, "sha256": digest, "bytes": size}
        if expected is not None and (step != expected["step"] or digest != expected["sha256"]):
            raise JobError("checkpoint bytes differ from their logged receipt")
        return info

    def inspect_checkpoint(self, info):
        result = json.loads(self.command(self.learn, "inspect-checkpoint", "--checkpoint", self.checkpoint))
        if (result["step"] != info["step"] or result["sha256"] != info["sha256"] or
                result["parameters"] != self.plan["parameters"] or result["tokenizer"] != self.plan["tokenizer"] or
                result["corpus"] != {"token_manifest": self.plan["token_manifest"],
                                     "valid_per_million": self.training["valid_per_million"]}):
            raise JobError("native checkpoint verification differs from the registered job")

    def args(self, resume):
        t, m = self.training, self.model
        args = [self.learn, "train", "--tokens", self.plan["token_manifest"], "--cas", self.cas, "--out", self.run_dir,
                "--seed", self.plan["seed"], "--valid-per-million", t["valid_per_million"], "--steps", self.steps,
                "--batch", t["batch"], "--micro-batch", t["micro_batch"],
                "--validation-sequences", t["validation_sequences"], "--lr", t["lr"], "--min-lr", t["min_lr"],
                "--warmup", t["warmup"], "--weight-decay", t["weight_decay"], "--grad-clip", t["grad_clip"],
                "--ctx", m["ctx"], "--d-model", m["d_model"], "--layers", m["n_layer"], "--heads", m["n_head"],
                "--d-ff", m["d_ff"], "--log-every", t["log_every"], "--eval-every", t["eval_every"],
                "--checkpoint-every", t["checkpoint_every"], "--cuda-device", self.limits["gpu_device"]]
        if resume:
            args.append("--resume")
        return [str(a) for a in args]


def read_manifest(job, digest):
    return json.loads(job.command(job.store, "manifest", "show", "--cas", job.cas, digest))
