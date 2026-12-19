#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Submit all registered B1 candidates and resume from the signed evaluator log.

The private submission JSON lists role, label and checkpoint paths relative
to PRIVATE_ROOT. The independently authored exam is provisioned by its
owner before this operator runs. No exam text or answers enter this script.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from b1_holdout import ROOT, EVALUATOR, VERIFY, STORE, atomic_write, catalog_environment, run, statement
from receipts import select_receipt, validate_log


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def submissions(private, protocol, rows):
    roles = protocol["roles"]
    if not isinstance(rows, list) or any(not isinstance(r, dict) or set(r) != {"role", "label", "checkpoint"} for r in rows):
        raise ValueError("submissions must list role, label and checkpoint for each slot")
    slots = {role: spec["slots"] for role, spec in roles.items()}
    if dict(Counter(r["role"] for r in rows)) != slots:
        raise ValueError("submissions must fill every declared role slot exactly once")
    labels, digests, seen, prepared = set(), set(), Counter(), []
    for row in rows:
        role, label = row["role"], row["label"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", label) or label in labels:
            raise ValueError("duplicate or invalid submission label")
        base = roles[role].get("base_role")
        if base is not None and seen[base] != slots[base]:
            raise ValueError("submit all base role candidates before their tuned role")
        path = (private / row["checkpoint"]).resolve(strict=True)
        if not path.is_relative_to(private) or not path.is_file():
            raise ValueError("checkpoint must be a regular file in the private workspace")
        digest = file_digest(path)
        if digest in digests:
            raise ValueError("duplicate checkpoint submission")
        prepared.append((role, label, path, digest))
        labels.add(label)
        digests.add(digest)
        seen[role] += 1
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("submissions", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    private = args.private_root.resolve()
    protocol = json.loads(args.protocol.read_bytes())
    name = protocol["name"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ValueError("invalid protocol name")
    prepared = submissions(private, protocol, json.loads(args.submissions.read_bytes()))
    cas = private / "data/private/cas"
    out = private / "data/private/b1" / ("evaluation-" + name)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = catalog_environment(private)
    for digest in (protocol["training_pool"], protocol["token_manifest"]):
        run([STORE, "catalog", "admitted", digest], cwd=private, env=env)
    binary_sha = file_digest(VERIFY)
    if f"| {binary_sha} |" not in (ROOT / "contracts/evaluator/installs.md").read_text():
        raise ValueError("the installed evaluator binary has no installation record")
    try:
        schema = json.loads(run([VERIFY, "conversation-version"]))
    except subprocess.CalledProcessError as error:
        raise ValueError("install the updated B1 evaluator before declaring a protocol") from error
    if schema.get("score_receipt_version") != 2:
        raise ValueError("installed evaluator has an unsupported conversation score schema")
    key = run([EVALUATOR, "public-key"])
    if key.strip() != (ROOT / "contracts/evaluator/allowed_signers").read_bytes().strip():
        raise ValueError("installed evaluator key differs from the recorded signing key")
    signers = out / "allowed_signers"
    atomic_write(signers, key)
    binding = run([sys.executable, ROOT / "tools/evaluator/conversation_binding.py", args.protocol, cas, "--store-cli", STORE])
    subject = [("protocol.name", name), ("evaluator.binary_sha256", binary_sha)]

    def verified_log():
        log = run([EVALUATOR, "log", "--protocol", name])
        path = out / "receipts.jsonl"
        atomic_write(path, log)
        run([VERIFY, "verify", "--allowed-signers", signers, path])
        validate_log(log, subject)
        return log

    # Declaration is idempotent for the identical binding. It also serves as
    # a preflight for the seed-free candidate receipt schema before scoring.
    run([EVALUATOR, "declare-conversation", "--protocol", name], input=binding)
    log = verified_log()
    declaration = select_receipt(log, "declare-conversation")
    if declaration is None:
        raise ValueError("evaluator did not sign the declaration")
    declared = statement(declaration)
    if declared["binding_sha256"] != hashlib.sha256(binding).hexdigest() or declared.get("score_receipt_version") != 2:
        raise ValueError("declaration differs from the binding or requires the updated evaluator")
    subject.append(("protocol.sha256", declared["protocol"]["sha256"]))
    validate_log(log, subject)
    atomic_write(out / "declare.json", declaration)

    sealed = select_receipt(log, "seal-conversation")
    if sealed is None:
        print("B1 evaluation: sealing the independent exam", flush=True)
        run([EVALUATOR, "seal-conversation", "--protocol", name])
        log = verified_log()
        sealed = select_receipt(log, "seal-conversation")
    if sealed is None:
        raise ValueError("evaluator did not sign the seal")
    atomic_write(out / "seal.json", sealed)
    for role, label, path, digest in prepared:
        fields = [("role", role), ("label", label)]
        receipt = select_receipt(log, "score-conversation", fields)
        if receipt is None:
            print(f"B1 evaluation: scoring {label}", flush=True)
            with path.open("rb") as checkpoint:
                run([EVALUATOR, "score-conversation", "--protocol", name, "--role", role, "--label", label], stdin=checkpoint)
            log = verified_log()
            receipt = select_receipt(log, "score-conversation", fields)
        if receipt is None:
            raise ValueError("evaluator did not sign the score")
        scored = statement(receipt)
        candidate = scored["candidate"]
        if (candidate["sha256"] != digest or scored.get("score_receipt_version") != 2 or
                "train_config" in candidate or "seed" in candidate):
            raise ValueError("scored candidate or receipt schema differs from the submission")
        atomic_write(out / f"score-{label}.json", receipt)

    decision = select_receipt(log, "decision-conversation")
    if decision is None:
        run([EVALUATOR, "decide-conversation", "--protocol", name])
        decision = select_receipt(verified_log(), "decision-conversation")
    if decision is None:
        raise ValueError("evaluator did not sign the decision")
    atomic_write(out / "decision.json", decision)
    print(json.dumps({"receipts": str(out / "receipts.jsonl"), "outcome": statement(decision)["outcome"]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"b1-evaluate: {error}", file=sys.stderr)
        sys.exit(1)
