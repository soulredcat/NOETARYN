#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the independent evaluator's A1 admission exam (stage 6's Exit Gate).

Run from the researcher's terminal after the B1 hold-out
(tools/evaluator/b1_holdout.py) checked the training pool. The evaluator
draws its own secret seed, decides the items in the three arms of
docs/experiments/A1.md and signs the aggregate report; the seed, the items
and the per-item ledger stay in its state. It runs once per training pool.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from b1_holdout import EVALUATOR, ROOT, STORE, VERIFY, atomic_write, pipe_pool, run, statement
from receipts import select_receipt, validate_log


def pipe_object(cas, digest, command, log_path):
    with log_path.open("ab") as log:
        producer = subprocess.Popen([str(STORE), "cas", "cat", str(cas), digest], stdout=subprocess.PIPE, stderr=log)
        try:
            consumer = subprocess.Popen([str(arg) for arg in command], stdin=producer.stdout, stdout=subprocess.PIPE, stderr=log)
        except OSError:
            producer.terminate()
            producer.wait()
            raise
        finally:
            producer.stdout.close()
        consumer.communicate()
        status = producer.wait()
    if status or consumer.returncode:
        raise RuntimeError(f"object stream or evaluator failed; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("--name", default="b1", help="the held-out pool's name")
    parser.add_argument("--tree", action="append", required=True, help="staged OpenAssistant tree file SHA-256 (repeat)")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.name):
        raise ValueError("invalid hold-out name")
    if not all(re.fullmatch(r"[a-f0-9]{64}", tree) for tree in args.tree):
        raise ValueError("invalid tree digest")
    private = args.private_root.resolve()
    cas = private / "data/private/cas"
    out = private / "data/private/b1" / ("holdout-" + args.name)
    signers = out / "allowed_signers"
    key = run([EVALUATOR, "public-key"])
    if key.strip() != (ROOT / "contracts/evaluator/allowed_signers").read_bytes().strip():
        raise ValueError("installed evaluator key differs from the recorded signing key")
    atomic_write(signers, key)

    def verified_log():
        data = run([EVALUATOR, "log", "--pool", args.name])
        path = out / "receipts.jsonl"
        atomic_write(path, data)
        run([VERIFY, "verify", "--allowed-signers", signers, path])
        validate_log(data, [("pool.name", args.name)])
        return data

    subject = [("pool.name", args.name)]
    log = verified_log()
    checked = select_receipt(log, "training-pool", subject, latest=True)
    if checked is None:
        raise RuntimeError("no signed training-pool check; run tools/evaluator/b1_holdout.py first")
    check = statement(checked)["training_pool"]
    if check["excluded"] is not True:
        raise ValueError("the checked training pool holds held-out documents")
    train = check["training_pool_sha256"]

    for tree in args.tree:
        if select_receipt(log, "admission-messages", subject + [("tree", tree)]) is None:
            print(f"A1: evaluator is staging tree file {tree}", flush=True)
            pipe_object(cas, tree, [EVALUATOR, "admission-messages", "--name", args.name, "--tree", tree], out / "admission-messages.log")
            log = verified_log()
        if select_receipt(log, "admission-messages", subject + [("tree", tree)]) is None:
            raise RuntimeError(f"evaluator did not record tree file {tree}")

    fields = subject + [("admission_exam.training_pool", train)]
    exam = select_receipt(log, "admission-exam", fields)
    if exam is None:
        print("A1: independent evaluator is running the exam", flush=True)
        command = [EVALUATOR, "admission-exam", "--name", args.name, "--train", train]
        for tree in args.tree:
            command += ["--tree", tree]
        pipe_pool(cas, train, command, out / "admission-exam.log")
        exam = select_receipt(verified_log(), "admission-exam", fields)
    if exam is None:
        raise RuntimeError("evaluator did not record the exam")
    atomic_write(out / "admission-exam.json", exam)
    report = statement(exam)["admission_exam"]
    if report["trees"] != args.tree:
        raise ValueError("the signed exam used other tree files")
    print(json.dumps({"training_pool": train, "passed": report["result"]["passed"],
                      "criteria": report["result"]["criteria"], "receipt": str(out / "admission-exam.json")}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"a1-rerun: {error}", file=sys.stderr)
        sys.exit(1)
