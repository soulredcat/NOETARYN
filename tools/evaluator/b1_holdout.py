#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the independent B1 hold-out, split and training-pool exclusion check.

Run from the researcher's terminal after installing the evaluator. The
candidate never receives held-out text; only verified identities and signed
aggregate receipts are written to the private workspace.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from receipts import select_receipt, validate_log

ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = ROOT / "tools/evaluator/run.sh"
VERIFY = Path("/usr/local/libexec/noetaryn/noetaryn-evaluator")
DATA = ROOT / "target/release/noetaryn-data"
STORE = ROOT / "target/release/noetaryn-store"


def atomic_write(path, data):
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("wb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def run(command, **kwargs):
    return subprocess.run([str(arg) for arg in command], check=True, stdout=subprocess.PIPE, **kwargs).stdout


def statement(receipt):
    return json.loads(json.loads(receipt)["statement"])


def catalog_environment(private):
    env = os.environ.copy()
    if not env.get("NOETARYN_PG"):
        for line in (private / ".env").read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().partition("=")
            if separator and key == "NOETARYN_PG":
                env[key] = value.strip().strip('"').strip("'")
                break
    if not env.get("NOETARYN_PG"):
        raise ValueError("set NOETARYN_PG or supply the private catalog .env")
    return env


def pipe_pool(cas, pool, command, log_path):
    with log_path.open("ab") as log:
        producer = subprocess.Popen([str(DATA), "export-pool", "--cas", str(cas), "--pool", pool], stdout=subprocess.PIPE, stderr=log)
        try:
            consumer = subprocess.Popen([str(arg) for arg in command], stdin=producer.stdout, stdout=subprocess.PIPE, stderr=log)
        except OSError:
            producer.terminate()
            producer.wait()
            raise
        finally:
            producer.stdout.close()
        output, _ = consumer.communicate()
        status = producer.wait()
    if status or consumer.returncode:
        raise RuntimeError(f"pool stream or evaluator failed; see {log_path}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_root", type=Path)
    parser.add_argument("pool", help="published unsplit pool SHA-256")
    parser.add_argument("--name", default="b1")
    parser.add_argument("--articles-per-million", type=int, default=1000)
    parser.add_argument("--dialogues-per-million", type=int, default=50000)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{64}", args.pool) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.name):
        raise ValueError("invalid pool digest or hold-out name")
    if not all(1 <= rate < 1_000_000 for rate in (args.articles_per_million, args.dialogues_per_million)):
        raise ValueError("hold-out rates must be in 1..999999")
    os.umask(0o077)
    private = args.private_root.resolve()
    cas = private / "data/private/cas"
    out = private / "data/private/b1" / ("holdout-" + args.name)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = catalog_environment(private)
    run([STORE, "catalog", "admitted", args.pool], cwd=private, env=env)
    signers = out / "allowed_signers"
    key = run([EVALUATOR, "public-key"])
    if key.strip() != (ROOT / "contracts/evaluator/allowed_signers").read_bytes().strip():
        raise ValueError("installed evaluator key differs from the recorded signing key")
    atomic_write(signers, key)

    def verified_log():
        data = run([EVALUATOR, "log", "--pool", args.name])
        path = out / "receipts.jsonl"
        atomic_write(path, data)
        if data:
            run([VERIFY, "verify", "--allowed-signers", signers, path])
            validate_log(data, [("pool.name", args.name), ("pool.sha256", args.pool)])
        return data

    # The append-only evaluator log is authoritative, even after a command
    # was interrupted before its local receipt was written.
    subject = [("pool.name", args.name)]
    log = verified_log()
    holdout = select_receipt(log, "holdout", subject)
    if holdout is None:
        print("B1: independent evaluator is drawing the hold-out", flush=True)
        pipe_pool(cas, args.pool, [EVALUATOR, "holdout", "--name", args.name, "--pool", args.pool,
                                  "--articles-per-million", args.articles_per_million,
                                  "--dialogues-per-million", args.dialogues_per_million], out / "holdout.log")
        holdout = select_receipt(verified_log(), "holdout", subject)
    if holdout is None:
        raise RuntimeError("evaluator did not record the hold-out")
    drawn = statement(holdout)["holdout"]
    rates = {"articles_per_million": args.articles_per_million, "dialogues_per_million": args.dialogues_per_million}
    if drawn["pool_sha256"] != args.pool or drawn["rates"] != rates:
        raise ValueError("the named hold-out already binds a different pool or selection rate")
    if not drawn["held_out_articles"] or not drawn["held_out_dialogues"]:
        raise ValueError("the hold-out requires both articles and dialogues")
    atomic_write(out / "holdout.json", holdout)
    keys = run([EVALUATOR, "heldout-keys", "--name", args.name])
    if hashlib.sha256(keys).hexdigest() != drawn["identities_sha256"]:
        raise ValueError("held-out identities do not match the signed receipt")
    key_path = out / "held-out.txt"
    atomic_write(key_path, keys)
    print("B1: hold-out verified; building training pool", flush=True)

    split_path = out / "split.json"
    if split_path.exists():
        split = json.loads(split_path.read_bytes())
    else:
        result = run([DATA, "split", "--cas", cas, "--pool", args.pool, "--held-out", key_path], cwd=private, env=env)
        atomic_write(split_path, result)
        split = json.loads(result)
    split = split["result"]
    train = split["manifest"]
    total_held = drawn["held_out_articles"] + drawn["held_out_dialogues"]
    total = drawn["stream"]["articles"] + drawn["stream"]["dialogues"]
    if split["pool"] != args.pool or split["held_out_documents"] != total_held or split["documents"] != total - total_held:
        raise ValueError("split record disagrees with the signed hold-out")
    manifest_bytes = run([STORE, "cas", "cat", cas, train])
    if hashlib.sha256(manifest_bytes).hexdigest() != train:
        raise ValueError("training pool manifest digest differs")
    manifest = json.loads(manifest_bytes)
    if (args.pool not in manifest["parent_digests"] or
            manifest["attributes"]["held_out_identities_sha256"] != drawn["identities_sha256"]):
        raise ValueError("training pool manifest does not bind the hold-out identities")
    run([STORE, "catalog", "admitted", train], cwd=private, env=env)

    fields = subject + [("training_pool.training_pool_sha256", train)]
    checked = select_receipt(verified_log(), "training-pool", fields, latest=True)
    if checked is None:
        print("B1: independent training-pool check", flush=True)
        pipe_pool(cas, train, [EVALUATOR, "check-pool", "--name", args.name, "--train", train], out / "check-pool.log")
        checked = select_receipt(verified_log(), "training-pool", fields, latest=True)
    if checked is None:
        raise RuntimeError("evaluator did not record the training-pool check")
    atomic_write(out / "training-pool.json", checked)
    check = statement(checked)["training_pool"]
    if check["held_out_pool_sha256"] != args.pool or check["excluded"] is not True:
        raise ValueError("independent training-pool check found held-out exposure")
    for kind in ("articles", "dialogues"):
        if check["stream"][kind] != drawn["stream"][kind] - drawn["held_out_" + kind]:
            raise ValueError("checked pool size disagrees with the signed hold-out")
    print(json.dumps({"holdout": args.name, "training_pool": train, "receipts": str(out / "receipts.jsonl")}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"b1-holdout: {error}", file=sys.stderr)
        sys.exit(1)
