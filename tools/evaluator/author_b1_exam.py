#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Interactive, owner-only authoring of the private B1 conversation exam.

Run through sudo in the examiner's own terminal. The completed task file is
written directly into evaluator custody. Only its digest and counts need to
be returned to the researcher. Interrupted authoring resumes from a private
worksheet, which the evaluator never exposes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import secrets
import stat
import sys
import tempfile

STATE = Path("/var/lib/noetaryn-eval")
KINDS = ("factual", "format", "abstention")
MAX_TEXT_BYTES = 128 << 10


def private_path(path, uid, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
        raise ValueError(f"invalid evaluator custody at {path.name}")


def write_private(path, value, uid, gid, *, replace=False):
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            os.fchmod(output.fileno(), 0o600)
            os.fchown(output.fileno(), uid, gid)
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
            if replace:
                temporary.replace(path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return " ".join(text.split()).lower()


def nonempty(text):
    return isinstance(text, str) and bool(text.strip()) and len(text.encode("utf-8")) <= MAX_TEXT_BYTES


def requirement(message):
    value = json.loads(message)
    if not isinstance(value, dict):
        raise ValueError("requirement must be a JSON object")
    kind = value.get("type")
    if kind == "json_object" and set(value) == {"type", "keys"}:
        keys = value["keys"]
        if isinstance(keys, list) and 1 <= len(keys) <= 64 and all(nonempty(k) for k in keys) and len(set(keys)) == len(keys):
            return value
    if kind in ("json_array", "lines"):
        field, minimum = ("length", 0) if kind == "json_array" else ("count", 1)
        if set(value) == {"type", field} and type(value[field]) is int and minimum <= value[field] <= 64:
            return value
    raise ValueError("use json_object/keys, json_array/length, or lines/count")


def answers(message, context, factual):
    values = json.loads(message)
    if not isinstance(values, list) or not 1 <= len(values) <= 32 or not all(nonempty(v) for v in values):
        raise ValueError("enter a JSON array of one to 32 nonempty accepted answers")
    if factual and any(normalized(v) not in normalized(context) for v in values):
        raise ValueError("each factual answer must occur in the displayed context")
    return values


def excerpt(text, limit):
    prefix = text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    if len(prefix) < len(text) and " " in prefix:
        prefix = prefix.rsplit(" ", 1)[0]
    return prefix.strip()


def prompt(task):
    if task["kind"] == "format":
        return task["instruction"]
    return f'Context:\n{task["context"]}\n\nQuestion:\n{task["question"]}'


def author(kind, index, articles, budget):
    task = {"id": f"{kind}-{index + 1:04d}", "kind": kind}
    if kind == "format":
        instruction = input("Write a response-format instruction: ").strip()
        if not nonempty(instruction):
            raise ValueError("instruction is empty")
        task.update(instruction=instruction, requirement=requirement(input("Requirement (JSON): ")))
    else:
        article = secrets.choice(articles)
        context = excerpt(article["body"]["text"], budget * 3 // 4)
        print(f"\nPrivate article excerpt:\n{context}\n", flush=True)
        label = "answerable" if kind == "factual" else "unanswerable"
        question = input(f"Write an {label} question, or leave blank for another excerpt: ").strip()
        if not nonempty(question):
            return None
        task.update(article=f'{article["source_sha256"]}/{article["key"]}', context=context, question=question,
                    answers=answers(input("Accepted answers (JSON array): "), context, kind == "factual"))
    if len(prompt(task).encode("utf-8")) > budget:
        raise ValueError("prompt exceeds the byte-fallback token budget; shorten the instruction or question")
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--protocol", required=True)
    for kind in KINDS:
        parser.add_argument(f"--{kind}", required=True, type=int)
    parser.add_argument("--context-tokens", type=int, default=1024)
    parser.add_argument("--max-answer-tokens", type=int, default=128)
    args = parser.parse_args()
    if os.geteuid() != 0 or not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("the owner must run this tool with sudo in a private interactive terminal")
    if not all(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name) for name in (args.pool, args.protocol)):
        raise ValueError("invalid pool or protocol name")
    counts = {kind: getattr(args, kind) for kind in KINDS}
    budget = args.context_tokens - args.max_answer_tokens - 4
    if any(not 1 <= n <= 100_000 for n in counts.values()) or not 1 <= args.max_answer_tokens <= 256 or budget <= 32:
        raise ValueError("invalid question counts or model context and answer limits")
    evaluator = pwd.getpwnam("noetaryn-eval")
    uid, gid = evaluator.pw_uid, evaluator.pw_gid
    pool = STATE / "pools" / args.pool
    for directory in (STATE, pool.parent, pool):
        private_path(directory, uid, directory=True)
    held = pool / "heldout.jsonl"
    private_path(held, uid)
    articles = [document for line in held.read_text(encoding="utf-8").splitlines()
                if (document := json.loads(line))["body"]["type"] == "article"]
    if not articles:
        raise ValueError("hold-out contains no articles")
    exams = STATE / "conversation-exams"
    if not exams.exists():
        exams.mkdir(mode=0o700)
        os.chown(exams, uid, gid)
    private_path(exams, uid, directory=True)
    target = exams / (args.protocol + ".json")
    draft = exams / ("." + args.protocol + ".authoring.json")
    if target.exists():
        raise FileExistsError("the protocol question file already exists")
    settings = vars(args)
    tasks = []
    if draft.exists():
        private_path(draft, uid)
        saved = json.loads(draft.read_bytes())
        if saved["settings"] != settings:
            raise ValueError("resume with the same authoring settings")
        tasks = saved["tasks"]
    used = {prompt(t) for t in tasks}
    for kind in KINDS:
        start = sum(t["kind"] == kind for t in tasks)
        for index in range(start, counts[kind]):
            while True:
                print(f"\n{kind} {index + 1}/{counts[kind]}", flush=True)
                try:
                    task = author(kind, index, articles, budget)
                    if task is None:
                        continue
                    if prompt(task) in used:
                        raise ValueError("this prompt has already been authored")
                except ValueError as error:
                    print(f"{error}. Try again.", flush=True)
                    continue
                break
            tasks.append(task)
            used.add(prompt(task))
            write_private(draft, {"settings": settings, "tasks": tasks}, uid, gid, replace=True)
    digest = write_private(target, {"format": "noetaryn.conversation-exam", "format_version": 1, "tasks": tasks}, uid, gid)
    draft.unlink(missing_ok=True)
    print(json.dumps({"protocol": args.protocol, "questions_sha256": digest, "counts": counts}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Authoring interrupted. Resume with the same command.", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, KeyError) as error:
        print(f"author-b1-exam: {error}", file=sys.stderr)
        sys.exit(1)
