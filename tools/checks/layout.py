#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Folder and file rules (AGENTS.md sections 1 and 2); absolute.

- Every directory holding repository files, at any depth, has a row in the
  folder map of AGENTS.md stating its single responsibility, and every row
  names an existing directory.
- A folder holds at most 10 files (the repository root excepted); more are
  grouped into subfolders by responsibility.
- Folder names reserved for private material are refused at any depth.
- Every Rust module root (lib.rs, main.rs, mod.rs) states its
  responsibility in a `//!` comment right after the SPDX line.
- Line limits: 200 for entry points (main.rs, lib.rs, mod.rs) and scripts
  in tools/; 300 for library modules; 400 for tests, SQL and CUDA sources.

Without arguments (the pre-commit hook) the files staged for commit are
checked against the placement and length rules, and the indexed folder map
against the index, the tree the commit records: untracked files that other work
leaves in a shared checkout are not part of the commit. With --all, every
tracked and untracked (not ignored) file. Exit status 1 on any violation.
Standard library only; run with `python3 -I`.
"""

import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
MAP_ROW = re.compile(r"^\| `([^`]+)/` \| .+ \|$")

ROOT_FILES = {
    ".gitignore", "Cargo.toml", "Cargo.lock", "LICENSE", "NOTICE",
    "GITHUB_METADATA.txt", "OWNER_INPUTS.template.json",
}
# Reserved for private material by the hooks and .gitignore (ADR-017).
RESERVED = {"data", "datasets", "eval-data", "restricted", "artifacts", "runs", "checkpoints"}
MAX_FILES_PER_FOLDER = 10

ENTRY_NAMES = {"main.rs", "lib.rs", "mod.rs"}
SOURCE_SUFFIXES = {".rs", ".py", ".sh", ".sql", ".cu", ".cuh"}
LIMIT_ENTRY, LIMIT_LIBRARY, LIMIT_TEST = 200, 300, 400

# Files whose bytes are pinned by SHA-256 and can never change (ADR-011).
IDENTITY_PINNED = {"db/migrations/0001_catalog.sql", "db/migrations/0002_integrity.sql"}


def git(*args):
    out = subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout
    return [line for line in out.split("\n") if line]


def folder_map(staged):
    """Folders named in the AGENTS.md map: the indexed copy when checking a commit."""
    if staged:
        text = subprocess.run(["git", "-C", str(ROOT), "show", ":AGENTS.md"], check=True, capture_output=True, text=True).stdout
    else:
        text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    return {m.group(1) for m in map(MAP_ROW.match, text.split("\n")) if m}


def is_test(path):
    parts = path.split("/")
    name = parts[-1]
    return (
        "tests" in parts[:-1]
        or name == "tests.rs"
        or (name.startswith("tests_") and name.endswith(".rs"))
        or (name.startswith("test_") and name.endswith(".py"))
    )


def limit(path):
    """Line limit of a source file, or None for files without one."""
    suffix = PurePosixPath(path).suffix
    if suffix not in SOURCE_SUFFIXES:
        return None
    if path.startswith("tools/") or PurePosixPath(path).name in ENTRY_NAMES:
        return LIMIT_ENTRY
    if suffix in {".sql", ".cu", ".cuh"} or is_test(path):
        return LIMIT_TEST
    return LIMIT_LIBRARY


def placement(path):
    """Why the path is misplaced, or None if it is where it belongs."""
    parts = path.split("/")
    if len(parts) == 1:
        if path in ROOT_FILES or path.endswith(".md"):
            return None
        return "file at the repository root that is not a record or workspace file"
    reserved = RESERVED.intersection(parts[:-1])
    if reserved:
        return f"folder name '{sorted(reserved)[0]}' is reserved for private material"
    if parts[0] == "crates" and len(parts) > 3:
        if parts[2] not in {"src", "tests"}:
            return "crate content belongs in src/ or tests/"
        if PurePosixPath(path).suffix not in {".rs", ".cu", ".cuh"}:
            return "only Rust and CUDA sources belong in a crate's src/ and tests/"
    if parts[0] == "db" and not (len(parts) == 3 and parts[1] == "migrations" and path.endswith(".sql")):
        return "db/ holds only db/migrations/*.sql"
    if parts[0] in {"noetaryn", "tests"} and not path.endswith(".py"):
        return f"{parts[0]}/ holds only Python sources"
    if PurePosixPath(path).name in ENTRY_NAMES:
        head = (ROOT / path).read_text(encoding="utf-8").split("\n")[:2]
        if len(head) < 2 or not head[1].startswith("//!"):
            return "module root must state its responsibility in a //! comment after the SPDX line"
    return None


def folder_problems(paths, staged):
    """Folder map coverage and folder sizes over the whole tree."""
    mapped = folder_map(staged)
    counts, folders = {}, set()
    for path in paths:
        parent = PurePosixPath(path).parent
        if str(parent) != ".":
            counts[str(parent)] = counts.get(str(parent), 0) + 1
        for ancestor in parent.parents:
            if str(ancestor) != ".":
                folders.add(str(ancestor))
        if str(parent) != ".":
            folders.add(str(parent))
    problems = [f"{d}/: folder has no row in the AGENTS.md folder map" for d in sorted(folders - mapped)]
    problems += [f"{d}/: AGENTS.md folder map row names a folder that does not exist" for d in sorted(mapped - folders)]
    problems += [
        f"{d}/: {n} files, limit {MAX_FILES_PER_FOLDER}; group them into subfolders by responsibility"
        for d, n in sorted(counts.items()) if n > MAX_FILES_PER_FOLDER
    ]
    return problems


def lines(path):
    with open(ROOT / path, "rb") as f:
        return sum(1 for _ in f)


def main(argv):
    if argv not in ([], ["--all"]):
        print("usage: layout.py [--all]", file=sys.stderr)
        return 2
    listing = ["ls-files", "--cached"] + (["--others", "--exclude-standard"] if argv == ["--all"] else [])
    everything = [p for p in git(*listing) if (ROOT / p).is_file()]
    if argv == ["--all"]:
        paths = everything
    else:
        paths = [p for p in git("diff", "--cached", "--name-only", "--diff-filter=ACMR") if (ROOT / p).is_file()]
    problems = folder_problems(everything, argv != ["--all"])
    for path in sorted(set(paths)):
        where = placement(path)
        if where:
            problems.append(f"{path}: {where}")
        cap = limit(path)
        if cap is not None and path not in IDENTITY_PINNED:
            count = lines(path)
            if count > cap:
                problems.append(f"{path}: {count} lines, limit {cap}; split it along its responsibilities")
    for problem in problems:
        print(f"layout: {problem}", file=sys.stderr)
    if problems:
        print(f"layout: {len(problems)} problem(s); see AGENTS.md", file=sys.stderr)
        return 1
    print(f"layout: ok ({len(paths)} files checked, {len(folder_map(argv != ["--all"]))} mapped folders)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
