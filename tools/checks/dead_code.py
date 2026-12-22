#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""No dead code (AGENTS.md section 3): the repository-wide part of the rule.

The compiler denies unused private items, imports, variables and
unreachable code in every crate (workspace lints in Cargo.toml). This check
covers what a single compilation cannot see:
- suppressions: `allow`/`expect` of dead_code or unused lints, `noqa`
  markers, and code disabled with `cfg(any())`;
- public Rust items (module-level items and inherent methods) that nothing
  else in the workspace names;
- Python functions and classes, and shell functions, that are never named
  outside their definition;
- dependencies a crate declares but never uses, and workspace dependencies
  no crate declares.

Without arguments every tracked and untracked (not ignored) file is checked.
With --staged (the pre-commit hook) the files of the index are checked as
the index records them: the tree the commit records, without the untracked
files and unstaged edits that other work leaves in a shared checkout. Exit status 1 lists every finding. Standard library
only; run with `python3 -I tools/checks/dead_code.py`.
"""

import ast
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SUPPRESSIONS = re.compile(
    r"(allow|expect)\s*\(\s*(dead_code|unused)|#\s*noqa|cfg\s*\(\s*any\s*\(\s*\)\s*\)"
)
RUST_ITEM = re.compile(r"^pub (?:async )?(?:unsafe )?(?:const )?(fn|struct|enum|trait|const|static|type) ([A-Za-z_][A-Za-z0-9_]*)")
RUST_METHOD = re.compile(r"^    pub (?:async )?(?:unsafe )?(?:const )?fn ([A-Za-z_][A-Za-z0-9_]*)")
SHELL_FN = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{")
# Entry points the toolchain calls by convention.
CONVENTIONAL = {"main", "setUp", "tearDown", "setUpClass", "tearDownClass"}


# With --staged: the bytes of each file as the index records them.
INDEX = {}


def tracked(staged):
    listing = ["ls-files", "--cached"] + ([] if staged else ["--others", "--exclude-standard"])
    out = subprocess.run(["git", "-C", str(ROOT), *listing], check=True, capture_output=True, text=True).stdout
    if not staged:
        return [p for p in out.split("\n") if p and (ROOT / p).is_file()]
    entries = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "-s", "-z"], check=True, capture_output=True).stdout
    blobs = {}
    for entry in entries.decode("utf-8").split("\0"):
        if entry:
            meta, path = entry.split("\t", 1)
            mode, blob = meta.split()[:2]
            if mode != "160000":
                blobs[path] = blob
    paths = sorted(blobs)
    batch = subprocess.run(["git", "-C", str(ROOT), "cat-file", "--batch"], input="".join(blobs[p] + "\n" for p in paths).encode(), check=True, capture_output=True).stdout
    at = 0
    for path in paths:
        header = batch.index(b"\n", at)
        size = int(batch[at:header].split()[2])
        INDEX[path] = batch[header + 1:header + 1 + size]
        at = header + 2 + size
    return paths


def read(path):
    if path in INDEX:
        return INDEX[path].decode("utf-8")
    return (ROOT / path).read_text(encoding="utf-8")


def uses(name, corpus, definition_lines):
    """Occurrences of `name` as a word, minus those on its definition lines."""
    total = len(re.findall(rf"\b{re.escape(name)}\b", corpus))
    return total - definition_lines


def rust_findings(files):
    corpus = "\n".join(read(p) for p in files)
    findings = []
    for path in files:
        if "/src/" not in path:
            continue
        top, after_test = "", False
        for number, line in enumerate(read(path).split("\n"), 1):
            if line and not line[0].isspace() and not line.startswith(("//", "#", "}")):
                top = line
            if line.lstrip().startswith(("#[test]", "#[tokio::test")):
                after_test = True
                continue
            m = RUST_ITEM.match(line)
            name = m.group(2) if m else None
            if not name:
                mm = RUST_METHOD.match(line)
                if mm and top.startswith("impl") and " for " not in top:
                    name = mm.group(1)
            if name and not after_test and name not in CONVENTIONAL and uses(name, corpus, 1) <= 0:
                findings.append(f"{path}:{number}: public item `{name}` is never used in the workspace")
            if line.strip() and not line.lstrip().startswith(("#[", "///")):
                after_test = False
    return findings


def python_findings(files, shell_corpus):
    corpus = "\n".join(read(p) for p in files) + "\n" + shell_corpus
    findings = []
    for path in files:
        tree = ast.parse(read(path), filename=path)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = node.name
                if name.startswith("test") or name in CONVENTIONAL:
                    continue
                bases = [getattr(b, "attr", getattr(b, "id", "")) for b in getattr(node, "bases", [])]
                if "TestCase" in bases:
                    continue  # collected by unittest discovery
                if uses(name, corpus, 1) <= 0:
                    findings.append(f"{path}:{node.lineno}: `{name}` is never used")
    return findings


def shell_findings(files):
    corpus = "\n".join(read(p) for p in files)
    findings = []
    for path in files:
        for number, line in enumerate(read(path).split("\n"), 1):
            m = SHELL_FN.match(line)
            if m and uses(m.group(1), corpus, 1) <= 0:
                findings.append(f"{path}:{number}: shell function `{m.group(1)}` is never called")
    return findings


def dependency_findings(files):
    findings = []
    root = tomllib.loads(read("Cargo.toml"))
    declared = set()
    for manifest in [p for p in files if p.startswith("crates/") and p.endswith("/Cargo.toml")]:
        crate = manifest.rsplit("/", 1)[0]
        toml = tomllib.loads(read(manifest))
        own_name = toml["package"]["name"]
        sources = "\n".join(read(p) for p in files if p.startswith(crate + "/") and p.endswith(".rs"))
        for table in ("dependencies", "dev-dependencies", "build-dependencies"):
            for dep, spec in toml.get(table, {}).items():
                declared.add(dep)
                if dep == own_name:
                    continue  # the crate enabling its own features for its tests
                ident = (spec.get("package", dep) if isinstance(spec, dict) else dep).replace("-", "_")
                if not re.search(rf"\b{re.escape(ident)}\b", sources):
                    findings.append(f"{manifest}: dependency `{dep}` ({table}) is never used")
    for dep in root.get("workspace", {}).get("dependencies", {}):
        if dep not in declared:
            findings.append(f"Cargo.toml: workspace dependency `{dep}` is declared by no crate")
    return findings


def main(argv):
    if argv not in ([], ["--staged"]):
        print("usage: dead_code.py [--staged]", file=sys.stderr)
        return 2
    files = tracked(argv == ["--staged"])
    me = str(Path(__file__).resolve().relative_to(ROOT))
    code = [p for p in files if p.endswith((".rs", ".py", ".sh", ".cu", ".cuh")) and p != me]
    findings = []
    for path in code:
        for number, line in enumerate(read(path).split("\n"), 1):
            if SUPPRESSIONS.search(line):
                findings.append(f"{path}:{number}: dead-code suppression or disabled code")
    rust = [p for p in files if p.endswith(".rs")]
    python = [p for p in files if p.endswith(".py")]
    shell = [p for p in files if p.endswith(".sh")]
    shell_corpus = "\n".join(read(p) for p in shell)
    findings += rust_findings(rust) + python_findings(python, shell_corpus) + shell_findings(shell)
    findings += dependency_findings(files)
    for finding in findings:
        print(f"dead_code: {finding}", file=sys.stderr)
    if findings:
        print(f"dead_code: {len(findings)} finding(s); see AGENTS.md section 3", file=sys.stderr)
        return 1
    print(f"dead_code: ok ({len(code)} source files)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
