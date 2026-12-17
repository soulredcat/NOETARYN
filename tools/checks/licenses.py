#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks the repository's licensing policy (docs/operations/DEPENDENCIES.md, DECISIONS.md ADR-024).

1. LICENSE is the unmodified Apache License 2.0 text and NOTICE exists.
2. Every workspace package declares `Apache-2.0`.
3. Every tracked project-owned source file (.rs, .sh, .py, .sql, .cu, .cuh)
   carries `SPDX-License-Identifier: Apache-2.0` in its first three lines.
   Files whose bytes are identity-pinned (applied SQL migrations) are listed
   in IDENTITY_PINNED; LICENSE covers them.
4. Every third-party package in the Linux build closure (cargo metadata,
   offline, exact Cargo.lock versions) has an SPDX license expression that
   can be satisfied by licenses compatible with distributing NOETARYN under
   Apache-2.0.
5. The dependency inventory in docs/operations/DEPENDENCIES.md lists exactly that
   closure (name, version, license), so attribution stays current.

Run from anywhere: `python3 -I tools/checks/licenses.py`. Exit status 0 means
compliant; 1 lists every violation.
"""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
# SHA-256 of https://www.apache.org/licenses/LICENSE-2.0.txt.
APACHE_2_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
SPDX_TAG = "SPDX-License-Identifier: Apache-2.0"
HEADER_SUFFIXES = {".rs", ".sh", ".py", ".sql", ".cu", ".cuh"}
# Migrations are pinned by SHA-256 in the catalog binary (ADR-011); editing
# an applied migration would break every catalog that ran it.
IDENTITY_PINNED = {"db/migrations/0001_catalog.sql", "db/migrations/0002_integrity.sql"}
# Licenses under which third-party code may be used by and distributed with
# an Apache-2.0 project. Copyleft, non-commercial and unknown licenses fail.
ALLOWED = {
    "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "MIT", "MIT-0", "BSD-2-Clause",
    "BSD-3-Clause", "ISC", "Zlib", "Unicode-3.0", "Unicode-DFS-2016", "BSL-1.0",
    "Unlicense", "CC0-1.0", "0BSD",
}
TARGET = "x86_64-unknown-linux-gnu"


def tokens(expr):
    expr = expr.replace("/", " OR ")
    return re.findall(r"\(|\)|[A-Za-z0-9.+-]+(?: WITH [A-Za-z0-9.+-]+)?", expr)


def satisfiable(expr):
    """True if the SPDX expression can be met using ALLOWED licenses only."""
    toks = tokens(expr)
    pos = 0

    def primary():
        nonlocal pos
        if pos >= len(toks):
            raise ValueError("truncated expression")
        tok = toks[pos]
        pos += 1
        if tok == "(":
            value = disjunction()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError("unbalanced parentheses")
            pos += 1
            return value
        return tok in ALLOWED

    def conjunction():
        nonlocal pos
        value = primary()
        while pos < len(toks) and toks[pos] == "AND":
            pos += 1
            value = primary() and value
        return value

    def disjunction():
        nonlocal pos
        value = conjunction()
        while pos < len(toks) and toks[pos] == "OR":
            pos += 1
            value = conjunction() or value
        return value

    result = disjunction()
    if pos != len(toks):
        raise ValueError("trailing tokens")
    return result


def tracked_files():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


def main():
    problems = []

    license_file = ROOT / "LICENSE"
    if not license_file.is_file() or hashlib.sha256(license_file.read_bytes()).hexdigest() != APACHE_2_SHA256:
        problems.append("LICENSE is missing or differs from the official Apache License 2.0 text")
    notice = ROOT / "NOTICE"
    if not notice.is_file() or not notice.read_text(encoding="utf-8").strip():
        problems.append("NOTICE is missing or empty")

    headers = 0
    for path in tracked_files():
        p = pathlib.PurePosixPath(path)
        if p.suffix not in HEADER_SUFFIXES or path in IDENTITY_PINNED:
            continue
        full = ROOT / path
        if not full.is_file():
            continue
        head = full.read_text(encoding="utf-8", errors="replace").split("\n")[:3]
        if not any(SPDX_TAG in line for line in head):
            problems.append(f"{path}: no '{SPDX_TAG}' in the first three lines")
        headers += 1

    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--offline", "--locked", "--format-version", "1", "--filter-platform", TARGET],
        cwd=ROOT, capture_output=True, check=True).stdout)
    packages = {p["id"]: p for p in meta["packages"]}
    workspace = set(meta["workspace_members"])
    for pid in sorted(workspace):
        p = packages[pid]
        if p.get("license") != "Apache-2.0":
            problems.append(f"workspace package {p['name']}: license is {p.get('license')!r}, not 'Apache-2.0'")

    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    seen, stack = set(), list(workspace)
    while stack:
        for dep in nodes[stack.pop()]["deps"]:
            if dep["pkg"] not in seen:
                seen.add(dep["pkg"])
                stack.append(dep["pkg"])
    closure = {}
    for pid in seen - workspace:
        p = packages[pid]
        expr = p.get("license")
        closure[(p["name"], p["version"])] = expr
        if not expr:
            problems.append(f"{p['name']} {p['version']}: no SPDX license expression (license file only); review by hand")
            continue
        try:
            if not satisfiable(expr):
                problems.append(f"{p['name']} {p['version']}: license '{expr}' is not on the compatible list")
        except ValueError as e:
            problems.append(f"{p['name']} {p['version']}: unparseable license '{expr}' ({e})")

    deps_doc = (ROOT / "docs" / "operations" / "DEPENDENCIES.md").read_text(encoding="utf-8")
    section = deps_doc.split("## Full closure", 1)[-1].split("\n## ", 1)[0]
    listed = {(m[0], m[1]): m[2].strip() for m in re.findall(r"^\| ([A-Za-z0-9_-]+) \| ([0-9][^ |]*) \| ([^|]+?) \|$", section, re.M)}
    documented = {k: v for k, v in closure.items() if v}
    for key in sorted(documented.keys() - listed.keys()):
        problems.append(f"docs/operations/DEPENDENCIES.md: {key[0]} {key[1]} missing from the full closure")
    for key in sorted(listed.keys() - documented.keys()):
        problems.append(f"docs/operations/DEPENDENCIES.md: {key[0]} {key[1]} listed but not in the build closure")
    for key in sorted(listed.keys() & documented.keys()):
        if listed[key] != documented[key]:
            problems.append(f"docs/operations/DEPENDENCIES.md: {key[0]} {key[1]} listed as '{listed[key]}', Cargo says '{documented[key]}'")
    match = re.search(r"Total third-party packages: (\d+)\.", deps_doc)
    if not match or int(match.group(1)) != len(closure):
        problems.append(f"docs/operations/DEPENDENCIES.md: total third-party packages should be {len(closure)}")

    if problems:
        print("license check: FAILED", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print(f"license check: ok ({headers} source files with SPDX headers, {len(workspace)} workspace packages Apache-2.0, "
          f"{len(closure)} third-party packages with compatible licenses, inventory current)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
