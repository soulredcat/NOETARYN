# Contributing to NOETARYN

NOETARYN is research software licensed under the Apache License 2.0 (LICENSE, NOTICE). The charter and the architecture decisions up to December 2026 are in the Git history (commit e1c71db); the instructions for contributors and coding agents and the folder map are in AGENTS.md.

## Licensing of contributions
- Under Section 5 of the Apache License 2.0, any contribution you intentionally submit for inclusion is licensed under Apache-2.0, without additional terms. No separate contributor agreement is used.
- Sign off every commit (`git commit -s`). The sign-off certifies the Developer Certificate of Origin 1.1 (https://developercertificate.org): you wrote the change or otherwise have the right to submit it under the project's license.
- Every new project-owned source file (`.rs`, `.sh`, `.py`, `.sql`, `.cu`, `.cuh`) starts with `SPDX-License-Identifier: Apache-2.0` in a comment within its first three lines. A shell script with a shebang puts it on line 2.
- Third-party code is accepted only under a license compatible with Apache-2.0 distribution. Keep its copyright and license notices intact, never relicense it as Apache-2.0, and record it in docs/operations/DEPENDENCIES.md.
- `python3 -I tools/checks/licenses.py` must pass. It checks the license text, the SPDX headers, the dependency licenses and the dependency inventory.

## What must never be submitted
- Model weights, checkpoints and optimizer states.
- Training data, test and evaluation data, exam items and seeds.
- Credentials and `.env` files.
- Private databases, object stores and catalog backups.
- Hardware inventories and the specifications of test and development machines.
- Material from other projects that you have no right to contribute.

These stay outside the public repository (PUBLICATION.md); the Apache-2.0 license does not extend to them.

## Engineering rules
- **Gates.** Work is planned with CodingFlowNode (AGENTS.md): a task counts as done only with passed evidence, and a gate with a command runs that command itself. A mechanism is prototyped, validated, profiled and then optimized; full training runs only on validated, optimized paths.
- The repository rules are absolute, for people and AI agents alike: every folder has one responsibility and a row in the folder map of AGENTS.md, a folder holds at most 10 files outside the root, source files stay within 200 lines for entry points and tools scripts, 300 for library modules and 400 for tests, SQL and CUDA, there is no dead code, and code is rebuilt instead of patched around. `tools/checks/` enforces them. Run the checks of `.github/workflows/checks.yml` before submitting; GitHub runs them on each push and pull request. On a machine with a GPU and PostgreSQL 18, `tools/checks/local.sh` runs all of them and fails if any test skips, which also covers the CUDA tests that GitHub's runner skips.
- All repository text is English: code, comments, documentation and commit messages (ADR-021).
- Code is permanent (ADR-022). No placeholders, stopgaps or simulated features. A research prototype is a real, tested implementation that answers one question; it becomes the optimized implementation or is removed once the question is answered (ADR-035). A faster path replaces a slower one only after it is validated against the reference implementation and measured.
- Before submitting, run the tests and the lints:
  - `cargo test --offline --workspace`
  - `cargo clippy --offline --workspace --all-targets --all-features`
  - `python3 -m unittest discover -s tests -v`
- Experiments are pre-registered before data generation and training (docs/experiments/G1.md, docs/experiments/R1.md), and negative results are kept.
- The independent evaluator's custody boundary (docs/evaluation/EVALUATOR.md) is changed only through reviewed changes that keep exam items, seeds, keys and decisions out of reach of the researcher and the candidate.

## Conduct
Participation is governed by CODE_OF_CONDUCT.md. Report security problems as described in SECURITY.md, not in public issues.
