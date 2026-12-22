# Contributing to NOETARYN

NOETARYN is research software licensed under the Apache License 2.0 (LICENSE, NOTICE). The charter is GOAL.md; architecture decisions are in DECISIONS.md.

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
- **Super-absolute: stage-gate development** (AGENTS.md section 0, ADR-035). Stages follow ROADMAP.md in dependency order, each behind Entry and Exit Gates, and every new mechanism passes an Innovation Gate and a Validation Gate. A mechanism is prototyped, validated, profiled and then optimized; full training runs only on qualified, optimized paths.
- The repository rules in AGENTS.md are absolute, for people and AI agents alike. They cover the folder map and hierarchy, the file length limits, no dead code, and rebuilding instead of patching around. Run every check listed there before submitting; GitHub runs them on each push and pull request.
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
