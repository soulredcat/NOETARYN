# Responsible research disclosure

NOETARYN aims to contribute scientifically useful research through reviewed publications, selected reproducible experiments, and transparent reporting of limitations. Internal code, private data, credentials, blind evaluation sets and sensitive capability artifacts are not automatically released. Publication requires human approval, rights review and security assessment. Any reported capability must be supported by evidence; negative results and uncertainty are not concealed to inflate claims.

## What never goes to this repository
Credentials and `.env` files; training data; test and evaluation data, including held-out and exam split seeds; model weights, checkpoints and optimizer states; object stores and catalog backups; raw hardware inventory and the hardware specifications of test and development machines (CPU, GPU, memory, storage devices; ADR-020); and anything the owner designates "super core". These stay in the private workspace. Test code and data-generator code are public; the data they produce is not.

## Licensing
The material published in this repository is licensed under the Apache License 2.0 (LICENSE, NOTICE; DECISIONS.md ADR-024), from the licensing commit onward. Licensing the public software grants no rights to the separately maintained private materials listed above. Those are not published, and the license does not apply to them.

The categories are kept distinct:
- **Open-source software:** everything in this repository.
- **Unpublished model artifacts:** weights, checkpoints, optimizer states.
- **Restricted research materials:** data, exams, seeds, super core, private artifacts.
- **Third-party content:** dependencies and NVIDIA's CUDA libraries, under their own licenses (docs/operations/DEPENDENCIES.md).

Rights already granted under Apache-2.0 to released material are not revoked. Anything published later is licensed under Apache-2.0 at the moment it is released.

## Release record
| Date (UTC) | Scope | Approval | Review performed |
|---|---|---|---|
| 2026-12-17 | Research source code (Rust storage core, PostgreSQL catalog, CLI, migrations, contracts), Python reference harness, technical and progress documentation | Owner instruction: "private" covers only material that must stay secret; the AI source is published here for review | Secret and private-path scan; credentials, private data, raw hardware inventory and another project's references excluded; dependency licenses reviewed (all permissive, docs/operations/DEPENDENCIES.md); files copied without private Git history |
| 2026-12-18 | Apache-2.0 licensing of the project-owned material in this repository; LICENSE, NOTICE, SPDX headers, contribution, conduct and security policies | Owner directive "NOETARYN — Official Open-Source Licensing" and owner instruction to publish it | Pre-commit secret, private-path and hardware scan; `tools/checks/licenses.py` (license text, SPDX headers, 89 third-party packages compatible, inventory current); workspace tests (including the PostgreSQL integration suites) and Python tests passed; copyright holder "soulredcat and NOETARYN contributors": the repository owner, who authored every commit, plus contributors such as the authors of the bootstrap material, without an invented legal entity (decision delegated by the owner) |

Each release's exact content is identified by its Git commit; the commit hash is the artifact hash of record.

