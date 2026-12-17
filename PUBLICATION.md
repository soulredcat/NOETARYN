# Responsible research disclosure

NOETARYN aims to contribute scientifically useful research through reviewed publications, selected reproducible experiments, and transparent reporting of limitations. Internal code, private data, credentials, blind evaluation sets and sensitive capability artifacts are not automatically released. Publication requires human approval, rights review and security assessment. Any reported capability must be supported by evidence; negative results and uncertainty are not concealed to inflate claims.

## What never goes to this repository
Credentials and `.env` files; training data; test and evaluation data, including held-out and exam split seeds; model weights, checkpoints and optimizer states; object stores and catalog backups; raw hardware inventory and the hardware specifications of test and development machines (CPU, GPU, memory, storage devices; ADR-020); and anything the owner designates "super core". These stay in the private workspace. Test code and data-generator code are public; the data they produce is not.

## Release record
| Date (UTC) | Scope | Approval | Review performed |
|---|---|---|---|
| 2026-12-17 | Research source code (Rust storage core, PostgreSQL catalog, CLI, migrations, contracts), Python reference harness, technical and progress documentation | Owner instruction: "private" covers only material that must stay secret; the AI source is published here for review | Secret and private-path scan; credentials, private data, raw hardware inventory and another project's references excluded; dependency licenses reviewed (all permissive, docs/DEPENDENCIES.md); files copied without private Git history |

Each release's exact content is identified by its Git commit; the commit hash is the artifact hash of record.

