# Security policy

## Scope
Security reports are welcome for the code in this repository, in particular:
- **Independent evaluator** (`crates/noetaryn-eval`, docs/evaluation/EVALUATOR.md): custody of exams, seeds and the signing key; exposure exclusion; signature verification; submission slots.
- **Content-addressed store and catalog** (`crates/noetaryn-store`, `crates/noetaryn-catalog`): integrity verification, append-only enforcement, migrations, backup and restore.
- **Training and data tooling** (`crates/noetaryn-learn`, `tools/`): handling of private data paths, and lineage records.
- **Local guards:** the publication checks that keep secrets, private data and hardware specifications out of this repository.

The trained models, datasets and evaluation material are not published. Reports about them are still welcome, through the same channel.

## Reporting a vulnerability
- Report privately through GitHub's private vulnerability reporting for this repository (the "Report a vulnerability" button on the Security tab).
- Do not open a public issue or pull request that describes the vulnerability.
- Include the affected commit, the component, steps to reproduce, and the impact you expect.

Reports are acknowledged and assessed. Fixes are published in this repository; the advisory follows the fix.

## Supported versions
Only the latest commit of `main` is supported. There are no released binaries.

## Security boundaries the project maintains
The candidate system never controls exam data, hidden seeds, evaluation metrics, signing keys, acceptance thresholds, evaluation results or promotion decisions (GOAL.md, section 13). Weight updates happen only in human-authorized research jobs (GOAL.md, section 14).
