# Independent evaluator installations

Each row is one installation of `noetaryn-evaluator` under its own account (docs/evaluation/EVALUATOR.md). Verify the evaluator's signed statements against `allowed_signers` in this directory.

| Date (UTC) | Source revision | Binary SHA-256 | Key fingerprint | Notes |
|---|---|---|---|---|
| 2026-12-18 | 6b29752d3f7017fb218ecff57247a41ef27b075d | c23a6022184eff2eade1062f5fad85df2e10ca4b00cd1592b0beba9eb2635ae0 | SHA256:3KqN+DJGNaL8/OwY4GLj2gWjSByZk8mCeUSnjJhAFlU | First installation; key created by `init` inside the evaluator account. Post-install checks: the researcher account cannot list the state directory (mode 0700, evaluator-owned); the binary is root-owned and not writable by the researcher; the sudo rule allows only this binary as the evaluator account; an environment override of the state path is ignored. |
