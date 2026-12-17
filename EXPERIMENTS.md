# Experiment log

## E000 — synthetic affine harness
Hypothesis: a deterministic exact affine learner should recover a simple generated rule from distinct examples and retain earlier fitted tasks. Constant baseline and inconsistent input rejection provide controls. The generator is visible; this is a smoke fixture, not a blind exam or proof of generalization beyond the affine family.

Run: `python3 -m noetaryn smoke --out artifacts/smoke.json`.
Evidence: report includes seed, counts, candidate and control results, retention result and digest. See packaging report for observed execution. No neural training or internet retrieval occurred.
