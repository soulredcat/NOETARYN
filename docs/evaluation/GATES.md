# Research roadmap — evidence gates

| Gate | Objective | Required evidence | Authority |
|---|---|---|---|
| G0 | Offline bootstrap | Passing deterministic smoke suite, documented negative controls and limitations | Local bounded work |
| G1 | Original model research foundation | Rights-cleared data manifest, from-scratch small neural baseline, seed and config lineage, held-out language and reasoning reports, measured resource use | Owner approves data/dependencies/budget |
| G2 | Integrated cognitive evaluation | Same candidate across diverse tasks, held-out families, retention vs prior baseline, calibration and transfer tests, matched-budget comparisons | Independent evaluation |
| G3 | Research assistant prototype | Evidence-backed limitation reports, citation accuracy, hypothesis quality and bounded human-reviewed proposal artifacts, adversarial content tests | Independent review; no deployment authority |
| G4 | Research assistant qualification | Longitudinal evaluation, human utility study, failure reporting, reproducible recovery and safety tests | Explicit owner decision |
| G5 | General intelligence research | New hypotheses, broad unseen environments and independent capability/safety studies | Separate authorized project scope |
| G6 | Potential advanced intelligence research | New risk assessment, external review, new authorization | Not authorized by this bootstrap |

G0–G4 are engineering/research milestones, not percentages of progress to AGI. G5/G6 are research directions, not an executable automatic plan. No gate authorizes autonomous changes to a running model. Model evolution is conducted by bounded experimental jobs with immutable inputs and independent evaluation, each registered before it runs; they are authorized by records of their gate evidence (ADR-043), never by the model.

## G1 backlog (conditional)
1. Define data manifest and reject unknown rights or split collisions; write fixtures and audits.
2. Select one simple causal decoder baseline and one small controlled reasoning task; document alternatives; train from random initialization only after budget approval.
3. Track model configuration, source revision, seed, data hash, elapsed time, peak RSS and accelerator memory where measurable.
4. Produce a local evaluation CLI and negative-control comparison; preserve failed runs.
5. Define a read-only research report schema; no agent execution or dynamic code loading.
6. Write an evidence-based handoff. Do not begin large training or new research phases without approval.

## G0-D — required permanent infrastructure gate before G1
Implement and validate the durable Rust storage interface, PostgreSQL catalog migration and immutable dataset/artifact formats, with corruption, concurrency and crash-recovery tests. Run hardware inventory and approved resource benchmarks. G0 smoke is only the reference baseline. G0-D is incomplete until real persistence integration and restore tests pass; later scale claims require measured evidence. Use STORAGE.md, HARDWARE.md and LANGUAGES.md. No unattended improvement or autonomous resource management is in scope.
