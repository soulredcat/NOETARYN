# Security and research governance

Default deny network, executable plugins, subprocess tools, filesystem writes outside the job artifact directory, credentials, deployment, publication and resource allocation from model outputs. The bootstrap is a deterministic local program, not a sandbox implementation; use OS isolation before running untrusted code or models with tool access.

For real experiments: human launches bounded jobs in isolated environments; evaluator controls blind data and metrics; the model cannot edit policy, evaluator, active weights or source. No automatic code execution from web content or model suggestions. No persistent autonomous self-development loop. An externally controlled stop and rollback process is required before deployment; test it, do not rely on a model promise.

Threats: prompt injection, untrusted downloads, poisoned data, benchmark gaming, unauthorized modification, secret leakage, and unsafe capability releases. Record incidents and stop the affected experiment. Keep audit logs with an independent operator. For any capability or permission escalation require fresh human risk assessment and explicit authorization.

Public disclosure is reviewed, not automatic. Sensitive access controls are not a substitute for safety evaluation. Private artifacts still require least privilege and independent oversight.
