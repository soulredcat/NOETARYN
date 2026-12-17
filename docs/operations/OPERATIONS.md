# Owner inputs and operations

## Approved by bootstrap
Local, offline Python standard-library smoke experiments only. No paid resources, credential use, network, dependency download, large training or publication is authorized. This package does not provision a cluster.

## Owner must supply for G1+
- Compute inventory and topology (CPU, RAM, GPUs, VRAM, interconnect, disk, OS/drivers).
- Maximum job time, GPU-hours, peak RAM/VRAM, storage, power and spending limits.
- Approved local software dependencies and license inventory.
- Rights-cleared data sources and retention policy.
- Research lead, independent evaluator, security reviewer, publication approver.
- Private repo URL and access policy (do not put credentials in docs).

## Runbook
1. Validate environment and approval record. Use immutable source revision and configs.
2. Run smoke tests on CPU. Fail closed on invalid inputs, missing permissions or budget.
3. Human launches approved experiment; record seed, hardware, versions and measured limits.
4. Keep output in a local artifacts directory; do not publish by default.
5. Independently evaluate a frozen candidate; record failures and limitations.
6. Review results, decide next bounded milestone, preserve rollback artifacts.

No automatic external access or release. Use backup checksums and restore tests when persistent research artifacts are introduced.

Run read-only local inventory as described in HARDWARE.md. A completed inventory is not a compute approval. Durable G0-D implementation requires approved Rust dependencies and a PostgreSQL test instance to verify integration. Keep database credentials in a secret store or environment, not committed configs. Establish backup and restore evidence before claiming durability. Scheduler remains human-operated and external to candidate intelligence.
