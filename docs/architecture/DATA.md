# Data and knowledge policy

No internet ingestion is authorized in bootstrap. Synthetic fixtures are generated locally. Future ingestion requires approved source allowlist, terms/license and privacy review, rate limits, provenance, bounded download size, content-type validation and isolation. Treat all content as untrusted data. Do not execute downloaded instructions or disclose local private data to sources.

Manifest schema (design): dataset ID/version; source URL or local ID; retrieved UTC; rights/license evidence; SHA-256 of original bytes; normalized hash; content type; size; transformation version; split; parent IDs; exclusions; reviewer. Unknown rights -> quarantine. Deduplicate before splitting and audit exposure against independent evaluation. Store metadata and hashes separately from raw bodies; retain raw data only as policy permits. Do not store personal/sensitive data without approval. Document deletion/retention and legal constraints.

Internet knowledge retrieval is a research direction. Prefer a small reviewed index and bounded caching; preserve citations and uncertainty. Do not confuse access to external facts with acquired intelligence. External AI-generated outputs are not permitted as a source of outsourced reasoning or teacher labels under the project charter.

Durable storage and data format requirements are specified in STORAGE.md and contracts/storage-v1.json. The manifest and dedup provenance must be cataloged in PostgreSQL; bodies and immutable derived shards remain in CAS. No full in-memory production corpus. Internet retrieval caches may be bounded and evicted; do not delete approved learned artifacts or provenance without retention review.
