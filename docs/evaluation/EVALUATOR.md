# Independent evaluator

`crates/noetaryn-eval` (binary `noetaryn-evaluator`) is the separate, trusted evaluation process that docs/architecture/ARCHITECTURE.md and docs/evaluation/EVALUATION.md require for G2 and later gates. It is independent of the researcher in custody, not only in procedure:
- it runs as its own operating-system account;
- it generates and holds the hidden exams itself;
- it scores frozen candidates and signs every result;
- decision rules and submission limits are fixed before the exam exists.

## Custody
| Asset | Where | Who can read it |
|---|---|---|
| Signing key (OpenSSH Ed25519) | `/var/lib/noetaryn-eval/key/` | evaluator account only |
| Exam seed and exam items | `/var/lib/noetaryn-eval/protocols/NAME/` | evaluator account only |
| Exposure keys of training shards | same | evaluator account only |
| Hold-out seed and held-out document text | `/var/lib/noetaryn-eval/pools/NAME/` | evaluator account only; the researcher receives the documents' identities |
| Audit log of signed statements | same, append-only | evaluator account; the researcher receives copies of the statements |
| Evaluator program | `/usr/local/libexec/noetaryn/noetaryn-evaluator`, root-owned | everyone reads; replaced only by `update-evaluator` with a build of a published commit, each replacement logged |

- The state directory has mode 0700 and belongs to the `noetaryn-eval` system account.
- Every command refuses state that is a symlink, belongs to another account, or is open to group or others. Files are created under umask 077.
- The researcher account may start the installed program as `noetaryn-eval`, and may replace it only with the build of a commit on the public `main` branch (ADR-043). Both are sudoers rules for one root-owned program each.
- `sudo` clears the environment, so the researcher cannot redirect the program to other state.
- No command prints exam items, held-out text, a seed or the key. Inputs (protocols, training shards, pools, checkpoints) arrive on standard input, so the evaluator never needs read access to the researcher's files.

## Statements and signatures
Every action is a JSON statement, signed with an OpenSSH signature (SSHSIG, namespace `noetaryn-evaluation`) and appended to the log of its subject: a protocol or a held-out pool. Each statement records:
- its kind, sequence number and UTC time;
- its subject: the protocol's name and digest, or the pool's name and manifest digest;
- the evaluator's allowed-signers line and the SHA-256 of the running evaluator binary.

The statement kinds are:
- `declare`: the protocol (exam specification, roles with submission slots, answer interfaces and training shards, decision rules).
- `exclude`: one training shard's digest and exposure counts.
- `seal`: the exam digest, item counts, exclusion audit and the exclusions used.
- `score`: the candidate's SHA-256, size, model shape and training metadata, the role and its interface, the scoring device, and all metrics with Wilson 95% intervals.
- `decision`: each rule's result, validity, accepted and rejected hypotheses, and the receipts used (sequence, candidate digest, statement digest).
- `holdout`: the unsplit pool, its document counts, the rates per kind, the held-out counts and text bytes, and the SHA-256 of the held-out identities.
- `training-pool`: one training pool checked against a hold-out: its digest, document counts, the deduplication policy, and the identity, exact and near-duplicate violations with the first identities of each.
- `declare-conversation`, `seal-conversation`, `score-conversation`, `decision-conversation`: the B1 corpus binding, sealed question digest and counts, aggregate candidate metrics and the decision under the declared rules.
- `declare-memory`, `seal-memory`, `score-memory`: the B3 examiner-approved ranking protocol, private exam identity and aggregate retrieval metrics with the declared rule outcomes.
- `declare-catalog-memory`, `seal-catalog-memory`, `score-catalog-memory`: the B3 examiner-owned native catalog retrieval protocol, private exam identity, active and scanned set digests and aggregate retrieval outcomes.
- `declare-catalog-recall`, `seal-catalog-recall`, `score-catalog-recall`: the B3 native retrieval-conditioned recall protocol, frozen candidate, sealed record set, context use and aggregate answer outcomes.
- `declare-semantic-memory`, `seal-semantic-memory`, `score-semantic-memory`: the B3 reviewed-graph protocol, sealed inventory and aggregate adjacency, association and path-integrity outcomes.
- `declare-semantic-recall`, `seal-semantic-recall`, `score-semantic-recall`: the B3 reviewed-graph conditioned recall protocol, frozen candidate, sealed inventory, context accounting and aggregate answer outcomes.
- `declare-procedure-transfer`, `seal-procedure-transfer`, `score-procedure-transfer`: the B3 independent native procedural retrieval and matched frozen transfer protocol, sealed inventory and aggregate context, accuracy and cost outcomes.
- `declare-persistent-retention`, `seal-persistent-retention`, `score-persistent-retention`: the B3 frozen episodic retention protocol, sealed baseline and matched growth inventories, literal evidence audit and paired aggregate outcomes.
- `declare-acceptance`, `seal-acceptance`, `score-acceptance`: the Phase 1 usability acceptance protocol, the digest of the drawn sessions, the registered checkpoint and the class rates with the decision.
- `declare-retention`, `seal-retention`, `score-retention`: the B3 frozen working-context comparison, private paired trial identity, registered checkpoint and aggregate recall outcomes.

Anyone can verify a statement with OpenSSH alone, using the allowed-signers line the evaluator prints:

```sh
jq -j .statement receipt.json > statement.json
jq -j .signature receipt.json > statement.json.sig
ssh-keygen -Y verify -f allowed_signers -I noetaryn-evaluator -n noetaryn-evaluation -s statement.json.sig < statement.json
```

`noetaryn-evaluator verify --allowed-signers FILE RECEIPTS...` does the same for whole logs and needs no evaluator state.

## Protocols
A protocol (`format: noetaryn.evaluation-protocol`) is declared once and can never change. It contains:
- **Exam specification.**
  - English test documents, agreement pairs per condition, the answer-token limit, and reasoning splits. Each split has items per family and difficulty ranges: string length for `reverse`, operand digits for `add`, hops for `chain`.
  - Agreement conditions (`agreement_conditions`, in exam order). Protocols that omit the field use the three base conditions, `simple`, `prepositional_attractor` and `relative_clause_attractor`, and their exams are unchanged. Three harder conditions can follow them:
    - `nested_attractors`: a prepositional phrase nested in another, both nouns of the opposite number;
    - `long_distance`: an object relative clause whose subject carries a prepositional phrase, so two attractors and the clause's own verb stand between the subject and its verb;
    - `unseen_nouns`: a prepositional attractor built only from nouns that no training generator uses, so agreement must follow number marking rather than memorized words.

    Each condition has its own random stream, so adding conditions appends items and leaves the others unchanged. Each declared condition, and `all`, is a metric (`agreement.<condition>`).
  - The working-state gate's turn tasks (`working_state`, optional; docs/research/WORKING-STATE.md). The section lists items per task, events per story turn, conditions and dialogues per dialogue task.
    - Each condition gives the number of story turns and whether story and question share one turn (`turns<n>` or `window<n>`). Dialogues form the condition `dialogue`, one prompt per system response.
    - Items use the held-out wordings, which training documents never use, and each condition and task has its own random stream.
    - A prompt ends where an answer begins. The greedy continuation is right only if it is the answer followed by the turn's end, so an answer that runs on is wrong.
    - Each task, and `all`, is a metric (`working_state.<condition>.<task>`). Protocols without the section have exams and metrics unchanged.
  - Where candidates are scored: `scoring` is `cpu` (the default, and the only option for protocols declared before GPU scoring existed) or `cuda` (the first CUDA device). Both compute the candidate's FP32 model and agree to FP32 rounding (docs/architecture/ACCELERATION.md, step 5), and every candidate of a protocol is scored the same way.
- **Roles.**
  - Each role has a fixed number of slots. The evaluator scores exactly that many candidates and refuses more, so the researcher cannot submit until a good result appears.
  - Each role has an answer interface: the digit order of addition answers, and an optional separator after which the final answer follows a trace. The evaluator maps outputs to canonical answers with it.
  - Each role lists the SHA-256 of every training shard its candidates saw.
- **Rules.** Each rule is either a hypothesis or a validity condition:
  - `exceeds`: at least k candidates have a Wilson lower bound above the highest upper bound of the reference roles;
  - `at_most` / `at_least`: every candidate's rate is below or above a threshold;
  - `not_worse`: a lower-is-better scalar is within a margin of the best reference value.

  If a validity rule fails, no hypothesis is accepted.

Exam generation (`seal`):
- It requires every declared training shard to have been excluded.
- It draws a fresh seed from the operating system and rejects every item whose key occurs in any excluded shard. The keys:
  - **reasoning:** the semantic key of the prompt. `add` uses the unordered operand pair, so a commuted training problem is also excluded. `chain` uses the statement set and query, independent of statement order. `reverse` uses the string.
  - **English:** exact documents and sentences.
- Reasoning items are also unique across splits.
- The seal statement reports the rejections and the share of exam sentences that also occur in training text.

## Install once, update automatically (ADR-043)
The owner installs the evaluator and its updater once, from a checkout whose HEAD is on the public `main` branch:
```sh
sudo tools/evaluator/install.sh
```

- The install creates the accounts `noetaryn-eval` (state, exams, key), `noetaryn-build` (its own Rust toolchain and a mirror of the public repository) and `noetaryn-agent` (Phase 2's self-improvement cycle). It installs `build-published` and `update-evaluator` root-owned in `/usr/local/libexec/noetaryn` and writes the sudoers rules, checked with `visudo`. Then it runs the first update, which creates or keeps the key.
- Every later update needs no password:
  ```sh
  tools/evaluator/update.sh [COMMIT]
  ```
  `update-evaluator` has `noetaryn-build` fetch the public repository and build the commit, refusing one that is not on `main`. It installs the binary root-owned, reading it as the build account, and appends the time, commit, digest, previous digest and invoking user to `/var/log/noetaryn/evaluator-installs.log`, which only root writes. `update.sh` checks the installed digest and adds the installation's row to `contracts/evaluator/installs.md`.
- The allowed-signers line is published in `contracts/evaluator/allowed_signers`. Every installed binary's digest is recorded with its source revision in `contracts/evaluator/installs.md`.

## Held-out pools (B1)
Natural-language evaluation needs documents no candidate was trained on (docs/phases/B1.md, step 3). The evaluator draws them itself, before any training pool exists:
1. `noetaryn-data export-pool` writes the unsplit pool as a pool stream (`crates/noetaryn-text`): the root, every manifest in the order a depth-first walk loads it, then every document shard. The evaluator walks the same tree as it reads, so every object must be the one the walk expects, with its digest and size checked, and every document must match its content identity.
2. `holdout` draws a fresh secret seed and holds out a document when the SHA-256 of the selection tag (`noetaryn.holdout/1`), the seed and the document's identity (source and key) falls below its kind's rate. It keeps the held-out text and signs the counts and the SHA-256 of the identities.
3. `heldout-keys` prints those identities. `noetaryn-data split` builds the training pool from the rest, keeping each document's bytes and order, and records the identities' SHA-256 in its manifest.
4. `check-pool` reads a training pool the same way. It must be derived from the held-out pool. A document that is held out, an exact copy of a held-out document, or a near duplicate under the ingestion policy (MinHash bands, confirmed by exact 5-word shingle sets at 80% Jaccard similarity) is a violation. The statement is signed either way and says whether the pool is clean.

**Inherited hold-outs.** A model family keeps its hold-out when its training continues on a newer pool of the same sources: its tokenizer and weights were fitted without those documents, and its evaluations use them. `noetaryn-data split --inherited HELD_OUT_POOL` reads the family's held-out documents from the unsplit pool the evaluator drew them from and builds the newer pool's training pool without them and without exact or near copies of them under the ingestion policy, which the newer pool's own deduplication never compared with them. Identities that are not documents of the newer pool (units its admission refused) are counted. The held-out pool becomes a parent of the training pool, so `check-pool` screens it like any other derived pool. `tokenize` encodes a training pool with a tokenizer fitted on another training pool only when both record the same held-out identities.

The operator can run the complete sequence after the unsplit pool is published and admitted, using the release `noetaryn-data` and `noetaryn-store` binaries:

```sh
python3 tools/evaluator/b1_holdout.py PRIVATE_ROOT UNSPLIT_SHA256
```

The script verifies the installed signing key and signed receipts, binds the split to the identities' digest, checks current catalog admission and resumes from the evaluator's signed log. The private output directory is `PRIVATE_ROOT/data/private/b1/holdout-b1/`. Fit the tokenizer only after the signed training-pool check reports clean exclusion.

## Admission exam (A1, stage 6)
Stage 6's Exit Gate needs A1 (docs/experiments/A1.md) re-run from a seed no candidate saw. The evaluator holds the exam's harness. `en-v1` and the Gopher/CCNet alternative live there as frozen baselines of this exam only, and the decision rule is the pre-registered one.
1. `admission-messages` reads one staged OpenAssistant tree file on standard input, checks its SHA-256 and keeps its non-English messages of at least 200 bytes. The statement carries their count.
2. `admission-exam` reads a training pool as a pool stream. It runs only on a pool the hold-out's log signs as checked and excluded, so it never reads a held-out document. It runs once per training pool, because a second seed could only fish for a pass. It draws a fresh seed, decides every item in the three arms and signs the aggregate report. The seed and the per-item ledger stay in its state; the statement carries the ledger's SHA-256.

The operator runs both after `b1_holdout.py`. The script verifies the signing key and every receipt and resumes from the signed log:

```sh
python3 tools/evaluator/a1_rerun.py PRIVATE_ROOT --tree TREE_SHA256 --tree TREE_SHA256
```

## Conversation protocols (B1)

A conversation protocol uses format `noetaryn.conversation-protocol`, version 1. Before any candidate is scored, it binds one named hold-out, the SHA-256 of a training pool already signed as excluded from that hold-out, its token manifest and tokenizer manifest, the tokenizer identity, the validation rate, the hash of the independently authored questions, a generation limit, fixed role slots and the same pre-registered verdict rules used for synthetic exams. Each role pins the model shape and completed training steps. A tuned role names its base role; its checkpoint must name a base checkpoint already scored under that role.

The researcher transfers the exact manifests and tokenizer specification and merge table with `tools/evaluator/conversation_binding.py`. The evaluator verifies their hashes, kinds and parent relationships against the checked training pool, and verifies the tokenizer identity and candidate vocabulary. Candidate checkpoints must carry format-v3 or format-v4 corpus lineage (docs/phases/B1.md). Version 4 additionally binds the packed dialogue sampler. Token-shard production is the researcher's declared input; the corpus receipt checks normalized text for held-out and near-duplicate exposure.

### Examiner-authored questions

The examiner independently prepares one UTF-8 JSON file in format `noetaryn.conversation-exam`, version 1, containing a `tasks` array. It is installed by the owner in the evaluator's private directory `conversation-exams/<protocol>.json`, owned by the evaluator with mode 0600. The evaluator CLI provides no command to write this file. Its digest is declared in the protocol before scoring, and the sealed copy never leaves the evaluator's custody.

Each task has a unique `id` and one of three `kind` values:

- `factual` carries `article` (a held-out document identity), `context` (an exact excerpt), `question` and `answers` (accepted exact answers). Every accepted answer must occur in the excerpt. The context and question are supplied together to the model.
- `format` carries `instruction` and a `requirement` object. Types are `json_object` (`keys`, exactly the requested key set), `json_array` (`length`), and `lines` (`count`, with no blank lines).
- `abstention` carries `article`, `context`, `question` and `answers`. The examiner verifies that the question is unanswerable from the excerpt and defines the accepted expressions of uncertainty.

Factual and abstention answer comparison folds case and whitespace while retaining punctuation. The seal verifies each article excerpt, all three nonempty task sets, unique tasks and prompts, the questions' hash and that the longest tokenized prompt plus the answer limit fits every declared model. No question text, token sequence or candidate answer is printed in receipts or errors.

The owner can author these tasks in a private interactive terminal using the guided authoring utility. For example, for 20 tasks in each category, a 1,024-token context and a 128-token answer limit:

```sh
sudo python3 tools/evaluator/author_b1_exam.py --pool b1 --protocol b1 --factual 20 --format 20 --abstention 20 --context-tokens 1024 --max-answer-tokens 128
```

The examiner writes the questions, accepted answers and format instructions. The tool presents random held-out article excerpts, checks factual answers and the conservative prompt byte budget, and saves interrupted work in an evaluator-owned private worksheet. It installs the finished question file exactly once and prints the question digest and counts for the protocol. The owner retains the private excerpts and tasks in the examiner terminal; the researcher receives the digest and aggregate counts.

### Scoring and decision

The model is evaluated in FP32 on CUDA, using its frozen tokenizer:
- `articles.bits_per_byte` scores the held-out articles in sliding context windows.
- `dialogue.bits_per_byte` scores only the assistant's text and end-of-turn tokens per assistant text byte.
- `factual`, `format` and `abstention` are exact task proportions with Wilson 95% intervals. Prompts have conversation role tokens. Generation is greedy, bounded by the declared number of tokens and stopped by the end-of-turn token. A generation containing another role or document marker or invalid UTF-8 fails the task.

Each signed score binds the candidate, exam, checked-pool receipt, objective and five metrics. The candidate record includes its configuration digest, model shape, training steps and corpus and base-checkpoint identities. Private initialization seeds stay in the frozen checkpoint. Candidate loading verifies all tensor shapes and finite values, retaining the frozen parameters for scoring. Duplicate labels, duplicate checkpoints, undeclared base lineage and overfilled roles are refused. The decision records the results of the declared rules and the exact score receipts used. A B1 report may establish a baseline; it does not confer the charter's conversational or scientific qualification.

The protocol JSON contains `format`, `format_version`, `name`, `pool` (the hold-out name), `training_pool`, `token_manifest`, `tokenizer_manifest`, `tokenizer`, `valid_per_million`, `questions_sha256`, `max_answer_tokens`, `roles` and `rules`. Each role contains `slots`, `model` (the checkpoint's model configuration), `training_steps` and optionally `base_role`. The rule paths are the five metric names above.

```sh
python3 tools/evaluator/conversation_binding.py PRIVATE/b1-protocol.json PRIVATE/cas | tools/evaluator/run.sh declare-conversation --protocol b1
# The owner provisions the private, independently authored question file.
tools/evaluator/run.sh seal-conversation --protocol b1
tools/evaluator/run.sh score-conversation --protocol b1 --role base --label base-seed1 < PRIVATE/base/checkpoint.safetensors
tools/evaluator/run.sh score-conversation --protocol b1 --role dialogue --label dialogue-seed1 < PRIVATE/dialogue/checkpoint.safetensors
tools/evaluator/run.sh decide-conversation --protocol b1
tools/evaluator/run.sh conversation-status --protocol b1
tools/evaluator/run.sh log --protocol b1 > PRIVATE/b1-receipts.jsonl
```

The complete conversation operator is restartable from the evaluator's verified signed log. The updated evaluator is installed with `tools/evaluator/update.sh` before declaration; `noetaryn-evaluator conversation-version` reports the supported score receipt schema without reading evaluator state. Prepare a private submission list with exactly one entry per declared role slot, placing base candidates before their corresponding tuned candidates. For example:

```json
[
  {"role":"base","label":"base-seed1","checkpoint":"data/private/b1/base/checkpoint.safetensors"},
  {"role":"dialogue","label":"dialogue-seed1","checkpoint":"data/private/b1/dialogue/checkpoint.safetensors"}
]
```

```sh
python3 tools/evaluator/b1_evaluate.py PRIVATE_ROOT PRIVATE_ROOT/b1-protocol.json PRIVATE_ROOT/b1-submissions.json
```

The script verifies current corpus admission, the installed binary and signing key, the exact binding, receipt sequence and candidate identities. It resumes declaration, sealing, scoring and decision from the verified log without consuming another role slot for a completed submission. The private receipts directory is `PRIVATE_ROOT/data/private/b1/evaluation-<protocol>/`.

## Episodic retrieval protocols (B3)

The B3 ranking evaluation measures the existing CPU lexical retrieval implementation over a fixed set of independently provisioned records. It invokes the same `LexicalQuery` used by the catalog's episodic receiver. The independent evaluator supplies both the records and the relevance judgments; only query text and record bytes reach this retrieval implementation. It compares lexical ranking with a query-independent observation-order control over the same bounded set and output limit. Ground truth includes relevant records outside that bounded set, so a missed record still reduces recall.

The examiner, through operating-system access, places `memory-protocols/NAME.json` inside the evaluator's private state directory **before** authoring or selecting the exam. This is an owner-approved protocol, with the following fields:

- `format: noetaryn.memory-protocol`, `format_version: 1`, `name`, and the SHA-256 of the installed evaluator binary as `evaluator_sha256`.
- `scan_limit` (1–1,000 records), `top` (1–scan limit), `minimum_queries_per_class` (1–333) and `max_total_scanned_bytes` (lexical record bytes over all queries, at most 16 GiB).
- `minimum_direct_recall`, `minimum_paraphrase_recall`, `maximum_absent_hit_rate` and `minimum_mrr_gain`; these are rates in [0, 1]. The gain is the difference in mean reciprocal rank between the two methods, averaged equally over the two positive query classes.

The owner decides these thresholds and budgets before signing the declaration. After registration, the examiner supplies `memory-exams/NAME.json` with `format: noetaryn.memory-exam`, `format_version: 1`, `records` (complete typed JSONL conversation records represented as strings, at most 1,000 records and 1 MiB per record), and `queries` (at most 1,000). Each query has its text in `query`, a `class` of `direct`, `paraphrase` or `absent`, and `relevant` containing the exact SHA-256 identities of all independently judged relevant transcript records. Absent queries have an empty relevance set. Use independently authored synthetic records or explicitly authorized private episodes; the candidate must have no access to the exam, its relevance judgments or its authoring material. Both examiner directories must have mode 0700 and the supplied files must be private regular files owned by the evaluator.

```sh
tools/evaluator/run.sh declare-memory --protocol NAME
tools/evaluator/run.sh score-memory --protocol NAME
tools/evaluator/run.sh log --protocol NAME > memory-receipts.jsonl
```

No protocol or exam contents are accepted on standard input. The declaration pins the exact protocol bytes and running binary. The scorer validates the exam, seals its private bytes by digest before scoring and returns an existing signed result on repeat. A recovery after sealing checks the exact exam digest again. Logs contain aggregate outcomes and identities only.

The scored set is ordered by observation time and then record digest. Direct and paraphrase results report macro recall, precision, reciprocal rank and hit counts. Hit and nonempty-result rates include Wilson 95% intervals. The absent category reports how often any result was returned and leaves relevance-based metrics undefined. A returned distractor is therefore visible even where there is no relevant record. The receipt records common record preparation time, per-method retrieval time, actual lexical records and bytes scanned, and elapsed evaluation time. This is a ranking-layer comparison using transcript identities. Catalog rights, CAS integrity, retention enforcement and graph traversal are separately tested through their actual interfaces. End-to-end knowledge retention, learned retrieval, and downstream answer quality require separately registered experiments through the same independent authority. The installed B1 evaluator and its protocol remain preserved until the owner approves an evaluator upgrade.

## Catalog episodic retrieval protocols (B3)

The catalog comparison invokes the actual PostgreSQL episodic receiver and verified CAS reader using the same relevance metrics and observation-order control as the private ranking-layer protocol. The examiner provisions a separate current-schema catalog containing explicitly approved, private examination episodes. Its database and CAS are held under examiner authority, with a database login granted only the required reads. The evaluator additionally sets the connection to read-only. The examiner provisions and maintains the catalog through the permanent storage interfaces before scoring; the evaluator runs only the read path.

Before authoring the exam, the examiner places `catalog-memory-protocols/NAME.json` in private evaluator state. The binding contains `format: noetaryn.catalog-memory-binding`, `format_version: 1`, a nested `protocol` with the existing memory-protocol fields (including the exact evaluator identity and total scan-byte budget), and `max_scan_bytes`, a positive per-query logical-byte ceiling within the total budget. The examiner separately places local PostgreSQL connection information in the private regular file `catalog-memory-catalogs/NAME/connection`, and the verified private object store in `catalog-memory-catalogs/NAME/cas`. Both directories and their parent must be examiner-owned and private. Connection settings are accepted solely from this private file and are absent from signed receipts. Use a durable, examiner-managed catalog and store for real examinations; isolated generated test clusters exercise the same code in integration tests.

After declaring the protocol, the examiner supplies `catalog-memory-exams/NAME.json` with `format: noetaryn.catalog-memory-exam`, `format_version: 1`, `records` (the complete active episode set in catalog observation order, at most 1,000 distinct manifests and transcript digests), and `queries` using the existing query classes. Each record entry contains `manifest`, `record` and `bytes` (the cataloged logical transcript size, at most 1 MiB in this controlled protocol). Each relevance judgment names episode manifest digests. Relevant records beyond the count or byte ceiling remain in the recall denominator. The exact bound prefix is determined by the declared count and byte limits; the observation-order control returns its first records within the same output limit.

```sh
tools/evaluator/run.sh declare-catalog-memory --protocol NAME
tools/evaluator/run.sh score-catalog-memory --protocol NAME
tools/evaluator/run.sh log --protocol NAME > catalog-memory-receipts.jsonl
```

The scorer seals the private exam, verifies that the complete active catalog set matches the declared ordered identities and sizes, and checks each actual bounded scan against the exact expected prefix. Every attempted scan must have completed, without an ended access decision, and every returned identity must belong to that prefix. The full active set is checked again after scoring. A mismatch, revoked record, failed integrity check or violation of a declared budget prevents a score receipt; an interrupted score must still match the same sealed exam and active set on recovery. Signed score receipts identify the full active list and the expected scan prefix by digest, contain the established class aggregates and actual completed record and byte counts, and measure retrieval time including catalog and storage access. Only aggregate results and digests leave custody. This measures end-to-end episodic ranking through the permanent receiver. The catalog recall protocol provides the separate fixed-weight answer comparison using those retrieved histories.

## Semantic and associative retrieval protocols (B3)

This comparison invokes the real native catalog one-hop and breadth-first relationship receivers over the examiner's separate reviewed graph and CAS. The examiner places `semantic-memory-protocols/NAME.json` in private evaluator state before authoring the exam. The protocol contains:

- `format: noetaryn.semantic-memory-protocol`, `format_version: 1`, `name`, and `evaluator_sha256`.
- `scan_limit` (1–1,000 claims per invocation), `depth_limit` (1–8 for associative traversal), `max_total_scanned_claims` (at most 2,000,000), `max_verified_bytes` (logical bytes of unique returned claim records, at most 16 GiB), and `minimum_queries_per_class` (1–333). Before scoring, the total scan allowance must cover both full per-query scan ceilings for all sealed queries.
- `minimum_direct_recall`, `minimum_multihop_recall`, `minimum_claim_recall`, `maximum_absent_hit_rate`, and `minimum_multihop_gain` are owner-declared rates in [0, 1]. Direct and multihop recall measure returned concept relevance in the associative condition. Claim recall averages the two positive class means equally. An absent-query hit is any returned active claim. Multihop gain compares the associative and adjacency mean concept recalls in the multihop class.

After registration, the examiner supplies `semantic-memory-exams/NAME.json` with `format: noetaryn.semantic-memory-exam`, `format_version: 1`, `claims` (the complete reviewed semantic inventory in manifest digest order, at most 1,000 records, including expired, withdrawn and superseded claims), and `queries` (1–1,000). The inventory uses the same metadata representation produced by `noetaryn-store semantic list`; retain its access decisions, exact sources, scope, review status and revision identities. Each query contains an exact concept digest in `root`, a `class` of `direct`, `multihop` or `absent`, and independently judged relevant `relevant_concepts` and `relevant_claims` (concept and claim manifest digests, respectively). Positive targets must be reachable along active reviewed relationships; direct targets and claims are incident to the root, and a multihop query includes a target further than one edge. Absent queries have empty relevance sets. Traversal follows explicit relationships in either direction, as defined by the existing associative receiver. Relevance can include targets outside the declared scan or depth limits, and missing them contributes to recall.

Provision the private read-only catalog connection and verified CAS under `catalog-memory-catalogs/NAME/` using the same separated authority as catalog episodic retrieval. No examination metadata or credentials are submitted by the candidate.

```sh
tools/evaluator/run.sh declare-semantic-memory --protocol NAME
tools/evaluator/run.sh score-semantic-memory --protocol NAME
tools/evaluator/run.sh log --protocol NAME > semantic-memory-receipts.jsonl
```

The evaluator seals the exact private inventory and queries. It checks the complete catalog inventory before and after scoring, and uses an independent metadata reference traversal to verify every actual scan attempt, inactive-source exclusion, retained claim, exact discovery path and budget boundary. The native catalog remains the measured retrieval path. Returned active claim records are verified through the CAS and catalog access interface once per unique manifest under the registered byte ceiling. A mismatch, loss of access, invalid canonical record or exceeded budget prevents a score. Completed scores are recovered from their existing signed receipt; an interrupted run requires the same sealed inventory and current access metadata.

The signed outcome includes the inventory digest, direct, multihop and absent concept and claim relevance aggregates with hit-rate intervals and mean reciprocal rank, returned concept and claim counts, scanned and source-inaccessible claim counts, the receivers' reported depth and scan boundaries, actual unique claim verification bytes, retrieval, reference audit and verification time and the declared rule results. The receipt contains no individual claim, source, query or relevance identity. Review states and competing observations remain intact. This measures retrieval of explicitly reviewed relationships and exact record integrity; evidence verification and factual assessment remain separate B4 research objectives.

## Catalog retrieval-conditioned recall (B3)

The catalog recall evaluation binds the native episodic retrieval protocol to one frozen model and compares lexical-ranked history, query-independent observation-order history and the offline query. The examiner supplies `catalog-recall-protocols/NAME.json` in private evaluator state before authoring the exam. It contains:

- `format: noetaryn.catalog-recall-binding`, `format_version: 1`, and `catalog` (the complete catalog-memory binding, including the protocol name, evaluator identity, relevance thresholds and scan budgets).
- `candidate` with `checkpoint_sha256`, `checkpoint_bytes`, `tokenizer`, `scoring`, `context_tokens`, `max_answer_tokens` and `max_total_positions` using the same frozen-candidate and position budget semantics as the working-context retention protocol. Supply `tokenizer_spec_json` and `merges` as the exact tokenizer artifacts.
- `max_history_bytes`, a positive logical replay-byte ceiling per query in each history condition, and `max_total_replay_bytes`, a positive total logical-byte ceiling across both history conditions and all queries (at most 16 GiB). The per-query ceiling must be within the total.
- `minimum_direct_accuracy`, `minimum_paraphrase_accuracy`, `minimum_absent_accuracy` and `minimum_positive_gain` in [0, 1]. The gain is accuracy on positive queries with lexical-ranked history minus accuracy on those same queries with observation-order history. Acceptance requires the registered ranking and answer rules.

After declaration, the examiner supplies `catalog-recall-exams/NAME.json` with `format: noetaryn.catalog-recall-exam`, `format_version: 1`, `retrieval` (the complete catalog-memory exam, including the active set and relevance judgments in manifest identities), and `answers` (one list of 1–32 distinct normalized acceptable answers for each sealed retrieval query in order). Positive answer strings must be absent from the query. Absent-information trials use examiner-defined abstention answers. The examiner establishes the relevance and answer semantics independently of the candidate. The private catalog connection and verified CAS are provisioned under `catalog-memory-catalogs/NAME/` with the same read-only authority and private ownership as catalog retrieval.

```sh
tools/evaluator/run.sh declare-catalog-recall --protocol NAME
tools/evaluator/run.sh score-catalog-recall --protocol NAME < PRIVATE/frozen-checkpoint.safetensors
tools/evaluator/run.sh log --protocol NAME > catalog-recall-receipts.jsonl
```

The scorer checks the exact candidate and tokenizer, seals the exam and validates the catalog inventory and actual scan attempts. For each query it replays the histories returned by the two retrieval conditions through the shared role-aware working context, verifying current access and transcript identity. The per-query byte ceiling reserves each record before opening it. Histories are appended as complete records in ranking order, with room reserved for the query, answer and closing marker. The first history exceeding the remaining replay-byte or context-token ceiling stops that condition; a record read before the token-limit decision contributes to the replay cost even when excluded from context. Exceeding the global byte or position budget invalidates the score. The offline condition includes only the final query. Access changes during preparation or decoding prevent a score receipt.

The signed receipt includes the ordinary catalog ranking aggregates, the exact candidate and exam digests, normalized direct, paraphrase and absent answer rates with Wilson intervals, paired positive-query gain and regression counts, relevant context hit rates, history records and logical bytes read and included, byte and token stops, prompt and generated token counts, preparation and decoding time and total reserved positions. Integrity verification may additionally read stored representations. The lexical, observation-order and offline conditions share the frozen decoder and declared limits while their actual prompt lengths and computation are measured separately. No individual prompt, history, answer or private identity list is published. A completed score is recovered from its signed log; an interrupted score must still match the sealed exam and approved catalog.

## Reviewed semantic-context recall (B3)

The examiner supplies `semantic-recall-protocols/NAME.json` before authoring the private exam. The binding contains:

- `format: noetaryn.semantic-recall-binding`, `format_version: 1`, and `graph` (the complete semantic-memory protocol, including evaluator identity, name, retrieval thresholds and scan, depth and verification-byte budgets).
- `candidate` with `checkpoint_sha256`, `checkpoint_bytes`, `tokenizer`, `scoring`, `context_tokens`, `max_answer_tokens` and `max_total_positions` as in catalog recall. Supply the exact `tokenizer_spec_json` and `merges` artifacts.
- `max_context_bytes` and `max_total_context_bytes`, positive logical claim-byte ceilings per query and context condition and across both context conditions for all queries. The per-condition ceiling must be within the total (at most 16 GiB). These bound repeated context consideration separately from the unique manifest verification budget.
- `minimum_direct_accuracy`, `minimum_multihop_accuracy`, `minimum_absent_accuracy`, and `minimum_multihop_gain` in [0, 1]. The first three apply to association-conditioned answers. Gain is association accuracy minus adjacency accuracy on the same multihop trials. Acceptance also requires the graph rules to pass.

After registration, the examiner supplies `semantic-recall-exams/NAME.json` with `format: noetaryn.semantic-recall-exam`, `format_version: 1`, `retrieval` (the complete semantic-memory exam), and `tasks` (one independently authored `question` and `answers` list per query, in sealed order). Questions must be distinct after normalization, at most 16 KiB, with 1–32 distinct normalized answers of at most 1,024 bytes each. Positive answer strings must be absent from the question. The examiner defines abstention answers for absent trials and supplies roots, relevance and answers independently. Use the same examiner-owned catalog and CAS provisioning under `catalog-memory-catalogs/NAME/` as in semantic retrieval.

```sh
tools/evaluator/run.sh declare-semantic-recall --protocol NAME
tools/evaluator/run.sh score-semantic-recall --protocol NAME < PRIVATE/frozen-checkpoint.safetensors
tools/evaluator/run.sh log --protocol NAME > semantic-recall-receipts.jsonl
```

The scorer verifies the candidate before sealing the exam. Both native retrieval conditions share the semantic reference audit. Each returned active canonical record is verified through CAS at most once per manifest and cached within the registered graph verification-byte budget. The context builder checks current access again and visits results in actual retrieval order. Its user message begins with `Reviewed observations (human assessments):`, then, for each whole included record, `Claim MANIFEST review=STATUS` on a separate line followed by the exact canonical JSON. It ends with `Question:` and the original question. The question-only condition uses the same role framing and original question. A context condition stops at the first claim exceeding its byte or token ceiling and falls back to the question-only prompt if no claim fits. A claim considered before a token stop counts toward logical context bytes. Exceeding the total context-byte or position allowance invalidates the score before generation. The sealed inventory is rechecked before, between and after the decoding conditions.

The signed result binds the frozen checkpoint, tokenizer, configuration and private exam identities, and includes the graph retrieval audit, per-class normalized exact answer rates with Wilson intervals for each condition, paired multihop improvements and regressions, relevant-context hit rates, considered and included canonical claim bytes and counts, included review status counts, token and byte stops, reserved positions, actual prompt and generated tokens, preparation and decoding costs. Conditions share ceilings, with actual lengths and computation measured separately. The receipts expose no individual claims, roots, prompts, answers or connection settings. Completed scores are recovered from their signed log; resumption requires the same sealed inventory and exam. Review status is the designated human assessment. An evaluation of factual verification, learned routing or neural consolidation requires its own authorized research protocol.

## Reviewed procedural transfer (B3)

The examiner supplies `procedure-transfer-protocols/NAME.json` before preparing the private exam. The binding contains:

- `format: noetaryn.procedure-transfer-binding`, `format_version: 1`, `name` and `evaluator_sha256`.
- `candidate` with `checkpoint_sha256`, `checkpoint_bytes`, `tokenizer`, `scoring`, `context_tokens`, `max_answer_tokens` and `max_total_positions` as in catalog recall, plus exact `tokenizer_spec_json` and `merges` artifacts.
- `scan_limit` (1–1,000), `max_total_scanned` (1–2,000,000), and `max_verified_bytes` (positive, at most 16 GiB), covering both native lookups per task and each unique verified procedure manifest.
- `max_context_bytes` and `max_total_context_bytes`, positive logical record-byte ceilings per query/condition and over both contexts for all queries (total at most 16 GiB, per-condition at most the total).
- `minimum_queries_per_class` (1–333), `minimum_application_recall`, `minimum_transfer_recall`, `maximum_absent_hit_rate`, `minimum_application_context_hit`, `minimum_transfer_context_hit`, `minimum_application_accuracy`, `minimum_transfer_accuracy`, `minimum_absent_accuracy`, `minimum_transfer_gain_over_control` and `minimum_transfer_gain_over_offline` (rates in [0, 1]). These rules apply to target retrieval and answers, and accuracy differences on paired transfer trials. The fixed protocol also requires every positive target/control prompt pair to match on input positions, procedure and step counts, and review-status counts with nonempty context.

After declaration, the examiner supplies `procedure-transfer-exams/NAME.json` with `format: noetaryn.procedure-transfer-exam`, `format_version: 1`, `procedures` (the complete reviewed procedural inventory in manifest order, 1–1,000 records including inactive and historical versions, using the `noetaryn-store procedure list` metadata representation), and `tasks` (1–1,000 distinct questions). Each task contains `class` (`application`, `transfer`, or `absent`), `task` and `control_task` (distinct concept digests), `relevant` (independently judged current procedure manifest digests for the target root, empty for absent), `question` (at most 16 KiB), and `answers` (1–32 distinct normalized strings of at most 1,024 bytes). Control roots must have at least one active procedure and be independently judged unrelated to the problem. The examiner authors new instances and establishes applicability, correct answers and absence judgments independently of the candidate. Positive literal answer phrases must be absent from the question and considered procedure fields; a question embedded in a considered procedure field is rejected. The literal checks supplement examiner-managed separation of training and evaluation material. Use the examiner-owned read-only catalog and CAS under `catalog-memory-catalogs/NAME/` with the usual private ownership and mode restrictions.

```sh
tools/evaluator/run.sh declare-procedure-transfer --protocol NAME
tools/evaluator/run.sh score-procedure-transfer --protocol NAME < PRIVATE/frozen-checkpoint.safetensors
tools/evaluator/run.sh log --protocol NAME > procedure-transfer-receipts.jsonl
```

The scorer validates the candidate identity before sealing. Native task and control lookups are independently audited against the sealed inventory, with all actual attempts, active result metadata and scan stops matched to the reference. The evaluator caches exact, verified canonical record bytes within the unique verification budget and rechecks current access before context use. Both context messages start with `Reviewed procedures (human assessments):`, then full `Procedure MANIFEST review=STATUS` headers and canonical records in actual lookup order, and end with `Question:` and the original problem. The offline condition frames only the question. The whole-record context builder shared with the local cognitive recall path stops before the first record exceeding per-condition bytes or reserved tokens, with no partial procedure. Exceeding total scan, verification, context-byte or position allowances invalidates evaluation. The inventory is rechecked before, between and after decoding. Procedure instructions enter only the decoder's user-message context and carry no tool execution authority.

Receipts bind the protocol, sealed exam and frozen checkpoint identities and report the inventory audit and verification cost, per-class retrieval relevance and false hits, context bytes and included records, steps and review states, relevant-context hits, budget stops, actual prompt and generated positions, matched positive-pair rates, normalized answer accuracy with Wilson intervals, paired transfer gains/regressions over the irrelevant control and offline conditions, and preparation/retrieval/generation time. Unequal positive pairs are measured and fail the fixed acceptance rule. Actual generated lengths and retrieval work can differ under matched input positions and declared ceilings. Relevance judgments never select context; no claims, instruction records, questions, answers or private connection settings are published. A completed score recovers from the signed log and interrupted scoring still requires the same sealed exam and approved inventory. Transfer and novelty depend on independent examiner-authored tasks; the protocol does not establish a quantitative claim about the frozen candidate until it is independently run.

## Persistent episodic retention under matched growth (B3)

The examiner provisions `persistent-retention-protocols/NAME.json` before preparing the private exam. The binding contains:

- `format: noetaryn.persistent-retention-binding`, `format_version: 1`, `catalog` (the complete catalog-memory binding, including evaluator identity, name, per-snapshot recall/hit rules, scan count and logical-byte budgets).
- `candidate` with `checkpoint_sha256`, `checkpoint_bytes`, `tokenizer`, `scoring`, `context_tokens`, `max_answer_tokens` and the **total** `max_total_positions` over the three retrieved conditions and one shared offline condition. Supply exact `tokenizer_spec_json` and `merges`.
- `max_total_scanned_bytes` for the three snapshots together, `max_evidence_bytes` for auditing the prior evidence and both sets of additions, `max_history_bytes` per question/snapshot, and `max_total_replay_bytes` across all three snapshots (positive logical-byte limits no greater than 16 GiB, with the per-condition history ceiling within the total).
- `minimum_observation_gap_ms` (positive integer within the canonical format's safe integer range) and `minimum_added_records` (1–999), the required recorded observation separation and the minimum number of new distractors in each matched actual growth scan.
- `minimum_baseline_accuracy`, `minimum_baseline_gain_over_offline`, `minimum_neutral_accuracy`, `minimum_interference_accuracy`, `minimum_absent_accuracy`, `minimum_neutral_retention`, `minimum_interference_retention`, `maximum_interference_drop`, and `minimum_distractor_hit_gain`, each in [0, 1]. Accuracy and gains concern positive queries unless defined as absent. Retention is the later-correct share of baseline-correct positive trials. Interference drop is neutral positive accuracy minus interference positive accuracy; the distractor-hit gain is the interference-minus-neutral share of positive queries retrieving any new irrelevant record. A retention rate with no baseline-correct trials is undefined and fails its rule.

After declaration, the examiner supplies `persistent-retention-exams/NAME.json` with `format: noetaryn.persistent-retention-exam`, `format_version: 1`, `baseline`, `neutral`, and `interference` (complete active inventories of `CatalogMemoryRecord` objects, each as in catalog recall with `manifest`, `record` and `bytes`, in observation order). Both growth inventories must begin with the identical baseline list and have equal added counts and each corresponding addition's logical size. New records must be distinct across the conditions. The evaluator additionally requires corresponding additions to have equal role-framed token counts in the bound tokenizer and identical recorded creation and last-turn timestamps. Both growth scans must include all baseline records and the registered minimum additions. `queries` supplies the common `RetrievalQuery` list with positive relevant baseline manifest identities and empty relevance for absent trials; `answers` supplies an accepted answer list for each query in order, subject to the catalog recall bounds and a literal answer-exposure check. The examiner judges which added records have neutral versus overlapping but irrelevant retrieval cues and establishes the private task independence.

Provision `catalog-memory-catalogs/NAME/baseline/`, `catalog-memory-catalogs/NAME/neutral/`, and `catalog-memory-catalogs/NAME/interference/`, each with its own private `connection` file and verified `cas` directory following the existing examiner-owned read-only catalog provisioning. The evaluator checks complete active sets and identical earlier review/access metadata across the snapshots, and verifies the minimum recorded separation from old last-turn to new creation timestamps. It reads the baseline and added records under the evidence-byte ceiling to verify exact bytes and observation metadata. At least one accepted answer must occur in the designated relevant old records. Literal positive answers in irrelevant old or added records and exam questions in added records invalidate the audit. The match rules preserve the independent comparison; the observation gap describes recorded timestamps rather than proving physical elapsed time.

```sh
tools/evaluator/run.sh declare-persistent-retention --protocol NAME
tools/evaluator/run.sh score-persistent-retention --protocol NAME < PRIVATE/frozen-checkpoint.safetensors
tools/evaluator/run.sh log --protocol NAME > persistent-retention-receipts.jsonl
```

All three snapshot scans use the same native lexical retrieval contract. The scorer audits exact attempts and query ranking metrics under identical stage limits, and replays complete approved histories with the receiving tokenizer. Before generation it prepares every snapshot prompt and one common offline prompt set and reserves the total positions and logical bytes. It rechecks all sealed inventories between the four fixed-weight generation conditions. Only the prepared role-framed text enters the model. The evaluator signs the candidate, sealed inventory and trial digests, ranking metrics, audited evidence bytes, records and role-framed positions, observation gaps, actual retrieval and replay costs, relevant/new context outcomes, positive and absent accuracy with Wilson intervals, paired gains/regressions and conditional retention, maximum-drop and distractor contrast rules and elapsed time. The growth scans are matched by record count and logical bytes; actual retrieved prompts and generated lengths remain measured outcomes. Completed scores recover from the signed log. Resumption requires the same sealed exam and inventory/access state. No individual transcript, question, answer or private connection setting is published.

## Working-context retention protocols (B3)

A working-context retention protocol measures one immutable tokenizer-v2 checkpoint under three prompt conditions. The examiner places `retention-protocols/NAME.json` in the private evaluator state directory before authoring the exam. The binding contains `protocol`, the exact canonical `tokenizer_spec_json` string and `merges` byte array. The protocol fields are:

- `format: noetaryn.retention-protocol`, `format_version: 1`, `name`, and `evaluator_sha256`.
- `checkpoint_sha256`, `checkpoint_bytes` and `tokenizer` identify the one frozen candidate and its tokenizer. The `scoring` field selects `cpu` or `cuda` before scoring.
- `context_tokens` (5–65,536, within the candidate's context), `max_answer_tokens` (1–256), `max_total_positions` (the sum of all three prompt lengths and reserved generated positions per trial, at most 2^30) and `minimum_queries_per_class` (1–333).
- `minimum_immediate_accuracy`, `minimum_interference_accuracy`, `minimum_absent_accuracy`, and `minimum_positive_gain` are owner-declared rates in [0, 1]. The gain is paired positive-query accuracy with the relevant history minus accuracy with its matched control.

After declaration, the examiner supplies `retention-exams/NAME.json` with `format: noetaryn.retention-exam`, `format_version: 1` and `tasks` (at most 1,000). A task contains `class` (`immediate`, `interference`, or `absent`), `history` and `control_history` (distinct complete typed timestamped JSONL conversation records as strings, at most 1 MiB each), `query`, `answers` (1–32 nonempty accepted strings), and `evidence_turn` (zero-based user/assistant pair index, or null for absent trials). Use new independently authored material or records whose use was explicitly authorized. For positive tasks the evaluator requires an accepted answer to occur in the designated pair only, and none to appear in the query or matched control. The immediate pair must be the last pair; interference requires a later pair. Absent tasks use examiner-authored acceptable abstention answers. The examiner determines the correct relevance and answer semantics. Histories are re-encoded from their stored text and must have the same number of pairs and produce equal-length framed prompts. The exact transcript bytes remain in the private exam. Both provision directories and files follow the evaluator's existing private ownership and mode requirements.

```sh
tools/evaluator/run.sh declare-retention --protocol NAME
tools/evaluator/run.sh score-retention --protocol NAME < PRIVATE/frozen-checkpoint.safetensors
tools/evaluator/run.sh log --protocol NAME > retention-receipts.jsonl
```

The declaration pins the binding bytes and running evaluator binary. The scorer checks the candidate digest and tokenizer before sealing the exam by digest. It runs all three conditions through the same frozen model with the same answer limit. The history and matched-control prompts consume equal input positions; the offline control has only the new query. Different generated lengths and actual per-condition decoding time are recorded. Correctness uses the examiner's normalized exact answers; invalid special-token outputs fail the trial. Per-class hit rates include Wilson 95% intervals, and the result counts positive trials improved or regressed against the matched control. The receipt records position consumption and elapsed evaluation time, and contains no private prompt, history, answer or training seed. Completed scores are recovered from the existing signed log and the sealed exam digest is rechecked after an interrupted score.

The comparison measures fixed-weight working-context recall and interference. Learned retrieval and persistent neural consolidation require separate experiments, and the actual independent exam requires owner authorization. The B1 evaluation protocol and installed evaluator remain preserved until a separately approved upgrade.

## Usability acceptance protocols (stage 8)

An acceptance protocol scores one immutable tokenizer-v2 checkpoint on the tests of docs/evaluation/ACCEPTANCE.md. Its binding arrives on standard input; `noetaryn acceptance-binding` writes it. The binding names the candidate and the exam's size. It holds no exam content and no criterion: the exam is drawn from the evaluator's own seed, and the thresholds and abstention expressions are constants of the evaluator, so a declaration cannot relax them (ADR-043). The binding contains `protocol`, the exact canonical `tokenizer_spec_json` and `merges`:

- `format: noetaryn.acceptance-protocol`, `format_version: 1`, `name` and `evaluator_sha256`.
- `checkpoint_sha256`, `checkpoint_bytes`, `tokenizer` and `scoring` (`cpu` or `cuda`) identify the candidate, as for the other frozen protocols.
- `context_tokens` (within the candidate's context) and `max_total_positions` (every prompt with its reserved answer positions, at most 2^30).
- `spec`: sessions, questions per session, known and absent people per session and `max_answer_tokens`; any other field is refused. Every class must reach 200 scored turns.

```sh
noetaryn acceptance-binding --name NAME --checkpoint PRIVATE/frozen-checkpoint.safetensors --cas PRIVATE/cas --spec PRIVATE/spec.json \
  | tools/evaluator/run.sh declare-acceptance --protocol NAME
tools/evaluator/run.sh score-acceptance --protocol NAME < PRIVATE/frozen-checkpoint.safetensors
tools/evaluator/run.sh log --protocol NAME > acceptance-receipts.jsonl
```

The first score draws a seed from the operating system, keeps it in the protocol's private directory and seals the drawn sessions by digest. The sessions use held-out names and wordings. Each is decoded greedily with the candidate's own replies in its history, framed by the shared pipeline (`answer` in `noetaryn-cognition`), and every reply is judged as ACCEPTANCE.md defines. The signed statement holds the class rates with Wilson intervals, the false-claim rate and the failed criteria.

## Use (researcher)
```sh
tools/evaluator/run.sh declare --protocol r1 < contracts/evaluation/r1.json
tools/evaluator/run.sh exclude --protocol r1 < PRIVATE/data/private/r1/train/train.ntks
tools/evaluator/run.sh seal --protocol r1
tools/evaluator/run.sh score --protocol r1 --role r1 --label r1-seed1 < PRIVATE/data/private/r1/runs/seed1/checkpoint.safetensors
tools/evaluator/run.sh decide --protocol r1
tools/evaluator/run.sh log --protocol r1 > receipts.jsonl
noetaryn-data export-pool --cas PRIVATE/cas --pool UNSPLIT | tools/evaluator/run.sh holdout --name b1 --pool UNSPLIT --articles-per-million 1000 --dialogues-per-million 50000
tools/evaluator/run.sh heldout-keys --name b1 > held-out.txt
noetaryn-data split --cas PRIVATE/cas --pool UNSPLIT --held-out held-out.txt
noetaryn-data export-pool --cas PRIVATE/cas --pool TRAIN | tools/evaluator/run.sh check-pool --name b1 --train TRAIN
noetaryn-store cas cat PRIVATE/cas TREE | tools/evaluator/run.sh admission-messages --name b1 --tree TREE
noetaryn-data export-pool --cas PRIVATE/cas --pool TRAIN | tools/evaluator/run.sh admission-exam --name b1 --train TRAIN --tree TREE --tree TREE
tools/evaluator/run.sh log --pool b1 > pool-receipts.jsonl
```

## Validation
Unit tests cover:
- custody checks (group and world access, symlinks, missing state), refusal to replace files, name checks;
- signing and verification with OpenSSH, including a changed statement and a foreign key;
- exposure keys (commuted pairs, round trip, corrupt files);
- exam generation (no exposed or duplicate problem, determinism per seed, refusal when the space is exhausted);
- protocol validation;
- every rule kind;
- held-out pools: seeded selection independent of pool order, refusal of empty hold-outs and of the wrong split, and checks that find a held-out document, an exact copy and a near duplicate, and refuse a training pool not derived from the held-out pool;
- pool streams (`crates/noetaryn-text`): an altered or missing shard, bytes after the end, a missing end and another root are refused;
- the A1 harness: every defect class, the Gopher rules, the `en-v1` rules and the decision rule.

Given the seed of the candidate-side A1 run (EXPERIMENTS.md E012), the evaluator's harness reproduced that run's per-item ledger byte for byte and its aggregate report, reading the pool through the pool stream.

The A1 commands ran end to end with the real binaries and the B1 data in a throwaway state directory. The exam was refused before a hold-out existed and before a passed training-pool check. A tree file with other bytes was refused, a staged tree could not be staged again, and the check of the B1 training pool against the throwaway hold-out was signed as unclean. With that check marked clean in the throwaway log, the exam drew a fresh seed, kept its ledger and signed a report that verified; a second run was refused. That seed was visible to the candidate side, so the run is a test, not the Exit Gate; it passed all four criteria.

An end-to-end run of the held-out pool commands with the real binaries, in a throwaway state directory, held out 8 of 30 articles and 2 of 10 dialogues at 30%. The identities' SHA-256 matched the signed statement, a second hold-out under the same name was refused, a clean training pool was signed as clean, a pool with one held-out document copied under another key was signed with one exact violation, and all three statements verified.

The B1 operator script was tested on 160 generated documents using a separate temporary PostgreSQL catalog and evaluator key. Rerunning after removing local hold-out, split and training-pool receipts recovered the same training manifest and two signed log statements without a new draw or check.

An end-to-end run used the real G1 and G1b shards and one checkpoint each, in a throwaway state directory:
- Exclusion took 0.14 s (G1) and 1.1 s (G1b).
- Sealing took 0.2 s and rejected 2,182 exposed reasoning items and 1,435 exposed agreement pairs.
- Scoring took 3 s for the G1 model and 38 s for the G1b model.
- A third submission was refused once the role's slot was used.
- All seven statements verified with plain `ssh-keygen`. A statement with one rate changed failed, and so did a check under another namespace.

## Limitations
- One machine. The evaluator account is separated from the researcher account by the operating system, and the administrator can read everything. Separate hardware or a separate operator is stronger and remains an owner decision.
- The development agent can update the evaluator (ADR-043), so the evaluator's independence from it is auditable, not enforced: every installed binary is a published commit with a root log line, and every statement names its binary. The system being evaluated runs as `noetaryn-agent` and cannot update it.
- Legacy synthetic checkpoints do not record their training shards; the evaluator checks the shards declared by their roles. Corpus format-v3 and format-v4 checkpoints pin the token manifest and validation split, and the conversation evaluator checks the manifest's declared lineage to the screened pool. The evaluator cannot prove which inputs produced a submitted weight tensor.
- Exam items come from the same public generators as the training data, with a hidden seed, so they are new problems of known families. Held-out task families authored outside the research process are needed for transfer claims.
- Held-out pools screen training pools for exact and near duplicates of held-out documents. A near duplicate is decided at the ingestion policy's threshold; paraphrases below it are not detected. Natural-language exam scoring is implemented; the independent examiner must still author and provision the B1 questions before the real corpus is evaluated.
