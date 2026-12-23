# Brain architecture (stage 3, ADR-036)

This is the design of the complete NOETARYN Brain: every system, the state each one keeps, how the systems communicate, and the gate each must pass. It is ROADMAP.md stage 3. It covers every target in the "Brain systems" table of [MODERNIZATION](MODERNIZATION.md) and builds on the backbone of [BACKBONE](BACKBONE.md).

Nothing here is implemented or qualified yet. Each system enters only through its Innovation Gate and Validation Gate (AGENTS.md section 0), and the targets are candidates, not results. Language generation is one output of the Brain, not its definition (M4).

## Design principles
- **One representation.** Every system reads and writes vectors in the backbone's latent space. A versioned envelope carries them with sender, receiver, provenance, budget and uncertainty, so communication stays auditable while its content is learned.
- **Memory is ordered by update frequency.** Fast state changes every token; slow state changes only through verified, authorized training. This is the Continuum Memory System, and it gives each memory mechanism one place in the hierarchy instead of a parallel system.
- **One family per function.** Mechanisms that solve the same problem compete in one Innovation Gate, and only the winner stays (M5). Titans and the MIRAS variants, Continuous Memory Machines, Plastic CTM, HOPE and TTT-E2E all learn at test time. They are candidates for the neural memory and test-time adaptation levels, not five systems.
- **Durable knowledge has one authority.** Everything that must survive a session lives in the content-addressed store and the PostgreSQL catalog, with provenance, rights, review and tombstones. Neural memory states are derived and can be rebuilt from those records. Knowledge enters the slow weights only through verified consolidation and authorized training.
- **Bounded, decaying writes.** Every test-time write has a bounded size and a positive forgetting rate, and the rank of each memory state is monitored. This prevents the divergence and silent collapse shown by Léger et al. (arXiv:2612.29065).
- **The safety envelope is not learned.** Permissions, resource budgets, rights, evaluation and deployment are enforced outside any learned component. A learned router chooses within the envelope and never widens it (M9).
- **Candidate output is a claim.** Anything the Brain produces stays a claim or a proposal until review and admission accept it into durable memory (B4).
- **Built for every phase.** The owner's capability phases (ADR-040) are implemented in order, but every interface serves all three from the start. Phase 2 adds systems behind the same envelope, memory, admission and evaluator interfaces, and no Phase 1 system is replaced because Phase 2 begins ("Self-improvement" below).

## Gate conventions
Every Innovation Gate below follows the same rules:
- parameters, training tokens and FLOPs per token are matched, and memory bytes are reported;
- three seeds per arm;
- metrics, thresholds and the decision rule are registered before training and never changed afterwards (M8);
- the independent evaluator scores the exams;
- reported compute includes routing, retrieval, verification and dispatch overhead.

## System map
| System | Role | State and where it lives | Main interfaces |
|---|---|---|---|
| Cognitive representation | Common content of all communication | None of its own; vectors in envelopes | All systems |
| Adaptive cognitive routing | Chooses which systems run and with what budget | Router weights (model) | Envelope, halting, metacognition |
| Adaptive neural working state | Holds the current task | Recurrent and slot state (per episode, in memory) | Backbone, router |
| Neural memory | Fast associative memory learned at test time | Memory network weights (per context, in memory) | Backbone layers, consolidation |
| Continuum Memory System | Orders all memories by update frequency | The levels below | Every memory system |
| Episodic memory | Records of experienced episodes | Approved records (CAS + catalog); derived keys (CAS) | Retrieval, consolidation |
| Semantic memory | Reviewed facts and concepts | Reviewed claims (catalog); concept vectors (CAS) | Verification, associations |
| Associative memory | Links between concepts and episodes | Reviewed edges (catalog); learned weights (model) | Semantic, episodic, router |
| Procedural memory | Skills and how to apply them | Reviewed procedures (catalog); skill vectors (model) | Router, working state |
| Continual learning | Learns new knowledge without losing old | Nested optimization levels (model) | Consolidation, retention tests |
| Neural plasticity | Fast synaptic change during computation | Fast weights (per episode) | Neural memory family |
| World model | Predicts consequences at several timescales | Hierarchical latent predictor (model) | Reasoning, planning, verification |
| Metacognition | Knows how reliable its own answers are | Confidence head (model); calibration maps (CAS) | Halting, abstention, writes |
| Knowledge verification | Checks claims against evidence and exact rules | Verdicts with evidence (catalog) | Admission engine, consolidation |
| Test-time adaptation | Adapts weights to a long context | Adapted weights (per context, in memory) | Neural memory family |
| Knowledge consolidation | Moves verified knowledge from fast to slow memory | Consolidation records (catalog) | Episodic, verification, training |

## The memory hierarchy
The Continuum Memory System (Nested Learning, arXiv:2512.24695) is the organizing frame. Each level updates at its own frequency and passes what it keeps to the next slower level only through the rules of that level.

| Level | Updates | State | Kept for |
|---|---|---|---|
| L0 attention window | Every token | Keys and values of the gated attention layers | The window |
| L1 recurrent state | Every token, with decay | Gated DeltaNet-2 and latent-recurrence state | The episode |
| L2 neural memory | Every chunk, by a bounded test-time write | Weights of a small memory network | The context |
| L3 test-time adaptation | Once per long context | A low-rank adaptation of selected weights | The context |
| L4 consolidated weights | Verified, authorized training | Model weights | Until replaced |
| L5 durable records | Review and admission | Episodes, claims, procedures, edges in the catalog | Until revoked, expired or tombstoned |

L0 and L1 exist in the backbone design. L2 and L3 are filled by the winners of the neural-memory and test-time-adaptation gates. L5 exists today: B3's episodic, semantic, procedural and associative records. L4 changes only in an authorized training stage.

- **Alternatives weighed.** The conventional split into short-term attention and long-term feed-forward weights; one external memory beside a fixed model.
- **Innovation Gate.** The full hierarchy against the backbone with only L0 and L1, and against L0, L1 and L2 alone: retention over short, session and long timescales, long-context loss, and recall after interference.
- **Validation Gate.** Each level's update frequency is deterministic and its state bounded; no level writes a slower level except through that level's rule.

## Communication and control

### Cognitive representation
- **Now.** Typed B2 messages carry text or tokenizer-bound tokens between explicitly named receivers.
- **Design.** Envelope version 2 keeps the typed metadata (sender, receiver, provenance, budget, uncertainty) and adds a payload of latent vectors from a declared checkpoint and layer. A receiver refuses vectors from a checkpoint it was not trained with, as it refuses an unknown tokenizer today.
- **Sources.** The shared global workspace (Goyal et al., arXiv:2103.01197), where specialists exchange information through a limited-capacity latent channel.
- **Alternatives weighed.** Text-only messages are auditable but lose information and cost decoding. Unconstrained neural messages are expressive but cannot be audited or versioned.
- **Stage 4 research.** [WORKING-STATE](../research/WORKING-STATE.md): an envelope certified against a fixed probe frame, so a replaced module does not force the others to be retrained (ADR-040).
- **Innovation Gate.** Latent payloads against text payloads on the same tasks: answer quality, task success per unit of compute, and bytes exchanged.
- **Validation Gate.** Envelope round-trip and refusal tests; payload determinism per checkpoint.

### Adaptive cognitive routing
- **Now.** Explicit routing: the caller names each receiver.
- **Design.** A learned router reads the working state and the metacognitive confidence. It chooses which memories to query, whether to run the world model, and how many recursive reasoning steps to allow, within the budgets of the envelope. It is trained with a compute penalty, together with the backbone's learned halting.
- **Sources.** The global workspace above; sparse mixture-of-experts routing; learned halting in BACKBONE.
- **Alternatives weighed.** Fixed pipelines that always run every system; a separate reinforcement-learned controller, which is less stable and harder to attribute.
- **Innovation Gate.** Against explicit routing and against always running every system, at matched quality: compute per correct answer, accuracy at a fixed compute budget, compute actually saved after routing overhead, and recovery from routing errors.
- **Validation Gate.** The router never exceeds an envelope budget. Its choices are logged and reproducible from a seed.

### Adaptive neural working state
- **Now.** A bounded token context with an acknowledged key-value prefix.
- **Design.** The working state is the backbone's recurrent state (L1) plus a small set of latent slots that the router writes. Slots hold the goal, intermediate results and retrieved items for the current task. The bounded text context stays as the interface to the user.
- **Sources.** Gated DeltaNet-2 state (BACKBONE); slot-based workspaces (Goyal et al.).
- **Alternatives weighed.** A longer context alone, which costs more and decays in accuracy with length; external scratchpads in text.
- **Stage 4 research.** [WORKING-STATE](../research/WORKING-STATE.md): carried state against re-reading, bounded and ledgered slots, and projection at turn boundaries.
- **Innovation Gate.** Against the recurrent state without slots: multi-step tasks that need intermediate results, at matched parameters.
- **Validation Gate.** Slot capacity and reset are bounded; state checkpoints round-trip exactly.

## Memory systems

### Neural memory (L2)
- **Design.** A small network whose weights are written at test time. The MIRAS decomposition (arXiv:2504.13173) names each design choice: memory architecture, attentional-bias objective, retention gate and learning algorithm. Every candidate is specified in those four terms.
- **Candidates.**
  - Titans (arXiv:2501.00663): surprise-driven gradient writes with momentum and forgetting.
  - The MIRAS variants Moneta, Yaad and Memora: other bias objectives and retention gates.
  - Continuous Memory Machines (Regan et al., arXiv:2610.07907): matrix-valued short- and long-term memories on the Continuous Thought Machine, updated jointly.
  - HOPE (Behrouz et al., arXiv:2512.24695): a self-modifying sequence model that learns its own update rule, combined with the Continuum Memory System.
  - Plastic CTM (Regan et al., TMLR 2026; Sakana AI project page "From Continuous Thought to Continuous Memory"): learned weights W plus a plastic matrix P. During inference, P accumulates the outer products of neuron-level outputs with a per-synapse decay taken from the learned synchronization decay. The synapse uses (W+P) normalized by its Frobenius norm. The page does not state when P resets; here it resets per episode.
- **Limitations.**
  - Deep test-time memories can diverge or collapse while their prediction loss looks normal (Léger et al., arXiv:2612.29065).
  - CMM is so far evaluated on algorithmic, maze, few-shot and frozen-feature classification tasks, not on language.
  - The systematic evaluation of plastic recurrent networks reports that the benefit of plasticity depends on the task and architecture, that some plastic models barely use their plasticity, and that the canonical maze-exploration benchmark is saturated under modern training. These findings come from the project page's summary of the TMLR paper.
- **Stage 4 research.** [NEURAL-MEMORY](../research/NEURAL-MEMORY.md): the publications in MIRAS terms, their limitations, three original candidates and the tournament protocol.
- **Innovation Gate.** One tournament at matched parameters, training tokens and FLOPs per token. Metrics: multi-query associative recall, recall after interference, held-out language-model loss and long-context retrieval. Every candidate is also run with its test-time writes disabled: a candidate whose score does not drop is not using its memory and fails. Saturated benchmarks are not used. The winner is compared with the backbone without L2.
- **Validation Gate.** Write-size bounds and forgetting are tested; memory-state rank is monitored, with a test that a collapsed memory is detected; the memory writes have their own CPU/GPU parity and gradient checks.

### Episodic memory
- **Now.** Explicitly approved conversation records with expiry and revocation, retrieved by bounded BM25 lexical search.
- **Design.** Records stay the authority (L5). Retrieval keys become learned vectors from the backbone, stored as a derived index in the store that is rebuilt from the records. A revoked, expired or tombstoned record leaves the index in the same change that ends its access.
- **Sources.** Dense passage retrieval (Karpukhin et al., arXiv:2004.04906); event segmentation for episodic memory in language models.
- **Alternatives weighed.** Lexical only (today); dense only; hybrid lexical and dense.
- **Stage 4 research.** [RETRIEVAL](../research/RETRIEVAL.md), for episodic, semantic and associative retrieval: exact attribution, certified deletion and knowledge growth without retraining.
- **Innovation Gate.** Lexical, dense and hybrid compared on the existing B3 retrieval and retention evaluations: recall at k, answer accuracy and scanned bytes. Only the winner stays.
- **Validation Gate.** The index rebuild is deterministic; revocation removes hits; retrieval stays within its byte and time limits.

### Semantic memory
- **Now.** Reviewed claims with sources, temporal scope, revisions and bounded one-hop relationship retrieval.
- **Design.** The reviewed claim graph stays symbolic and authoritative. Each concept and relation also gets a learned vector. Queries are scored neurally, and symbolic constraints decide what may be returned: temporal validity, revision, revocation and source rights.
- **Sources.** Knowledge-graph embedding; neuro-symbolic reasoning over structured knowledge.
- **Alternatives weighed.** Purely parametric facts in weights, which cannot be revoked or cited; purely symbolic lookup, which fails on paraphrase.
- **Innovation Gate.** Against symbolic lookup: answer accuracy on paraphrased and multi-hop questions, and citation precision. No answer may cite a revoked or expired claim.
- **Validation Gate.** Constraint enforcement is tested exhaustively on generated graphs; vectors are rebuilt from the records.

### Associative memory
- **Now.** Bounded traversal of reviewed relationships.
- **Design.** Learned spreading activation over concept and episode vectors, with a modern Hopfield retrieval step (Ramsauer et al., arXiv:2008.02217) and edge weights that adapt with co-activation. Only reviewed edges can carry durable associations. Learned weights rank them and never create a durable edge on their own.
- **Alternatives weighed.** Fixed-depth traversal (today); a graph neural network over the claim graph.
- **Innovation Gate.** Against bounded traversal: association tasks that need indirect links, path precision, and compute per query.
- **Validation Gate.** Traversal never crosses a withdrawn source; activation is bounded and terminates.

### Procedural memory
- **Now.** Reviewed procedures with ordered steps and bounded task lookup.
- **Design.** Each procedure also gets a learned skill vector that conditions the recurrent core while the skill is applied, so a skill becomes a reusable mode of computation rather than only text to read.
- **Alternatives weighed.** Procedures as retrieved text only (today); skills as separate fine-tuned modules.
- **Innovation Gate.** The existing frozen procedural-transfer evaluation, extended: transfer to unseen tasks of the same skill, against text retrieval, at matched compute.
- **Validation Gate.** Revoking a procedure disables its skill vector; skill application is reproducible.

## Learning and plasticity

### Continual learning
- **Design.** Nested Learning treats the model as optimization problems nested at several update frequencies. Continual learning is therefore a property of the whole hierarchy rather than one module: L2 and L3 absorb new context quickly, and L4 changes only through verified consolidation. HOPE competes in the neural-memory tournament; this gate measures whether the winning hierarchy learns new knowledge without overwriting old knowledge.
- **Sources.** Nested Learning and HOPE (Behrouz et al., arXiv:2512.24695).
- **Alternatives weighed.** Elastic weight consolidation (Kirkpatrick et al., arXiv:1612.00796); replay of admitted data; frozen weights with external memory only.
- **Stage 4 research.** [CONTINUAL-LEARNING](../research/CONTINUAL-LEARNING.md): replay as the baseline, the stability gap and loss of plasticity, and three original candidates.
- **Innovation Gate.** Sequential learning of held-out knowledge domains: retention of earlier domains, forward transfer and new-domain accuracy, at matched compute, against replay and frozen-weights baselines.
- **Validation Gate.** The retention measurements of B3 and B1 are reused; level frequencies are tested for determinism.

### Neural plasticity
- **Design.** Fast synaptic change during computation is one candidate mechanism of the neural-memory family, not a separate system. Plastic CTM and differentiable plasticity (Miconi et al., arXiv:1804.02464) are tested as L2 write rules beside gradient-based writes. Fast-weight programmers (Schlag et al., arXiv:2102.11174) are the theory that links them.
- **Innovation Gate.** Inside the neural-memory tournament, with few-shot in-context learning and continual learning added to its metrics, and with the same write-disabled control.
- **Validation Gate.** As for the neural memory.

### Test-time adaptation (L3)
- **Design.** TTT-E2E (Tandon et al., arXiv:2512.23675) continues next-token learning on the given context from an initialization meta-learned during training. Here it adapts a low-rank subset of weights per long context and discards the adaptation afterwards. It never writes L4.
- **Limitations.** Meta-learning needs gradients of gradients and costs several times standard training.
- **Stage 4 research.** [TEST-TIME-ADAPTATION](../research/TEST-TIME-ADAPTATION.md): when adaptation wins, an order-independent span ledger, and the gate protocol.
- **Innovation Gate.** Against L2 alone and against a longer attention window: long-context loss and retrieval, latency and training cost, at matched compute.
- **Validation Gate.** Adaptation is bounded and reversible; second-order gradients are checked against finite differences.

### Knowledge consolidation
- **Now.** Planned in B4.
- **Design.** Multi-timescale verified consolidation moves knowledge from fast to slow memory in steps:
  - from L1 and L2 into an episodic record, after explicit approval;
  - from records into semantic and procedural claims, after review and verification;
  - from verified claims into weights, only in authorized training with admitted data.
  
  Each step leaves a consolidation record in the catalog naming its sources, so a later revocation or tombstone finds everything consolidated from them.
- **Sources.** Complementary learning systems (McClelland, McNaughton and O'Reilly, 1995); replay-based consolidation.
- **Stage 4 research.** [CONTINUAL-LEARNING](../research/CONTINUAL-LEARNING.md): no study shows consolidated facts beating retrieval, so facts stay in L5 unless a consolidation that keeps deletion exact qualifies.
- **Innovation Gate.** Retention and factual reliability after consolidation, against no consolidation and against unverified consolidation, with injected false claims that must not reach the weights.
- **Validation Gate.** Every consolidated item traces back to its sources; revocation propagates to derived records.

### Adaptive curriculum and selective learning
- **Design.** These are the B4 objectives for choosing what to learn, all used within the externally authorized training procedure:
  - Novelty: semantic and associative memory compare verified claims with reviewed knowledge, and the neural memory's surprise signal marks unexpected input.
  - Knowledge gaps: metacognition's diagnostics locate missing prerequisites, underrepresented concepts and unresolved questions.
  - Information density: the Unified Knowledge Admission Engine of stage 6 scores it.
  - Curriculum and selective learning: admitted data is ordered and selected at document, passage and token level by reliability, novelty, density, difficulty, diagnosed gaps, diversity and expected learning utility.
  
  The selection policy, selected units, mixture and schedule are versioned and reproducible in the training artifacts. The candidate never changes admission or evaluation authority.
- **Alternatives weighed.** Uniform sampling of admitted data; static mixtures; loss-based selection alone.
- **Stage 4 research.** [CONTINUAL-LEARNING](../research/CONTINUAL-LEARNING.md): selection gains vanish against a fully decayed schedule at matched compute; a retention-priced score is the original candidate.
- **Innovation Gate.** Learning per training token, retention and generalization against uniform sampling and a static mixture, with the total cost of selection included.
- **Validation Gate.** Selection is deterministic given its recorded state; selected units stay inside the registered admitted corpus.

## Modeling and self-assessment

### World model
- **Now.** Incomplete: the backbone predicts tokens only.
- **Design.** A hierarchical causal JEPA predicts future latent states of entities and events at several timescales. H-JEPA (Zhang et al., arXiv:2610.06805) supplies the hierarchy and top-down planning by subgoals. Causal-JEPA (Nam et al., arXiv:2602.11389) supplies object-level latent masking that forces counterfactual prediction; here the objects are the entities and events of a text. Hierarchical recursive reasoning in the backbone uses the world model for lookahead.
- **Limitations.** Both sources are evaluated on visual and control tasks. Their benefit for language and abstract reasoning is unproven.
- **Innovation Gate.** Synthetic causal and counterfactual reasoning tasks (extending the R-series generators) and multi-step planning, against the backbone without the world model, at matched compute.
- **Validation Gate.** Latent predictions are checked for collapse (variance and rank); planning stays within its step budget.

### Metacognition
- **Now.** Planned.
- **Design.** A multidimensional assessment keeps the basis of each conclusion inspectable, as B4 requires.
  - Its dimensions: evidence strength, source reliability and independence, verification results, logical consistency, freshness, contradiction severity, missing information and known model limits.
  - A confidence head combines them with internal signals (halting depth, agreement between memories, the world model's prediction error) into the probability that an answer is correct.
  - Only that probability is presented as a probability, and only after empirical calibration on independent held-out data for a defined event and domain. Token probabilities and self-assessments alone never count as confidence.
  - It drives halting, abstention, requests for more bounded work and permission to write memory.
  - Calibration follows Guo et al. (arXiv:1706.04599); abstention with guaranteed error rates uses conformal prediction (Angelopoulos and Bates, arXiv:2107.07511).
- **Stage 4 research.** [VERIFICATION](../research/VERIFICATION.md), for the calibrated confidence and abstention that Phase 1 needs.
- **Innovation Gate.** Expected calibration error, Brier score and selective risk–coverage on held-out and out-of-distribution sets, against the model's raw token probabilities.
- **Validation Gate.** Calibration maps are versioned and reproducible; the independent evaluator measures calibration on its own exams.

### Knowledge verification
- **Now.** Planned in B4.
- **Design.** Neuro-symbolic verification turns a candidate claim into checkable parts.
  - Each part is checked against semantic memory with its symbolic constraints.
  - Arithmetic and logic are executed exactly by symbolic engines, not estimated.
  - The verdict carries its evidence and is stored in the catalog with one of the statuses verified, supported, unverified, disputed, superseded or unknown. Neural predictions and agreement between models never establish a fact.
  
  The Unified Knowledge Admission Engine (stage 6) and consolidation both use it.
- **Evidence engine.** Claims, evidence and sources keep stable identities in the catalog. Each evidence link records whether it is direct evidence, indirect evidence, inference or an unsupported assumption, with its context and validity time. Source dependencies and common origins are tracked, so derivative reports cannot add support.
- **Contradictions and revision.** A new claim is compared with existing knowledge for logical, factual, mathematical, temporal, contextual and causal conflict. Scope, conditions and validity times separate a contradiction from a different context or a later state. A contradiction is resolved only when evidence or formal verification justifies it; otherwise the dispute and its uncertainty are kept. A resolution becomes a traceable revision proposal, and admitted revisions keep the superseded knowledge (semantic memory's revision history).
- **Sources.** Logic-LM (Pan et al., arXiv:2305.12295) and related translation of language into solver programs.
- **Stage 4 research.** [VERIFICATION](../research/VERIFICATION.md): the publications, their limitations, three original candidates and the gate protocol on a generated claim world.
- **Exact engines (stage 7, `crates/noetaryn-verify`).** Each verdict carries a certificate that an independent checker replays from the claim alone; a case outside an engine's domain or budget is unknown, never a guess.
  - Arithmetic: rationals in lowest terms with checked 128-bit operations; a claim's trace records every operation.
  - Time: half-open validity intervals and Allen's thirteen relations, which separate a contradiction (two values at one time in one scope) from a succession and from a different context. Memory admission compares validities through it, and the chat frames only the statements that hold at the turn's time.
  - Argumentation: the grounded labelling of the attack graph (Dung, 1995), whose undecided claims are the disputed ones.
  - Propositional logic: a deterministic Tseitin encoding and a DPLL search that answers with a countermodel or a tree-resolution refutation.
  - Rule bases in the style of ProofWriter: function-free rules over the theory's constants, under the closed world (negation as failure over stratified predicates) or the open world (true, false, unknown or inconsistent). Every derived literal keeps a derivation of least depth, so the gate's split by proof depth is exact.
  - Each engine is checked against an independent brute-force reference: unreduced fractions, endpoint definitions of the relations, every complete labelling of small graphs, and truth tables.
- **Alternatives weighed.** A learned verifier alone, which cannot be trusted to check itself; exact matching against sources, which fails on paraphrase.
- **Innovation Gate.** Verdict accuracy on claims with known truth, including adversarial and paraphrased false claims, against a learned-only verifier. Contradiction detection is scored separately, on conflicts versus legitimately different contexts and successive states, as is resistance to support inflated by derivative sources.
- **Validation Gate.** Symbolic engines are tested exhaustively on their domains; every verdict reproduces from its stored evidence.

## Existing code
- **Kept and extended.** The catalog's episodic, semantic, procedural and associative records (L5); rights, provenance and tombstones; source verification; the independent evaluator and its memory evaluations.
- **Improved.** B2 messages become envelope version 2; working context gains the working state; lexical retrieval competes with learned retrieval.
- **Replaced when a gate passes.** Explicit routing (it stays as the safety envelope); bounded traversal; any retrieval or routing path that loses its gate is removed in the same change (M5).

## Build order
Phase 1 (stage 7): the systems the first running AI needs (ADR-040), each on its modern target in docs/architecture/MODERNIZATION.md (ADR-044). The systems that change what is trained into the network come before the release training; the systems around the network are built on the trained model. Each conventional implementation is deleted when its replacement works.
1. The hybrid backbone as the only network (stage 5): corpus training, dialogue and grounded tuning, decoding in the chat and the acceptance probe, on an engine whose technology is not below the Transformer engine's. The Transformer family is then deleted.
2. Envelope version 2 and the adaptive neural working state (WS1) on the backbone's recurrent state, in place of the bounded context.
3. The memory hierarchy in the network: neural memory (Titans with MIRAS, the Continuum Memory System), continual learning (Nested Learning, HOPE), neural plasticity and test-time adaptation (TTT-E2E), each through its Validation Gate.
4. The release training of the mature model (stages 8 to 11).
5. Around the trained network, inside `noetaryn chat`: learned episodic retrieval in place of the lexical index, neural-symbolic semantic memory, learned associations, neuro-symbolic verification with empirical confidence calibration, and multi-timescale verified consolidation.

Phase 2 (stage 12), on the same interfaces:

6. The world model.
7. The full metacognition: the world model's prediction error joins the confidence head's inputs.
8. Adaptive cognitive routing, which needs metacognition and systems to route between. Explicit routing stays the safety envelope.
9. Autonomous planning by subgoals, on the world model's hierarchy and the router.

## Conversation pipeline (stage 7)
Every user turn passes through one pipeline, so the systems are integrated and tested together from the first version (ADR-041):
1. **Retrieval.** The turn queries the admitted semantic statements and the exchanges of approved episodes by BM25 over indexes derived from them, function words left out. Only statements whose validity holds at the turn's time are framed: one that has ended, or not yet begun, is not what memory holds then, so the turn is declined rather than answered with it. A turn that refers back with a third-person pronoun is ranked together with the user turn before it, where its subject is named; any other turn is ranked alone.
2. **Grounding.** The retrieved statements enter the prompt with their review status, within the context budget of reviewed memory.
3. **Generation.** The language model replies within its token and time limits.
4. **Verification.** A question holding one arithmetic expression is answered by the exact engine, and a reply that contradicts the exact value is replaced by it. Any other reply takes the strongest review among the retrieved statements it is grounded in, or is marked unverified.
5. **The answer.** The reply, its standing and its sources reach the user.
6. **Learning.** A fact the user gives the Brain to keep becomes a semantic record citing the conversation. The admission engine of stage 6 decides it inside the catalog's transaction, and it is retrievable at the next turn without retraining.
7. **Research when unknown (after Phase 1).** When retrieval grounds nothing, the Brain fetches pages from the internet whose terms permit it (ADR-041). Pages are admitted with their provenance and rights, their passages answer the turn with sources, and claims drawn from them start uncertain until independent sources corroborate them. Steps 6 and 7 share one admission path.

Built: steps 1 to 6. `noetaryn chat` loads the catalog's current admitted statements and the exchanges of its approved episodes when it starts, frames the ones retrieved for each turn, and prints each reply with a line naming its standing and its sources (`answer` in `noetaryn-cognition`). Started with `--learn-as` and `--record`, it accepts `/learn subject | relation | object`: the conversation so far becomes an episode, the fact a semantic record citing it, and the admission engine rejects a duplicate or refuses a conflict with its reason. The earlier exchange ranked first for a turn is framed as what was said, never as evidence: standing comes from statements and exact checks alone.

## Stage 7 Entry Gate (2026-12-23)
- **Dependencies.** Stage 3 passed on 2026-12-22. Stage 4 passed for every Phase 1 component on 2026-12-23: docs/research holds, for each, the publications checked at their sources, limitations, alternatives, original candidates with predictions and refutation conditions, and the Innovation Gate protocol. Stage 4 continues for the Phase 2 components before stage 12.
- **Question.** Which mechanisms give the Phase 1 capabilities — a working state across turns, neural memory, test-time adaptation, learned retrieval, verification with calibrated confidence, and continual learning — better than the components they would replace and the strongest alternatives, at matched budgets?
- **Success criteria.** For each component, the decision rule of its Innovation Gate protocol in docs/research, with thresholds and margins fixed in its pre-registration after a disclosed pilot and never changed afterwards (M8). A component whose arms all fail is not added, and the finding is recorded.
- **Budgets.** Parameters matched within ±2%, equal training tokens and FLOPs per token within each gate; three seeds per arm; the host at R5's shape for the first gates; one device.
- **Evaluation.** The independent evaluator holds every exam seed and scores every gate. The exam generators the gates need are added to it in one batch, so its replacement stays a single owner step (ADR-039).
- **Order.** Foundations that do not depend on the host come first: the exact engines and the claim world of verification, the derived indexes and the deletion audit of retrieval, and the streams of continual learning. The host-dependent systems follow the build order above on the Transformer family, active after R5 (ADR-042).
- **Exit Gate.** Every Phase 1 component qualified or recorded as not added, its Validation Gate passed, the evaluator's scores recorded, and every superseded implementation removed (M5).

## Self-improvement (stages 13 and 14)
A change the system proposes for itself follows the cycle of ADR-040: weakness, research, a pre-registered proposal, isolated implementation, tests, independent comparison with the current version, approval of a significant change, then integration with removal of what it replaces. The system never approves its own significant change and never controls its evaluation (M9).

Each foundation already provides, in Phase 1, what Phase 2 builds on:

| Foundation | Phase 1 provides | Phase 2 uses it for |
|---|---|---|
| Backbone | Adaptive depth with halting; a byte-complete vocabulary that reads code as text | Self-reasoning on hard problems; reading and writing code |
| Memory | Episodic records with provenance; reviewed procedures; L2 and L3 for long contexts | Long-term memory of experiments, results and their outcomes; learned skills |
| Knowledge engine | Admission and verification of every claim, with evidence and statuses | Self-research: its findings enter as claims and are verified like any other |
| Learning system | Consolidation and continual learning without retraining the whole model | Self-learning of the gaps it identifies |
| Evaluator | Independent protocols with fixed criteria, the current version scored as a role | Self-evaluation and the comparison in step 6 of the cycle |
| Experiment harness | Pre-registration, isolated worktrees, exports of recorded revisions, external resource limits | Self-coding and self-optimization in isolation |
| Metacognition | Calibrated confidence and abstention | Identifying weaknesses and choosing what to learn next |

## Stage 3 Exit Gate
Stage 3 passes when:
- every target system has its role, state, interfaces, sources, alternatives, Innovation Gate and Validation Gate recorded here;
- the design decisions are recorded (ADR-036);
- a reviewer who did not write this design checks it against MODERNIZATION.md and the B2, B3 and B4 functional objectives (M4), and the review is recorded;
- the systematic evaluation of plastic recurrent networks (Regan et al., TMLR 2026) is read in full, and the plasticity sections are checked against it rather than against the project page's summary.

**Review of 2026-12-22.** At the owner's direction, the review ran in the session that wrote this design, so it is not independent of its author. Its findings were fixed in this document; the record is in PROGRESS.md. Every criterion above is met except the last: OpenReview refuses automated access to the Regan et al. paper and no other copy was found. Its authors' project page and code release confirm the rule and the experiment list, but not the paper's findings.

**Owner decision of 2026-12-22.** The owner waived the full-text reading, and stage 3 is done. The plasticity sections therefore rest on the authors' project page and code release. That residual risk moves to stage 7: the neural-memory tournament's write-disabled control tests whether a plastic candidate uses its plasticity at all, and the paper is read once it is reachable, before any plasticity candidate is qualified.
