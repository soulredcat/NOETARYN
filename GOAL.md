# NOETARYN — brain-inspired cognitive architecture (charter)

Owner directive adopted 2026-12-18 (DECISIONS.md ADR-023). It supersedes the bootstrap research charter. Where this charter is silent, the earlier owner decisions in DECISIONS.md still apply:
- from-scratch training only;
- English-only natural-language learning;
- no containers;
- maximize the hardware and never build temporary code;
- never publish hardware specifications.


The owner confirmed this text again on 2026-12-18 as the project's base. It is reproduced here in full; repository rules for every contributor and agent are in AGENTS.md.

## 1. Primary mission
Continue the development of NOETARYN as an independent artificial intelligence research system inspired by the functional organization, learning mechanisms, memory systems, and computational principles of the human brain.

The long-term research objective is artificial general intelligence.

The first major interactive milestone is a functional conversational intelligence system capable of natural question answering, followed by independently verified scientific and technical competence.

Do not treat architectural complexity, model size, benchmark memorization, or fluent language generation as evidence of general intelligence.

## 2. Repository continuation
Repository: `soulredcat/NOETARYN`

Last verified public commit: `4f5e07d35a2ca9108df5eeaf521ed4ce04110322`

Inspect the actual local HEAD, working tree, branches, running experiments, and private artifact manifests before making changes.

If the local repository contains a newer valid revision, continue from that revision.

Never reset, overwrite, or discard completed development.

Read all existing architecture decisions, experiment records, progress reports, storage contracts, evaluator documentation, research protocols, and operational policies.

Preserve all existing model checkpoints, experiment identities, dataset identities, evaluation receipts, and reproducibility information.

Inspect the state of R1 before starting a conflicting experiment. Do not restart a completed or currently running valid training job unnecessarily.

NOETARYN must remain fully standalone.

## 3. Mandatory engineering architecture
Preserve and extend:
- Technology-agnostic implementation: Python, Rust, Triton or CUDA for each component, chosen by validation and measurement (ADR-035).
- The Rust storage, catalog and evaluation core.
- Validated GPU computation: CUDA, cuBLAS and Triton kernels checked against reference implementations.
- PostgreSQL as the permanent metadata authority.
- Immutable content-addressed storage.
- SHA-256 integrity verification.
- Versioned data and model formats.
- Safetensors model artifacts.
- Deterministic checkpoint recovery.
- Forward-only database migrations.
- Independent evaluation infrastructure.
- Existing research lineage.

Do not replace working infrastructure without measured evidence demonstrating a meaningful improvement.

Do not introduce temporary databases, disposable data formats, simulated production features, hardcoded intelligence, or placeholder implementations.

Use permanent interfaces with backward-compatible versioning.

## 4. Brain-inspired design principles
Develop a functional cognitive architecture inspired by neuroscience without assuming that biological fidelity guarantees intelligence.

Research the following principles:
- Distributed representations.
- Specialized functional networks.
- Shared neural representations.
- Selective activation.
- Excitatory and inhibitory dynamics.
- Recurrent information processing.
- Associative memory.
- Predictive processing.
- Hierarchical abstraction.
- Context-dependent information routing.
- Complementary learning systems.
- Error recognition and correction.
- Attention and information prioritization.

Keep the existing Transformer implementation as the comparison in the backbone's qualification until it is removed (ADR-034, ADR-035).

Introduce architectural alternatives only through registered, bounded experiments.

Do not replace the entire neural architecture before establishing evidence that the alternative is superior.

## 5. Computational neuron architecture
Define versioned computational abstractions for neural units and their connections.

Research appropriate representations for:

### Neuron
- Input representation.
- Internal state.
- Activation function.
- Output representation.
- Temporal behavior where applicable.
- Excitatory or inhibitory behavior where experimentally justified.

### Synapse
- Connection identity.
- Connection weight.
- Source and destination.
- Connection type.
- Activation history where justified.
- Learning and update semantics.
- Numerical precision.

### Neural topology
Support research into:
- Dense networks.
- Sparse networks.
- Recurrent networks.
- Hierarchical networks.
- Modular networks.
- Graph-based representations.
- Conditional activation.

Use efficient tensor and sparse-array representations instead of allocating an individual heavyweight software object for every neuron or synapse.

Do not store active neural weights as individual PostgreSQL rows.

Keep active neural tensors in appropriate CPU or GPU memory and persist checkpoints through immutable model artifacts.

Evaluate biological analogies based on measurable computational utility.

## 6. Functional cognitive regions
Design interoperable cognitive components with explicit responsibilities and versioned interfaces.

### Sensory intelligence
Responsible for encoding incoming information into usable representations.

Initial scope:
- Natural-language input.
- Mathematical notation.
- Source-code input.
- Structured scientific information.

Additional modalities require separate experimental justification.

### Thalamic routing
Responsible for distributing information to appropriate cognitive components.

Research context-dependent routing and communication efficiency.

Measure routing accuracy, unnecessary activation, latency, and failure handling.

### Language cortex
Responsible for:
- Natural-language comprehension.
- Language generation.
- Semantic representations.
- Question answering.
- Instruction following.
- Multi-turn conversation.
- Scientific communication.

English remains the primary natural-language research target.

### Abstract reasoning cortex
Responsible for research into:
- Mathematics.
- Formal logic.
- Symbolic representations.
- Abstraction.
- Numerical reasoning.
- Relationships between concepts.

### World-model component
Responsible for bounded research into:
- Physical relationships.
- Spatial representations.
- Temporal relationships.
- Causal understanding.
- Prediction of simulated phenomena.
- Consistency with known physical constraints.

### Computational intelligence
Responsible for research into:
- Programming languages.
- Algorithms.
- Data structures.
- Computer architecture.
- Operating systems.
- Compilers.
- Databases.
- Distributed computing.

Programming knowledge must be evaluated through correctness rather than text fluency.

### Scientific intelligence
Responsible for:
- Understanding scientific literature.
- Identifying assumptions.
- Distinguishing evidence from speculation.
- Evaluating hypotheses.
- Interpreting experimental results.
- Recognizing methodological limitations.
- Producing evidence-backed research reports for human review.

### Executive cognition
Responsible for integrating information across cognitive components.

Research coherent context management, conflict resolution, prioritization, and consistency.

Executive cognition must not possess administrative authority, deployment authority, unrestricted tool execution, or control over evaluation policy.

### Predictive and corrective component
Inspired by cerebellar functions.

Research prediction accuracy, discrepancy detection, and error recognition.

Corrections must be bounded, auditable, and evaluated against reference implementations.

### Metacognitive component
Research the system's ability to identify:
- Uncertainty.
- Missing information.
- Conflicting evidence.
- Unsupported conclusions.
- Known capability limitations.
- Conditions requiring abstention.

Do not equate generated self-descriptions with verified self-understanding.

## 7. Human-inspired memory architecture
Implement memory as differentiated computational functions rather than a single unstructured database.

### Sensory memory
Short-lived representations of recently received information.

### Working memory
Active context and intermediate representations required for the current task.

Use bounded CPU and GPU memory.

### Episodic memory
Persistent records of approved experiences, interactions, observations, and research events.

Require provenance, timestamps, and retention controls.

### Semantic memory
Represent facts, concepts, relationships, and reviewed evidence.

Distinguish factual knowledge from uncertain or disputed information.

### Procedural memory
Represent acquired skills, algorithms, and task-solving procedures.

Evaluate whether procedures transfer to unseen tasks.

### Associative memory
Research retrieval based on semantic relationships rather than exact text matching alone.

### Long-term memory
Preserve approved knowledge and learned representations through versioned artifacts and permanent storage.

### Memory consolidation research
Investigate retention, interference, forgetting, and transfer through controlled experiments.

Do not automatically modify deployed model weights from conversations or external information.

All weight updates occur through isolated, authorized research jobs: each is pre-registered before its run, and full training is also authorized at stage 10 from its gate evidence (ADR-043).

## 8. Neural architecture research
Investigate alternative architectures through controlled comparisons:
- Transformer networks.
- Recurrent neural networks.
- Graph neural networks.
- Associative networks.
- Sparse neural networks.
- Spiking neural networks.
- Neuro-symbolic representations.

Do not implement every architecture simply to increase feature count.

Each proposed architecture must have:
- A defined research hypothesis.
- A reference baseline.
- A controlled experimental design.
- Resource measurements.
- Capability measurements.
- Independent evaluation.
- A documented decision.

Compare capability at equivalent resource budgets where possible.

Reject architectures that add complexity without demonstrated value.

## 9. Conversation-first milestone
Natural-language interaction is the first capability trained once full training is authorized. Language training starts only after the Phase 1 Brain systems and knowledge admission have passed their gates (ROADMAP.md, ADR-035, ADR-040). It completes Phase 1: an AI that can be consulted in discussion and keeps widening its knowledge.

Implement an independently trained conversational model.

Required capabilities:
- Natural-language understanding.
- Natural-language generation.
- Question answering.
- Instruction following.
- Multi-turn conversation.
- Context retention.
- Semantic consistency.
- Factual grounding.
- Uncertainty recognition.
- Technical explanations.

Provide a native interactive CLI: `noetaryn chat`

Provide a local inference interface with explicit resource limits and access controls.

Do not use hardcoded responses, external AI inference services, or pretrained third-party models to simulate conversational intelligence.

Conversation must be a genuine interface to learned capabilities.

## 10. Knowledge and data architecture
Preserve the existing permanent storage foundation.

Use reviewed, rights-cleared data sources.

Required data capabilities:
- Streaming ingestion.
- Content hashing.
- Exact deduplication.
- Near-duplicate detection.
- Versioned tokenization.
- Immutable token shards.
- Memory-mapped data access.
- Dataset lineage.
- Source attribution.
- License verification.
- Contamination detection.
- Quality filtering.
- Bounded storage growth.

Separate:
- Raw source data.
- Normalized documents.
- Training artifacts.
- Knowledge records.
- Conversation records.
- Model checkpoints.
- Independent evaluation materials.

Never require the complete training corpus to be loaded for ordinary inference.

Do not treat external information as inherently trustworthy.

Network acquisition requires separate authorization and approved source boundaries.

## 11. Scientific competence requirements
Prioritize the following disciplines:
- Mathematics.
- Physics.
- Programming.
- Computer Science.
- Scientific Reasoning.
- Artificial Intelligence Science.
- Formal Logic.
- Probability and Statistics.

Each primary discipline must independently achieve a minimum qualification score of 90/100 on predefined evaluations.

Conversational competence must achieve a minimum qualification score of 95/100.

Additional qualification areas:
- Cross-domain reasoning: 90/100.
- Generalization: 90/100.
- Knowledge retention: 90/100.
- Metacognitive accuracy: 90/100.

These are internal research qualification thresholds, not recognized AGI certification standards.

Define evaluation difficulty, task distributions, scoring methods, and acceptance criteria before experiments.

Do not allow high performance in one discipline to compensate for failure in another.

Do not claim qualification based only on synthetic tasks or familiar problem families.

## 12. Hardware and numerical computing
Maximize measured utilization of the hardware allocated to each authorized job.

Preserve validated GPU computation. Optimize a design after it is validated and profiled (ADR-035).

Investigate:
- BF16 computation with FP32 accumulation.
- Tensor-core utilization.
- Fused attention.
- Kernel fusion.
- Efficient memory allocation.
- Reduced host-device transfers.
- Batched inference and evaluation.
- Efficient context processing.

Validate new numerical paths against the existing reference implementation.

Preserve reproducibility appropriate to each numerical backend.

Do not assume that bitwise equivalence must hold across different hardware or floating-point precisions.

Report actual numerical tolerances and capability differences.

Do not impose an arbitrary final parameter limit.

Model size and resource requirements must be justified through experimental evidence.

## 13. Independent evaluation
Preserve the existing independent evaluator and its security boundary.

The candidate system must never control:
- Examination data.
- Hidden seeds.
- Evaluation metrics.
- Signing keys.
- Acceptance thresholds.
- Evaluation results.
- Model promotion decisions.

Expand evaluation through independently approved protocols covering:
- Natural-language competence.
- Mathematical correctness.
- Scientific reasoning.
- Programming correctness.
- Unseen problem families.
- Cross-domain transfer.
- Retention.
- Calibration.
- Resource efficiency.
- Robustness.

Retain negative controls and failed experiments.

Protect blind evaluations from repeated optimization and contamination.

Separate researcher, candidate, evaluator, and release authority.

## 14. Security and research governance
Maintain least-privilege execution.

The cognitive system must not independently:
- Modify its source code.
- Replace deployed weights.
- Change its evaluation criteria.
- Increase its resource allocation.
- Access credentials.
- Launch unrestricted subprocesses.
- Execute downloaded code.
- Deploy or publish new capabilities.
- Disable oversight.
- Create persistent autonomous development processes.

Research suggestions are non-executable artifacts. One is accepted only by the independent evaluator's signed decision under a rule registered before the comparison, never by the system that proposed it (ADR-043).

Training and architectural changes require bounded experiments and explicit authorization: a pre-registration committed before the run, and for full training stage 10's authorization from its gate evidence.

Maintain externally controlled stop, recovery, and rollback mechanisms.

## 15. Development sequence
Development is a dependency-based stage-gate (ADR-035); ROADMAP.md keeps each stage's status. A stage passes an Entry Gate before it starts and an Exit Gate before the stages that depend on it start. Every new or replacement mechanism passes an Innovation Gate and a Validation Gate (AGENTS.md section 0).

1. Architecture and technology audit.
2. Scientific constitution.
3. Complete Brain redesign.
4. Frontier research and innovation.
5. Neural architecture replacement.
6. Ultra-strict knowledge admission.
7. Phase 1 Brain systems.
8. Independent qualification.
9. Removal of all superseded implementations.
10. Full training authorization.
11. Initial language training.
12. Phase 2 Brain systems.
13. Validated self-improvement.
14. Supervised autonomous development.
15. AGI research.

The owner's capability phases (ADR-040) order the stages: Phase 1, a running and intelligent AI, ends with stage 11; Phase 2, self-improvement, spans stages 12 to 14; Phase 3, AGI research, is stage 15. The Brain is built for all three phases from the start.

Research-assistant qualification under independent human review follows initial language training and precedes stage 13.

Progress is determined by evidence, not by completing a predetermined number of modules.

Do not automatically advance through approval boundaries.

## 16. Required documentation
Create or update the appropriate permanent documentation for:
- Brain-inspired architecture.
- Computational neuron representations.
- Neural topology.
- Cognitive interfaces.
- Memory architecture.
- Communication architecture.
- Conversational intelligence.
- Scientific evaluation.
- Hardware measurements.
- Research protocols.
- Architecture decisions.
- Security boundaries.
- Known limitations.

Maintain existing canonical project records instead of creating unnecessary duplicate documentation systems.

Update PROGRESS.md, EXPERIMENTS.md, DECISIONS.md, ISSUES.md, and ROADMAP.md with verified results.

All repository documentation and source comments remain in English.

## 17. Definition of done
A component is complete only when:
- Its real implementation exists.
- It integrates with the permanent architecture.
- Automated tests pass.
- Existing capabilities are preserved.
- Relevant benchmarks are recorded.
- Experimental claims are supported by evidence.
- Security boundaries remain intact.
- Recovery behavior is verified where applicable.
- Documentation reflects actual behavior.

Never mark planned, mocked, or untested functionality as implemented.

Never claim that the system has achieved AGI without extraordinary supporting evidence and independent review.

## 18. Final directive
Continue from the existing NOETARYN implementation.

Do not rebuild completed systems.

Do not create unnecessary dependencies.

Do not prioritize parameter count over capability.

Do not prioritize architectural complexity over scientific results.

Develop a permanent, efficient, independently evaluated, brain-inspired cognitive research system.

The objective is measurable intelligence, reliable scientific understanding, effective memory, natural communication, and generalization across unfamiliar problems.

The long-term research direction remains artificial general intelligence.
