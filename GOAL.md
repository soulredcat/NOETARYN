# NOETARYN — brain-inspired cognitive architecture (charter)

Owner directive adopted 2026-12-18 (DECISIONS.md ADR-023). It supersedes the bootstrap research charter. Where this charter is silent, the earlier owner decisions in DECISIONS.md still apply:
- from-scratch training only;
- English-only natural-language learning;
- no containers;
- maximize the hardware and never build temporary code;
- never publish hardware specifications.

## 1. Primary mission
Continue the development of NOETARYN as an independent artificial intelligence research system. It is inspired by the human brain's functional organization, learning mechanisms, memory systems and computational principles.

The long-term research objective is artificial general intelligence.

The first major interactive milestone is a functional conversational intelligence system capable of natural question answering. Independently verified scientific and technical competence follows it.

Architectural complexity, model size, benchmark memorization and fluent language generation are not evidence of general intelligence.

## 2. Repository continuation
- Repository: `soulredcat/NOETARYN`. Last verified public commit when this charter was adopted: `4f5e07d35a2ca9108df5eeaf521ed4ce04110322`.
- Inspect the actual local HEAD, working tree, branches, running experiments and private artifact manifests before making changes. If the local repository has a newer valid revision, continue from it.
- Never reset, overwrite or discard completed development.
- Read all existing architecture decisions, experiment records, progress reports, storage contracts, evaluator documentation, research protocols and operational policies.
- Preserve all existing model checkpoints, experiment identities, dataset identities, evaluation receipts and reproducibility information.
- Inspect the state of R1 before starting a conflicting experiment. Do not restart a completed or currently running valid training job unnecessarily.
- NOETARYN remains fully standalone.

## 3. Mandatory engineering architecture
Preserve and extend:
- native Rust systems architecture;
- native CUDA neural computation;
- cuBLAS and validated CUDA kernels;
- PostgreSQL as the permanent metadata authority;
- immutable content-addressed storage;
- SHA-256 integrity verification;
- versioned data and model formats;
- Safetensors model artifacts;
- deterministic checkpoint recovery;
- forward-only database migrations;
- independent evaluation infrastructure;
- existing research lineage.

Do not replace working infrastructure without measured evidence of a meaningful improvement. Do not introduce temporary databases, disposable data formats, simulated production features, hardcoded intelligence or placeholder implementations. Use permanent interfaces with backward-compatible versioning.

## 4. Brain-inspired design principles
Develop a functional cognitive architecture inspired by neuroscience. Biological fidelity does not by itself guarantee intelligence.

Research the following principles:
- distributed representations;
- specialized functional networks;
- shared neural representations;
- selective activation;
- excitatory and inhibitory dynamics;
- recurrent information processing;
- associative memory;
- predictive processing;
- hierarchical abstraction;
- context-dependent information routing;
- complementary learning systems;
- error recognition and correction;
- attention and information prioritization.

The existing Transformer implementation stays as the validated experimental baseline. Alternative architectures enter only through registered, bounded experiments. The neural architecture is not replaced as a whole before evidence shows that the alternative is superior.

## 5. Computational neuron architecture
Define versioned computational abstractions for neural units and their connections. Research appropriate representations for:

**Neuron**
- input representation;
- internal state;
- activation function;
- output representation;
- temporal behavior where applicable;
- excitatory or inhibitory behavior where experimentally justified.

**Synapse**
- connection identity;
- connection weight;
- source and destination;
- connection type;
- activation history where justified;
- learning and update semantics;
- numerical precision.

**Neural topology.** Support research into dense, sparse, recurrent, hierarchical and modular networks, graph-based representations, and conditional activation.

Rules for these representations:
- Use efficient tensor and sparse-array representations, not one heavyweight software object per neuron or synapse.
- Never store active neural weights as individual PostgreSQL rows.
- Keep active neural tensors in CPU or GPU memory, and persist checkpoints as immutable model artifacts.
- Judge biological analogies by measurable computational utility.

## 6. Functional cognitive regions
Design interoperable cognitive components with explicit responsibilities and versioned interfaces.

- **Sensory intelligence:** encodes incoming information into usable representations. Initial scope: natural-language input, mathematical notation, source-code input, structured scientific information. Other modalities need separate experimental justification.
- **Thalamic routing:** distributes information to the appropriate cognitive components. Research context-dependent routing and communication efficiency. Measure routing accuracy, unnecessary activation, latency and failure handling.
- **Language cortex:** natural-language comprehension, language generation, semantic representations, question answering, instruction following, multi-turn conversation, scientific communication. English remains the primary natural-language research target.
- **Abstract reasoning cortex:** mathematics, formal logic, symbolic representations, abstraction, numerical reasoning, relationships between concepts.
- **World-model component:** bounded research into physical, spatial, temporal and causal relationships, prediction of simulated phenomena, and consistency with known physical constraints.
- **Computational intelligence:** programming languages, algorithms, data structures, computer architecture, operating systems, compilers, databases, distributed computing. Programming knowledge is evaluated by correctness, not text fluency.
- **Scientific intelligence:**
  - understanding scientific literature;
  - identifying assumptions;
  - distinguishing evidence from speculation;
  - evaluating hypotheses;
  - interpreting experimental results;
  - recognizing methodological limitations;
  - producing evidence-backed research reports for human review.
- **Executive cognition:** integrates information across components. Research coherent context management, conflict resolution, prioritization and consistency. Executive cognition has no administrative authority, no deployment authority, no unrestricted tool execution and no control over evaluation policy.
- **Predictive and corrective component** (inspired by cerebellar functions): prediction accuracy, discrepancy detection, error recognition. Corrections are bounded, auditable and evaluated against reference implementations.
- **Metacognitive component:** the ability to identify uncertainty, missing information, conflicting evidence, unsupported conclusions, known capability limitations, and conditions that require abstention. Generated self-descriptions are not verified self-understanding.

## 7. Human-inspired memory architecture
Memory consists of differentiated computational functions, not a single unstructured database.

- **Sensory memory:** short-lived representations of recently received information.
- **Working memory:** active context and intermediate representations for the current task, in bounded CPU and GPU memory.
- **Episodic memory:** persistent records of approved experiences, interactions, observations and research events, with provenance, timestamps and retention controls.
- **Semantic memory:** facts, concepts, relationships and reviewed evidence. Factual knowledge is kept distinct from uncertain or disputed information.
- **Procedural memory:** acquired skills, algorithms and task-solving procedures, evaluated for transfer to unseen tasks.
- **Associative memory:** retrieval by semantic relationship, not only by exact text match.
- **Long-term memory:** approved knowledge and learned representations, preserved through versioned artifacts and permanent storage.
- **Memory consolidation research:** retention, interference, forgetting and transfer, studied through controlled experiments.

Deployed model weights are never modified automatically from conversations or external information. Every weight update happens in an isolated, human-authorized research job.

## 8. Neural architecture research
Investigate alternative architectures through controlled comparisons:
- Transformer networks;
- recurrent neural networks;
- graph neural networks;
- associative networks;
- sparse neural networks;
- spiking neural networks;
- neuro-symbolic representations.

Do not implement architectures merely to increase the feature count. Each proposed architecture needs:
- a defined research hypothesis;
- a reference baseline;
- a controlled experimental design;
- resource measurements;
- capability measurements;
- independent evaluation;
- a documented decision.

Compare capability at equivalent resource budgets where possible. Reject architectures that add complexity without demonstrated value.

## 9. Conversation-first milestone
Functional natural-language interaction comes before comprehensive scientific qualification. Implement an independently trained conversational model with these capabilities:
- natural-language understanding and generation;
- question answering;
- instruction following;
- multi-turn conversation;
- context retention;
- semantic consistency;
- factual grounding;
- uncertainty recognition;
- technical explanations.

Provide a native interactive CLI, `noetaryn chat`, and a local inference interface with explicit resource limits and access controls.

No hardcoded responses, no external AI inference services, and no pretrained third-party models may simulate conversational intelligence. Conversation must be a genuine interface to learned capabilities.

## 10. Knowledge and data architecture
Preserve the existing permanent storage foundation and use reviewed, rights-cleared data sources.

Required data capabilities:
- streaming ingestion;
- content hashing;
- exact deduplication;
- near-duplicate detection;
- versioned tokenization;
- immutable token shards;
- memory-mapped data access;
- dataset lineage;
- source attribution;
- license verification;
- contamination detection;
- quality filtering;
- bounded storage growth.

Keep these separate: raw source data, normalized documents, training artifacts, knowledge records, conversation records, model checkpoints, and independent evaluation materials.

Ordinary inference must never require loading the complete training corpus. External information is not inherently trustworthy. Network acquisition requires separate authorization and approved source boundaries.

## 11. Scientific competence requirements
Priority disciplines:
- mathematics;
- physics;
- programming;
- computer science;
- scientific reasoning;
- artificial intelligence science;
- formal logic;
- probability and statistics.

Minimum qualification scores on predefined evaluations:
- 90/100 for each primary discipline independently;
- 95/100 for conversational competence;
- 90/100 each for cross-domain reasoning, generalization, knowledge retention and metacognitive accuracy.

These are internal research qualification thresholds, not recognized AGI certification standards. Define evaluation difficulty, task distributions, scoring methods and acceptance criteria before experiments.

High performance in one discipline does not compensate for failure in another. Qualification is never claimed on the basis of synthetic tasks or familiar problem families alone.

## 12. Hardware and numerical computing
Maximize the measured utilization of the hardware allocated to each authorized job, and keep computation native on the GPU.

Investigate:
- BF16 computation with FP32 accumulation;
- tensor-core utilization;
- fused attention;
- kernel fusion;
- efficient memory allocation;
- reduced host-device transfers;
- batched inference and evaluation;
- efficient context processing.

Numerical rules:
- Validate every new numerical path against the existing reference implementation.
- Preserve the reproducibility appropriate to each numerical backend. Bitwise equivalence is not assumed across different hardware or floating-point precisions.
- Report actual numerical tolerances and capability differences.

There is no arbitrary final parameter limit. Model size and resource requirements are justified by experimental evidence.

## 13. Independent evaluation
Preserve the existing independent evaluator and its security boundary. The candidate system never controls examination data, hidden seeds, evaluation metrics, signing keys, acceptance thresholds, evaluation results, or model promotion decisions.

Expand evaluation through independently approved protocols covering:
- natural-language competence;
- mathematical correctness;
- scientific reasoning;
- programming correctness;
- unseen problem families;
- cross-domain transfer;
- retention;
- calibration;
- resource efficiency;
- robustness.

Further rules:
- Keep negative controls and failed experiments.
- Protect blind evaluations from repeated optimization and contamination.
- Keep researcher, candidate, evaluator and release authority separate.

## 14. Security and research governance
Maintain least-privilege execution. The cognitive system must not independently:
- modify its source code;
- replace deployed weights;
- change its evaluation criteria;
- increase its resource allocation;
- access credentials;
- launch unrestricted subprocesses;
- execute downloaded code;
- deploy or publish new capabilities;
- disable oversight;
- create persistent autonomous development processes.

Research suggestions are non-executable artifacts submitted for human review. Training and architectural changes require bounded experiments and explicit authorization. Stop, recovery and rollback mechanisms stay under external control.

## 15. Development sequence
1. **B0, current-state audit:** repository state, active experiments, model artifacts, evaluator installation, architectural compatibility.
2. **B1, conversational foundation:** a genuinely learned English conversational baseline and a native interactive CLI.
3. **B2, cognitive interface foundation:** permanent interfaces for representation, memory, routing and cognitive communication.
4. **B3, memory research:** working, semantic, episodic and associative memory, with retention and retrieval tests.
5. **B4, cognitive architecture experiments:** justified brain-inspired mechanisms, each against the existing baseline.
6. **B5, scientific knowledge research:** approved mathematical, physical, computational and scientific learning experiments.
7. **B6, integrated evaluation:** one integrated candidate across diverse, independently authored tasks.
8. **B7, research-assistant qualification:** scientific explanation, evidence quality, hypothesis assessment and research-report reliability under independent human review.

Progress is determined by evidence, not by completing a predetermined number of modules. Approval boundaries are never crossed automatically.

## 16. Required documentation
Keep permanent documentation for:
- the brain-inspired architecture;
- computational neuron representations;
- neural topology;
- cognitive interfaces;
- memory architecture;
- communication architecture;
- conversational intelligence;
- scientific evaluation;
- hardware measurements;
- research protocols;
- architecture decisions;
- security boundaries;
- known limitations.

Maintain the existing canonical records rather than duplicate documentation systems. PROGRESS.md, EXPERIMENTS.md, DECISIONS.md, ISSUES.md and ROADMAP.md carry the verified results. All repository documentation and source comments are in English.

## 17. Definition of done
A component is complete only when:
- its real implementation exists;
- it integrates with the permanent architecture;
- automated tests pass;
- existing capabilities are preserved;
- relevant benchmarks are recorded;
- experimental claims are supported by evidence;
- security boundaries remain intact;
- recovery behavior is verified where applicable;
- documentation reflects actual behavior.

Planned, mocked or untested functionality is never marked as implemented. No claim that the system has achieved AGI is made without extraordinary supporting evidence and independent review.

## 18. Final directive
- Continue from the existing NOETARYN implementation; do not rebuild completed systems.
- Do not create unnecessary dependencies.
- Do not prioritize parameter count over capability, or architectural complexity over scientific results.
- Develop a permanent, efficient, independently evaluated, brain-inspired cognitive research system.

The objective is measurable intelligence, reliable scientific understanding, effective memory, natural communication, and generalization across unfamiliar problems. The long-term research direction remains artificial general intelligence.
