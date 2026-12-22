# Architecture and technology audit (ADR-035)

This is the owner's audit of 2026-12-22. It was checked against the code at revision d0c60b2, in particular `crates/noetaryn-learn/src/model/layout.rs` and `crates/noetaryn-data/src/quality.rs`. For each part of NOETARYN it records what is used now and the target the part moves to.

The targets are the agreed frontier references. They are not combinations already shown to be better. Every replacement passes the Innovation Gate and the Validation Gate (AGENTS.md section 0) before it enters, and an original mechanism that beats a reference takes its place. Together, the neural targets form the Default Frontier Reference Architecture.

## Neural technology
The backbone design, its sources and the alternatives that were weighed are in [BACKBONE](BACKBONE.md).

| Component | Now | Target |
|---|---|---|
| Neural backbone | Conventional Transformer | Hybrid Gated DeltaNet-2 |
| Position encoding | Learned positional embedding | Hybrid RoPE/NoPE |
| Normalization | LayerNorm | RMSNorm + QK-Norm / DyT |
| Attention | Multi-head attention | Gated GQA / MLA |
| Feed-forward | GELU | Adaptive SwiGLU |
| Residual | Standard residual | Attention Residuals / mHC |
| Network depth | Fixed depth | Adaptive latent recurrence |
| Internal state | Transformer activations | Adaptive recurrent neural state |
| Reasoning | Autoregressive token generation | Hierarchical recursive reasoning |
| Computation allocation | Fixed computation | Learned adaptive halting |
| Optimizer | AdamW | Muon/AdamW hybrid |
| Training objective | Next-token prediction | Multi-objective developmental learning |
| Implementation | Native Rust/CUDA | Technology agnostic: Python, Rust, Triton, CUDA |

## Brain systems
The Brain concept is kept. Systems that exist are improved. The missing Brain functions of Phase 1 are completed before the next full training (ROADMAP.md, stage 7); those of Phase 2 follow it (stage 12, ADR-040). Their design is [BRAIN](BRAIN.md).

| System | Now | Target |
|---|---|---|
| Cognitive communication | Typed messages | Learned cognitive representation |
| Cognitive routing | Explicit routing | Adaptive cognitive routing |
| Working memory | Bounded context | Adaptive neural working state |
| Episodic memory | Lexical retrieval | Learned episodic retrieval |
| Semantic memory | Reviewed knowledge graph | Neural-symbolic semantic memory |
| Associative memory | Bounded graph traversal | Learned dynamic associations |
| Procedural memory | Reviewed procedures | Adaptive skill representation |
| Neural memory | Not available | Titans + MIRAS / CMM |
| Continual learning | Not available | Nested Learning / HOPE |
| Neural plasticity | Not available | Plastic CTM |
| Memory hierarchy | B3 memory systems | Continuum Memory System |
| World model | Incomplete | Hierarchical causal JEPA |
| Metacognition | Planned | Empirical confidence calibration |
| Knowledge verification | Planned (B4) | Neuro-symbolic verification |
| Test-time adaptation | Not available | TTT-E2E |
| Knowledge consolidation | Planned (B4) | Multi-timescale verified consolidation |

## Knowledge admission
Policy `en-v1` admitted a document by its word count, its share of letters and of ASCII letters, English marker words, control characters and boilerplate. One Unified Knowledge Admission Engine replaces it fundamentally. The engine serves Wikipedia, ebooks, scientific papers, memory admission and learning from the internet, and it runs before any training (ROADMAP.md, stage 6). Corpus ingestion and memory admission have run through the engine since 2026-12-22, when `en-v1` was removed ([ADMISSION](ADMISSION.md)).

| Now | Target |
|---|---|
| Text quality filtering | Knowledge quality qualification |
| Word count | Semantic information density |
| English word markers | Advanced language quality evaluation |
| Content deduplication | Semantic knowledge deduplication |
| Basic content admission | Claim-level evidence verification |
| Document acceptance | Multi-level knowledge qualification |
| Fixed filtering rules | Versioned admission policies |
| Catalog provenance | Complete knowledge and training lineage |
| Dataset filtering | Unified Knowledge Admission Engine |

## Crates
| Crate | Decision |
|---|---|
| `noetaryn-store` | Keep |
| `noetaryn-catalog` | Keep and extend |
| `noetaryn-eval` | Keep and improve |
| `noetaryn-cognition` | Modernize significantly |
| `noetaryn-data` | Replace the filtering and admission mechanisms |
| `noetaryn-tokenizer` | Re-evaluate |
| `noetaryn-learn` | Fundamental redesign |
| `noetaryn-text` | Keep the relevant parts |
| `noetaryn-cli` | Adjust |
| `noetaryn` | Restructure the Brain integration |

PostgreSQL, the content-addressed store, provenance, signed evaluation and the audit mechanisms are not rebuilt while they meet the new requirements. The largest changes are expected in `noetaryn-learn`, `noetaryn-data` and `noetaryn-cognition`.
