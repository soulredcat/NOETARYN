// SPDX-License-Identifier: Apache-2.0
//! The backbone's flat parameter layout ([`BackboneLayout`]) and its random
//! initialization. Weight matrices are stored `[in][out]`. Every tensor
//! starts at a multiple of [`ALIGN`] elements, so its device address meets
//! the 16-byte alignment of cuBLASLt operands in FP32 and in BF16; the
//! padding between tensors stays zero.

use crate::model::TensorSpec;
use crate::support::rng::Rng;

use super::{BackboneConfig, Mixer};

/// Which stack a block belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Prelude,
    Core,
    Coda,
}

/// Offsets of one block's tensors. `mixer` holds the mixer's tensors in the
/// order its kind defines (attention.rs, delta.rs).
#[derive(Debug, Clone)]
pub struct BlockPlan {
    pub mixer: Mixer,
    /// Attention mixers only: RoPE within the window (true) or NoPE over the
    /// whole causal context (false).
    pub rope: bool,
    pub mix_res: usize,
    pub mix_norm: usize,
    pub mixer_tensors: Vec<usize>,
    pub ffn_res: usize,
    pub ffn_norm: usize,
    /// `w_gate`, `w_up`, `w_down`, `beta`.
    pub ffn: [usize; 4],
}

#[derive(Debug, Clone)]
pub struct BackboneLayout {
    pub config: BackboneConfig,
    pub tensors: Vec<TensorSpec>,
    pub total: usize,
    pub tok: usize,
    pub stages: [Vec<BlockPlan>; 3],
    /// Output pseudo-query of each stack.
    pub stage_out: [usize; 3],
    pub head_norm: usize,
    pub halt_w: usize,
    pub halt_b: usize,
}

/// Alignment of tensor offsets, in elements.
pub const ALIGN: usize = 8;

const STAGES: [(Stage, &str); 3] = [(Stage::Prelude, "prelude"), (Stage::Core, "core"), (Stage::Coda, "coda")];

impl BackboneLayout {
    pub fn new(config: BackboneConfig) -> Self {
        let c = &config;
        let d = c.d_model;
        let (a, g) = (c.attention, c.delta);
        let attention_count = c.mixers().filter(|m| *m == Mixer::Attention).count();
        let mut tensors: Vec<TensorSpec> = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, decay: bool| -> usize {
            let offset = tensors.last().map_or(0, |t| (t.offset + t.len()).next_multiple_of(ALIGN));
            tensors.push(TensorSpec { name, shape, offset, decay });
            offset
        };
        let tok = add("tok_emb".into(), vec![c.vocab, d], true);
        let mut attention_index = 0;
        let mut stage_out = [0; 3];
        let stages = STAGES.map(|(stage, label)| {
            let pattern = match stage {
                Stage::Prelude => &c.prelude,
                Stage::Core => &c.core,
                Stage::Coda => &c.coda,
            };
            let plans = pattern
                .0
                .iter()
                .enumerate()
                .map(|(i, &mixer)| {
                    let p = format!("{label}.{i}");
                    let mix_res = add(format!("{p}.mix.res.w"), vec![d], false);
                    let mix_norm = add(format!("{p}.mix.norm.g"), vec![d], false);
                    let mut rope = false;
                    let mixer_tensors = match mixer {
                        Mixer::Attention => {
                            rope = attention_count > 1 && attention_index % 2 == 0;
                            attention_index += 1;
                            let (q, kv) = (a.heads * a.head_dim, a.kv_heads * a.head_dim);
                            vec![
                                add(format!("{p}.attn.w_q"), vec![d, q], true),
                                add(format!("{p}.attn.w_k"), vec![d, kv], true),
                                add(format!("{p}.attn.w_v"), vec![d, kv], true),
                                add(format!("{p}.attn.w_gate"), vec![d, q], true),
                                add(format!("{p}.attn.w_o"), vec![q, d], true),
                                add(format!("{p}.attn.q_norm.g"), vec![a.head_dim], false),
                                add(format!("{p}.attn.k_norm.g"), vec![a.head_dim], false),
                            ]
                        }
                        Mixer::Delta => {
                            let (k, v) = (g.heads * g.key_dim, g.heads * g.value_dim);
                            vec![
                                add(format!("{p}.delta.w_q"), vec![d, k], true),
                                add(format!("{p}.delta.w_k"), vec![d, k], true),
                                add(format!("{p}.delta.w_v"), vec![d, v], true),
                                add(format!("{p}.delta.w_erase"), vec![d, k], true),
                                add(format!("{p}.delta.w_write"), vec![d, v], true),
                                add(format!("{p}.delta.w_decay"), vec![d, k], true),
                                add(format!("{p}.delta.w_gate"), vec![d, v], true),
                                add(format!("{p}.delta.w_o"), vec![v, d], true),
                                add(format!("{p}.delta.conv_q"), vec![k, g.conv], false),
                                add(format!("{p}.delta.conv_k"), vec![k, g.conv], false),
                                add(format!("{p}.delta.conv_v"), vec![v, g.conv], false),
                                add(format!("{p}.delta.a_log"), vec![g.heads], false),
                                add(format!("{p}.delta.decay_bias"), vec![k], false),
                                add(format!("{p}.delta.out_norm.g"), vec![g.value_dim], false),
                            ]
                        }
                    };
                    let ffn_res = add(format!("{p}.ffn.res.w"), vec![d], false);
                    let ffn_norm = add(format!("{p}.ffn.norm.g"), vec![d], false);
                    let ffn = [
                        add(format!("{p}.ffn.w_gate"), vec![d, c.d_ff], true),
                        add(format!("{p}.ffn.w_up"), vec![d, c.d_ff], true),
                        add(format!("{p}.ffn.w_down"), vec![c.d_ff, d], true),
                        add(format!("{p}.ffn.beta"), vec![c.d_ff], false),
                    ];
                    BlockPlan { mixer, rope, mix_res, mix_norm, mixer_tensors, ffn_res, ffn_norm, ffn }
                })
                .collect::<Vec<_>>();
            stage_out[stage as usize] = add(format!("{label}.out.w"), vec![d], false);
            plans
        });
        let head_norm = add("head.norm.g".into(), vec![d], false);
        let halt_w = add("halt.w".into(), vec![d], false);
        let halt_b = add("halt.b".into(), vec![1], false);
        let total = tensors.last().map_or(0, |t| t.offset + t.len());
        Self { config, tensors, total, tok, stages, stage_out, head_norm, halt_w, halt_b }
    }

    /// Adds N(0, std²) noise from `rng` to every parameter, in layout order,
    /// leaving the padding zero.
    pub fn perturb(&self, params: &mut [f32], rng: &mut Rng, std: f64) {
        for t in &self.tensors {
            for v in &mut params[t.offset..t.offset + t.len()] {
                *v += (rng.normal() * std) as f32;
            }
        }
    }

    /// Number of parameters (the padding excluded).
    pub fn parameters(&self) -> usize {
        self.tensors.iter().map(TensorSpec::len).sum()
    }

    pub fn stage(&self, stage: Stage) -> &[BlockPlan] {
        &self.stages[stage as usize]
    }

    /// Approximate training FLOPs per token, on the convention of the
    /// Transformer's `ModelConfig::train_flops_per_token`: six per parameter
    /// applied (a forward multiply-add, a backward costing twice), plus
    /// causal attention's scores and weighted values and the Gated
    /// DeltaNet-2 state's decay, erase, write and read, three times their
    /// forward cost. A causal query reads (ctx + 1) / 2 keys on average, or
    /// fewer within a RoPE window. The prelude applies once; every outer
    /// step applies the core `inner + 1` times, then the coda, the tied head
    /// and the exit gate. Attention Residuals' depth mixing is left out.
    pub fn train_flops_per_token(&self) -> f64 {
        let c = &self.config;
        let (a, g, r) = (c.attention, c.delta, c.recursion);
        let params = |label: &str| {
            let prefix = format!("{label}.");
            self.tensors.iter().filter(|t| t.name.starts_with(&prefix)).map(TensorSpec::len).sum::<usize>() as f64
        };
        let keys = |rope: bool| {
            let window = if rope { a.window } else { c.ctx };
            (1..=c.ctx).map(|t| t.min(window)).sum::<usize>() as f64 / c.ctx as f64
        };
        let mixing = |stage: Stage| -> f64 {
            let cost = |b: &BlockPlan| match b.mixer {
                Mixer::Attention => 12.0 * keys(b.rope) * (a.heads * a.head_dim) as f64,
                Mixer::Delta => 24.0 * (g.heads * g.key_dim * g.value_dim) as f64,
            };
            self.stage(stage).iter().map(cost).sum()
        };
        let [prelude, core, coda] = STAGES.map(|(stage, label)| 6.0 * params(label) + mixing(stage));
        let head = 6.0 * ((c.vocab + 2) * c.d_model + 1) as f64;
        prelude + r.outer as f64 * ((r.inner + 1) as f64 * core + coda + head)
    }

    /// Random initialization (docs/architecture/BACKBONE.md). Attention
    /// Residuals average their sources instead of summing them, and their
    /// keys are RMS-normalized: a source of small magnitude would amplify
    /// key gradients by its inverse RMS. Every source therefore starts at
    /// unit scale, and no projection is scaled down:
    /// - weight matrices N(0, 1/fan_in);
    /// - the tied embedding N(0, 1/d), which gives unit-variance initial
    ///   logits (its input lookup is RMS-normalized);
    /// - convolution taps N(0, 1/taps);
    /// - gains and SwiGLU β 1;
    /// - pseudo-queries and the halting gate 0;
    /// - decay rates exp(a) spread over [1, 16] across heads;
    /// - decay steps softplus(bias) log-uniform in [1e-3, 1e-1].
    pub fn init(&self, seed: u64) -> Vec<f32> {
        let mut p = vec![0f32; self.total];
        let mut rng = Rng::stream(seed, "backbone-init");
        let heads = self.config.delta.heads;
        for t in &self.tensors {
            let slice = &mut p[t.offset..t.offset + t.len()];
            let leaf = t.name.rsplit('.').next().unwrap_or_default();
            match leaf {
                "g" | "beta" => slice.fill(1.0),
                "a_log" => {
                    for (h, v) in slice.iter_mut().enumerate() {
                        let rate = 1.0 + 15.0 * h as f64 / (heads.max(2) - 1) as f64;
                        *v = rate.ln() as f32;
                    }
                }
                "decay_bias" => {
                    for v in slice.iter_mut() {
                        let dt = (1e-3f64.ln() + rng.f64() * (1e-1f64.ln() - 1e-3f64.ln())).exp();
                        *v = (dt + (-(-dt).exp_m1()).ln()) as f32;
                    }
                }
                _ if t.shape.len() == 2 => {
                    let fan_in = match leaf {
                        "conv_q" | "conv_k" | "conv_v" => t.shape[1],
                        "tok_emb" => t.shape[1],
                        _ => t.shape[0],
                    };
                    let std = 1.0 / (fan_in as f64).sqrt();
                    for v in slice.iter_mut() {
                        *v = (rng.normal() * std) as f32;
                    }
                }
                _ => {}
            }
        }
        p
    }
}
