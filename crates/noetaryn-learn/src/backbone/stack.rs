// SPDX-License-Identifier: Apache-2.0
//! One application of a stack (prelude, core or coda) to a sequence. The
//! stack's sources are its input and every sublayer output. Each sublayer
//! reads a depth mixture of the sources (Attention Residuals), normalizes it
//! with RMSNorm and applies its mixer or feed-forward network. The stack's
//! output is a final depth mixture. At inference, halted tokens repeat
//! earlier sublayer inputs ([`Freeze`]).

use crate::model::Slot;

use super::layout::{BackboneLayout, BlockPlan, Stage};
use super::ops::{normalize, normalize_backward, Normed};
use super::sublayer::*;
use super::Mixer;

/// Parameters (f64) and slots shared by every stack application of a pass.
pub(super) struct Ctx<'a> {
    pub layout: &'a BackboneLayout,
    pub p: &'a [f64],
    pub slots: &'a [Slot],
}

enum Kind {
    Attention(Box<AttentionCache>),
    Delta(Box<DeltaCache>),
    Ffn(FfnCache),
}

struct Sublayer {
    res: usize,
    norm: usize,
    alpha: Vec<f64>,
    h: Vec<f64>,
    hn: Normed,
    kind: Kind,
}

pub(super) struct StackTape {
    stage: Stage,
    sources: Vec<Source>,
    subs: Vec<(usize, Sublayer)>,
    out_alpha: Vec<f64>,
}

/// Halted tokens of an inference pass: the normalized input of every
/// sublayer of a halted row is taken from `inputs` (one `rows × d` buffer per
/// sublayer, in order) instead of being computed.
pub(super) struct Freeze<'a> {
    pub halted: &'a [bool],
    pub inputs: &'a [Vec<f64>],
}

impl StackTape {
    /// The normalized input of every sublayer, in order.
    pub(super) fn inputs(&self) -> impl Iterator<Item = &[f64]> {
        self.subs.iter().map(|(_, s)| s.hn.y.as_slice())
    }

    /// The mean square of every Gated DeltaNet-2 readout of this
    /// application, head by head and row by row.
    pub(super) fn readout_squares(&self, value_dim: usize) -> impl Iterator<Item = f64> + '_ {
        self.subs.iter().filter_map(move |(_, s)| match &s.kind {
            Kind::Delta(c) => Some(c.readout_squares(value_dim)),
            _ => None,
        })
        .flatten()
    }
}

/// Runs `stage` on `u` (`rows × d`); returns its output and its tape.
pub(super) fn stack(ctx: &Ctx<'_>, stage: Stage, u: Vec<f64>, freeze: Option<&Freeze<'_>>) -> (Vec<f64>, StackTape) {
    let (layout, p) = (ctx.layout, ctx.p);
    let c = &layout.config;
    let d = c.d_model;
    let mut sources = vec![Source::new(u, d)];
    let mut subs = Vec::new();
    for (b, plan) in layout.stage(stage).iter().enumerate() {
        for ffn_part in [false, true] {
            let (res, norm) = if ffn_part { (plan.ffn_res, plan.ffn_norm) } else { (plan.mix_res, plan.mix_norm) };
            let (h, alpha) = depth_mix(&p[res..][..d], &sources, d);
            let mut hn = normalize(&h, Some(&p[norm..][..d]), d, true);
            if let Some(f) = freeze {
                let held = &f.inputs[subs.len()];
                for t in (0..f.halted.len()).filter(|&t| f.halted[t]) {
                    hn.y[t * d..][..d].copy_from_slice(&held[t * d..][..d]);
                }
            }
            let (v, kind) = match (ffn_part, plan.mixer) {
                (true, _) => {
                    let (v, cache) = ffn(p, plan.ffn, &hn.y, d, c.d_ff);
                    (v, Kind::Ffn(cache))
                }
                (false, Mixer::Attention) => {
                    let (v, cache) = attention(p, &plan.mixer_tensors, &hn.y, ctx.slots, c.attention, plan.rope, d);
                    (v, Kind::Attention(Box::new(cache)))
                }
                (false, Mixer::Delta) => {
                    let (v, cache) = delta(p, &plan.mixer_tensors, &hn.y, ctx.slots, c.delta, d);
                    (v, Kind::Delta(Box::new(cache)))
                }
            };
            sources.push(Source::new(v, d));
            subs.push((b, Sublayer { res, norm, alpha, h, hn, kind }));
        }
    }
    let (out, out_alpha) = depth_mix(&p[layout.stage_out[stage as usize]..][..d], &sources, d);
    (out, StackTape { stage, sources, subs, out_alpha })
}

/// Adjoint of [`stack`] for the output gradient `dout`: adds parameter
/// gradients into `g` and returns the gradient of the stack's input.
pub(super) fn stack_backward(ctx: &Ctx<'_>, tape: &StackTape, dout: &[f64], g: &mut [f64]) -> Vec<f64> {
    let (layout, p) = (ctx.layout, ctx.p);
    let c = &layout.config;
    let d = c.d_model;
    let plans: &[BlockPlan] = layout.stage(tape.stage);
    let mut grads: Vec<SourceGrad> = tape.sources.iter().map(|s| SourceGrad::new(s.v.len())).collect();
    let out = layout.stage_out[tape.stage as usize];
    depth_mix_backward(dout, &p[out..][..d], &tape.sources, &tape.out_alpha, d, &mut g[out..][..d], &mut grads);
    for (l, (b, sub)) in tape.subs.iter().enumerate().rev() {
        grads[l + 1].settle(&tape.sources[l + 1], d);
        let dv = std::mem::take(&mut grads[l + 1].dv);
        let plan = &plans[*b];
        let dx = match &sub.kind {
            Kind::Ffn(cache) => ffn_backward(&dv, p, plan.ffn, &sub.hn.y, cache, (d, c.d_ff), g),
            Kind::Attention(cache) => attention_backward(&dv, p, &plan.mixer_tensors, &sub.hn.y, ctx.slots, c.attention, plan.rope, d, cache, g),
            Kind::Delta(cache) => delta_backward(&dv, p, &plan.mixer_tensors, &sub.hn.y, c.delta, d, cache, g),
        };
        let mut dh = vec![0.0; dx.len()];
        normalize_backward(&dx, &sub.h, &sub.hn, Some(&p[sub.norm..][..d]), d, true, &mut dh, Some(&mut g[sub.norm..][..d]));
        depth_mix_backward(&dh, &p[sub.res..][..d], &tape.sources[..=l], &sub.alpha, d, &mut g[sub.res..][..d], &mut grads[..=l]);
    }
    grads[0].settle(&tape.sources[0], d);
    std::mem::take(&mut grads[0].dv)
}
