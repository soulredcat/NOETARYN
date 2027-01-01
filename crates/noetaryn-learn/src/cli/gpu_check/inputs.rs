// SPDX-License-Identifier: Apache-2.0
//! Deterministic generated diagnostic batches and configurations.

use noetaryn_learn::model::{ModelConfig, Slot};
use noetaryn_learn::support::rng::Rng;
use noetaryn_store::formats::tree::Selection;
use noetaryn_learn::training::{CorpusInput, DialoguePacking, StepBatch, TrainConfig, IGNORE_TARGET};
use noetaryn_store::Digest;

#[derive(Debug, Clone, Copy)]
pub(crate) struct CheckMode {
    pub(crate) masked: bool,
    pub(crate) packed: bool,
    pub(crate) validation_sequences: Option<usize>,
}

pub(super) fn config(model: ModelConfig, seed: u64, batch: usize, steps: u64, mode: CheckMode) -> TrainConfig {
    TrainConfig {
        model,
        seed,
        steps,
        batch_sequences: batch,
        lr: 1e-3,
        min_lr: 1e-4,
        warmup_steps: steps.div_ceil(4),
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        log_every: 1,
        eval_every: 0,
        checkpoint_every: 0,
        tokenizer: mode.packed.then(|| Digest::of(b"generated diagnostic tokenizer")),
        micro_batch: None,
        validation_sequences: mode.validation_sequences,
        corpus: mode.packed.then(|| CorpusInput { token_manifest: Digest::of(b"generated diagnostic corpus"), selection: Selection::default(), valid_per_million: 1000 }),
        dialogue_base: mode.packed.then(|| Digest::of(b"generated diagnostic base")),
        dialogue_packing: mode.packed.then_some(DialoguePacking::BestFitV1),
        replay_per_million: None,
    }
}

/// Tokens below the last vocabulary entry from a seeded generator: the
/// comparison needs identical inputs on both sides, not natural text.
pub(super) fn tokens(rng: &mut Rng, n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|_| rng.below(vocab as u64 - 1) as u32).collect()
}

/// Generated next-token masks with a different context-only prefix in each
/// window and step. Every window has at least one supervised target.
pub(super) struct Targets {
    mask: Option<Vec<u32>>,
    slots: Option<Vec<Slot>>,
    pub(super) scored: usize,
}

impl Targets {
    pub(super) fn batch<'a>(&'a self, windows: &'a [u32]) -> StepBatch<'a> {
        StepBatch { windows, targets: self.mask.as_deref(), slots: self.slots.as_deref() }
    }
}

pub(super) fn targets(windows: &[u32], ctx: usize, phase: usize, mode: CheckMode) -> Targets {
    let count = windows.len() / (ctx + 1) * ctx;
    if mode.packed {
        let mut slots = Vec::with_capacity(count);
        let mut mask = Vec::with_capacity(count);
        let mut scored = 0;
        for (row, w) in windows.chunks(ctx + 1).enumerate() {
            let width = ctx.div_ceil(4) + (phase + row) % (ctx / 8).max(1);
            for start in (0..ctx).step_by(width) {
                let end = (start + width).min(ctx);
                for i in start..end {
                    slots.push(Slot { pos: (i - start) as u32, hole: [0, start as u32] });
                    let supervise = i - start >= (end - start) / 2 && (i + 1 < end || end == ctx);
                    mask.push(if supervise { w[i + 1] } else { IGNORE_TARGET });
                    scored += usize::from(supervise);
                }
            }
        }
        return Targets { mask: Some(mask), slots: Some(slots), scored };
    }
    if !mode.masked {
        return Targets { mask: None, slots: None, scored: count };
    }
    let mut masked = Vec::with_capacity(count);
    let mut scored = 0;
    for (i, w) in windows.chunks(ctx + 1).enumerate() {
        let prefix = (phase + i) % ctx;
        masked.extend(std::iter::repeat_n(IGNORE_TARGET, prefix));
        masked.extend_from_slice(&w[prefix + 1..]);
        scored += ctx - prefix;
    }
    Targets { mask: Some(masked), slots: None, scored }
}
