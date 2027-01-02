// SPDX-License-Identifier: Apache-2.0
//! Backbone training over the branches of a mixture
//! ([`crate::training::mixture`]). Every window comes from the branch the
//! mixture allots it to, at a start drawn uniformly over that branch's
//! stream read as a cycle, so every token of a branch is equally likely to
//! start a window and a branch shorter than a window still fills one. Each
//! evaluation scores every branch's validation documents once: their sum is
//! the run's validation metric, and the branches' losses set the shares of
//! the windows to come.

use std::io;
use std::path::Path;

use crate::backbone::BackboneLayout;
use crate::evaluation::scoring::LanguageMetrics;
use crate::training::mixture::{Branch, MixtureState};
use crate::training::{Event, TrainState};

use super::run::{train_loop, Source};
use super::{backbone_language, BackboneBackend, BackboneSummary, BackboneTrainConfig};

struct Mixed<'a> {
    branches: &'a [Branch],
    state: &'a mut MixtureState,
}

impl Source for Mixed<'_> {
    fn fill(&mut self, state: &mut TrainState, windows: &mut [Vec<u32>], span: usize) {
        for w in windows {
            let train = &self.branches[self.state.next(span - 1)].train;
            train.window_cyclic(state.sampler.index(train.len()), span, w);
        }
    }

    fn validate(&mut self, backend: &mut dyn BackboneBackend, cfg: &BackboneTrainConfig, step: u64, windows: u64, on_event: &mut dyn FnMut(&Event) -> io::Result<()>) -> io::Result<LanguageMetrics> {
        let mut valid = Vec::with_capacity(self.branches.len());
        for b in self.branches {
            valid.push((!b.valid.docs.is_empty()).then(|| backbone_language(backend, cfg.backbone.ctx, cfg.micro_batch, &b.valid)).transpose()?);
        }
        let measured: Vec<Option<f64>> = valid.iter().map(|v| v.as_ref().map(|m| m.bits_per_byte)).collect();
        let round = self.state.round().to_vec();
        let mixture = cfg.mixture.as_ref().expect("a mixed run has a mixture");
        self.state.update(mixture, &measured, windows, cfg.backbone.ctx).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        on_event(&Event::Mixture(self.state.record(step, &valid, &round)))?;
        let scored = valid.iter().flatten();
        let bytes: u64 = scored.clone().map(|m| m.bytes).sum();
        let bits: f64 = scored.clone().map(|m| m.bits_per_byte * m.bytes as f64).sum();
        Ok(LanguageMetrics { documents: scored.map(|m| m.documents).sum(), bytes, bits_per_byte: bits / bytes.max(1) as f64 })
    }

    fn mixture(&self) -> Option<&MixtureState> {
        Some(self.state)
    }
}

/// Runs updates until `min(stop_at, cfg.steps)` over `branches`, whose
/// shares `mixture` holds and updates at every evaluation of the run's
/// registered `cfg.mixture`. Checkpoints keep the mixture with the state.
#[allow(clippy::too_many_arguments)]
pub fn train_backbone_mixed(
    cfg: &BackboneTrainConfig,
    layout: &BackboneLayout,
    branches: &[Branch],
    mixture: &mut MixtureState,
    state: &mut TrainState,
    backend: &mut dyn BackboneBackend,
    stop_at: u64,
    checkpoint: Option<&Path>,
    mut on_event: impl FnMut(&Event) -> io::Result<()>,
) -> io::Result<BackboneSummary> {
    let names: Vec<&String> = branches.iter().map(|b| &b.name).collect();
    let tokens: Vec<u64> = branches.iter().map(|b| b.train.len() as u64).collect();
    if cfg.mixture.is_none() || mixture.names.iter().collect::<Vec<_>>() != names || mixture.tokens != tokens {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "the mixture state belongs to another run or other branches"));
    }
    train_loop(cfg, layout, &mut Mixed { branches, state: mixture }, state, backend, stop_at, checkpoint, &mut on_event)
}
