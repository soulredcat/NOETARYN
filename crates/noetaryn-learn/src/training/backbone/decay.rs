// SPDX-License-Identifier: Apache-2.0
//! A decay branched from a stable checkpoint onto data of its own: another
//! selection of the parent's token manifest, another mixture, or both, and
//! the mixture state the decay starts from. The steps before the branch
//! point stay the parent's: the decay starts from its checkpoint, and only
//! the windows drawn after it follow the decay's data.

use noetaryn_store::formats::tree::Selection;
use serde::Serialize;

use super::{branch, BackboneTrainConfig};
use crate::training::mixture::{Branch, MixtureConfig, MixtureState};

/// What a branched decay trains on where it does not keep its parent's
/// data: its own selection of the parent's token manifest, its own
/// mixture, or both.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecayData {
    pub selection: Option<Selection>,
    pub mixture: Option<MixtureConfig>,
}

/// How a branched decay's mixture starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DecayStart {
    /// It keeps the parent's data, cut and rule: the parent's mixture
    /// state goes on.
    Continued,
    /// It keeps the parent's data and cut under a rule of its own: a new
    /// state carries the parent's exposure ledger, so the epoch caps count
    /// the parent's passes.
    Carried,
    /// It selects or cuts other data: a new state, whose epoch caps count
    /// the decay's windows only. The parent's ledger stays in the parent's
    /// checkpoint, which the decay's run record names.
    New,
    /// Neither mixes: one stream.
    Stream,
}

/// The configuration of a decay of `decay_steps` steps branched from the
/// checkpoint at `step` of `parent` ([`branch`]) onto `data`, and how its
/// mixture starts.
pub fn branch_onto(parent: &BackboneTrainConfig, step: u64, decay_steps: u64, data: &DecayData) -> Result<(BackboneTrainConfig, DecayStart), String> {
    let mut cfg = branch(parent, step, decay_steps)?;
    if data.selection.is_some() || data.mixture.is_some() {
        let Some(corpus) = cfg.corpus.as_mut() else {
            return Err("a decay on data of its own selects or mixes branches of a token manifest, and the parent trained on a synthetic dataset".into());
        };
        if let Some(selection) = &data.selection {
            corpus.selection = selection.clone();
        }
        if let Some(mixture) = &data.mixture {
            cfg.mixture = Some(mixture.clone());
        }
        cfg.validate()?;
    }
    let same_data = cfg.corpus == parent.corpus;
    let start = match (&parent.mixture, &cfg.mixture) {
        (_, None) => DecayStart::Stream,
        (Some(p), Some(d)) if same_data && p == d => DecayStart::Continued,
        (Some(p), Some(d)) if same_data && p.by == d.by => DecayStart::Carried,
        _ => DecayStart::New,
    };
    Ok((cfg, start))
}

/// The mixture state of the decay `cfg`, branched at `step`, that starts
/// as `start` over its `branches` from the parent's state `parent`.
pub fn decay_state(cfg: &BackboneTrainConfig, start: DecayStart, step: u64, branches: &[Branch], parent: Option<MixtureState>) -> Result<Option<MixtureState>, String> {
    let windows = cfg.steps.saturating_sub(step) * cfg.batch_sequences as u64;
    match (start, &cfg.mixture, parent) {
        (DecayStart::Stream, ..) => Ok(None),
        (DecayStart::Continued, _, Some(p)) => Ok(Some(p)),
        (DecayStart::Carried, Some(m), Some(p)) => MixtureState::branched(m, branches, windows, cfg.backbone.ctx, &p).map(Some),
        (DecayStart::New, Some(m), _) => MixtureState::new(m, branches, windows, cfg.backbone.ctx).map(Some),
        _ => Err("the parent's checkpoint keeps no mixture state".into()),
    }
}
