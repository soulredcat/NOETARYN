// SPDX-License-Identifier: Apache-2.0
//! The mixture's state, its allotment of windows, its update at
//! evaluations, and the records it writes.

use serde::{Deserialize, Serialize};

use super::{rule, weighted, Branch, Exposure, MixtureConfig, MixtureRule};
use crate::evaluation::scoring::LanguageMetrics;

/// The mixture's state: shares, the deficit of every branch, learning
/// progress, validation losses and the exposure ledger. Floats are kept as
/// their bits, so a checkpoint restores them exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixtureState {
    pub names: Vec<String>,
    /// Training tokens of every branch.
    pub tokens: Vec<u64>,
    #[serde(with = "bits")]
    pub weights: Vec<f64>,
    #[serde(with = "bits")]
    credit: Vec<f64>,
    #[serde(with = "bits")]
    pub(super) progress: Vec<f64>,
    /// Validation bits per byte at the last evaluation, and the lowest.
    #[serde(with = "bits::option")]
    pub(super) last: Vec<Option<f64>>,
    #[serde(with = "bits::option")]
    best: Vec<Option<f64>>,
    pub exposure: Vec<Exposure>,
    /// Windows of every branch since the last evaluation.
    pub(super) round: Vec<u64>,
}

/// One branch at an evaluation: its validation loss, the lowest it had,
/// what it was trained on, its share of the last round and its next share.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BranchRecord {
    pub name: String,
    pub valid: Option<LanguageMetrics>,
    pub best_bits_per_byte: Option<f64>,
    pub exposure: Exposure,
    pub epochs: f64,
    pub round_share: f64,
    pub weight: f64,
}

/// The mixture at an evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixtureRecord {
    pub step: u64,
    pub branches: Vec<BranchRecord>,
}

impl MixtureState {
    /// The start of a run of `windows` windows of `ctx` predictions over
    /// `branches`. Refused when every branch together cannot fill the run
    /// within `max_epochs` passes.
    pub fn new(cfg: &MixtureConfig, branches: &[Branch], windows: u64, ctx: usize) -> Result<Self, String> {
        Self::starting(cfg, branches, windows, ctx, None)
    }

    /// The start of a decay of `windows` windows, branched from a run whose
    /// mixture was `parent` over the same branches, under its own rule: it
    /// carries the parent's exposure ledger, so its epoch caps count the
    /// passes the parent made. Refused when `parent` mixed other branches.
    pub fn branched(cfg: &MixtureConfig, branches: &[Branch], windows: u64, ctx: usize, parent: &MixtureState) -> Result<Self, String> {
        Self::starting(cfg, branches, windows, ctx, Some(parent))
    }

    fn starting(cfg: &MixtureConfig, branches: &[Branch], windows: u64, ctx: usize, parent: Option<&MixtureState>) -> Result<Self, String> {
        cfg.validate()?;
        let tokens: Vec<u64> = branches.iter().map(|b| b.train.len() as u64).collect();
        let m = branches.len();
        let mut state = Self {
            names: branches.iter().map(|b| b.name.clone()).collect(),
            weights: vec![0.0; m],
            credit: vec![0.0; m],
            progress: vec![0.0; m],
            last: vec![None; m],
            best: vec![None; m],
            exposure: vec![Exposure::default(); m],
            round: vec![0; m],
            tokens,
        };
        if let Some(p) = parent {
            if p.names != state.names || p.tokens != state.tokens {
                return Err("the parent's mixture has other branches: a decay carries its ledger only over the same ones".into());
            }
            state.exposure.clone_from(&p.exposure);
        }
        let caps = state.caps(cfg, windows, ctx);
        if caps.iter().sum::<f64>() < 1.0 {
            return Err(format!("the run's {windows} windows exceed {} passes over the selected branches", cfg.max_epochs));
        }
        state.weights = state.capped(cfg, None, &caps)?;
        Ok(state)
    }

    /// The shares of the windows to come within `caps`: `want` capped, the
    /// base of the rule capped without it, or the weighted rule's node by
    /// node.
    fn capped(&self, cfg: &MixtureConfig, want: Option<Vec<f64>>, caps: &[f64]) -> Result<Vec<f64>, String> {
        match (&cfg.rule, want) {
            (MixtureRule::Weighted { shares }, _) => weighted::shares(&self.names, &self.tokens, shares, caps),
            (_, Some(want)) => Ok(rule::capped(&want, caps)),
            (other, None) => Ok(rule::capped(&self.base(other), caps)),
        }
    }

    /// The branch of the next window of `ctx` predictions.
    pub fn next(&mut self, ctx: usize) -> usize {
        self.credit.iter_mut().zip(&self.weights).for_each(|(c, w)| *c += w);
        let live = (0..self.weights.len()).filter(|&i| self.weights[i] > 0.0);
        let b = live.fold(None, |best: Option<usize>, i| if best.is_none_or(|j| self.credit[i] > self.credit[j]) { Some(i) } else { best }).expect("a branch has a share");
        self.credit[b] -= 1.0;
        self.round[b] += 1;
        self.exposure[b].windows += 1;
        self.exposure[b].tokens += ctx as u64;
        b
    }

    /// The shares the rule wants before caps: natural, or equal over the
    /// branches that hold tokens.
    pub(super) fn base(&self, rule: &MixtureRule) -> Vec<f64> {
        let total: u64 = self.tokens.iter().sum();
        let live = self.tokens.iter().filter(|&&t| t > 0).count().max(1) as f64;
        self.tokens.iter().map(|&t| match rule {
            MixtureRule::Natural => t as f64 / total.max(1) as f64,
            _ => f64::from(u8::from(t > 0)) / live,
        }).collect()
    }

    /// The largest share of `windows` more windows every branch may have
    /// within its remaining budget of passes.
    fn caps(&self, cfg: &MixtureConfig, windows: u64, ctx: usize) -> Vec<f64> {
        let planned = (windows as f64 * ctx as f64).max(1.0);
        self.tokens.iter().zip(&self.exposure).map(|(&t, e)| (cfg.max_epochs * t as f64 - e.tokens as f64).max(0.0) / planned).collect()
    }

    /// Records the validation loss of every branch (`None` for a branch
    /// without validation documents) and sets the shares of the `windows`
    /// windows still to come. Refused when `cfg` does not fit the branches.
    pub fn update(&mut self, cfg: &MixtureConfig, measured: &[Option<f64>], windows: u64, ctx: usize) -> Result<(), String> {
        let caps = self.caps(cfg, windows, ctx);
        let want = match cfg.rule {
            MixtureRule::Progress { rate, smoothing, floor } => Some(rule::progress(self, measured, rate, smoothing, floor)),
            _ => None,
        };
        let next = self.capped(cfg, want, &caps)?;
        for (i, v) in measured.iter().enumerate() {
            if let Some(v) = *v {
                self.last[i] = Some(v);
                self.best[i] = Some(self.best[i].map_or(v, |b| b.min(v)));
            }
        }
        if windows > 0 {
            self.weights = next;
        }
        self.round.iter_mut().for_each(|r| *r = 0);
        Ok(())
    }

    /// The record of an evaluation at `step` with the branches' `valid`
    /// metrics, taken before [`MixtureState::update`] resets the round.
    pub fn record(&self, step: u64, valid: &[Option<LanguageMetrics>], round: &[u64]) -> MixtureRecord {
        let total = round.iter().sum::<u64>().max(1) as f64;
        let branches = (0..self.names.len()).map(|i| BranchRecord {
            name: self.names[i].clone(),
            valid: valid[i].clone(),
            best_bits_per_byte: self.best[i],
            exposure: self.exposure[i],
            epochs: self.exposure[i].tokens as f64 / self.tokens[i].max(1) as f64,
            round_share: round[i] as f64 / total,
            weight: self.weights[i],
        });
        MixtureRecord { step, branches: branches.collect() }
    }

    /// Windows of every branch since the last evaluation.
    pub fn round(&self) -> &[u64] {
        &self.round
    }
}

/// Floats stored as their bits.
mod bits {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &[f64], s: S) -> Result<S::Ok, S::Error> {
        v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        Ok(Vec::<u64>::deserialize(d)?.into_iter().map(f64::from_bits).collect())
    }

    pub mod option {
        use super::*;

        pub fn serialize<S: Serializer>(v: &[Option<f64>], s: S) -> Result<S::Ok, S::Error> {
            v.iter().map(|x| x.map(f64::to_bits)).collect::<Vec<Option<u64>>>().serialize(s)
        }

        pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Option<f64>>, D::Error> {
            Ok(Vec::<Option<u64>>::deserialize(d)?.into_iter().map(|x| x.map(f64::from_bits)).collect())
        }
    }
}
