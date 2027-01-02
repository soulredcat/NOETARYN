// SPDX-License-Identifier: Apache-2.0
//! Learning-rate schedules of a backbone run, and decays branched from a
//! stable checkpoint.
//!
//! A cosine schedule fixes its length in advance: every step's rate
//! depends on the total. Warmup-stable-decay (MiniCPM, arXiv:2404.06395;
//! Hägele et al., arXiv:2405.18392) holds the peak rate after warmup and
//! spends only its last steps in a cooldown, so the rate of a stable step
//! does not depend on the total. A run continues from any stable
//! checkpoint, and a decay of any length branches off it without changing
//! the steps before.

use serde::{Deserialize, Serialize};

use super::config::BackboneTrainConfig;
use crate::training::cosine_lr;

/// How the learning rate moves over a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Schedule {
    /// Linear warmup, then a cosine from `lr` to `min_lr` at the run's
    /// last step.
    #[default]
    Cosine,
    /// Linear warmup, `lr` held, then a cooldown from `lr` to `min_lr`
    /// over the last `decay_steps` steps.
    Wsd { decay_steps: u64, cooldown: Cooldown },
}

/// The shape of a warmup-stable-decay cooldown, as a function of its
/// progress `p` from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cooldown {
    /// `1 - p`.
    Linear,
    /// `1 - sqrt(p)`, which Hägele et al. found better than linear.
    OneMinusSqrt,
}

impl Schedule {
    pub fn is_cosine(&self) -> bool {
        *self == Schedule::Cosine
    }

    /// The first step of the cooldown, or `None` for a cosine schedule.
    pub fn stable_end(&self, steps: u64) -> Option<u64> {
        match *self {
            Schedule::Cosine => None,
            Schedule::Wsd { decay_steps, .. } => Some(steps.saturating_sub(decay_steps)),
        }
    }

    pub fn validate(&self, steps: u64, warmup: u64) -> Result<(), String> {
        match *self {
            Schedule::Cosine => Ok(()),
            Schedule::Wsd { decay_steps, .. } if decay_steps == 0 || decay_steps.saturating_add(warmup) > steps => {
                Err(format!("a cooldown of {decay_steps} steps needs 1 <= decay_steps <= steps - warmup_steps = {}", steps.saturating_sub(warmup)))
            }
            Schedule::Wsd { .. } => Ok(()),
        }
    }

    /// The rate of the update at `step` of a run of `steps` steps. Like the
    /// cosine, the cooldown reaches `min_lr` at step `steps`, just after
    /// the run's last update.
    pub fn lr(&self, step: u64, steps: u64, warmup: u64, lr: f32, min_lr: f32) -> f32 {
        let Schedule::Wsd { decay_steps, cooldown } = *self else {
            return cosine_lr(step, steps, warmup, lr, min_lr);
        };
        if step < warmup {
            return lr * (step + 1) as f32 / warmup as f32;
        }
        let start = steps.saturating_sub(decay_steps);
        if step < start {
            return lr;
        }
        let p = ((step - start) as f64 / decay_steps.max(1) as f64).min(1.0);
        let f = match cooldown {
            Cooldown::Linear => 1.0 - p,
            Cooldown::OneMinusSqrt => 1.0 - p.sqrt(),
        };
        min_lr + (lr - min_lr) * f as f32
    }
}

/// The configuration of a decay of `decay_steps` steps branched from the
/// checkpoint at `step` of the warmup-stable-decay run `parent`. The
/// checkpoint must lie in the parent's stable phase, after its warmup, so
/// every update before it used the rate the branch would have used.
pub fn branch(parent: &BackboneTrainConfig, step: u64, decay_steps: u64) -> Result<BackboneTrainConfig, String> {
    let Schedule::Wsd { cooldown, .. } = parent.schedule else {
        return Err("only a warmup-stable-decay run branches: a cosine run's rates depend on its length".into());
    };
    let stable_end = parent.schedule.stable_end(parent.steps).unwrap_or(0);
    if step < parent.warmup_steps || step > stable_end {
        return Err(format!("a branch starts in the stable phase, steps {} to {stable_end}; the checkpoint is at step {step}", parent.warmup_steps));
    }
    let mut cfg = parent.clone();
    cfg.steps = step + decay_steps;
    cfg.schedule = Schedule::Wsd { decay_steps, cooldown };
    cfg.validate()?;
    Ok(cfg)
}
