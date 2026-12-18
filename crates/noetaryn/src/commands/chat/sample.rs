// SPDX-License-Identifier: Apache-2.0
//! Choosing each token from the logits: the first largest at temperature 0,
//! otherwise a seeded draw at the temperature from the smallest set of most
//! likely tokens that holds `top_p` of the probability.

use noetaryn_learn::support::rng::Rng;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub seed: u64,
}

impl Sampling {
    pub fn validate(&self) -> Result<(), String> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err("the temperature must be finite and not negative".into());
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err("top_p must be in (0, 1]".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Sampler {
    sampling: Sampling,
    rng: Rng,
    /// Weights and tokens, most likely first.
    order: Vec<(f64, u32)>,
}

impl Sampler {
    pub fn new(sampling: Sampling) -> Self {
        Self { sampling, rng: Rng::stream(sampling.seed, "chat-sampling"), order: Vec::new() }
    }

    pub fn next(&mut self, logits: &[f32]) -> u32 {
        let best = logits.iter().enumerate().fold(0, |b, (i, &l)| if l > logits[b] { i } else { b });
        let t = self.sampling.temperature;
        if t == 0.0 {
            return best as u32;
        }
        let top = f64::from(logits[best]);
        self.order.clear();
        self.order.extend(logits.iter().enumerate().map(|(i, &l)| (((f64::from(l) - top) / t).exp(), i as u32)));
        self.order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let total: f64 = self.order.iter().map(|w| w.0).sum();
        let (mut mass, mut keep) = (0.0, 0);
        for w in &self.order {
            mass += w.0;
            keep += 1;
            if mass >= self.sampling.top_p * total {
                break;
            }
        }
        let mut u = self.rng.f64() * mass;
        for &(w, token) in &self.order[..keep] {
            if u < w {
                return token;
            }
            u -= w;
        }
        self.order[keep - 1].1
    }
}
