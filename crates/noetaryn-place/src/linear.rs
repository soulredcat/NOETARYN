// SPDX-License-Identifier: Apache-2.0
//! The linear baseline placer: one multinomial logistic regression per
//! subject that has children, and one for the root, over hashed features
//! (`features`) or the features the backbone gives a document read as an
//! encoder (`Features::Encoder`). A classifier chooses among its subject's children and,
//! below the root, "stay" for documents whose subject is the subject
//! itself, so that it learns where to stop. A document descends from the
//! root to the best class of each classifier until it stays or reaches a
//! leaf; every step carries the probability of the chosen child.
//!
//! Training is stochastic gradient descent with AdaGrad step sizes shared
//! by the classes of a feature (Duchi, Hazan and Singer, JMLR 12, 2011), in
//! an order drawn from the seed. Classifiers train independently, one per
//! thread, so the weights depend on the seed and the documents only.

use noetaryn_random::SplitMix64;
use noetaryn_store::Digest;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::features::features;
use crate::subjects::Hierarchy;
use crate::Result;

/// What the placer reads of a document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Features {
    /// Signed hashed words and word pairs of the first `max_words` words
    /// (`features`), in `buckets` buckets, a power of two: the baseline arm.
    Hashed { buckets: u32, max_words: u32 },
    /// The backbone read as an encoder: the mean final representation of a
    /// document's tokens under the checkpoint `checkpoint_sha256`, whose
    /// model is `width` wide, at the exit threshold `threshold_per_mille`.
    Encoder { checkpoint_sha256: Digest, width: u32, threshold_per_mille: u32 },
}

/// Training settings, integers only so they can be stated in a policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearConfig {
    pub features: Features,
    pub epochs: u32,
    /// The AdaGrad step, per million.
    pub rate_per_million: u32,
    pub seed: u64,
}

impl LinearConfig {
    /// 2^18 buckets, the first 512 words, four epochs, step 0.5.
    pub fn standard(seed: u64) -> Self {
        Self { features: Features::Hashed { buckets: 1 << 18, max_words: 512 }, epochs: 4, rate_per_million: 500_000, seed }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let features = match self.features {
            Features::Hashed { buckets, max_words } => buckets.is_power_of_two() && (1 << 8..=1 << 24).contains(&buckets) && max_words > 0,
            Features::Encoder { width, threshold_per_mille, .. } => (1..=1 << 16).contains(&width) && (1..=1000).contains(&threshold_per_mille),
        };
        if !features || !(1..=64).contains(&self.epochs) || !(1..=10_000_000).contains(&self.rate_per_million) {
            return Err("linear placer: hashed buckets a power of two in 2^8..2^24 and words positive, or an encoder width in 1..2^16 and a threshold in 1..1000; epochs 1..64 and a positive step".into());
        }
        Ok(())
    }

    /// The number of features.
    pub fn width(&self) -> usize {
        match self.features {
            Features::Hashed { buckets, .. } => buckets as usize,
            Features::Encoder { width, .. } => width as usize,
        }
    }

    /// The hashed features of `text`; an encoder's features come from the
    /// backbone, not from this crate.
    pub fn features_of(&self, text: &str) -> Result<Vec<(u32, f32)>> {
        match self.features {
            Features::Hashed { buckets, max_words } => Ok(features(text, buckets, max_words)),
            Features::Encoder { .. } => Err("an encoder placer reads the backbone's features of a document, not its text".into()),
        }
    }
}

/// A classifier: its subject (none for the root), its classes (a child, or
/// none for stay) and weights by feature, then class.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Head {
    pub node: Option<usize>,
    pub classes: Vec<Option<usize>>,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Head {
    fn probabilities(&self, x: &[(u32, f32)]) -> Vec<f32> {
        let c = self.classes.len();
        let mut s = self.bias.clone();
        for &(j, v) in x {
            let row = &self.weights[j as usize * c..][..c];
            s.iter_mut().zip(row).for_each(|(s, w)| *s += w * v);
        }
        let top = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        s.iter_mut().for_each(|v| *v = (*v - top).exp());
        let total: f32 = s.iter().sum();
        s.iter_mut().for_each(|v| *v /= total);
        s
    }

    fn train(&mut self, examples: &[(&[(u32, f32)], usize)], config: &LinearConfig, seed: u64) {
        let c = self.classes.len();
        let rate = config.rate_per_million as f32 / 1e6;
        let (mut g, mut gb) = (vec![0f32; config.width()], 0f32);
        let mut order: Vec<usize> = (0..examples.len()).collect();
        let mut random = SplitMix64::new(seed);
        for _ in 0..config.epochs {
            for i in (1..order.len()).rev() {
                order.swap(i, (random.next_u64() % (i as u64 + 1)) as usize);
            }
            for &e in &order {
                let (x, target) = examples[e];
                let mut grad = self.probabilities(x);
                grad[target] -= 1.0;
                let energy = grad.iter().map(|d| d * d).sum::<f32>() / c as f32;
                for &(j, v) in x {
                    let acc = &mut g[j as usize];
                    *acc += v * v * energy;
                    let step = rate * v / (acc.sqrt() + 1e-6);
                    let row = &mut self.weights[j as usize * c..][..c];
                    row.iter_mut().zip(&grad).for_each(|(w, d)| *w -= step * d);
                }
                gb += energy;
                let step = rate / (gb.sqrt() + 1e-6);
                self.bias.iter_mut().zip(&grad).for_each(|(b, d)| *b -= step * d);
            }
        }
    }
}

/// A trained linear placer for one subject tree.
#[derive(Debug, Clone, PartialEq)]
pub struct Linear {
    pub config: LinearConfig,
    pub(crate) heads: Vec<Head>,
    /// The classifier of each subject that has children.
    pub(crate) head_of: Vec<Option<usize>>,
}

impl Linear {
    /// An untrained placer: one classifier for the root, then one for every
    /// subject with children in tree order, with zero weights.
    pub(crate) fn empty(h: &Hierarchy, config: LinearConfig) -> Result<Self> {
        config.validate()?;
        let mut nodes: Vec<Option<usize>> = vec![None];
        nodes.extend((0..h.parent.len()).filter(|&n| !h.children[n].is_empty()).map(Some));
        let heads: Vec<Head> = nodes
            .into_iter()
            .map(|node| {
                let mut classes: Vec<Option<usize>> = node.map_or(&h.fields, |n| &h.children[n]).iter().copied().map(Some).collect();
                if node.is_some() {
                    classes.push(None);
                }
                let k = classes.len();
                Head { node, classes, weights: vec![0.0; config.width() * k], bias: vec![0.0; k] }
            })
            .collect();
        let mut head_of = vec![None; h.parent.len()];
        for (i, head) in heads.iter().enumerate() {
            if let Some(n) = head.node {
                head_of[n] = Some(i);
            }
        }
        Ok(Self { config, heads, head_of })
    }

    /// Trains on `(text, subject)` pairs, with hashed features.
    pub fn fit(h: &Hierarchy, config: LinearConfig, documents: &[(&str, usize)]) -> Result<Self> {
        let x: Vec<Vec<(u32, f32)>> = documents.par_iter().map(|(text, _)| config.features_of(text)).collect::<Result<_>>()?;
        let labeled: Vec<(&[(u32, f32)], usize)> = x.iter().zip(documents).map(|(x, (_, gold))| (x.as_slice(), *gold)).collect();
        Self::fit_features(h, config, &labeled)
    }

    /// Trains on `(features, subject)` pairs: sparse `(feature, value)`
    /// lists below the configured width.
    pub fn fit_features(h: &Hierarchy, config: LinearConfig, documents: &[(&[(u32, f32)], usize)]) -> Result<Self> {
        let mut placer = Self::empty(h, config)?;
        let config = &placer.config;
        if documents.iter().any(|(x, _)| x.iter().any(|&(j, _)| j as usize >= config.width())) {
            return Err("a feature lies outside the placer's width".into());
        }
        placer.heads.par_iter_mut().enumerate().for_each(|(i, head)| {
            let class_of = |gold: usize| -> Option<usize> {
                let up: Vec<usize> = h.ancestors(gold).collect();
                let child = match head.node {
                    Some(n) if gold == n => return head.classes.iter().position(Option::is_none),
                    Some(n) => up.iter().position(|&a| a == n).and_then(|p| p.checked_sub(1)).map(|p| up[p]),
                    None => up.last().copied(),
                };
                child.and_then(|c| head.classes.iter().position(|&k| k == Some(c)))
            };
            let examples: Vec<(&[(u32, f32)], usize)> = documents.iter().filter_map(|&(x, gold)| class_of(gold).map(|t| (x, t))).collect();
            head.train(&examples, config, noetaryn_random::mix(config.seed ^ i as u64));
        });
        Ok(placer)
    }

    /// The greedy path of a document with features `x` from the root, with
    /// the probability of each chosen child. Refused when a feature lies
    /// outside the placer's width.
    pub fn descend(&self, x: &[(u32, f32)]) -> Result<Vec<(usize, f32)>> {
        if x.iter().any(|&(j, _)| j as usize >= self.config.width()) {
            return Err("a feature lies outside the placer's width".into());
        }
        let (mut path, mut head) = (vec![], Some(0));
        while let Some(i) = head {
            let p = self.heads[i].probabilities(x);
            let best = (0..p.len()).fold(0, |b, c| if p[c] > p[b] { c } else { b });
            let Some(child) = self.heads[i].classes[best] else { break };
            path.push((child, p[best]));
            head = self.head_of[child];
        }
        Ok(path)
    }
}
