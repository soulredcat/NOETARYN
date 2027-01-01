// SPDX-License-Identifier: Apache-2.0
//! The linear baseline placer: one multinomial logistic regression per
//! subject that has children, and one for the root, over hashed features
//! (`features`). A classifier chooses among its subject's children and,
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
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::features::features;
use crate::subjects::Hierarchy;
use crate::Result;

/// Training settings, integers only so they can be stated in a policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinearConfig {
    /// Feature buckets, a power of two.
    pub buckets: u32,
    /// The words of a document read, from its start.
    pub max_words: u32,
    pub epochs: u32,
    /// The AdaGrad step, per million.
    pub rate_per_million: u32,
    pub seed: u64,
}

impl LinearConfig {
    /// 2^18 buckets, the first 512 words, four epochs, step 0.5.
    pub fn standard(seed: u64) -> Self {
        Self { buckets: 1 << 18, max_words: 512, epochs: 4, rate_per_million: 500_000, seed }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if !self.buckets.is_power_of_two() || !(1 << 8..=1 << 24).contains(&self.buckets) || self.max_words == 0 || !(1..=64).contains(&self.epochs) || !(1..=10_000_000).contains(&self.rate_per_million) {
            return Err("linear placer: buckets must be a power of two in 2^8..2^24, words and the step positive, epochs 1..64".into());
        }
        Ok(())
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
        let (mut g, mut gb) = (vec![0f32; config.buckets as usize], 0f32);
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
                Head { node, classes, weights: vec![0.0; config.buckets as usize * k], bias: vec![0.0; k] }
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

    /// Trains on `(text, subject)` pairs.
    pub fn fit(h: &Hierarchy, config: LinearConfig, documents: &[(&str, usize)]) -> Result<Self> {
        let mut placer = Self::empty(h, config)?;
        let config = &placer.config;
        let x: Vec<Vec<(u32, f32)>> = documents.par_iter().map(|(text, _)| features(text, config.buckets, config.max_words)).collect();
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
            let examples: Vec<(&[(u32, f32)], usize)> = documents.iter().zip(&x).filter_map(|((_, gold), x)| class_of(*gold).map(|t| (x.as_slice(), t))).collect();
            head.train(&examples, config, noetaryn_random::mix(config.seed ^ i as u64));
        });
        Ok(placer)
    }

    /// The greedy path of `text` from the root, with the probability of each
    /// chosen child.
    pub fn descend(&self, text: &str) -> Vec<(usize, f32)> {
        let x = features(text, self.config.buckets, self.config.max_words);
        let (mut path, mut head) = (vec![], Some(0));
        while let Some(i) = head {
            let p = self.heads[i].probabilities(&x);
            let best = (0..p.len()).fold(0, |b, c| if p[c] > p[b] { c } else { b });
            let Some(child) = self.heads[i].classes[best] else { break };
            path.push((child, p[best]));
            head = self.head_of[child];
        }
        path
    }
}
