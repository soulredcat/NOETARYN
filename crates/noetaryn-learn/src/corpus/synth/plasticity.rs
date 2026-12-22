// SPDX-License-Identifier: Apache-2.0
//! Plasticity streams in token form, the fifth stream of the
//! continual-learning gate (docs/research/CONTINUAL-LEARNING.md): one base
//! mapping from keys to labels, and a sequence of tasks that each re-map it,
//! in the forms of permuted and label-permuted tasks (Dohare et al., Nature
//! 632, 2024, "Loss of plasticity in deep continual learning"). An
//! input-permuted task asks key k for the base label of π(k); a
//! label-permuted task asks for σ(base(k)). Every task is a seeded stream
//! of its own, so task i is the same however many tasks come before it, and
//! the stream can run for hundreds of switches.

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shift {
    InputPermuted,
    LabelPermuted,
}

/// A stream: its seed, sizes and kind of shift, and the base mapping.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlasticityStream {
    pub seed: u64,
    pub shift: Shift,
    pub labels: u32,
    base: Vec<u32>,
}

fn permutation(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut p: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        p.swap(i, rng.index(i + 1));
    }
    p
}

impl PlasticityStream {
    /// `keys` keys with labels drawn uniformly from `labels`.
    pub fn new(seed: u64, shift: Shift, keys: u32, labels: u32) -> Self {
        let mut rng = Rng::stream(seed, "plasticity-base");
        let base = (0..keys).map(|_| rng.below(u64::from(labels)) as u32).collect();
        Self { seed, shift, labels, base }
    }

    /// The label of every key in task `task`; task 0 is the base mapping.
    pub fn task(&self, task: u32) -> Vec<u32> {
        if task == 0 {
            return self.base.clone();
        }
        let mut rng = Rng::stream(self.seed, &format!("plasticity-task-{task}"));
        match self.shift {
            Shift::InputPermuted => permutation(&mut rng, self.base.len()).iter().map(|&k| self.base[k as usize]).collect(),
            Shift::LabelPermuted => {
                let sigma = permutation(&mut rng, self.labels as usize);
                self.base.iter().map(|&l| sigma[l as usize]).collect()
            }
        }
    }
}

/// One training or test line: a key and its label in a task.
pub fn plasticity_line(key: u32, label: u32) -> String {
    format!("k{key}=l{label}\n")
}
