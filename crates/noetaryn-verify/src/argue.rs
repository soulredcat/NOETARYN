// SPDX-License-Identifier: Apache-2.0
//! Abstract argumentation (Dung, Artificial Intelligence 77(2), 1995). The
//! grounded extension is the least fixed point of the characteristic function
//! F(S) = {a : every attacker of a is attacked by S}. Its labelling marks
//! accepted arguments `In`, arguments attacked by an accepted one `Out`, and
//! the rest `Undecided`: those are the disputed claims of the verifier. The
//! labelling is unique and deterministic, so a stored verdict reproduces from
//! its attack graph.

use serde::{Deserialize, Serialize};

/// The grounded label of an argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Label {
    In,
    Out,
    Undecided,
}

/// An argumentation framework: `arguments` arguments numbered from zero, and
/// attacks `(attacker, attacked)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Framework {
    pub arguments: usize,
    pub attacks: Vec<(usize, usize)>,
}

impl Framework {
    /// The grounded labelling, or `None` if an attack names an argument out
    /// of range.
    pub fn grounded(&self) -> Option<Vec<Label>> {
        let n = self.arguments;
        let mut attackers = vec![Vec::new(); n];
        for &(a, b) in &self.attacks {
            if a >= n || b >= n {
                return None;
            }
            attackers[b].push(a);
        }
        let mut label = vec![Label::Undecided; n];
        loop {
            let mut changed = false;
            for x in 0..n {
                if label[x] != Label::Undecided {
                    continue;
                }
                if attackers[x].iter().all(|&a| label[a] == Label::Out) {
                    label[x] = Label::In;
                    changed = true;
                } else if attackers[x].iter().any(|&a| label[a] == Label::In) {
                    label[x] = Label::Out;
                    changed = true;
                }
            }
            if !changed {
                return Some(label);
            }
        }
    }
}
