// SPDX-License-Identifier: Apache-2.0
//! Isolated trace steps, the mechanism R4 tests. A chain answer written as a
//! lookup trace (`?b=` → `c,a,7`) is a sequence of steps, each a node and its
//! separator. With [`Steps::Isolated`] every step attends to the tokens
//! before the trace and to its own tokens only, at the positions of the
//! trace's first step: its computation is the same function of the prompt
//! and the current node whatever the number of steps before it.
//!
//! The rule reads byte tokens of tokenizer v1: a trace opens after the first
//! `=` that follows a `?` in a document, a step ends after `,` or `;`, and
//! BOS ends the document. A window that begins inside a trace sees no
//! opening and treats it as ordinary text.

use serde::{Deserialize, Serialize};

/// Document separator of tokenizer v1.
const BOS: u32 = 256;
pub(crate) const QUERY: u32 = b'?' as u32;
pub(crate) const OPEN: u32 = b'=' as u32;
pub(crate) const STEP_ENDS: [u32; 2] = [b',' as u32, b';' as u32];

/// What the tokens of a reasoning trace attend to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Steps {
    /// Every token attends to every earlier token of its window, at its
    /// index in the window (every model before R4).
    #[default]
    Shared,
    /// Each step of a trace attends to the tokens before the trace and to
    /// its own tokens, at the positions of the trace's first step.
    Isolated,
}

impl Steps {
    pub fn is_shared(&self) -> bool {
        *self == Self::Shared
    }
}

impl std::str::FromStr for Steps {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "shared" => Ok(Self::Shared),
            "isolated" => Ok(Self::Isolated),
            _ => Err(format!("unknown trace steps {s:?} (shared or isolated)")),
        }
    }
}

/// Where one token sits: the position whose embedding it adds, and the
/// window indices `hole[0]..hole[1]` of the keys it does not attend to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Slot {
    pub pos: u32,
    pub hole: [u32; 2],
}

impl Slot {
    /// Whether the token attends to the key at window index `j` (`j` ≤ its own index).
    pub fn sees(&self, j: usize) -> bool {
        !(self.hole[0] as usize..self.hole[1] as usize).contains(&j)
    }
}

/// The rule applied token by token, so a sequence can grow one token at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tracer {
    steps: Steps,
    /// A `?` occurred since the document began.
    query: bool,
    /// Window index of the open trace's first token.
    trace: Option<u32>,
    /// Window index of the current step's first token.
    step: u32,
    /// Window index of the next token.
    next: u32,
}

impl Tracer {
    pub fn new(steps: Steps) -> Self {
        Self { steps, query: false, trace: None, step: 0, next: 0 }
    }

    /// Slot of the next token `t`; advances past it.
    pub fn push(&mut self, t: u32) -> Slot {
        let i = self.next;
        self.next += 1;
        let plain = Slot { pos: i, hole: [0, 0] };
        if self.steps.is_shared() {
            return plain;
        }
        if t == BOS {
            (self.query, self.trace) = (false, None);
            return plain;
        }
        match self.trace {
            Some(a) => {
                let slot = Slot { pos: a + (i - self.step), hole: [a, self.step] };
                if STEP_ENDS.contains(&t) {
                    self.step = i + 1;
                }
                slot
            }
            None => {
                if t == QUERY {
                    self.query = true;
                } else if t == OPEN && self.query {
                    (self.trace, self.step) = (Some(i + 1), i + 1);
                }
                plain
            }
        }
    }
}

/// Slots of `tokens`, a window starting at index 0.
pub fn slots(steps: Steps, tokens: &[u32]) -> Vec<Slot> {
    let mut tracer = Tracer::new(steps);
    tokens.iter().map(|&t| tracer.push(t)).collect()
}
