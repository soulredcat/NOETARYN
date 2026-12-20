// SPDX-License-Identifier: Apache-2.0
//! Deterministic packing of complete assistant-target windows. Each window
//! retains its original relative positions and causal attention, including
//! when several windows share one physical sequence.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::io;

use noetaryn_tokenizer::bpe::BOS;
use serde::Serialize;

use crate::evaluation::scoring::Window;
use crate::model::Slot;

use super::{TokenStream, IGNORE_TARGET};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PackingTotals {
    pub packs: u64,
    pub windows: u64,
    pub positions: u64,
    pub supervised_positions: u64,
    pub context_only_positions: u64,
    pub boundary_positions: u64,
    pub padding_positions: u64,
}

/// Best-fit-decreasing packing with a stable tie order from the training
/// stream. Every logical window appears exactly once; uniform sampling of
/// packs gives each member window the same inclusion probability.
#[derive(Debug)]
pub struct PackedDialogue {
    context: usize,
    packs: Vec<Vec<Window>>,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl PackedDialogue {
    pub fn new(mut windows: Vec<Window>, context: usize) -> io::Result<Self> {
        if context == 0 || u32::try_from(context).is_err() || context == usize::MAX || windows.is_empty() {
            return Err(invalid("packing needs a positive supported context and assistant windows"));
        }
        let span = context + 1;
        if windows.iter().any(|w| w.end <= w.start || w.end - w.start > span || w.score_from == 0 || w.score_from >= w.end - w.start) {
            return Err(invalid("invalid assistant window for packing"));
        }
        // Stable sort preserves the already seeded order within equal lengths.
        windows.sort_by_key(|w| Reverse(w.end - w.start));
        let mut packs: Vec<Vec<Window>> = Vec::new();
        let mut available: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for window in windows {
            let len = window.end - window.start;
            let (remaining, index) = if let Some((&remaining, _)) = available.range(len..).next() {
                let indices = available.get_mut(&remaining).expect("available capacity");
                let index = indices.pop().expect("nonempty capacity bucket");
                if indices.is_empty() {
                    available.remove(&remaining);
                }
                (remaining, index)
            } else {
                let index = packs.len();
                packs.push(Vec::new());
                (span, index)
            };
            packs[index].push(window);
            if remaining > len {
                available.entry(remaining - len).or_default().push(index);
            }
        }
        Ok(Self { context, packs })
    }

    pub(super) fn pack_count(&self) -> usize {
        self.packs.len()
    }

    pub fn totals(&self) -> io::Result<PackingTotals> {
        let mut totals = PackingTotals { packs: self.packs.len() as u64,
            positions: (self.packs.len() as u64).checked_mul(self.context as u64)
                .ok_or_else(|| invalid("packed position count overflows"))?, ..PackingTotals::default() };
        for pack in &self.packs {
            let mut occupied = 0;
            for w in pack {
                let len = w.end - w.start;
                occupied += len;
                totals.windows += 1;
                totals.supervised_positions += (len - w.score_from) as u64;
                totals.context_only_positions += (w.score_from - 1) as u64;
            }
            // The terminal token of each segment predicts a masked seam,
            // except when the last token is outside the row's input positions.
            totals.boundary_positions += (pack.len() - usize::from(occupied == self.context + 1)) as u64;
            totals.padding_positions += self.context.saturating_sub(occupied) as u64;
        }
        Ok(totals)
    }

    /// Appends one physical row, its target mask and explicit positions and
    /// attention holes. Padding queries attend only to themselves, and the
    /// first token of a new logical window is never a target of its neighbor.
    pub(crate) fn append(&self, index: usize, stream: &TokenStream, tokens: &mut Vec<u32>, targets: &mut Vec<u32>,
                         slots: &mut Vec<Slot>, scratch: &mut Vec<u32>) -> io::Result<()> {
        let pack = self.packs.get(index).ok_or_else(|| invalid("packed window index exceeds the plan"))?;
        let (token_from, target_from, slot_from) = (tokens.len(), targets.len(), slots.len());
        tokens.resize(token_from + self.context + 1, BOS);
        targets.resize(target_from + self.context, IGNORE_TARGET);
        slots.extend((0..self.context).map(|at| Slot { pos: 0, hole: [0, at as u32] }));
        let mut at = 0;
        for w in pack {
            let len = w.end - w.start;
            if w.end > stream.len() {
                return Err(invalid("packed window exceeds the training stream"));
            }
            stream.window(w.start, len, scratch);
            tokens[token_from + at..][..len].copy_from_slice(scratch);
            let scored_start = target_from + at + w.score_from - 1;
            targets[scored_start..][..len - w.score_from].copy_from_slice(&scratch[w.score_from..]);
            for i in 0..len.min(self.context - at) {
                slots[slot_from + at + i] = Slot { pos: i as u32, hole: [0, at as u32] };
            }
            at += len;
        }
        Ok(())
    }
}
