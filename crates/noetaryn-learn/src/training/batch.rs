// SPDX-License-Identifier: Apache-2.0
//! Physical batch targets and the isolation contract of packed windows.

use std::io;
use crate::model::Slot;

/// Target sentinel, outside every supported vocabulary, used for context
/// and padding positions that contribute no loss or output-head gradient.
pub const IGNORE_TARGET: u32 = u32::MAX;

pub(crate) fn target_count(windows: &[u32], targets: Option<&[u32]>, ctx: usize) -> io::Result<usize> {
    let bad = || io::Error::new(io::ErrorKind::InvalidInput, "invalid or empty batch targets");
    let span = ctx.checked_add(1).ok_or_else(bad)?;
    if ctx == 0 || windows.is_empty() || !windows.len().is_multiple_of(span) {
        return Err(bad());
    }
    let count = windows.len() / span * ctx;
    let Some(targets) = targets else { return Ok(count) };
    if targets.len() != count {
        return Err(bad());
    }
    let mut scored = 0;
    for (actual, w) in targets.chunks(ctx).zip(windows.chunks(span)) {
        for (&target, &next) in actual.iter().zip(&w[1..]) {
            if target != IGNORE_TARGET {
                if target != next {
                    return Err(bad());
                }
                scored += 1;
            }
        }
    }
    if scored == 0 { Err(bad()) } else { Ok(scored) }
}

/// One physical batch of next-token windows, optionally with explicit
/// position embeddings and attention holes for independently packed windows.
#[derive(Debug, Clone, Copy)]
pub struct StepBatch<'a> {
    pub windows: &'a [u32],
    pub targets: Option<&'a [u32]>,
    pub slots: Option<&'a [Slot]>,
}

impl StepBatch<'_> {
    pub(crate) fn validate(&self, ctx: usize, explicit: bool) -> io::Result<usize> {
        let count = target_count(self.windows, self.targets, ctx)?;
        let bad = || io::Error::new(io::ErrorKind::InvalidInput, "invalid explicit batch positions or attention holes");
        if explicit != self.slots.is_some() {
            return Err(bad());
        }
        if let Some(slots) = self.slots {
            let targets = self.targets.ok_or_else(bad)?;
            if slots.len() != targets.len() {
                return Err(bad());
            }
            for (row, mask) in slots.chunks(ctx).zip(targets.chunks(ctx)) {
                let mut start = 0;
                for (i, slot) in row.iter().enumerate() {
                    let boundary = slot.hole[1] as usize;
                    if boundary != start {
                        if boundary != i || i == 0 || mask[i - 1] != IGNORE_TARGET {
                            return Err(bad());
                        }
                        start = boundary;
                    }
                    if slot.hole[0] != 0 || slot.pos as usize != i - start {
                        return Err(bad());
                    }
                }
            }
        }
        Ok(count)
    }
}
