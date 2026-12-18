// SPDX-License-Identifier: Apache-2.0
//! What follows a pass: the greedy token of each of many rows, and the full
//! logits of one sequence decoded token by token through its cache.

use std::io;

use super::*;
use crate::model::Slot;

impl InferEngine {
    /// After [`InferEngine::pass`]: the logits of row `rows[s]`, per s, a
    /// chunk at a time, each chunk handed to `per_chunk(first row, rows)`.
    fn row_logits(&self, rows: &[u32], per_chunk: impl FnMut(usize, usize) -> Result<(), GpuError>) -> Result<(), GpuError> {
        let (b, n) = (&self.b, rows.len());
        self.upload(&b.rows, rows)?;
        self.launch("gather", per_row(n), &[A::P(b.y.ptr), A::P(b.x.ptr), A::P(b.rows.ptr), int(self.layout.config.d_model)])?;
        self.layernorm(b.ln.ptr, b.y.ptr, self.layout.lnf_g(), n)?;
        self.logits(b.ln.ptr, n, per_chunk)
    }

    /// After [`InferEngine::pass`]: the greedy next token read at row `rows[s]`, per s.
    pub(super) fn next_tokens(&self, rows: &[u32]) -> Result<Vec<u32>, GpuError> {
        let (b, vocab) = (&self.b, self.layout.config.vocab);
        self.row_logits(rows, |r0, r| self.launch("argmax", per_row(r), &[A::P(b.next.ptr + 4 * r0 as u64), A::P(b.logits.ptr), int(vocab), int(self.ldv)]))?;
        self.download(&b.next, rows.len())
    }

    /// Appends `tokens` to the sequence in cache slot 0, which holds `pos`
    /// tokens, and returns the FP32 logits of the token that follows them.
    /// The engine needs one slot ([`InferEngine::for_prompts`] with count 1).
    pub fn extend(&mut self, tokens: &[u32], pos: usize) -> io::Result<Vec<f32>> {
        self.check_tokens([&tokens.to_vec()])?;
        let ctx = self.layout.config.ctx;
        if tokens.is_empty() || pos + tokens.len() > ctx {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} tokens after {pos} do not fit the context of {ctx}", tokens.len())));
        }
        if !self.layout.config.steps.is_shared() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "isolated trace steps need the whole sequence; extend serves shared steps"));
        }
        let at: Vec<Slot> = (pos..pos + tokens.len()).map(|i| Slot { pos: i as u32, hole: [0, 0] }).collect();
        self.pass(tokens, &[0], &[pos as u32], tokens.len(), &at).map_err(io::Error::other)?;
        self.row_logits(&[tokens.len() as u32 - 1], |_, _| Ok(())).map_err(io::Error::other)?;
        self.download(&self.b.logits, self.layout.config.vocab).map_err(io::Error::other)
    }
}
