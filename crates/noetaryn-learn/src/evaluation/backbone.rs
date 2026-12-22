// SPDX-License-Identifier: Apache-2.0
//! The backbone's f64 reference under its exit rule
//! ([`crate::backbone::infer`]) as a [`Scorer`]: the scorer every other
//! scorer of the backbone agrees with.

use std::io;

use crate::backbone::{infer, BackboneLayout};
use crate::compute::cpu::parallel::par_map;
use crate::corpus::tokenizer::BOS;

use super::scoring::{Scorer, Window};
use super::windows::{document_windows, validate_windows, WindowScorer};

#[derive(Debug, Clone, Copy)]
pub struct BackboneScorer<'a> {
    pub layout: &'a BackboneLayout,
    pub params: &'a [f32],
}

/// The first arg max of `row`.
fn argmax(row: &[f64]) -> usize {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

impl Scorer for BackboneScorer<'_> {
    fn doc_bits(&mut self, docs: &[Vec<u32>], threads: usize) -> io::Result<Vec<(f64, usize)>> {
        self.window_bits(docs, &document_windows(self.layout.config.ctx, docs), threads)
    }

    fn greedy(&mut self, prompts: &[Vec<u32>], max_new: usize, threads: usize) -> io::Result<Vec<Vec<u32>>> {
        self.greedy_until(prompts, max_new, BOS, threads)
    }
}

impl WindowScorer for BackboneScorer<'_> {
    fn window_bits(&mut self, docs: &[Vec<u32>], windows: &[Vec<Window>], threads: usize) -> io::Result<Vec<(f64, usize)>> {
        let Self { layout, params } = *self;
        let c = &layout.config;
        validate_windows(c.ctx, docs, windows)?;
        let pairs: Vec<_> = docs.iter().zip(windows).collect();
        Ok(par_map(&pairs, threads, || (), |(), (doc, windows)| {
            let (mut nats, mut count) = (0.0, 0);
            for w in *windows {
                let tokens = &doc[w.start..w.end];
                let out = infer(layout, params, &tokens[..tokens.len() - 1], c.recursion.halt_threshold);
                for t in w.score_from..tokens.len() {
                    let row = &out.logits[(t - 1) * c.vocab..][..c.vocab];
                    let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    nats += row.iter().map(|z| (z - m).exp()).sum::<f64>().ln() + m - row[tokens[t] as usize];
                }
                count += tokens.len() - w.score_from;
            }
            (nats / std::f64::consts::LN_2, count)
        }))
    }

    fn greedy_until(&mut self, prompts: &[Vec<u32>], max_new: usize, stop: u32, threads: usize) -> io::Result<Vec<Vec<u32>>> {
        let Self { layout, params } = *self;
        let c = &layout.config;
        if stop as usize >= c.vocab || prompts.iter().any(Vec::is_empty) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid prompt or stop token"));
        }
        Ok(par_map(prompts, threads, || (), |(), prompt| {
            let (mut seq, mut out) = (prompt.clone(), Vec::new());
            for _ in 0..max_new {
                if seq.len() > c.ctx {
                    break;
                }
                let logits = infer(layout, params, &seq, c.recursion.halt_threshold).logits;
                let next = argmax(&logits[(seq.len() - 1) * c.vocab..]) as u32;
                if next == stop {
                    break;
                }
                out.push(next);
                seq.push(next);
            }
            out
        }))
    }
}
