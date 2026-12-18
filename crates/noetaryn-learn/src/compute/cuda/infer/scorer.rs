// SPDX-License-Identifier: Apache-2.0
//! The inference engine as a [`Scorer`]: sliding-window document scoring and
//! greedy decoding, many sequences per pass.

use std::cmp::Reverse;
use std::io;

use super::*;
use crate::corpus::tokenizer::BOS;
use crate::evaluation::scoring::{Scorer, Window};
use crate::evaluation::windows::{document_windows, validate_windows, WindowScorer};
use crate::model::{slots, Slot, Tracer};

/// Slots of a sequence's `len` padding rows from window index `from`.
fn padding(from: usize, len: usize) -> impl Iterator<Item = Slot> {
    (from..from + len).map(|i| Slot { pos: i as u32, hole: [0, 0] })
}

impl InferEngine {
    pub(super) fn check_tokens<'a>(&self, seqs: impl IntoIterator<Item = &'a Vec<u32>>) -> io::Result<()> {
        let vocab = self.layout.config.vocab;
        match seqs.into_iter().flatten().find(|&&t| t as usize >= vocab) {
            Some(t) => Err(io::Error::new(io::ErrorKind::InvalidInput, format!("token {t} outside the vocabulary of {vocab}"))),
            None => Ok(()),
        }
    }
}

impl Scorer for InferEngine {
    fn doc_bits(&mut self, docs: &[Vec<u32>], threads: usize) -> io::Result<Vec<(f64, usize)>> {
        self.window_bits(docs, &document_windows(self.layout.config.ctx, docs), threads)
    }

    fn greedy(&mut self, prompts: &[Vec<u32>], max_new: usize, threads: usize) -> io::Result<Vec<Vec<u32>>> {
        self.greedy_until(prompts, max_new, BOS, threads)
    }

}

impl WindowScorer for InferEngine {
    /// Every window of every document (as the CPU scorer windows them),
    /// longest first, `seqs` windows per pass.
    fn window_bits(&mut self, docs: &[Vec<u32>], windows: &[Vec<Window>], _threads: usize) -> io::Result<Vec<(f64, usize)>> {
        self.check_tokens(docs)?;
        validate_windows(self.layout.config.ctx, docs, windows)?;
        let windows: Vec<(usize, Window)> = windows.iter().enumerate().flat_map(|(i, ws)| ws.iter().map(move |&w| (i, w))).collect();
        let inputs = |w: &Window| w.end - w.start - 1;
        let mut order: Vec<usize> = (0..windows.len()).collect();
        order.sort_by_key(|&k| Reverse(inputs(&windows[k].1)));
        let mut nats = vec![0f64; windows.len()];
        for group in order.chunks(self.seqs) {
            let nq = inputs(&windows[group[0]].1);
            let (mut ids, mut targets) = (vec![0u32; group.len() * nq], vec![-1i32; group.len() * nq]);
            let mut at = Vec::with_capacity(ids.len());
            for (s, &k) in group.iter().enumerate() {
                let (doc, w) = (&docs[windows[k].0], windows[k].1);
                ids[s * nq..][..inputs(&w)].copy_from_slice(&doc[w.start..w.end - 1]);
                at.extend(slots(self.layout.config.steps, &doc[w.start..w.end - 1]));
                at.extend(padding(inputs(&w), nq - inputs(&w)));
                for t in w.score_from - 1..inputs(&w) {
                    targets[s * nq + t] = doc[w.start + t + 1] as i32;
                }
            }
            let cache: Vec<u32> = (0..group.len() as u32).collect();
            self.pass(&ids, &cache, &vec![0; group.len()], nq, &at)?;
            let nll = self.nll(&targets)?;
            for (s, &k) in group.iter().enumerate() {
                let w = windows[k].1;
                nats[k] = (w.score_from - 1..inputs(&w)).map(|t| nll[s * nq + t]).sum();
            }
        }
        let mut out = vec![(0f64, 0usize); docs.len()];
        for ((i, w), n) in windows.iter().zip(nats) {
            out[*i].0 += n;
            out[*i].1 += w.end - w.start - w.score_from;
        }
        Ok(out.into_iter().map(|(n, c)| (n / std::f64::consts::LN_2, c)).collect())
    }

    /// Prompts longest first, `seqs` per pass: one pass over the prompts,
    /// then one single-row pass per generated token for the sequences still
    /// running, each extending its own cache slot.
    fn greedy_until(&mut self, prompts: &[Vec<u32>], max_new: usize, stop: u32, _threads: usize) -> io::Result<Vec<Vec<u32>>> {
        self.check_tokens(prompts)?;
        if stop as usize >= self.layout.config.vocab || prompts.iter().any(Vec::is_empty) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid prompt or stop token"));
        }
        let ctx = self.layout.config.ctx;
        let mut out = vec![Vec::new(); prompts.len()];
        // As the CPU scorer: a prompt longer than the context yields nothing.
        let mut order: Vec<usize> = (0..prompts.len()).filter(|&i| max_new > 0 && prompts[i].len() <= ctx).collect();
        order.sort_by_key(|&i| Reverse(prompts[i].len()));
        for group in order.chunks(self.seqs) {
            let nq = prompts[group[0]].len();
            let mut ids = vec![0u32; group.len() * nq];
            let (mut at, mut tracers) = (Vec::with_capacity(ids.len()), Vec::with_capacity(group.len()));
            for (s, &i) in group.iter().enumerate() {
                ids[s * nq..][..prompts[i].len()].copy_from_slice(&prompts[i]);
                let mut tracer = Tracer::new(self.layout.config.steps);
                at.extend(prompts[i].iter().map(|&t| tracer.push(t)));
                at.extend(padding(prompts[i].len(), nq - prompts[i].len()));
                tracers.push(tracer);
            }
            let slots: Vec<u32> = (0..group.len() as u32).collect();
            self.pass(&ids, &slots, &vec![0; group.len()], nq, &at)?;
            let ends: Vec<u32> = group.iter().enumerate().map(|(s, &i)| (s * nq + prompts[i].len() - 1) as u32).collect();
            let mut next = self.next_tokens(&ends)?;
            let mut lens: Vec<usize> = group.iter().map(|&i| prompts[i].len()).collect();
            let mut live: Vec<u32> = slots;
            for k in 0..max_new {
                let mut running = Vec::new();
                for (&s, &token) in live.iter().zip(&next) {
                    let s = s as usize;
                    if token == stop {
                        continue;
                    }
                    out[group[s]].push(token);
                    lens[s] += 1;
                    if k + 1 < max_new && lens[s] <= ctx {
                        running.push(s as u32);
                    }
                }
                if running.is_empty() {
                    break;
                }
                let last: Vec<u32> = running.iter().map(|&s| out[group[s as usize]][out[group[s as usize]].len() - 1]).collect();
                let pos0: Vec<u32> = running.iter().map(|&s| (lens[s as usize] - 1) as u32).collect();
                let at: Vec<Slot> = running.iter().zip(&last).map(|(&s, &t)| tracers[s as usize].push(t)).collect();
                self.pass(&last, &running, &pos0, 1, &at)?;
                next = self.next_tokens(&(0..running.len() as u32).collect::<Vec<_>>())?;
                live = running;
            }
        }
        Ok(out)
    }
}
