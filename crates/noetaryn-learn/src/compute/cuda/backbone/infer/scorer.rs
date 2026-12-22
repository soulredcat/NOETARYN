// SPDX-License-Identifier: Apache-2.0
//! The backbone on the device as a [`Scorer`]: document windows and greedy
//! continuations, `seqs` sequences per pass. Each pass runs a whole window;
//! decoding recomputes it for every new token.

use std::io;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use noetaryn_tokenizer::bpe::BOS;

use crate::backbone::BackboneLayout;
use crate::compute::cuda::backbone::engine::BackboneEngine;
use crate::compute::cuda::{err, GpuError};
use crate::evaluation::scoring::{Scorer, Window};
use crate::evaluation::windows::{document_windows, validate_windows, WindowScorer};
use crate::training::IGNORE_TARGET;

use super::{Halt, Readout};

pub struct BackboneInference {
    stream: Arc<CudaStream>,
    engine: BackboneEngine,
    halt: Halt,
    params: CudaSlice<f32>,
    ctx: usize,
    vocab: usize,
    seqs: usize,
}

impl std::fmt::Debug for BackboneInference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackboneInference").field("engine", &self.engine).finish_non_exhaustive()
    }
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

impl BackboneInference {
    /// Loads `params` of `layout` onto CUDA device `device` for passes of
    /// `seqs` sequences, under the layout's exit threshold.
    pub fn new(device: usize, layout: &BackboneLayout, params: &[f32], seqs: usize) -> Result<Self, GpuError> {
        let stream = CudaContext::new(device).map_err(err)?.default_stream();
        let mut engine = BackboneEngine::new(stream.clone(), layout, seqs)?;
        let halt = Halt::new(&mut engine, layout.config.recursion.halt_threshold)?;
        let params = stream.clone_htod(params).map_err(err)?;
        Ok(Self { engine, halt, params, ctx: layout.config.ctx, vocab: layout.config.vocab, seqs: seqs.max(1), stream })
    }

    /// Readout of at most `seqs` windows of `ctx + 1` tokens with `targets`
    /// (`ctx` per window), padded with ignored windows.
    pub fn readout(&self, windows: &[Vec<u32>], targets: &[u32]) -> io::Result<Readout> {
        if windows.len() > self.seqs || windows.iter().flatten().any(|&t| t as usize >= self.vocab) {
            return Err(invalid(format!("at most {} windows of tokens below {}", self.seqs, self.vocab)));
        }
        let (mut windows, mut targets) = (windows.to_vec(), targets.to_vec());
        windows.resize(self.seqs, vec![BOS; self.ctx + 1]);
        targets.resize(self.seqs * self.ctx, IGNORE_TARGET);
        let params = self.params.device_ptr(&self.stream).0;
        // SAFETY: `params` holds the layout's total length on the engine's stream.
        Ok(unsafe { self.engine.infer(params, &self.halt, &windows, Some(&targets)) }?)
    }
}

impl Scorer for BackboneInference {
    fn doc_bits(&mut self, docs: &[Vec<u32>], threads: usize) -> io::Result<Vec<(f64, usize)>> {
        self.window_bits(docs, &document_windows(self.ctx, docs), threads)
    }

    fn greedy(&mut self, prompts: &[Vec<u32>], max_new: usize, threads: usize) -> io::Result<Vec<Vec<u32>>> {
        self.greedy_until(prompts, max_new, BOS, threads)
    }
}

impl WindowScorer for BackboneInference {
    fn window_bits(&mut self, docs: &[Vec<u32>], windows: &[Vec<Window>], _threads: usize) -> io::Result<Vec<(f64, usize)>> {
        validate_windows(self.ctx, docs, windows)?;
        let all: Vec<(usize, Window)> = windows.iter().enumerate().flat_map(|(i, ws)| ws.iter().map(move |&w| (i, w))).collect();
        let mut out = vec![(0f64, 0usize); docs.len()];
        for group in all.chunks(self.seqs) {
            let (mut batch, mut targets) = (Vec::with_capacity(group.len()), Vec::with_capacity(group.len() * self.ctx));
            for &(i, w) in group {
                let tokens = &docs[i][w.start..w.end];
                let mut window = tokens.to_vec();
                window.resize(self.ctx + 1, BOS);
                batch.push(window);
                targets.extend((1..=self.ctx).map(|t| if t >= w.score_from && t < tokens.len() { tokens[t] } else { IGNORE_TARGET }));
            }
            let r = self.readout(&batch, &targets)?;
            for (s, &(i, w)) in group.iter().enumerate() {
                out[i].0 += r.nll[s * self.ctx..][..self.ctx].iter().sum::<f64>();
                out[i].1 += w.end - w.start - w.score_from;
            }
        }
        Ok(out.into_iter().map(|(n, c)| (n / std::f64::consts::LN_2, c)).collect())
    }

    fn greedy_until(&mut self, prompts: &[Vec<u32>], max_new: usize, stop: u32, _threads: usize) -> io::Result<Vec<Vec<u32>>> {
        if stop as usize >= self.vocab || prompts.iter().any(Vec::is_empty) {
            return Err(invalid("invalid prompt or stop token".into()));
        }
        let mut out = vec![Vec::new(); prompts.len()];
        for (group, outs) in prompts.chunks(self.seqs).zip(out.chunks_mut(self.seqs)) {
            let mut seqs: Vec<Vec<u32>> = group.to_vec();
            let mut open: Vec<bool> = seqs.iter().map(|s| s.len() <= self.ctx).collect();
            for _ in 0..max_new {
                if !open.contains(&true) {
                    break;
                }
                let windows: Vec<Vec<u32>> = seqs.iter().map(|s| {
                    let mut w = s[..s.len().min(self.ctx)].to_vec();
                    w.resize(self.ctx + 1, BOS);
                    w
                }).collect();
                let r = self.readout(&windows, &vec![IGNORE_TARGET; windows.len() * self.ctx])?;
                for (s, seq) in seqs.iter_mut().enumerate() {
                    if !open[s] {
                        continue;
                    }
                    let next = r.argmax[s * self.ctx + seq.len() - 1];
                    if next == stop {
                        open[s] = false;
                        continue;
                    }
                    outs[s].push(next);
                    seq.push(next);
                    open[s] = seq.len() <= self.ctx;
                }
            }
        }
        Ok(out)
    }
}
