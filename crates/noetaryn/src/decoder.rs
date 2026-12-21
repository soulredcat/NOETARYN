// SPDX-License-Identifier: Apache-2.0
//! Shared incremental frozen decoding with explicit token, context and time limits.

use noetaryn_learn::support::rng::Rng;
use std::io;
use std::time::Instant;

use noetaryn_cognition::conversation::{Limits, Sampling, Stop};
use noetaryn_learn::compute::cuda::infer::InferEngine;
use noetaryn_tokenizer::bpe::{Bpe, BOS, END_OF_TURN, FIRST_MERGE};
use serde::Serialize;

#[derive(Debug)]
pub struct Sampler {
    sampling: Sampling,
    rng: Rng,
    /// Weights and tokens, most likely first.
    order: Vec<(f64, u32)>,
}

impl Sampler {
    pub fn new(sampling: Sampling) -> Self {
        Self { sampling, rng: Rng::stream(sampling.seed, "chat-sampling"), order: Vec::new() }
    }

    pub fn next(&mut self, logits: &[f32]) -> u32 {
        let best = logits.iter().enumerate().fold(0, |b, (i, &l)| if l > logits[b] { i } else { b });
        let t = self.sampling.temperature;
        if t == 0.0 {
            return best as u32;
        }
        let top = f64::from(logits[best]);
        self.order.clear();
        self.order.extend(logits.iter().enumerate().map(|(i, &l)| (((f64::from(l) - top) / t).exp(), i as u32)));
        self.order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let total: f64 = self.order.iter().map(|w| w.0).sum();
        let (mut mass, mut keep) = (0.0, 0);
        for w in &self.order {
            mass += w.0;
            keep += 1;
            if mass >= self.sampling.top_p * total {
                break;
            }
        }
        let mut u = self.rng.f64() * mass;
        for &(w, token) in &self.order[..keep] {
            if u < w {
                return token;
            }
            u -= w;
        }
        self.order[keep - 1].1
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Reply {
    pub text: String,
    pub tokens: usize,
    pub stop: Stop,
    pub seconds: f64,
}

#[derive(Debug)]
pub(crate) struct DecodedReply {
    pub reply: Reply,
    pub token_ids: Vec<u32>,
}

pub(crate) struct Decoder<'a> {
    engine: InferEngine,
    bpe: &'a Bpe,
    sampler: Sampler,
    limits: Limits,
}

impl<'a> Decoder<'a> {
    pub fn new(engine: InferEngine, bpe: &'a Bpe, sampler: Sampler, limits: Limits) -> Self {
        Self { engine, bpe, sampler, limits }
    }

    /// Extend the existing cache by a role-framed suffix, then generate only
    /// within the reserved reply room. The caller owns the role boundaries.
    pub fn generate(&mut self, prompt: &[u32], cached: usize, reply_room: usize, started: Instant) -> io::Result<DecodedReply> {
        let mut logits = self.engine.extend(prompt, cached)?;
        let mut position = cached + prompt.len();
        let mut token_ids = Vec::new();
        let stop = loop {
            if token_ids.len() == self.limits.max_new { break Stop::NewTokens; }
            if started.elapsed().as_secs_f64() > self.limits.max_seconds { break Stop::Time; }
            if token_ids.len() == reply_room { break Stop::Context; }
            let token = self.sampler.next(&logits);
            if token == END_OF_TURN { break Stop::EndOfTurn; }
            if (BOS..FIRST_MERGE).contains(&token) { break Stop::Special; }
            token_ids.push(token);
            logits = self.engine.extend(&[token], position)?;
            position += 1;
        };
        let text = String::from_utf8_lossy(&self.bpe.decode(&token_ids).map_err(io::Error::other)?).into_owned();
        Ok(DecodedReply { reply: Reply { text, tokens: token_ids.len(), stop, seconds: started.elapsed().as_secs_f64() }, token_ids })
    }
}
