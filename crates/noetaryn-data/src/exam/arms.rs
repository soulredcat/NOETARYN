// SPDX-License-Identifier: Apache-2.0
//! The three arms of A1. Each keeps its own exact and MinHash index and sees
//! the same units in the same order. A duplicate is found before a unit is
//! judged, and only an approved unit enters an index.

use std::path::Path;

use noetaryn_admission::{Engine, Kind, Signals, Unit, Verdict};
use noetaryn_text::{Body, Index, Signature};
use serde::Serialize;

use super::gopher;
use crate::quality::Item;
use crate::source::Result;

#[derive(Debug, Clone, Serialize)]
pub(super) struct Outcome {
    pub verdict: Verdict,
    pub reasons: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signals: Option<Signals>,
}

impl Outcome {
    fn rejected(reason: &str) -> Self {
        Self { verdict: Verdict::Rejected, reasons: vec![reason.into()], signals: None }
    }

    fn approved() -> Self {
        Self { verdict: Verdict::Approved, reasons: vec![], signals: None }
    }
}

pub(super) struct Arms {
    en_v1: Index,
    alternative: (Engine, Index),
    engine: (Engine, Index),
}

fn judge(engine: &mut Engine, index: &mut Index, sig: Signature, unit: &Unit) -> Result<Outcome> {
    if let Some((kind, _)) = index.find(&sig)? {
        return Ok(Outcome::rejected(kind));
    }
    let decision = engine.decide(unit)?;
    if decision.verdict == Verdict::Approved {
        index.insert(sig)?;
    }
    Ok(Outcome { verdict: decision.verdict, reasons: decision.reasons, signals: Some(decision.signals) })
}

impl Arms {
    pub fn new(scratch: &Path, alternative: Engine, engine: Engine) -> Result<Self> {
        Ok(Self { en_v1: Index::new(scratch)?, alternative: (alternative, Index::new(scratch)?), engine: (engine, Index::new(scratch)?) })
    }

    pub fn engine(&self) -> &Engine {
        &self.engine.0
    }

    /// The outcomes of `en-v1`, the alternative and the engine, in that order.
    pub fn decide(&mut self, body: &Body, origin: u32) -> Result<[Outcome; 3]> {
        let (text, dialogue) = (body.text(), body.is_dialogue());
        let kind = if dialogue { Kind::Dialogue } else { Kind::Article };
        let unit = Unit { kind, text: &text, origin };
        let en_v1 = match Item::prepare(String::new(), body.clone()).outcome {
            Err(reason) => Outcome::rejected(reason),
            Ok((_, sig)) => self.en_v1.insert(sig)?.map_or_else(Outcome::approved, |(kind, _)| Outcome::rejected(kind)),
        };
        let signature = || Signature::new(body.digest(), &text, dialogue);
        let alternative = if text.chars().any(|c| c.is_control() && !matches!(c, '\t' | '\r' | '\n')) {
            Outcome::rejected("control")
        } else if let Some(reason) = gopher::reject(&text, dialogue) {
            Outcome::rejected(reason)
        } else {
            let (engine, index) = &mut self.alternative;
            judge(engine, index, signature(), &unit)?
        };
        let (engine, index) = &mut self.engine;
        let engine = judge(engine, index, signature(), &unit)?;
        Ok([en_v1, alternative, engine])
    }
}
