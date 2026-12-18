// SPDX-License-Identifier: Apache-2.0
//! Original English grammar with number agreement, and agreement test pairs.

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Num {
    Sg,
    Pl,
}

impl Num {
    pub(super) fn random(rng: &mut Rng) -> Self {
        if rng.chance(0.5) {
            Self::Sg
        } else {
            Self::Pl
        }
    }
    pub(super) fn flip(self) -> Self {
        match self {
            Self::Sg => Self::Pl,
            Self::Pl => Self::Sg,
        }
    }
    pub(super) fn pick<'a>(self, pair: &(&'a str, &'a str)) -> &'a str {
        match self {
            Self::Sg => pair.0,
            Self::Pl => pair.1,
        }
    }
}

/// How the subject noun phrase is modified in an agreement test sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgreementCondition {
    /// No material between subject head and verb.
    Simple,
    /// Prepositional phrase whose noun has the opposite number.
    PrepositionalAttractor,
    /// Object relative clause whose subject has the opposite number.
    RelativeClauseAttractor,
    /// A prepositional phrase nested in another; both nouns have the
    /// opposite number.
    NestedAttractors,
    /// An object relative clause whose subject carries a prepositional
    /// phrase: two attractors of the opposite number and the clause's own
    /// verb stand between the subject and its verb.
    LongDistance,
    /// A prepositional attractor whose nouns no training generator uses
    /// (`UNSEEN_NOUNS`): agreement must follow number marking, not
    /// memorized words.
    UnseenNouns,
}

impl AgreementCondition {
    /// The conditions of every exam declared before the harder ones existed,
    /// and of the candidate-side harness.
    pub const BASE: [Self; 3] = [Self::Simple, Self::PrepositionalAttractor, Self::RelativeClauseAttractor];

    /// The name protocols and reports use (the serialized form).
    pub fn name(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::PrepositionalAttractor => "prepositional_attractor",
            Self::RelativeClauseAttractor => "relative_clause_attractor",
            Self::NestedAttractors => "nested_attractors",
            Self::LongDistance => "long_distance",
            Self::UnseenNouns => "unseen_nouns",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Modifier {
    None,
    Pp(Num),
    SubjectRc,
    ObjectRc(Num),
    NestedPp(Num),
    LongRc(Num),
}

pub(super) struct Grammar<'r> {
    pub(super) rng: &'r mut Rng,
    nouns: &'static [Noun],
}

impl<'r> Grammar<'r> {
    pub(super) fn new(rng: &'r mut Rng) -> Self {
        Self { rng, nouns: NOUNS }
    }

    pub(super) fn noun(&mut self, animate: Option<bool>) -> &'static Noun {
        loop {
            let n = self.rng.pick(self.nouns);
            if animate.is_none_or(|a| a == n.animate) {
                return n;
            }
        }
    }

    pub(super) fn np_with(&mut self, num: Num, animate: Option<bool>, depth: u32, modifier: Modifier, out: &mut Vec<&'static str>) {
        let det = *self.rng.pick(if num == Num::Sg { DET_SG } else { DET_PL });
        let start = out.len();
        out.push(det);
        if self.rng.chance(0.35) {
            out.push(self.rng.pick(ADJECTIVES));
        }
        let noun = self.noun(animate);
        out.push(num.pick(&(noun.sg, noun.pl)));
        if det == "a" && out[start + 1].starts_with(['a', 'e', 'i', 'o', 'u']) {
            out[start] = "an";
        }
        match modifier {
            Modifier::None => {}
            Modifier::Pp(inner) => {
                out.push(self.rng.pick(PREPOSITIONS));
                let m = self.random_modifier(depth + 1, None);
                self.np_with(inner, None, depth + 1, m, out);
            }
            Modifier::SubjectRc => {
                out.push("that");
                self.vp(num, depth + 1, out);
            }
            Modifier::ObjectRc(inner) => {
                out.push("that");
                let m = self.random_modifier(depth + 1, Some(true));
                self.np_with(inner, Some(true), depth + 1, m, out);
                out.push(inner.pick(self.rng.pick(TRANSITIVE)));
            }
            Modifier::NestedPp(inner) => {
                out.push(self.rng.pick(PREPOSITIONS));
                self.np_with(inner, None, depth + 1, Modifier::Pp(inner), out);
            }
            Modifier::LongRc(inner) => {
                out.push("that");
                self.np_with(inner, Some(true), depth + 1, Modifier::Pp(inner), out);
                out.push(inner.pick(self.rng.pick(TRANSITIVE)));
            }
        }
    }

    pub(super) fn random_modifier(&mut self, depth: u32, head_animate: Option<bool>) -> Modifier {
        let p = match depth {
            0 => 0.45,
            1 => 0.15,
            _ => 0.0,
        };
        if !self.rng.chance(p) {
            return Modifier::None;
        }
        match self.rng.index(3) {
            0 => Modifier::Pp(Num::random(self.rng)),
            1 if head_animate == Some(true) => Modifier::SubjectRc,
            _ => Modifier::ObjectRc(Num::random(self.rng)),
        }
    }

    pub(super) fn np(&mut self, num: Num, animate: Option<bool>, depth: u32, out: &mut Vec<&'static str>) {
        let m = self.random_modifier(depth, animate);
        self.np_with(num, animate, depth, m, out);
    }

    pub(super) fn vp(&mut self, num: Num, depth: u32, out: &mut Vec<&'static str>) {
        if self.rng.chance(0.55) {
            out.push(num.pick(self.rng.pick(TRANSITIVE)));
            let object_num = Num::random(self.rng);
            self.np(object_num, None, depth + 1, out);
        } else {
            out.push(num.pick(self.rng.pick(INTRANSITIVE)));
        }
    }

    pub(super) fn sentence(&mut self) -> String {
        let mut words = Vec::with_capacity(24);
        let num = Num::random(self.rng);
        self.np(num, Some(true), 0, &mut words);
        self.vp(num, 0, &mut words);
        if self.rng.chance(0.2) {
            words.push(self.rng.pick(ADVERBS));
        }
        finish_sentence(&words)
    }

    /// A grammatical sentence and the same sentence with the main verb's
    /// number flipped.
    pub(super) fn agreement_pair(&mut self, condition: AgreementCondition) -> (String, String) {
        let num = Num::random(self.rng);
        let modifier = match condition {
            AgreementCondition::Simple => Modifier::None,
            AgreementCondition::PrepositionalAttractor | AgreementCondition::UnseenNouns => Modifier::Pp(num.flip()),
            AgreementCondition::RelativeClauseAttractor => Modifier::ObjectRc(num.flip()),
            AgreementCondition::NestedAttractors => Modifier::NestedPp(num.flip()),
            AgreementCondition::LongDistance => Modifier::LongRc(num.flip()),
        };
        if condition == AgreementCondition::UnseenNouns {
            self.nouns = UNSEEN_NOUNS;
        }
        let mut words = Vec::with_capacity(24);
        // Depth 1 keeps the attractor phrase itself unmodified and short.
        self.np_with(num, Some(true), 1, modifier, &mut words);
        let verb = *self.rng.pick(INTRANSITIVE);
        let adverb = self.rng.chance(0.3).then(|| *self.rng.pick(ADVERBS));
        let mut good = words.clone();
        good.push(num.pick(&verb));
        let mut bad = words;
        bad.push(num.flip().pick(&verb));
        if let Some(a) = adverb {
            good.push(a);
            bad.push(a);
        }
        (finish_sentence(&good), finish_sentence(&bad))
    }
}

pub(super) fn finish_sentence(words: &[&str]) -> String {
    let mut s = words.join(" ");
    if let Some(first) = s.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    s.push('.');
    s
}

/// Splits a document into its sentences (each ends with '.').
pub fn sentences(doc: &str) -> impl Iterator<Item = &str> {
    doc.split_inclusive('.').map(str::trim).filter(|s| !s.is_empty())
}

pub fn english_document(rng: &mut Rng) -> String {
    let count = rng.range(2, 6) as usize;
    let mut g = Grammar::new(rng);
    (0..count).map(|_| g.sentence()).collect::<Vec<_>>().join(" ")
}

/// A grammatical sentence and its number-flipped twin for `condition`.
pub fn agreement_pair(rng: &mut Rng, condition: AgreementCondition) -> (String, String) {
    Grammar::new(rng).agreement_pair(condition)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgreementPair {
    pub condition: AgreementCondition,
    pub grammatical: String,
    pub ungrammatical: String,
}
