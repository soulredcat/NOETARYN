// SPDX-License-Identifier: Apache-2.0
//! Reasoning task families (reversal, addition, multi-hop binding), difficulty bands and canonical keys.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::support::rng::Rng;

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Reverse,
    Add,
    Chain,
}

impl Family {
    pub const ALL: [Family; 3] = [Family::Reverse, Family::Add, Family::Chain];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Reverse => "reverse",
            Self::Add => "add",
            Self::Chain => "chain",
        }
    }

    /// Prompt prefix of the family.
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Reverse => "rev:",
            Self::Add => "add:",
            Self::Chain => "chain:",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.name() == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Example {
    pub family: Family,
    pub prompt: String,
    pub answer: String,
}

impl Example {
    pub fn text(&self) -> String {
        format!("{}{}", self.prompt, self.answer)
    }
}

/// Difficulty band: in-distribution (training and IID test) or harder (OOD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Band {
    InDistribution,
    OutOfDistribution,
}

impl Band {
    /// The ranges of the G1 bands.
    pub const fn difficulty(self) -> Difficulty {
        match self {
            Self::InDistribution => Difficulty { reverse_length: [3, 8], add_digits: [1, 3], chain_hops: [1, 3] },
            Self::OutOfDistribution => Difficulty { reverse_length: [9, 10], add_digits: [4, 4], chain_hops: [4, 4] },
        }
    }
}

/// Inclusive difficulty ranges per family: string length for `reverse`,
/// operand digits for `add`, hops for `chain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Difficulty {
    pub reverse_length: [u64; 2],
    pub add_digits: [u64; 2],
    pub chain_hops: [u64; 2],
}

/// Largest supported values: reversal and addition answers must fit the
/// answer budget of an exam, and a chain needs `hops + 3` distinct letters.
pub const MAX_REVERSE_LENGTH: u64 = 64;
pub const MAX_ADD_DIGITS: u64 = 18;
pub const MAX_CHAIN_HOPS: u64 = 23;

impl Difficulty {
    pub fn validate(&self) -> Result<(), String> {
        for (name, [lo, hi], min, max) in [
            ("reverse_length", self.reverse_length, 1, MAX_REVERSE_LENGTH),
            ("add_digits", self.add_digits, 1, MAX_ADD_DIGITS),
            ("chain_hops", self.chain_hops, 1, MAX_CHAIN_HOPS),
        ] {
            if lo < min || hi > max || lo > hi {
                return Err(format!("{name} [{lo}, {hi}] must satisfy {min} <= lo <= hi <= {max}"));
            }
        }
        Ok(())
    }
}

pub(super) fn reverse(rng: &mut Rng, d: &Difficulty) -> Example {
    let len = rng.range(d.reverse_length[0], d.reverse_length[1]);
    let s: String = (0..len).map(|_| (b'a' + rng.below(26) as u8) as char).collect();
    Example { family: Family::Reverse, prompt: format!("rev:{s}="), answer: s.chars().rev().collect() }
}

pub(super) fn number_with_digits(rng: &mut Rng, digits: u32) -> u64 {
    if digits == 1 {
        rng.range(0, 9)
    } else {
        rng.range(10u64.pow(digits - 1), 10u64.pow(digits) - 1)
    }
}

pub(super) fn add(rng: &mut Rng, d: &Difficulty) -> Example {
    let [lo, hi] = d.add_digits;
    let da = rng.range(lo, hi) as u32;
    let a = number_with_digits(rng, da);
    let db = rng.range(lo, hi) as u32;
    let b = number_with_digits(rng, db);
    Example { family: Family::Add, prompt: format!("add:{a}+{b}="), answer: (a + b).to_string() }
}

pub(super) fn chain(rng: &mut Rng, d: &Difficulty) -> Example {
    // A fixed hop count draws nothing, as in the G1 generator.
    let [lo, hi] = d.chain_hops;
    let hops = if lo == hi { lo as usize } else { rng.range(lo, hi) as usize };
    // One distractor chain of two statements with its own value.
    chain_with(rng, hops, &[2]).expect("difficulty bounds the letters a chain needs")
}

/// A chain of `hops` hops among distractor chains of the given numbers of
/// statements, each with its own value; `None` when the 26 letters do not
/// suffice. [`example_at`] draws chains with one distractor chain of two.
pub fn chain_with(rng: &mut Rng, hops: usize, distractors: &[usize]) -> Option<Example> {
    let used = distractors.iter().try_fold(hops.checked_add(1)?, |n, len| n.checked_add(*len))?;
    if hops == 0 || distractors.contains(&0) || used > 26 {
        return None;
    }
    let mut letters: Vec<char> = ('a'..='z').collect();
    rng.shuffle(&mut letters);
    let value = rng.below(10);
    let chain_vars = &letters[..=hops];
    let mut statements = vec![format!("{}={value}", chain_vars[0])];
    for w in chain_vars.windows(2) {
        statements.push(format!("{}={}", w[1], w[0]));
    }
    let mut next = hops + 1;
    for &len in distractors {
        let d = &letters[next..next + len];
        next += len;
        statements.push(format!("{}={}", d[0], rng.below(10)));
        for w in d.windows(2) {
            statements.push(format!("{}={}", w[1], w[0]));
        }
    }
    rng.shuffle(&mut statements);
    Some(Example {
        family: Family::Chain,
        prompt: format!("chain:{};?{}=", statements.join(";"), chain_vars[hops]),
        answer: value.to_string(),
    })
}

/// [`example`] in the answer format of `config`.
pub(super) fn configured_example(rng: &mut Rng, family: Family, band: Band, config: &SynthConfig) -> Example {
    let mut ex = example(rng, family, band);
    if family == Family::Add && config.add_answer_lsd_first {
        ex.answer = ex.answer.chars().rev().collect();
    }
    if family == Family::Chain && config.chain_answer_trace {
        ex.answer = chain_trace(&ex.prompt).expect("generated chains are well formed");
    }
    if family == Family::Chain && config.chain_answer_queries {
        ex.answer = chain_queries(&ex.prompt).expect("generated chains are well formed");
    }
    ex
}

pub fn example(rng: &mut Rng, family: Family, band: Band) -> Example {
    example_at(rng, family, &band.difficulty())
}

/// An example with canonical answer (addition most-significant digit first,
/// chain answer the value alone) drawn from explicit difficulty ranges.
pub fn example_at(rng: &mut Rng, family: Family, d: &Difficulty) -> Example {
    match family {
        Family::Reverse => reverse(rng, d),
        Family::Add => add(rng, d),
        Family::Chain => chain(rng, d),
    }
}

/// Family of a reasoning prompt, by its prefix.
pub fn family_of(prompt: &str) -> Option<Family> {
    Family::ALL.into_iter().find(|f| prompt.starts_with(f.prefix()))
}

/// Key under which two items count as the same problem, so an exam never
/// contains a training problem in another surface form:
/// * `add`: the unordered operand pair (a+b and b+a are one problem);
/// * `chain`: the set of statements and the queried variable (statement
///   order does not change the problem);
/// * `reverse`: the string.
///
/// Returns `None` for text that is not a well-formed reasoning prompt.
pub fn semantic_key(prompt: &str) -> Option<String> {
    let family = family_of(prompt)?;
    let body = prompt.strip_prefix(family.prefix())?.strip_suffix('=')?;
    match family {
        Family::Reverse => (!body.is_empty() && body.bytes().all(|b| b.is_ascii_lowercase())).then(|| format!("reverse:{body}")),
        Family::Add => {
            let (a, b) = body.split_once('+')?;
            let parse = |t: &str| (!t.is_empty() && t.bytes().all(|c| c.is_ascii_digit())).then(|| t.parse::<u64>().ok()).flatten();
            let (a, b) = (parse(a)?, parse(b)?);
            Some(format!("add:{}+{}", a.min(b), a.max(b)))
        }
        Family::Chain => {
            let (statements, query) = body.split_once(";?")?;
            let mut list: Vec<&str> = statements.split(';').collect();
            if query.is_empty() || list.iter().any(|s| s.is_empty()) {
                return None;
            }
            list.sort_unstable();
            Some(format!("chain:{}?{query}", list.join(";")))
        }
    }
}

/// The lookup path of a chain prompt as a trace answer: every variable
/// passed from the query to the value, then the value, comma-separated
/// (`chain:c=a;a=7;b=c;?b=` gives `c,a,7`). The final answer is the text
/// after the last comma.
pub fn chain_trace(prompt: &str) -> Option<String> {
    let body = prompt.strip_prefix(Family::Chain.prefix())?.strip_suffix('=')?;
    let (statements, query) = body.split_once(";?")?;
    let mut binding: HashMap<&str, &str> = HashMap::new();
    for s in statements.split(';') {
        let (var, value) = s.split_once('=')?;
        if var.is_empty() || value.is_empty() || value.contains('=') || binding.insert(var, value).is_some() {
            return None;
        }
    }
    let mut trace = Vec::new();
    let mut current = query;
    while let Some(&next) = binding.get(current) {
        trace.push(next);
        if next.bytes().all(|b| b.is_ascii_digit()) {
            return Some(trace.join(","));
        }
        if trace.len() > binding.len() {
            return None;
        }
        current = next;
    }
    None
}

/// The lookup path of a chain prompt as restated queries: the first
/// variable passed, then every further step as `;?{variable}:{binding}`
/// (`chain:c=a;a=7;b=c;?b=` gives `c;?c:a;?a:7`). Each step is a query of
/// its own, anchored at its own `?` however long the chain is. The final
/// answer is the text after the last `:`.
pub fn chain_queries(prompt: &str) -> Option<String> {
    let trace = chain_trace(prompt)?;
    let mut steps = trace.split(',');
    let mut previous = steps.next()?;
    let mut out = previous.to_owned();
    for next in steps {
        out.push_str(";?");
        out.push_str(previous);
        out.push(':');
        out.push_str(next);
        previous = next;
    }
    Some(out)
}
