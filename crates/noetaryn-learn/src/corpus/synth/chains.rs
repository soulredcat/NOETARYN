// SPDX-License-Identifier: Apache-2.0
//! Multi-hop variable binding: chain prompts, their lookup paths in every
//! answer format, and training items that query several chains at once.

use std::collections::HashMap;

use crate::support::rng::Rng;

use super::*;

/// Most chains one training item may query: each needs up to four letters
/// at the in-distribution hop counts, beside a distractor chain of two.
pub const MAX_EXTRA_QUERIES: u64 = 5;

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
    chains_with(rng, &[hops], distractors)
}

/// Queried chains of the given hop counts, each with its own value, among
/// unqueried distractor chains of the given numbers of statements. The
/// prompt queries the chains in order (`?b,y=`), and the canonical answer
/// lists their values in that order, separated by `;`. With one chain this
/// is [`chain_with`], draw for draw.
pub fn chains_with(rng: &mut Rng, hops: &[usize], distractors: &[usize]) -> Option<Example> {
    let queried = hops.iter().try_fold(0usize, |n, h| n.checked_add(h.checked_add(1)?))?;
    let used = distractors.iter().try_fold(queried, |n, len| n.checked_add(*len))?;
    if hops.is_empty() || hops.contains(&0) || distractors.contains(&0) || used > 26 {
        return None;
    }
    let mut letters: Vec<char> = ('a'..='z').collect();
    rng.shuffle(&mut letters);
    let (mut statements, mut queries, mut values) = (Vec::new(), Vec::new(), Vec::new());
    let mut next = 0;
    for &h in hops {
        let value = rng.below(10);
        let vars = &letters[next..=next + h];
        next += h + 1;
        statements.push(format!("{}={value}", vars[0]));
        for w in vars.windows(2) {
            statements.push(format!("{}={}", w[1], w[0]));
        }
        queries.push(vars[h].to_string());
        values.push(value.to_string());
    }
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
        prompt: format!("chain:{};?{}=", statements.join(";"), queries.join(",")),
        answer: values.join(";"),
    })
}

/// A training item of `config`: with `chain_extra_queries`, a chain item
/// queries 1 to 1 + that many in-distribution chains in one prompt, so the
/// lookup step is trained at answer positions beyond one chain's length
/// while no chain is longer than in distribution. Held-out items always
/// query one chain.
pub(super) fn training_example(rng: &mut Rng, family: Family, config: &SynthConfig) -> Example {
    if family != Family::Chain || config.chain_extra_queries == 0 {
        return configured_example(rng, family, Band::InDistribution, config);
    }
    let [lo, hi] = Band::InDistribution.difficulty().chain_hops;
    let count = 1 + rng.range(0, config.chain_extra_queries) as usize;
    let hops: Vec<usize> = (0..count).map(|_| rng.range(lo, hi) as usize).collect();
    let mut ex = chains_with(rng, &hops, &[2]).expect("validated configurations fit 26 letters");
    ex.answer = chain_trace(&ex.prompt).expect("generated chains are well formed");
    ex
}

/// Bindings and queries of a well-formed chain prompt.
fn parse(prompt: &str) -> Option<(HashMap<&str, &str>, Vec<&str>)> {
    let body = prompt.strip_prefix(Family::Chain.prefix())?.strip_suffix('=')?;
    let (statements, queries) = body.split_once(";?")?;
    let mut binding: HashMap<&str, &str> = HashMap::new();
    for s in statements.split(';') {
        let (var, value) = s.split_once('=')?;
        if var.is_empty() || value.is_empty() || value.contains('=') || binding.insert(var, value).is_some() {
            return None;
        }
    }
    let queries: Vec<&str> = queries.split(',').collect();
    queries.iter().all(|q| !q.is_empty()).then_some((binding, queries))
}

fn path<'a>(binding: &HashMap<&str, &'a str>, query: &str) -> Option<Vec<&'a str>> {
    let mut trace = Vec::new();
    let mut current = query;
    while let Some(&next) = binding.get(current) {
        trace.push(next);
        if next.bytes().all(|b| b.is_ascii_digit()) {
            return Some(trace);
        }
        if trace.len() > binding.len() {
            return None;
        }
        current = next;
    }
    None
}

/// The lookup path of a chain prompt as a trace answer: every variable
/// passed from the query to the value, then the value, comma-separated
/// (`chain:c=a;a=7;b=c;?b=` gives `c,a,7`). The final answer is the text
/// after the last comma. A prompt querying several chains (`?b,y=`) gets
/// their traces in order, separated by `;`.
pub fn chain_trace(prompt: &str) -> Option<String> {
    let (binding, queries) = parse(prompt)?;
    let traces: Option<Vec<String>> = queries.iter().map(|q| path(&binding, q).map(|p| p.join(","))).collect();
    traces.map(|t| t.join(";"))
}

/// The lookup path of a chain prompt as restated queries: the first
/// variable passed, then every further step as `;?{variable}:{binding}`
/// (`chain:c=a;a=7;b=c;?b=` gives `c;?c:a;?a:7`). Each step is a query of
/// its own, anchored at its own `?` however long the chain is. The final
/// answer is the text after the last `:`. Defined for one query only.
pub fn chain_queries(prompt: &str) -> Option<String> {
    let (binding, queries) = parse(prompt)?;
    let [query] = queries.as_slice() else { return None };
    let steps = path(&binding, query)?;
    let mut out = steps[0].to_owned();
    for w in steps.windows(2) {
        out.push_str(";?");
        out.push_str(w[0]);
        out.push(':');
        out.push_str(w[1]);
    }
    Some(out)
}
