// SPDX-License-Identifier: Apache-2.0
//! Rule-base items in the style of ProofWriter: entities with attributes
//! and relations, rules over one variable, and a statement to verify under
//! the closed or the open world. A chain of rules of the requested depth is
//! planted among distracting facts and rules; the answer and the depth of
//! its proof come from the exact rule engine, not from the construction.
//! Two samplings of the statement over the same kind of problem expose
//! shortcuts: `Natural` asks about a random entity and ends the chain
//! negatively half of the time under the open world, so most answers are
//! false or unknown; `Balanced` draws the answer class uniformly first.
//! Variants of one draw form contrastive pairs: `Negated` asks the
//! complement of the statement, and `Weakened` states the last rule of the
//! planted chain with an existential quantifier ("some people who ..."),
//! which is no rule, so the engine decides without it. `Antonym` asks the
//! antonym of the statement's attribute under the open world. Both items of
//! such a pair declare the two attributes disjoint, one rule each way, since
//! the engine has no contraposition, so the antonym is refuted exactly when
//! the statement is proved.

use super::seeded::{name, Seeded, Templates};

use crate::rules::{close, Answer, Atom, Literal, Rule, Term, Theory, World};
use serde::{Deserialize, Serialize};

const ATTRIBUTES: [&str; 8] = ["big", "red", "kind", "round", "cold", "quiet", "young", "rough"];
/// The antonym of each attribute, a predicate of its own after the relations.
const ANTONYMS: [&str; 8] = ["small", "green", "cruel", "square", "hot", "loud", "old", "smooth"];
/// Binary relations: the singular and the plural form.
const RELATIONS: [(&str, &str); 2] = [("likes", "like"), ("sees", "see")];
const ENTITIES: u32 = 3;
const X: Term = Term::Var(0);

/// How the statement is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sampling {
    Natural,
    Balanced,
}

/// What a draw states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Variant {
    Plain,
    Negated,
    Weakened,
    Antonym,
}

/// A rule-base item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicItem {
    pub text: String,
    pub theory: Theory,
    pub world: World,
    pub statement: Literal,
    /// The exact engine's answer, and the depth of its proof if it has one.
    pub answer: Answer,
    pub depth: Option<u32>,
    pub template: usize,
}

fn unary(positive: bool, p: usize, t: Term) -> Literal {
    Literal { positive, atom: Atom { predicate: p as u32, args: vec![t] } }
}

fn antonym(positive: bool, p: usize, t: Term) -> Literal {
    unary(positive, ATTRIBUTES.len() + RELATIONS.len() + p, t)
}

fn binary(positive: bool, r: usize, a: Term, b: Term) -> Literal {
    Literal { positive, atom: Atom { predicate: (ATTRIBUTES.len() + r) as u32, args: vec![a, b] } }
}

/// Draws an item whose planted chain has `depth` rules (at most 7).
pub fn logic_item(g: &mut Seeded, depth: usize, world: World, sampling: Sampling, templates: Templates) -> Option<LogicItem> {
    build(g, depth, world, sampling, templates, Variant::Plain, false)
}

/// The plain item of a draw and its `variant`; `None` if the draw has no
/// rule to weaken, asks an antonym under the closed world, or its theory is
/// not stratified.
pub fn logic_pair(g: &mut Seeded, depth: usize, world: World, sampling: Sampling, templates: Templates, variant: Variant) -> Option<(LogicItem, LogicItem)> {
    if variant == Variant::Antonym && world == World::Closed {
        return None;
    }
    let mut twin = g.clone();
    let declared = variant == Variant::Antonym;
    Some((build(g, depth, world, sampling, templates, Variant::Plain, declared)?, build(&mut twin, depth, world, sampling, templates, variant, declared)?))
}

/// With `declared`, the theory declares the chain's end and one more
/// attribute disjoint from their antonyms.
fn build(g: &mut Seeded, depth: usize, world: World, sampling: Sampling, templates: Templates, variant: Variant, declared: bool) -> Option<LogicItem> {
    let mut chain: Vec<usize> = (0..ATTRIBUTES.len()).collect();
    for i in (1..chain.len()).rev() {
        chain.swap(i, g.below(i as u64 + 1) as usize);
    }
    let chain = &chain[..=depth.min(ATTRIBUTES.len() - 1)];
    let other = |g: &mut Seeded| 1 + g.below(u64::from(ENTITIES) - 1) as u32;
    let (asked, negative_end) = match sampling {
        Sampling::Natural => (g.below(u64::from(ENTITIES)) as u32, world == World::Open && g.chance(0.5)),
        Sampling::Balanced => {
            let classes: &[Answer] = if world == World::Open { &[Answer::True, Answer::False, Answer::Unknown] } else { &[Answer::True, Answer::False] };
            match (*g.pick(classes), world) {
                (Answer::True, _) => (0, false),
                (Answer::False, World::Open) => (0, true),
                _ => (other(g), false),
            }
        }
    };
    let mut facts = vec![unary(true, chain[0], Term::Const(0))];
    let mut rules = Vec::new();
    for (i, w) in chain.windows(2).enumerate() {
        let mut body = vec![unary(true, w[0], X)];
        if g.chance(0.4) {
            // A second condition that the planted entity meets.
            let r = g.below(RELATIONS.len() as u64) as usize;
            let partner = Term::Const(other(g));
            body.push(binary(true, r, X, partner));
            facts.push(binary(true, r, Term::Const(0), partner));
        }
        let last = i + 2 == chain.len();
        rules.push(Rule { head: unary(!(last && negative_end), w[1], X), body });
    }
    let planted = rules.len();
    // Distractors: facts about the other entities and rules that do not fire on the chain.
    for _ in 0..2 + g.below(3) {
        let e = Term::Const(other(g));
        let p = g.below(ATTRIBUTES.len() as u64) as usize;
        if !chain.contains(&p) {
            facts.push(unary(world == World::Closed || g.chance(0.7), p, e));
        }
    }
    for _ in 0..1 + g.below(3) {
        let (a, b) = (g.below(ATTRIBUTES.len() as u64) as usize, g.below(ATTRIBUTES.len() as u64) as usize);
        if a != b && !chain.contains(&b) {
            let negated = world == World::Open && g.chance(0.3);
            rules.push(Rule { head: unary(!negated, b, X), body: vec![unary(true, a, X), unary(world == World::Open || g.chance(0.7), *g.pick(chain), X)] });
        }
    }
    let end = *chain.last().expect("a chain has an end");
    if declared {
        let more = (end + 1 + g.below(ATTRIBUTES.len() as u64 - 1) as usize) % ATTRIBUTES.len();
        for p in [end, more] {
            rules.push(Rule { head: antonym(false, p, X), body: vec![unary(true, p, X)] });
            rules.push(Rule { head: unary(false, p, X), body: vec![antonym(true, p, X)] });
        }
    }
    facts.sort();
    facts.dedup();
    let weak = match variant {
        Variant::Weakened if planted == 0 => return None,
        Variant::Weakened => planted.checked_sub(1).map(|at| (at, rules.remove(at))),
        _ => None,
    };
    let theory = Theory { facts, rules };
    let statement = match variant {
        Variant::Antonym => antonym(true, end, Term::Const(asked)),
        _ => unary(variant != Variant::Negated, end, Term::Const(asked)),
    };
    let verdict = close(&theory, world, 1 << 20).ok()?.answer(&statement)?;
    let depth = verdict.proofs.first().and_then(|p| p.depth());
    let template = templates.draw(g, 4);
    let names: Vec<String> = (0..ENTITIES).map(|_| name(g)).collect();
    let text = render(g, &theory, weak.as_ref().map(|(at, r)| (*at, r)), &statement, &names, template);
    Some(LogicItem { text, theory, world, statement, answer: verdict.answer, depth, template })
}

fn phrase(l: &Literal, names: &[String], plural: bool) -> String {
    let arg = |i: usize| match l.atom.args[i] {
        Term::Const(c) => names[c as usize].clone(),
        Term::Var(_) => String::new(),
    };
    let p = l.atom.predicate as usize;
    let word = if p < ATTRIBUTES.len() { Some(ATTRIBUTES[p]) } else { p.checked_sub(ATTRIBUTES.len() + RELATIONS.len()).map(|a| ANTONYMS[a]) };
    let relation = || RELATIONS[p - ATTRIBUTES.len()];
    match (word, l.positive, plural) {
        (Some(w), true, false) => format!("is {w}"),
        (Some(w), false, false) => format!("is not {w}"),
        (Some(w), true, true) => format!("are {w}"),
        (Some(w), false, true) => format!("are not {w}"),
        (None, true, false) => format!("{} {}", relation().0, arg(1)),
        (None, true, true) => format!("{} {}", relation().1, arg(1)),
        (None, false, false) => format!("does not {} {}", relation().1, arg(1)),
        (None, false, true) => format!("do not {} {}", relation().1, arg(1)),
    }
}

/// The facts and rules in a shuffled order; a weakened rule keeps the place
/// of the rule it replaces, so a pair differs in that sentence only.
fn render(g: &mut Seeded, theory: &Theory, weak: Option<(usize, &Rule)>, statement: &Literal, names: &[String], template: usize) -> String {
    let subject = |l: &Literal| match l.atom.args[0] {
        Term::Const(c) => names[c as usize].clone(),
        Term::Var(_) => "someone".to_string(),
    };
    let mut lines: Vec<String> = theory.facts.iter().map(|f| format!("{} {}.", subject(f), phrase(f, names, false))).collect();
    for r in &theory.rules {
        let body: Vec<String> = r.body.iter().map(|l| phrase(l, names, false)).collect();
        let body = body.join(" and ");
        lines.push(match template {
            0 => format!("If someone {body} then they {}.", phrase(&r.head, names, true)),
            1 => format!("Anyone who {body} {}.", phrase(&r.head, names, false)),
            2 => format!("Everyone who {body} {}.", phrase(&r.head, names, false)),
            _ => format!("Whoever {body} {}.", phrase(&r.head, names, false)),
        });
    }
    if let Some((at, r)) = weak {
        let body: Vec<String> = r.body.iter().map(|l| phrase(l, names, true)).collect();
        lines.insert(theory.facts.len() + at, format!("Some people who {} {}.", body.join(" and "), phrase(&r.head, names, true)));
    }
    for i in (1..lines.len()).rev() {
        lines.swap(i, g.below(i as u64 + 1) as usize);
    }
    format!("{} Statement: {} {}.", lines.join(" "), subject(statement), phrase(statement, names, false))
}
