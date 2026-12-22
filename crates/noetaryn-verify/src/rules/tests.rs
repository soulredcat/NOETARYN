// SPDX-License-Identifier: Apache-2.0
//! The rule engine against a naive layered oracle on random theories, known
//! ProofWriter-style cases, and tampered proofs.

use super::*;
use crate::world::Seeded;
use std::collections::BTreeSet;

fn lit(positive: bool, predicate: u32, args: &[Term]) -> Literal {
    Literal { positive, atom: Atom { predicate, args: args.to_vec() } }
}

const X: Term = Term::Var(0);
const Y: Term = Term::Var(1);
const BOB: Term = Term::Const(0);

/// Every ground substitution of `k` variables over `domain`, by counting.
fn substitutions(domain: &[u32], k: usize) -> Vec<Vec<u32>> {
    let n = domain.len();
    if k > 0 && n == 0 {
        return Vec::new();
    }
    (0..n.pow(k as u32)).map(|code| (0..k).map(|v| domain[code / n.pow((k - 1 - v) as u32) % n]).collect()).collect()
}

/// The oracle: the model by naive iteration per level, then each literal's
/// least depth as the first layer L_d that holds it, where L_d adds the heads
/// of instances whose premises are in L_{d-1}.
fn oracle(theory: &Theory, world: World, level: impl Fn(u32) -> u32) -> (BTreeSet<Literal>, Vec<BTreeSet<Literal>>) {
    let domain = theory.domain();
    let holds = |model: &BTreeSet<Literal>, closed_negation: &BTreeSet<Literal>, l: &Literal| {
        if world == World::Closed && !l.positive { !closed_negation.contains(&l.complement()) } else { model.contains(l) }
    };
    let mut model: BTreeSet<Literal> = theory.facts.iter().cloned().collect();
    let top = theory.rules.iter().map(|r| level(r.head.atom.predicate)).max().unwrap_or(0);
    for lvl in 0..=top {
        loop {
            let before = model.len();
            for rule in theory.rules.iter().filter(|r| level(r.head.atom.predicate) == lvl) {
                for s in substitutions(&domain, rule.variables() as usize) {
                    if rule.body.iter().all(|l| holds(&model, &model, &l.ground(&s).unwrap())) {
                        model.insert(rule.head.ground(&s).unwrap());
                    }
                }
            }
            if model.len() == before {
                break;
            }
        }
    }
    let mut layers = vec![theory.facts.iter().cloned().collect::<BTreeSet<_>>()];
    loop {
        let last = layers.last().unwrap().clone();
        let mut next = last.clone();
        for rule in &theory.rules {
            for s in substitutions(&domain, rule.variables() as usize) {
                if rule.body.iter().all(|l| holds(&last, &model, &l.ground(&s).unwrap())) {
                    next.insert(rule.head.ground(&s).unwrap());
                }
            }
        }
        if next.len() == last.len() {
            return (model, layers);
        }
        layers.push(next);
    }
}

fn random_theory(g: &mut Seeded, world: World) -> Theory {
    // Predicates 0..5 are unary and 5 is binary; predicate p sits at level p / 2.
    let term = |g: &mut Seeded| match g.below(4) {
        0 => Term::Const(g.below(3) as u32),
        1 => Y,
        _ => X,
    };
    let atom = |g: &mut Seeded, p: u32| Atom { predicate: p, args: (0..if p == 5 { 2 } else { 1 }).map(|_| term(g)).collect() };
    let mut rules = Vec::new();
    for _ in 0..1 + g.below(6) {
        let head = g.below(6) as u32;
        let body = (0..1 + g.below(3))
            .map(|_| {
                let negative = g.below(3) == 0 && (world == World::Open || head >= 2);
                let p = match (world, negative) {
                    (World::Open, _) => g.below(6) as u32,
                    (World::Closed, true) => g.below(head as u64 / 2 * 2) as u32,
                    (World::Closed, false) => g.below((head as u64 / 2 + 1) * 2) as u32,
                };
                Literal { positive: !negative, atom: atom(g, p) }
            })
            .collect();
        let positive = world == World::Closed || g.below(4) != 0;
        rules.push(Rule { head: Literal { positive, atom: atom(g, head) }, body });
    }
    let facts = (0..1 + g.below(5))
        .map(|_| {
            let p = g.below(6) as u32;
            let args = (0..if p == 5 { 2 } else { 1 }).map(|_| Term::Const(g.below(3) as u32)).collect();
            Literal { positive: world == World::Closed || g.below(4) != 0, atom: Atom { predicate: p, args } }
        })
        .collect();
    Theory { facts, rules }
}

#[test]
fn closure_agrees_with_the_layered_oracle() {
    let mut g = Seeded::new(5);
    let mut answers = BTreeSet::new();
    for case in 0..400 {
        let world = if case % 2 == 0 { World::Closed } else { World::Open };
        let theory = random_theory(&mut g, world);
        let closure = close(&theory, world, 1 << 20).unwrap();
        let (model, layers) = oracle(&theory, world, |p| if world == World::Closed { p / 2 } else { 0 });
        for p in 0..6u32 {
            for s in substitutions(&[0, 1, 2], if p == 5 { 2 } else { 1 }) {
                let args: Vec<Term> = s.iter().map(|&c| Term::Const(c)).collect();
                for positive in [true, false] {
                    let query = lit(positive, p, &args);
                    let verdict = closure.answer(&query).unwrap();
                    let atom = lit(true, p, &args);
                    let want = match world {
                        World::Closed => if model.contains(&atom) == positive { Answer::True } else { Answer::False },
                        World::Open => match (model.contains(&query), model.contains(&query.complement())) {
                            (true, true) => Answer::Inconsistent,
                            (true, false) => Answer::True,
                            (false, true) => Answer::False,
                            (false, false) => Answer::Unknown,
                        },
                    };
                    assert_eq!(verdict.answer, want, "{theory:?} {query:?}");
                    for proof in &verdict.proofs {
                        let concluded = proof.conclusion().unwrap();
                        let least = layers.iter().position(|layer| layer.contains(concluded)).unwrap() as u32;
                        assert_eq!(proof.depth(), Some(least));
                    }
                    assert!(certifies(&theory, world, &query, &verdict, 1 << 20));
                    answers.insert((world == World::Closed, format!("{want:?}")));
                }
            }
        }
    }
    // Both worlds produced every answer they can give.
    assert_eq!(answers.len(), 6, "{answers:?}");
}

#[test]
fn a_proofwriter_style_theory() {
    let (big, red, kind) = (0, 1, 2);
    let rule = Rule { head: lit(true, kind, &[X]), body: vec![lit(true, big, &[X]), lit(false, red, &[X])] };
    let closed = Theory { facts: vec![lit(true, big, &[BOB])], rules: vec![rule.clone()] };
    let verdict = close(&closed, World::Closed, 1000).unwrap().answer(&lit(true, kind, &[BOB])).unwrap();
    assert_eq!((verdict.answer, verdict.proofs[0].depth()), (Answer::True, Some(1)));
    // The open world needs the negation stated.
    let open = Theory { facts: closed.facts.clone(), rules: vec![rule.clone()] };
    assert_eq!(close(&open, World::Open, 1000).unwrap().answer(&lit(true, kind, &[BOB])).unwrap().answer, Answer::Unknown);
    let stated = Theory { facts: vec![lit(true, big, &[BOB]), lit(false, red, &[BOB])], rules: vec![rule] };
    let verdict = close(&stated, World::Open, 1000).unwrap().answer(&lit(true, kind, &[BOB])).unwrap();
    assert_eq!(verdict.answer, Answer::True);
    assert!(certifies(&stated, World::Open, &lit(true, kind, &[BOB]), &verdict, 1000));
}

#[test]
fn theories_outside_the_domain_are_refused() {
    let loop_through_negation = Theory {
        facts: vec![lit(true, 2, &[BOB])],
        rules: vec![
            Rule { head: lit(true, 0, &[X]), body: vec![lit(false, 1, &[X])] },
            Rule { head: lit(true, 1, &[X]), body: vec![lit(false, 0, &[X])] },
        ],
    };
    assert_eq!(close(&loop_through_negation, World::Closed, 1000).err(), Some(RuleError::NotStratified));
    assert!(close(&loop_through_negation, World::Open, 1000).is_ok());
    let negative_fact = Theory { facts: vec![lit(false, 0, &[BOB])], rules: Vec::new() };
    assert_eq!(close(&negative_fact, World::Closed, 1000).err(), Some(RuleError::NegativeConclusion));
    let arity = Theory { facts: vec![lit(true, 0, &[BOB]), lit(true, 0, &[BOB, BOB])], rules: Vec::new() };
    assert_eq!(close(&arity, World::Open, 1000).err(), Some(RuleError::Arity));
    let open_fact = Theory { facts: vec![lit(true, 0, &[X])], rules: Vec::new() };
    assert_eq!(close(&open_fact, World::Open, 1000).err(), Some(RuleError::NonGroundFact));
    let pairs = Theory { facts: vec![lit(true, 0, &[BOB]), lit(true, 0, &[Term::Const(1)])], rules: vec![Rule { head: lit(true, 1, &[X, Y]), body: vec![lit(true, 0, &[X]), lit(true, 0, &[Y])] }] };
    assert_eq!(close(&pairs, World::Closed, 3).err(), Some(RuleError::Exhausted));
    assert!(close(&pairs, World::Closed, 1000).unwrap().answer(&lit(true, 1, &[X, Y])).is_none());
}

#[test]
fn tampered_proofs_are_rejected() {
    // A chain of depth three: a(bob) -> b -> c -> d.
    let rules = (0..3).map(|p| Rule { head: lit(true, p + 1, &[X]), body: vec![lit(true, p, &[X])] }).collect();
    let theory = Theory { facts: vec![lit(true, 0, &[BOB]), lit(true, 0, &[Term::Const(1)])], rules };
    let query = lit(true, 3, &[BOB]);
    let verdict = close(&theory, World::Closed, 1000).unwrap().answer(&query).unwrap();
    assert_eq!(verdict.proofs[0].depth(), Some(3));
    assert!(certifies(&theory, World::Closed, &query, &verdict, 1000));
    let mut forged = verdict.clone();
    forged.proofs[0].steps[1].substitution = vec![1];
    assert!(!certifies(&theory, World::Closed, &query, &forged, 1000));
    let mut forged = verdict.clone();
    forged.proofs[0].steps[0].literal = lit(true, 0, &[Term::Const(2)]);
    assert!(!certifies(&theory, World::Closed, &query, &forged, 1000));
    let mut forged = verdict.clone();
    forged.answer = Answer::False;
    assert!(!certifies(&theory, World::Closed, &query, &forged, 1000));
    let mut forged = verdict;
    forged.proofs[0].steps.pop();
    assert!(!certifies(&theory, World::Closed, &query, &forged, 1000));
}
