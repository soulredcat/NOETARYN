// SPDX-License-Identifier: Apache-2.0
//! Checking rule-base verdicts. A proof is replayed step by step against the
//! theory: each step must be one of its facts or an instance of one of its
//! rules, with every body literal that needs proof matched by an earlier
//! step. A closed-world negation, and an answer that rests on a failure to
//! derive, have no finite witness; they are checked against a closure that
//! the checker recomputes, which is deterministic.

use super::closure::{close, Answer, Closure, Proof, Verdict};
use super::theory::{Literal, Theory, World};

impl Proof {
    /// The literal the proof concludes.
    pub fn conclusion(&self) -> Option<&Literal> {
        self.steps.last().map(|s| &s.literal)
    }

    /// The depth of the conclusion: zero for a fact, else one more than the
    /// deepest premise; `None` for an empty proof.
    pub fn depth(&self) -> Option<u32> {
        let mut depth: Vec<u32> = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            let below = step.premises.iter().map(|&p| depth.get(p).copied()).collect::<Option<Vec<_>>>()?;
            depth.push(if step.rule.is_some() { 1 + below.into_iter().max().unwrap_or(0) } else { 0 });
        }
        depth.last().copied()
    }

    /// True if every step is a fact of `theory` or an instance of one of its
    /// rules whose premises are earlier steps, and every closed-world
    /// negation in a body is outside `closure`.
    pub fn replays(&self, theory: &Theory, world: World, closure: &Closure) -> bool {
        self.steps.iter().enumerate().all(|(at, step)| {
            if step.premises.iter().any(|&p| p >= at) {
                return false;
            }
            let Some(r) = step.rule else {
                return step.premises.is_empty() && theory.facts.contains(&step.literal);
            };
            let Some(rule) = theory.rules.get(r) else { return false };
            if step.substitution.len() != rule.variables() as usize || rule.head.ground(&step.substitution).as_ref() != Some(&step.literal) {
                return false;
            }
            let mut premises = step.premises.iter();
            rule.body.iter().all(|l| {
                let Some(g) = l.ground(&step.substitution) else { return false };
                if world == World::Closed && !g.positive {
                    !closure.derives(&g.complement())
                } else {
                    premises.next().is_some_and(|&p| self.steps[p].literal == g)
                }
            }) && premises.next().is_none()
        })
    }
}

/// True if `verdict` is the answer `theory` gives to `query` under `world`
/// within `budget`, and each of its proofs replays and concludes what the
/// answer claims.
pub fn certifies(theory: &Theory, world: World, query: &Literal, verdict: &Verdict, budget: u64) -> bool {
    let Ok(closure) = close(theory, world, budget) else { return false };
    let atom = Literal { positive: true, atom: query.atom.clone() };
    let expected: Vec<Literal> = match (verdict.answer, world) {
        (Answer::True, World::Closed) if !query.positive => Vec::new(),
        (Answer::False, World::Closed) if query.positive => Vec::new(),
        (Answer::False, World::Closed) => vec![atom],
        (Answer::True, _) => vec![query.clone()],
        (Answer::False, World::Open) => vec![query.complement()],
        (Answer::Inconsistent, _) => vec![query.clone(), query.complement()],
        (Answer::Unknown, _) => Vec::new(),
    };
    closure.answer(query).as_ref() == Some(verdict)
        && verdict.proofs.len() == expected.len()
        && verdict.proofs.iter().zip(&expected).all(|(p, l)| p.conclusion() == Some(l) && p.replays(theory, world, &closure))
}
