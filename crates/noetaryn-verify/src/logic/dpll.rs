// SPDX-License-Identifier: Apache-2.0
//! DPLL search with unit propagation (Davis, Logemann and Loveland, 1962)
//! that certifies both answers: a model, or a tree-resolution refutation
//! built while the search backtracks. Every node returns a clause that its
//! assignment falsifies. A conflict clause is resolved with the reasons of
//! the node's propagated literals, newest first, until only literals the
//! parent assigned remain. A decision whose literal the returned clause does
//! not use skips its other branch; otherwise the two branch clauses resolve
//! on the decision variable. At the root no literal is assigned, so the
//! clause is empty. The search keeps an explicit stack, so its depth is not
//! bounded by the thread's stack, and a node budget bounds its time.

use super::formula::Cnf;
use super::proof::{resolvent, Refutation, Step};

/// The outcome of a search.
pub(crate) enum Search {
    /// A model of every clause, by variable from one (index zero unused).
    Model(Vec<bool>),
    Refuted(Refutation),
    Exhausted,
}

/// A decision: the node's own propagations start at `mark`; `first` holds
/// the clause of the first branch once it has been refuted.
struct Frame {
    mark: usize,
    literal: i32,
    first: Option<usize>,
}

struct Solver<'a> {
    cnf: &'a Cnf,
    /// Per variable: 1 true, -1 false, 0 unassigned.
    value: Vec<i8>,
    /// Assigned literals in order, with the step of the clause that forced
    /// each, `None` for a decision.
    trail: Vec<(i32, Option<usize>)>,
    steps: Vec<Step>,
    /// The clause of each step.
    clauses: Vec<Vec<i32>>,
    /// The step of each input clause, once used.
    input: Vec<Option<usize>>,
}

/// Searches `cnf` for a model, visiting at most `budget` nodes.
pub(crate) fn solve(cnf: &Cnf, budget: u64) -> Search {
    let mut s = Solver {
        cnf,
        value: vec![0; cnf.variables as usize + 1],
        trail: Vec::new(),
        steps: Vec::new(),
        clauses: Vec::new(),
        input: vec![None; cnf.clauses.len()],
    };
    let (mut frames, mut mark, mut nodes) = (Vec::<Frame>::new(), 0, 0u64);
    'node: loop {
        nodes += 1;
        if nodes > budget {
            return Search::Exhausted;
        }
        let mut conflict = match s.propagate() {
            Some(c) => {
                let c = s.explain(c, mark);
                s.undo(mark);
                c
            }
            None => match s.pick() {
                None => return Search::Model(s.value.iter().map(|&v| v > 0).collect()),
                Some(literal) => {
                    frames.push(Frame { mark, literal, first: None });
                    s.assign(literal, None);
                    mark = s.trail.len();
                    continue 'node;
                }
            },
        };
        loop {
            let Some(frame) = frames.last_mut() else {
                return Search::Refuted(s.refutation(conflict));
            };
            s.undo(s.trail.len() - 1);
            let decided = if frame.first.is_none() { frame.literal } else { -frame.literal };
            if s.contains(conflict, -decided) {
                match frame.first {
                    None => {
                        frame.first = Some(conflict);
                        s.assign(-frame.literal, None);
                        mark = s.trail.len();
                        continue 'node;
                    }
                    Some(first) => conflict = s.resolve(first, conflict, frame.literal.unsigned_abs()),
                }
            }
            let parent = frame.mark;
            frames.pop();
            conflict = s.explain(conflict, parent);
            s.undo(parent);
        }
    }
}

impl Solver<'_> {
    fn truth(&self, literal: i32) -> i8 {
        let v = self.value[literal.unsigned_abs() as usize];
        if literal > 0 { v } else { -v }
    }

    fn assign(&mut self, literal: i32, reason: Option<usize>) {
        self.value[literal.unsigned_abs() as usize] = if literal > 0 { 1 } else { -1 };
        self.trail.push((literal, reason));
    }

    fn undo(&mut self, to: usize) {
        while self.trail.len() > to {
            let (literal, _) = self.trail.pop().expect("trail is longer than its mark");
            self.value[literal.unsigned_abs() as usize] = 0;
        }
    }

    fn contains(&self, step: usize, literal: i32) -> bool {
        self.clauses[step].binary_search(&literal).is_ok()
    }

    fn input_step(&mut self, i: usize) -> usize {
        if let Some(step) = self.input[i] {
            return step;
        }
        self.steps.push(Step::Input(i));
        self.clauses.push(self.cnf.clauses[i].clone());
        self.input[i] = Some(self.steps.len() - 1);
        self.steps.len() - 1
    }

    fn resolve(&mut self, left: usize, right: usize, pivot: u32) -> usize {
        let clause = resolvent(&self.clauses[left], &self.clauses[right], pivot).expect("the clashing pivot of a falsified clause and a reason");
        self.steps.push(Step::Resolve { left, right, pivot });
        self.clauses.push(clause);
        self.steps.len() - 1
    }

    /// Unit propagation to a fixed point: `Some(step)` of a falsified clause.
    fn propagate(&mut self) -> Option<usize> {
        let cnf = self.cnf;
        loop {
            let mut changed = false;
            for (i, clause) in cnf.clauses.iter().enumerate() {
                let (mut open, mut count) = (0, 0);
                if clause.iter().any(|&l| match self.truth(l) {
                    1 => true,
                    0 => {
                        (open, count) = (l, count + 1);
                        false
                    }
                    _ => false,
                }) {
                    continue;
                }
                match count {
                    0 => return Some(self.input_step(i)),
                    1 => {
                        let reason = self.input_step(i);
                        self.assign(open, Some(reason));
                        changed = true;
                    }
                    _ => {}
                }
            }
            if !changed {
                return None;
            }
        }
    }

    /// The first unassigned literal of the first clause not yet satisfied.
    fn pick(&self) -> Option<i32> {
        let open = |c: &&Vec<i32>| c.iter().all(|&l| self.truth(l) <= 0);
        self.cnf.clauses.iter().find(open).and_then(|c| c.iter().copied().find(|&l| self.truth(l) == 0))
    }

    /// Resolves `step` with the reasons of the literals propagated since
    /// `mark`, newest first, while it holds their negations.
    fn explain(&mut self, mut step: usize, mark: usize) -> usize {
        for at in (mark..self.trail.len()).rev() {
            if let (literal, Some(reason)) = self.trail[at] {
                if self.contains(step, -literal) {
                    step = self.resolve(step, reason, literal.unsigned_abs());
                }
            }
        }
        step
    }

    /// The steps that derive `last`, renumbered in order.
    fn refutation(&self, last: usize) -> Refutation {
        let mut used = vec![false; self.steps.len()];
        used[last] = true;
        for at in (0..=last).rev() {
            if let (true, Step::Resolve { left, right, .. }) = (used[at], self.steps[at]) {
                (used[left], used[right]) = (true, true);
            }
        }
        let mut index = vec![0; self.steps.len()];
        let mut steps = Vec::new();
        for at in (0..=last).filter(|&at| used[at]) {
            index[at] = steps.len();
            steps.push(match self.steps[at] {
                Step::Input(i) => Step::Input(i),
                Step::Resolve { left, right, pivot } => Step::Resolve { left: index[left], right: index[right], pivot },
            });
        }
        Refutation { steps }
    }
}
