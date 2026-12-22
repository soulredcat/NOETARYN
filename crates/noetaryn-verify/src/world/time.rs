// SPDX-License-Identifier: Apache-2.0
//! Temporal items: two statements about one functional role of one subject,
//! each with a scope and a validity interval in years. The verifier must
//! tell a contradiction (two holders at one time in one scope) from a
//! succession, from a different context and from agreement; the gold
//! standing comes from the exact interval engine.

use super::seeded::{name, Seeded};
use super::Templates;
use crate::time::{compare, Interval, Standing, Validity};
use serde::{Deserialize, Serialize};

/// A temporal item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeItem {
    pub text: String,
    pub first: Validity,
    pub second: Validity,
    pub same_holder: bool,
    /// The exact engine's standing of the first statement to the second.
    pub standing: Standing,
    pub template: usize,
}

const ROLES: [&str; 6] = ["mayor", "head coach", "chief editor", "lead architect", "chair", "director"];
const SCOPES: [&str; 6] = ["of the northern branch", "of the southern branch", "of the youth division", "of the senior division", "of the coastal office", "of the inland office"];

/// The standings an item is drawn for, uniformly.
const TARGETS: [Standing; 4] = [Standing::Contradiction, Standing::Succession { first_is_earlier: true }, Standing::DifferentContext, Standing::Agree];

/// One draw: everything an item states.
#[derive(Clone)]
struct Draw {
    role: &'static str,
    subject: String,
    scopes: (usize, usize),
    holders: (String, String),
    first: Interval,
    second: Interval,
    template: usize,
}

impl Draw {
    fn item(&self) -> TimeItem {
        let validity = |scope: usize, interval| Validity { scope: format!("{} {} of {}", self.role, SCOPES[scope], self.subject), interval };
        let (first, second) = (validity(self.scopes.0, self.first), validity(self.scopes.1, self.second));
        let same_holder = self.holders.0 == self.holders.1;
        let (standing, _) = compare(&first, &second, same_holder);
        let text = render(self.template, self.role, &self.subject, (SCOPES[self.scopes.0], SCOPES[self.scopes.1]), (&self.holders.0, &self.holders.1), self.first, self.second);
        TimeItem { text, first, second, same_holder, standing, template: self.template }
    }
}

fn other_name(g: &mut Seeded, not: &str) -> String {
    loop {
        let n = name(g);
        if n != not {
            return n;
        }
    }
}

fn draw(g: &mut Seeded, templates: Templates) -> Draw {
    let target = *g.pick(&TARGETS);
    let (role, subject) = (*g.pick(&ROLES), name(g));
    let scope = g.below(SCOPES.len() as u64) as usize;
    let other_scope = (scope + 1 + g.below(SCOPES.len() as u64 - 1) as usize) % SCOPES.len();
    let start = g.range(1950, 2010);
    let length = g.range(2, 12);
    let holder = name(g);
    let other = other_name(g, &holder);
    let first = Interval::new(start, Some(start + length)).expect("a positive length");
    let second = match target {
        Standing::Succession { .. } => Interval::new(start + length + g.range(0, 3), g.chance(0.5).then(|| start + length + g.range(4, 15))),
        _ => Interval::new(start + g.range(0, length - 1), g.chance(0.5).then(|| start + length + g.range(1, 10))),
    }
    .expect("a positive length");
    let second_scope = if target == Standing::DifferentContext { other_scope } else { scope };
    let second_holder = if target == Standing::Agree { holder.clone() } else { other };
    Draw { role, subject, scopes: (scope, second_scope), holders: (holder, second_holder), first, second, template: templates.draw(g, 4) }
}

/// Draws an item worded by one of `templates`, its standing drawn uniformly.
pub fn time_item(g: &mut Seeded, templates: Templates) -> TimeItem {
    draw(g, templates).item()
}

/// A contrastive pair: an item and the item that one edit turns into another
/// standing. A contradiction's second term moves to start where the first
/// ends (a succession), a succession's moves one year earlier (a
/// contradiction), a different context takes the first scope, and an
/// agreement takes another holder (both contradictions).
pub fn time_pair(g: &mut Seeded, templates: Templates) -> (TimeItem, TimeItem) {
    let d = draw(g, templates);
    let mut c = d.clone();
    let end = d.first.end().expect("first terms are bounded");
    match d.item().standing {
        Standing::Contradiction => c.second = Interval::new(end, d.second.end().map(|e| e.max(end + 1))).expect("a positive length"),
        Standing::Succession { .. } => c.second = Interval::new(end - 1, d.second.end()).expect("a positive length"),
        Standing::DifferentContext => c.scopes.1 = c.scopes.0,
        Standing::Agree => c.holders.1 = other_name(g, &d.holders.0),
    }
    (d.item(), c.item())
}

fn span(i: Interval, template: usize) -> String {
    match (i.end(), template % 2) {
        (Some(e), 0) => format!("from {} to {e}", i.start()),
        (Some(e), _) => format!("between {} and {e}", i.start()),
        (None, 0) => format!("from {} onwards", i.start()),
        (None, _) => format!("since {}", i.start()),
    }
}

fn render(template: usize, role: &str, subject: &str, scopes: (&str, &str), holders: (&str, &str), first: Interval, second: Interval) -> String {
    let (s1, s2) = (span(first, template), span(second, template));
    match template {
        0 | 1 => format!("{}, the {role} {} of {subject} was {}. {}, the {role} {} of {subject} was {}.", capital(&s1), scopes.0, holders.0, capital(&s2), scopes.1, holders.1),
        _ => format!("{} served as {role} {} of {subject} {s1}; {} served as {role} {} of {subject} {s2}.", holders.0, scopes.0, holders.1, scopes.1),
    }
}

fn capital(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_ascii_uppercase().to_string() + c.as_str()).unwrap_or_default()
}
