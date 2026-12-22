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

/// Draws an item worded by one of `templates`, its standing drawn uniformly.
pub fn time_item(g: &mut Seeded, templates: Templates) -> TimeItem {
    let target = *g.pick(&TARGETS);
    let (role, subject) = (*g.pick(&ROLES), name(g));
    let scope = g.below(SCOPES.len() as u64) as usize;
    let other_scope = (scope + 1 + g.below(SCOPES.len() as u64 - 1) as usize) % SCOPES.len();
    let start = g.range(1950, 2010);
    let length = g.range(2, 12);
    let (holder, other) = (name(g), name(g));
    let first = Interval::new(start, Some(start + length)).expect("a positive length");
    let second = match target {
        Standing::Succession { .. } => Interval::new(start + length + g.range(0, 3), g.chance(0.5).then(|| start + length + g.range(4, 15))),
        _ => Interval::new(start + g.range(0, length - 1), g.chance(0.5).then(|| start + length + g.range(1, 10))),
    }
    .expect("a positive length");
    let second_scope = if target == Standing::DifferentContext { other_scope } else { scope };
    let same_holder = target == Standing::Agree;
    let a = Validity { scope: format!("{role} {} of {subject}", SCOPES[scope]), interval: first };
    let b = Validity { scope: format!("{role} {} of {subject}", SCOPES[second_scope]), interval: second };
    let (standing, _) = compare(&a, &b, same_holder);
    let template = templates.draw(g, 4);
    let second_holder = if same_holder { holder.clone() } else { other };
    let text = render(template, role, &subject, (SCOPES[scope], SCOPES[second_scope]), (&holder, &second_holder), first, second);
    TimeItem { text, first: a, second: b, same_holder, standing, template }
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
