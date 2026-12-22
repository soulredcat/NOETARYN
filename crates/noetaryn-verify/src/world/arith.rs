// SPDX-License-Identifier: Apache-2.0
//! Arithmetic items: a claim `a op b = c`, or a chain of up to five
//! operations, about plain numbers or quantities with units. A false item
//! states a value off by one, with two adjacent digits swapped, or in
//! another unit without conversion. Each item carries its solver program
//! (quantities in their dimension's base unit) and its truth from the exact
//! engine. A negated pair states the same draw with and without negation,
//! so only the negation separates their truths.

use super::seeded::Seeded;
use super::Templates;
use crate::arith::{check, value, Claim, Expr, Op, Rational, Relation};
use serde::{Deserialize, Serialize};

/// How a false item departs from the true value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Flaw {
    None,
    OffByOne,
    SwappedDigits,
    ChangedUnit,
}

/// An arithmetic item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArithItem {
    pub text: String,
    /// The solver program.
    pub claim: Claim,
    /// The exact engine's verdict.
    pub truth: bool,
    pub flaw: Flaw,
    pub steps: usize,
    pub template: usize,
}

/// A unit: its symbol, its dimension, and its size in the base unit.
const UNITS: [(&str, usize, i128); 9] = [("mm", 0, 1), ("cm", 0, 10), ("m", 0, 1000), ("km", 0, 1_000_000), ("g", 1, 1), ("kg", 1, 1000), ("s", 2, 1), ("min", 2, 60), ("h", 2, 3600)];

fn num(n: i128) -> Expr {
    Expr::Num(Rational::integer(n).expect("small integers are rationals"))
}

/// The program of a quantity: its number times its unit's size.
fn quantity(n: i128, unit: Option<usize>) -> Expr {
    match unit {
        Some(u) => Expr::Apply(Op::Mul, Box::new(num(n)), Box::new(num(UNITS[u].2))),
        None => num(n),
    }
}

fn shown(n: i128, unit: Option<usize>) -> String {
    unit.map_or(n.to_string(), |u| format!("{n} {}", UNITS[u].0))
}

/// `n` with two adjacent distinct digits swapped, if it has them.
fn swapped(n: i128, g: &mut Seeded) -> Option<i128> {
    let mut digits: Vec<u8> = n.unsigned_abs().to_string().into_bytes();
    let pairs: Vec<usize> = (0..digits.len().saturating_sub(1)).filter(|&i| digits[i] != digits[i + 1] && (i > 0 || digits[i + 1] != b'0')).collect();
    if pairs.is_empty() {
        return None;
    }
    let i = *g.pick(&pairs);
    digits.swap(i, i + 1);
    let m: i128 = String::from_utf8(digits).ok()?.parse().ok()?;
    Some(if n < 0 { -m } else { m })
}

/// Draws an item of `steps` operations (1 to 5) worded by one of `templates`.
pub fn arith_item(g: &mut Seeded, steps: usize, templates: Templates) -> ArithItem {
    build(g, steps, templates, false)
}

/// An item and its negation, from one draw.
pub fn arith_negation(g: &mut Seeded, steps: usize, templates: Templates) -> (ArithItem, ArithItem) {
    let mut twin = g.clone();
    (build(g, steps, templates, false), build(&mut twin, steps, templates, true))
}

fn build(g: &mut Seeded, steps: usize, templates: Templates, negated: bool) -> ArithItem {
    let with_units = g.chance(0.3);
    let dimension = g.below(3) as usize;
    let of_dimension: Vec<usize> = (0..UNITS.len()).filter(|&u| UNITS[u].1 == dimension).collect();
    let unit = |g: &mut Seeded| with_units.then(|| *g.pick(&of_dimension));
    let start = (g.range(2, 99) as i128, unit(g));
    let mut program = quantity(start.0, start.1);
    let mut current = value(&program).expect("small quantities have values").numerator();
    let mut moves: Vec<(Op, i128, Option<usize>)> = Vec::new();
    for _ in 0..steps {
        let ops: &[Op] = if with_units { &[Op::Add, Op::Sub, Op::Mul] } else { &[Op::Add, Op::Sub, Op::Mul, Op::Div] };
        let mut op = *g.pick(ops);
        let divisors: Vec<i128> = (2..=9).filter(|d| current != 0 && current % d == 0).collect();
        if op == Op::Div && divisors.is_empty() {
            op = Op::Mul;
        }
        let (operand, u) = match op {
            Op::Add | Op::Sub => (g.range(1, 99) as i128, unit(g)),
            Op::Mul => (g.range(2, 9) as i128, None),
            Op::Div => (*g.pick(&divisors), None),
        };
        program = Expr::Apply(op, Box::new(program), Box::new(quantity(operand, u)));
        current = value(&program).expect("bounded chains do not overflow").numerator();
        moves.push((op, operand, u));
    }
    // The result in the smallest unit used, where every quantity is whole.
    let out = with_units.then(|| std::iter::once(start.1).chain(moves.iter().map(|m| m.2)).flatten().min_by_key(|&u| UNITS[u].2)).flatten();
    let exact = current / out.map_or(1, |u| UNITS[u].2);
    let mut flaws = vec![Flaw::OffByOne, Flaw::SwappedDigits];
    if with_units && exact != 0 {
        flaws.push(Flaw::ChangedUnit);
    }
    let flaw = if g.chance(0.5) { Flaw::None } else { *g.pick(&flaws) };
    let digits = if flaw == Flaw::SwappedDigits { swapped(exact, g) } else { None };
    let (stated, stated_unit, flaw) = match (flaw, digits) {
        (Flaw::None, _) => (exact, out, Flaw::None),
        (Flaw::SwappedDigits, Some(d)) => (d, out, flaw),
        (Flaw::ChangedUnit, _) => {
            let others: Vec<usize> = of_dimension.iter().copied().filter(|&u| Some(u) != out).collect();
            (exact, Some(*g.pick(&others)), flaw)
        }
        _ => (exact + if g.chance(0.5) { 1 } else { -1 }, out, Flaw::OffByOne),
    };
    let relation = if negated { Relation::Ne } else { Relation::Eq };
    let claim = Claim { left: program, relation, right: quantity(stated, stated_unit) };
    let truth = check(&claim).outcome == Ok(true);
    let template = templates.draw(g, 4);
    let text = render(template, start, &moves, &shown(stated, stated_unit), negated);
    ArithItem { text, claim, truth, flaw, steps, template }
}

fn render(template: usize, start: (i128, Option<usize>), moves: &[(Op, i128, Option<usize>)], result: &str, negated: bool) -> String {
    let not = if negated { " not" } else { "" };
    let first = shown(start.0, start.1);
    let word = |&(op, n, u): &(Op, i128, Option<usize>), gerund: bool| {
        let n = shown(n, u);
        match (op, gerund) {
            (Op::Add, false) => format!("add {n}"),
            (Op::Sub, false) => format!("subtract {n}"),
            (Op::Mul, false) => format!("multiply by {n}"),
            (Op::Div, false) => format!("divide by {n}"),
            (Op::Add, true) => format!("adding {n}"),
            (Op::Sub, true) => format!("subtracting {n}"),
            (Op::Mul, true) => format!("multiplying by {n}"),
            (Op::Div, true) => format!("dividing by {n}"),
        }
    };
    match template {
        0 => {
            let steps: Vec<String> = moves.iter().map(|m| format!("Then {}.", word(m, false))).collect();
            format!("Start with {first}. {} The result is{not} {result}.", steps.join(" "))
        }
        1 => {
            let symbol = |op| match op {
                Op::Add => "+",
                Op::Sub => "−",
                Op::Mul => "×",
                Op::Div => "÷",
            };
            let expr = moves.iter().fold(first, |acc, m| format!("({acc} {} {})", symbol(m.0), shown(m.1, m.2)));
            format!("{} {} {result}.", &expr[1..expr.len() - 1], if negated { "≠" } else { "=" })
        }
        2 => format!("Taking {first} and then {} {} {result}.", moves.iter().map(|m| word(m, true)).collect::<Vec<_>>().join(", then "), if negated { "does not give" } else { "gives" }),
        _ => format!("{result} is{not} what {first} becomes after {}.", moves.iter().map(|m| word(m, true)).collect::<Vec<_>>().join(" and then ")),
    }
}
