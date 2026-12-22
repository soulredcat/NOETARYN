// SPDX-License-Identifier: Apache-2.0
//! Exact arithmetic claims. Numbers are rationals in lowest terms with a
//! positive denominator, and every operation is checked: a result outside
//! 128 bits or a division by zero makes the claim unknown, never rounded.
//! `check` evaluates both sides in post-order and records each operation;
//! `replay` re-walks the claim against that trace and recomputes every step,
//! so a stored verdict reproduces from its evidence alone.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// A rational number in lowest terms with a positive denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rational {
    num: i128,
    den: i128,
}

impl Rational {
    /// `num / den` in lowest terms; `None` for a zero denominator or a value
    /// that needs `i128::MIN`, whose magnitude has no positive counterpart.
    pub fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 || num == i128::MIN || den == i128::MIN {
            return None;
        }
        let g = gcd(num, den);
        let (num, den) = (num / g, den / g);
        Some(if den < 0 { Self { num: -num, den: -den } } else { Self { num, den } })
    }

    /// The integer `n`; `None` for `i128::MIN`.
    pub fn integer(n: i128) -> Option<Self> {
        Self::new(n, 1)
    }

    /// The numerator in lowest terms.
    pub fn numerator(&self) -> i128 {
        self.num
    }

    /// The positive denominator in lowest terms.
    pub fn denominator(&self) -> i128 {
        self.den
    }

    fn add(self, other: Self) -> Option<Self> {
        let g = gcd(self.den, other.den);
        let lcm = (self.den / g).checked_mul(other.den)?;
        let a = self.num.checked_mul(lcm / self.den)?;
        let c = other.num.checked_mul(lcm / other.den)?;
        Self::new(a.checked_add(c)?, lcm)
    }

    fn mul(self, other: Self) -> Option<Self> {
        let (g1, g2) = (gcd(self.num, other.den), gcd(other.num, self.den));
        Self::new((self.num / g1).checked_mul(other.num / g2)?, (self.den / g2).checked_mul(other.den / g1)?)
    }

    fn apply(self, op: Op, other: Self) -> Result<Self, Undecided> {
        let value = match op {
            Op::Add => self.add(other),
            Op::Sub => self.add(Self { num: -other.num, den: other.den }),
            Op::Mul => self.mul(other),
            Op::Div if other.num == 0 => return Err(Undecided::DivisionByZero),
            Op::Div => Self::new(other.den, other.num).and_then(|inverse| self.mul(inverse)),
        };
        value.ok_or(Undecided::Overflow)
    }

    /// The order of two rationals, from the sign of their difference.
    fn compare(self, other: Self) -> Result<Ordering, Undecided> {
        Ok(self.apply(Op::Sub, other)?.num.cmp(&0))
    }
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut x, mut y) = (a.unsigned_abs(), b.unsigned_abs());
    while y != 0 {
        (x, y) = (y, x % y);
    }
    // Both operands exclude i128::MIN, so the result fits; gcd(0, 0) is 1.
    if x == 0 { 1 } else { x as i128 }
}

/// An arithmetic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
}

/// An arithmetic expression.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Expr {
    Num(Rational),
    Apply(Op, Box<Expr>, Box<Expr>),
}

/// The relation a claim asserts between its two sides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Relation {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Relation {
    fn holds(self, order: Ordering) -> bool {
        match self {
            Relation::Eq => order == Ordering::Equal,
            Relation::Ne => order != Ordering::Equal,
            Relation::Lt => order == Ordering::Less,
            Relation::Le => order != Ordering::Greater,
            Relation::Gt => order == Ordering::Greater,
            Relation::Ge => order != Ordering::Less,
        }
    }
}

/// An arithmetic claim: `left relation right`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim {
    pub left: Expr,
    pub relation: Relation,
    pub right: Expr,
}

/// Why a claim could not be decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Undecided {
    Overflow,
    DivisionByZero,
}

/// One operation of a trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub op: Op,
    pub left: Rational,
    pub right: Rational,
    pub result: Rational,
}

/// The verdict on a claim: `Ok(truth)` or why it is undecided, with the
/// operations performed up to that point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Verdict {
    pub outcome: Result<bool, Undecided>,
    pub steps: Vec<Step>,
}

/// The exact value of an expression, or why it has none.
pub fn value(expr: &Expr) -> Result<Rational, Undecided> {
    evaluate(expr, &mut Vec::new())
}

/// Decides a claim exactly.
pub fn check(claim: &Claim) -> Verdict {
    let mut steps = Vec::new();
    let outcome = (|| {
        let left = evaluate(&claim.left, &mut steps)?;
        let right = evaluate(&claim.right, &mut steps)?;
        Ok(claim.relation.holds(left.compare(right)?))
    })();
    Verdict { outcome, steps }
}

fn evaluate(expr: &Expr, steps: &mut Vec<Step>) -> Result<Rational, Undecided> {
    match expr {
        Expr::Num(value) => Ok(*value),
        Expr::Apply(op, a, b) => {
            let (left, right) = (evaluate(a, steps)?, evaluate(b, steps)?);
            let result = left.apply(*op, right)?;
            steps.push(Step { op: *op, left, right, result });
            Ok(result)
        }
    }
}

/// True if `verdict` is exactly what the claim's evidence gives: every step
/// matches the operands the claim produces at that point and recomputes to
/// its recorded result, and the outcome follows.
pub fn replay(claim: &Claim, verdict: &Verdict) -> bool {
    let mut trace = verdict.steps.iter();
    let outcome = (|| -> Result<Option<bool>, Undecided> {
        let left = walk(&claim.left, &mut trace)?;
        let right = walk(&claim.right, &mut trace)?;
        let (Some(left), Some(right)) = (left, right) else {
            return Ok(None);
        };
        Ok(Some(claim.relation.holds(left.compare(right)?)))
    })();
    let complete = trace.next().is_none();
    match (outcome, verdict.outcome) {
        (Ok(Some(t)), Ok(v)) => complete && t == v,
        (Ok(None), _) => false,
        (Err(a), Err(b)) => complete && a == b,
        _ => false,
    }
}

/// Re-walks an expression against a trace: `Ok(None)` if the trace disagrees.
fn walk<'a>(expr: &Expr, trace: &mut impl Iterator<Item = &'a Step>) -> Result<Option<Rational>, Undecided> {
    match expr {
        Expr::Num(value) => Ok(Some(*value)),
        Expr::Apply(op, a, b) => {
            let (Some(left), Some(right)) = (walk(a, trace)?, walk(b, trace)?) else {
                return Ok(None);
            };
            let result = left.apply(*op, right)?;
            Ok(match trace.next() {
                Some(s) if *s == (Step { op: *op, left, right, result }) => Some(result),
                _ => None,
            })
        }
    }
}
