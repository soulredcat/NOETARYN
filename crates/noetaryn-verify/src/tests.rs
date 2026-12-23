// SPDX-License-Identifier: Apache-2.0
//! Each engine against an independent brute-force oracle, and each
//! certificate against tampered copies.

use crate::argue::{Framework, Label};
use crate::arith::{check, replay, Claim, Expr, Op, Rational, Relation, Undecided};
use crate::logic::{certifies, encode, entails, Entailment, Formula, Step, MAX_VARIABLES};
use crate::time::{compare, relation, Allen, Interval, Standing, Validity};
use crate::world::Seeded;

fn num(n: i128) -> Expr {
    Expr::Num(Rational::integer(n).unwrap())
}

fn apply(op: Op, a: Expr, b: Expr) -> Expr {
    Expr::Apply(op, Box::new(a), Box::new(b))
}

#[test]
fn rationals_are_kept_in_lowest_terms() {
    let r = Rational::new(6, -4).unwrap();
    assert_eq!((r.numerator(), r.denominator()), (-3, 2));
    assert_eq!(Rational::new(0, -7).unwrap(), Rational::integer(0).unwrap());
    assert!(Rational::new(1, 0).is_none());
    assert!(Rational::new(i128::MIN, 1).is_none());
}

#[test]
fn arithmetic_claims_are_decided_exactly() {
    // 1/3 + 1/6 = 1/2, which binary floating point cannot represent.
    let third = Expr::Num(Rational::new(1, 3).unwrap());
    let sixth = Expr::Num(Rational::new(1, 6).unwrap());
    let half = Expr::Num(Rational::new(1, 2).unwrap());
    let claim = Claim { left: apply(Op::Add, third, sixth), relation: Relation::Eq, right: half };
    let verdict = check(&claim);
    assert_eq!(verdict.outcome, Ok(true));
    assert!(replay(&claim, &verdict));
    let wrong = Claim { relation: Relation::Lt, ..claim };
    assert_eq!(check(&wrong).outcome, Ok(false));
}

#[test]
fn undecidable_arithmetic_is_unknown_not_guessed() {
    let zero_division = Claim { left: apply(Op::Div, num(1), apply(Op::Sub, num(2), num(2))), relation: Relation::Eq, right: num(0) };
    assert_eq!(check(&zero_division).outcome, Err(Undecided::DivisionByZero));
    let big = num(i128::MAX / 2 + 1);
    let overflow = Claim { left: apply(Op::Mul, big.clone(), big), relation: Relation::Gt, right: num(0) };
    let verdict = check(&overflow);
    assert_eq!(verdict.outcome, Err(Undecided::Overflow));
    assert!(replay(&overflow, &verdict));
}

#[test]
fn arithmetic_agrees_with_unreduced_fractions() {
    // The oracle keeps fractions unreduced in i128, safe for small operands.
    fn oracle(e: &Expr) -> Option<(i128, i128)> {
        match e {
            Expr::Num(r) => Some((r.numerator(), r.denominator())),
            Expr::Apply(op, a, b) => {
                let ((p, q), (r, s)) = (oracle(a)?, oracle(b)?);
                let (n, d) = match op {
                    Op::Add => (p * s + r * q, q * s),
                    Op::Sub => (p * s - r * q, q * s),
                    Op::Mul => (p * r, q * s),
                    Op::Div if r == 0 => return None,
                    Op::Div => (p * s, q * r),
                };
                Some(if d < 0 { (-n, -d) } else { (n, d) })
            }
        }
    }
    fn random(g: &mut Seeded, depth: u32) -> Expr {
        if depth == 0 || g.below(3) == 0 {
            return Expr::Num(Rational::new(g.below(19) as i128 - 9, g.below(5) as i128 + 1).unwrap());
        }
        let op = [Op::Add, Op::Sub, Op::Mul, Op::Div][g.below(4) as usize];
        apply(op, random(g, depth - 1), random(g, depth - 1))
    }
    let mut g = Seeded::new(11);
    for _ in 0..2000 {
        let (a, b) = (random(&mut g, 3), random(&mut g, 3));
        let relation = [Relation::Eq, Relation::Ne, Relation::Lt, Relation::Le, Relation::Gt, Relation::Ge][g.below(6) as usize];
        let claim = Claim { left: a.clone(), relation, right: b.clone() };
        let verdict = check(&claim);
        assert!(replay(&claim, &verdict));
        match (oracle(&a), oracle(&b)) {
            (Some((p, q)), Some((r, s))) => {
                let order = (p * s).cmp(&(r * q));
                let want = match relation {
                    Relation::Eq => order.is_eq(),
                    Relation::Ne => order.is_ne(),
                    Relation::Lt => order.is_lt(),
                    Relation::Le => order.is_le(),
                    Relation::Gt => order.is_gt(),
                    Relation::Ge => order.is_ge(),
                };
                assert_eq!(verdict.outcome, Ok(want));
            }
            _ => assert_eq!(verdict.outcome, Err(Undecided::DivisionByZero)),
        }
    }
}

#[test]
fn tampered_arithmetic_traces_are_rejected() {
    let claim = Claim { left: apply(Op::Mul, apply(Op::Add, num(2), num(3)), num(4)), relation: Relation::Eq, right: num(20) };
    let verdict = check(&claim);
    assert!(replay(&claim, &verdict));
    let mut flipped = verdict.clone();
    flipped.outcome = Ok(false);
    assert!(!replay(&claim, &flipped));
    let mut forged = verdict.clone();
    forged.steps[0].result = Rational::integer(6).unwrap();
    assert!(!replay(&claim, &forged));
    let mut short = verdict.clone();
    short.steps.pop();
    assert!(!replay(&claim, &short));
    let mut long = verdict.clone();
    long.steps.push(verdict.steps[0]);
    assert!(!replay(&claim, &long));
}

#[test]
fn allen_relations_match_their_endpoint_definitions() {
    // Bounded intervals over a small range, plus unbounded ones.
    let mut all = Vec::new();
    for s in 0..6 {
        for e in s + 1..7 {
            all.push(Interval::new(s, Some(e)).unwrap());
        }
        all.push(Interval::new(s, None).unwrap());
    }
    let end = |i: &Interval| i.end().unwrap_or(i64::MAX);
    for a in &all {
        for b in &all {
            let (s1, e1, s2, e2) = (a.start(), end(a), b.start(), end(b));
            let want = if e1 < s2 {
                Allen::Before
            } else if e1 == s2 {
                Allen::Meets
            } else if e2 < s1 {
                Allen::After
            } else if e2 == s1 {
                Allen::MetBy
            } else if (s1, e1) == (s2, e2) {
                Allen::Equals
            } else if s1 == s2 {
                if e1 < e2 { Allen::Starts } else { Allen::StartedBy }
            } else if e1 == e2 {
                if s1 > s2 { Allen::Finishes } else { Allen::FinishedBy }
            } else if s1 > s2 && e1 < e2 {
                Allen::During
            } else if s1 < s2 && e1 > e2 {
                Allen::Contains
            } else if s1 < s2 {
                Allen::Overlaps
            } else {
                Allen::OverlappedBy
            };
            assert_eq!(relation(a, b), want, "{a:?} {b:?}");
            assert_eq!(relation(b, a), want.converse());
            assert_eq!(a.overlaps(b), !matches!(want, Allen::Before | Allen::Meets | Allen::After | Allen::MetBy));
        }
    }
    assert!(Interval::new(3, Some(3)).is_none());
}

#[test]
fn containment_overlap_and_stored_bounds_match_their_definitions() {
    let mut all = Vec::new();
    for s in -2..4 {
        all.extend((s + 1..5).map(|e| Interval::new(s, Some(e)).unwrap()));
        all.push(Interval::new(s, None).unwrap());
    }
    all.push(Interval::new(i64::MIN, Some(1)).unwrap());
    for a in &all {
        for t in -4..8 {
            assert_eq!(a.contains(t), a.start() <= t && a.end().is_none_or(|e| t < e), "{a:?} {t}");
        }
        for b in &all {
            // Every interval here starts below 4 and holds a point below 8.
            assert_eq!(a.overlaps(b), (-4..8).any(|t| a.contains(t) && b.contains(t)), "{a:?} {b:?}");
        }
    }
    assert_eq!(Interval::of_unix_ms(None, None), Some(Interval::ALWAYS));
    assert!(all.iter().all(|a| a.overlaps(&Interval::ALWAYS)) && Interval::ALWAYS.contains(i64::MIN));
    assert_eq!(Interval::of_unix_ms(None, Some(0)), Interval::new(i64::MIN, Some(0)));
    assert_eq!(Interval::of_unix_ms(Some(5), Some(9)), Interval::new(5, Some(9)));
    assert_eq!(Interval::of_unix_ms(Some(9), Some(9)), None);
    assert_eq!(Interval::of_unix_ms(Some(u64::MAX), None), None);
    assert_eq!(Interval::of_unix_ms(None, Some(u64::MAX)), None);
}

#[test]
fn temporal_standing_separates_conflict_succession_and_context() {
    let at = |scope: &str, s, e| Validity { scope: scope.to_string(), interval: Interval::new(s, e).unwrap() };
    assert_eq!(compare(&at("x", 0, Some(10)), &at("x", 5, None), false).0, Standing::Contradiction);
    assert_eq!(compare(&at("x", 0, Some(10)), &at("x", 10, None), false).0, Standing::Succession { first_is_earlier: true });
    assert_eq!(compare(&at("x", 10, None), &at("x", 0, Some(10)), false).0, Standing::Succession { first_is_earlier: false });
    assert_eq!(compare(&at("x", 0, None), &at("y", 0, None), false).0, Standing::DifferentContext);
    assert_eq!(compare(&at("x", 0, None), &at("x", 3, Some(4)), true), (Standing::Agree, Allen::Contains));
}

#[test]
fn grounded_labels_of_known_frameworks() {
    use Label::*;
    let f = |n, attacks: &[(usize, usize)]| Framework { arguments: n, attacks: attacks.to_vec() }.grounded();
    assert_eq!(f(3, &[(0, 1), (1, 2)]), Some(vec![In, Out, In]));
    assert_eq!(f(2, &[(0, 1), (1, 0)]), Some(vec![Undecided, Undecided]));
    assert_eq!(f(3, &[(0, 1), (1, 2), (2, 0)]), Some(vec![Undecided; 3]));
    assert_eq!(f(2, &[(0, 0), (0, 1)]), Some(vec![Undecided, Undecided]));
    assert_eq!(f(1, &[(0, 1)]), None);
}

#[test]
fn grounded_is_the_least_complete_labelling() {
    let mut g = Seeded::new(7);
    for _ in 0..300 {
        let n = 1 + g.below(6) as usize;
        let attacks: Vec<_> = (0..g.below(10)).map(|_| (g.below(n as u64) as usize, g.below(n as u64) as usize)).collect();
        let framework = Framework { arguments: n, attacks: attacks.clone() };
        let grounded = framework.grounded().unwrap();
        // Every complete labelling, by brute force over all 3^n labellings.
        let complete = |l: &[Label]| {
            (0..n).all(|x| {
                let attackers: Vec<_> = attacks.iter().filter(|&&(_, b)| b == x).map(|&(a, _)| l[a]).collect();
                let all_out = attackers.iter().all(|&a| a == Label::Out);
                let some_in = attackers.contains(&Label::In);
                (l[x] == Label::In) == all_out && (l[x] == Label::Out) == some_in
            })
        };
        assert!(complete(&grounded));
        for code in 0..3usize.pow(n as u32) {
            let l: Vec<_> = (0..n).map(|x| [Label::In, Label::Out, Label::Undecided][code / 3usize.pow(x as u32) % 3]).collect();
            if complete(&l) {
                assert!((0..n).all(|x| grounded[x] != Label::In || l[x] == Label::In));
            }
        }
    }
}

fn var(v: u32) -> Formula {
    Formula::Var(v)
}

fn not(f: Formula) -> Formula {
    Formula::Not(Box::new(f))
}

fn implies(a: Formula, b: Formula) -> Formula {
    Formula::Implies(Box::new(a), Box::new(b))
}

#[test]
fn entailments_of_known_arguments() {
    let modus_ponens = entails(&[var(0), implies(var(0), var(1))], &var(1), 1000);
    assert!(matches!(modus_ponens, Entailment::Entailed(_)));
    assert!(certifies(&[var(0), implies(var(0), var(1))], &var(1), &modus_ponens));
    let affirming = entails(&[var(1), implies(var(0), var(1))], &var(0), 1000);
    assert_eq!(affirming, Entailment::Countermodel(vec![false, true]));
    let excluded_middle = Formula::Or(vec![var(0), not(var(0))]);
    assert!(certifies(&[], &excluded_middle, &entails(&[], &excluded_middle, 1000)));
    let explosion = [var(0), not(var(0))];
    assert!(certifies(&explosion, &var(5), &entails(&explosion, &var(5), 1000)));
    assert_eq!(entails(&[var(0)], &var(1), 0), Entailment::Unknown);
    assert!(!certifies(&[var(0)], &var(1), &Entailment::Unknown));
    assert_eq!(entails(&[var(MAX_VARIABLES)], &var(0), 1000), Entailment::Unknown);
}

#[test]
fn entailment_agrees_with_truth_tables_and_certifies() {
    fn random(g: &mut Seeded, vars: u32, depth: u32) -> Formula {
        if depth == 0 || g.below(4) == 0 {
            return var(g.below(vars as u64) as u32);
        }
        let choice = g.below(5);
        let mut sub = || random(g, vars, depth - 1);
        match choice {
            0 => not(sub()),
            1 => Formula::And((0..1 + depth).map(|_| sub()).collect()),
            2 => Formula::Or((0..1 + depth).map(|_| sub()).collect()),
            3 => implies(sub(), sub()),
            _ => Formula::Iff(Box::new(sub()), Box::new(sub())),
        }
    }
    let mut g = Seeded::new(3);
    let (mut entailed, mut refuted) = (0, 0);
    for _ in 0..600 {
        let vars = 1 + g.below(6) as u32;
        let premises: Vec<_> = (0..g.below(4)).map(|_| random(&mut g, vars, 3)).collect();
        let conclusion = random(&mut g, vars, 3);
        let users = premises.iter().chain([&conclusion]).map(Formula::variables).max().unwrap();
        let want = (0..1u32 << users).all(|bits| {
            let model: Vec<bool> = (0..users).map(|v| bits >> v & 1 == 1).collect();
            !premises.iter().all(|p| p.evaluate(&model)) || conclusion.evaluate(&model)
        });
        let verdict = entails(&premises, &conclusion, 1 << 20);
        assert_eq!(matches!(verdict, Entailment::Entailed(_)), want);
        assert!(matches!(verdict, Entailment::Entailed(_) | Entailment::Countermodel(_)));
        assert!(certifies(&premises, &conclusion, &verdict));
        if want { entailed += 1 } else { refuted += 1 }
    }
    assert!(entailed > 50 && refuted > 50, "{entailed} {refuted}");
}

#[test]
fn tampered_certificates_are_rejected() {
    let premises = [implies(var(0), var(1)), implies(var(1), var(2)), var(0)];
    let Entailment::Entailed(proof) = entails(&premises, &var(2), 1000) else { panic!("transitivity is entailed") };
    assert!(certifies(&premises, &var(2), &Entailment::Entailed(proof.clone())));
    // The premises are satisfiable, so the refutation uses the negated
    // conclusion and proves nothing about another one.
    assert!(!certifies(&premises, &var(1), &Entailment::Entailed(proof.clone())));
    for at in 0..proof.steps.len() {
        let mut forged = proof.clone();
        forged.steps[at] = match forged.steps[at] {
            Step::Input(i) => Step::Input(i + 100),
            Step::Resolve { left, right, pivot } => Step::Resolve { left, right, pivot: pivot + 1 },
        };
        assert!(!certifies(&premises, &var(2), &Entailment::Entailed(forged)));
    }
    let mut truncated = proof.clone();
    truncated.steps.pop();
    assert!(!certifies(&premises, &var(2), &Entailment::Entailed(truncated)));
    assert!(!certifies(&premises, &var(2), &Entailment::Countermodel(vec![true, true, true])));
}

#[test]
fn the_encoding_is_deterministic_and_equisatisfiable() {
    let f = Formula::Iff(Box::new(var(0)), Box::new(Formula::And(vec![var(1), not(var(2))])));
    let cnf = encode(std::slice::from_ref(&f)).unwrap();
    assert_eq!(encode(std::slice::from_ref(&f)).unwrap(), cnf);
    assert!(cnf.clauses.iter().all(|c| c.windows(2).all(|w| w[0] < w[1])));
    // Every model of the formula extends to a model of the clauses.
    for bits in 0..8u32 {
        let model: Vec<bool> = (0..3).map(|v| bits >> v & 1 == 1).collect();
        let fixed = Formula::And((0..3).map(|v| if model[v as usize] { var(v) } else { not(var(v)) }).collect());
        let verdict = entails(&[f.clone(), fixed.clone()], &Formula::Or(vec![]), 1000);
        assert_eq!(matches!(verdict, Entailment::Countermodel(_)), f.evaluate(&model));
    }
}
