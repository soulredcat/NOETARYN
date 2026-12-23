// SPDX-License-Identifier: Apache-2.0
//! The arithmetic expression of a question: numbers with `+ - * / × ÷`,
//! the words plus, minus, times, `multiplied by` and `divided by`, and
//! parentheses. A question has an expression only if exactly one maximal
//! span of such tokens parses with at least one operation; otherwise
//! nothing is guessed. Its value comes from the exact engine, which says
//! when it cannot decide (an overflow or a division by zero).

use noetaryn_verify::arith::{value, Expr, Op, Rational, Undecided};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token {
    Num(Rational),
    Op(Op),
    Open,
    Close,
}

/// Deepest nesting of parentheses parsed.
const MAX_DEPTH: usize = 32;

/// A question's expression and its exact value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arithmetic {
    pub expression: Expr,
    pub value: Result<Rational, Undecided>,
}

/// `digits` or `digits.digits` as an exact rational.
fn number(text: &str) -> Option<Rational> {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    let scale = 10i128.checked_pow(u32::try_from(fraction.len()).ok()?)?;
    let digits: i128 = format!("{whole}{fraction}").parse().ok()?;
    Rational::new(digits, scale)
}

/// Tokens of `text`; `None` marks a break between arithmetic spans.
fn tokens(text: &str) -> Vec<Option<Token>> {
    let lower = text.to_lowercase();
    let (mut out, mut rest) = (Vec::new(), lower.as_str());
    while let Some(c) = rest.chars().next() {
        let width = c.len_utf8();
        if c.is_whitespace() {
            rest = &rest[width..];
        } else if c.is_ascii_digit() {
            let digits = |s: &str| s.find(|ch: char| !ch.is_ascii_digit()).unwrap_or(s.len());
            let mut end = digits(rest);
            if rest[end..].starts_with('.') && rest[end + 1..].starts_with(|ch: char| ch.is_ascii_digit()) {
                end += 1 + digits(&rest[end + 1..]);
            }
            out.push(number(&rest[..end]).map(Token::Num));
            rest = &rest[end..];
        } else if c.is_alphabetic() {
            let end = rest.find(|ch: char| !ch.is_alphabetic()).unwrap_or(rest.len());
            let word = &rest[..end];
            rest = &rest[end..];
            let by = rest.trim_start().strip_prefix("by").filter(|after| !after.starts_with(char::is_alphabetic));
            let op = match (word, by) {
                ("plus", _) => Some(Op::Add),
                ("minus", _) => Some(Op::Sub),
                ("times", _) => Some(Op::Mul),
                ("multiplied", Some(after)) | ("divided", Some(after)) => {
                    rest = after;
                    Some(if word == "multiplied" { Op::Mul } else { Op::Div })
                }
                _ => None,
            };
            out.push(op.map(Token::Op));
        } else {
            out.push(match c {
                '+' => Some(Token::Op(Op::Add)),
                '-' | '−' => Some(Token::Op(Op::Sub)),
                '*' | '×' => Some(Token::Op(Op::Mul)),
                '/' | '÷' => Some(Token::Op(Op::Div)),
                '(' => Some(Token::Open),
                ')' => Some(Token::Close),
                _ => None,
            });
            rest = &rest[width..];
        }
    }
    out
}

struct Parser<'a> {
    tokens: &'a [Token],
    at: usize,
    operations: usize,
}

impl Parser<'_> {
    fn binary(&mut self, ops: [Op; 2], depth: usize, next: fn(&mut Self, usize) -> Option<Expr>) -> Option<Expr> {
        let mut left = next(self, depth)?;
        while let Some(&Token::Op(op)) = self.tokens.get(self.at).filter(|t| matches!(t, Token::Op(o) if ops.contains(o))) {
            self.at += 1;
            let right = next(self, depth)?;
            left = Expr::Apply(op, Box::new(left), Box::new(right));
            self.operations += 1;
        }
        Some(left)
    }

    fn expr(&mut self, depth: usize) -> Option<Expr> {
        self.binary([Op::Add, Op::Sub], depth, Self::term)
    }

    fn term(&mut self, depth: usize) -> Option<Expr> {
        self.binary([Op::Mul, Op::Div], depth, Self::factor)
    }

    fn factor(&mut self, depth: usize) -> Option<Expr> {
        let token = *self.tokens.get(self.at)?;
        self.at += 1;
        match token {
            Token::Num(n) => Some(Expr::Num(n)),
            Token::Op(Op::Sub) if depth < MAX_DEPTH => {
                let inner = self.factor(depth + 1)?;
                Some(Expr::Apply(Op::Sub, Box::new(Expr::Num(Rational::integer(0)?)), Box::new(inner)))
            }
            Token::Open if depth < MAX_DEPTH => {
                let inner = self.expr(depth + 1)?;
                (self.tokens.get(self.at) == Some(&Token::Close)).then(|| self.at += 1)?;
                Some(inner)
            }
            _ => None,
        }
    }
}

/// The expression of a span, if all of it parses with an operation.
fn parse(span: &[Token]) -> Option<Expr> {
    let mut p = Parser { tokens: span, at: 0, operations: 0 };
    let expr = p.expr(0)?;
    (p.at == span.len() && p.operations > 0).then_some(expr)
}

/// The question's one arithmetic expression, valued exactly.
pub fn arithmetic(question: &str) -> Option<Arithmetic> {
    let tokens = tokens(question);
    let mut found = tokens.split(Option::is_none).filter_map(|span| parse(&span.iter().flatten().copied().collect::<Vec<_>>()));
    let expression = found.next()?;
    found.next().is_none().then(|| Arithmetic { value: value(&expression), expression })
}

/// The value a reply states last: a number, a negative number or `a / b`.
pub fn stated_value(reply: &str) -> Option<Rational> {
    let tokens = tokens(reply);
    let at = tokens.iter().rposition(|t| matches!(t, Some(Token::Num(_))))?;
    let Some(Token::Num(n)) = tokens[at] else { return None };
    let before = |k: usize| at.checked_sub(k).and_then(|i| tokens[i]);
    match (before(2), before(1)) {
        (Some(Token::Num(a)), Some(Token::Op(Op::Div))) => value(&Expr::Apply(Op::Div, Box::new(Expr::Num(a)), Box::new(Expr::Num(n)))).ok(),
        (left, Some(Token::Op(Op::Sub))) if !matches!(left, Some(Token::Num(_) | Token::Close)) => Rational::new(-n.numerator(), n.denominator()),
        _ => Some(n),
    }
}

/// `n` or `numerator/denominator` in lowest terms.
pub fn render(r: &Rational) -> String {
    match r.denominator() {
        1 => r.numerator().to_string(),
        d => format!("{}/{d}", r.numerator()),
    }
}
