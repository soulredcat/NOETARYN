// SPDX-License-Identifier: Apache-2.0
//! Validity in time. A claim holds over a half-open interval [start, end) of
//! integer time points, with no end while it is still valid. Allen's thirteen
//! relations name how two intervals lie, and `compare` separates the cases a
//! verifier must not confuse: a contradiction (two values at one time in one
//! scope), a succession (one value replaced by another), a different context
//! (another scope), and agreement.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// A non-empty half-open interval [start, end); `end: None` is unbounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Interval {
    start: i64,
    end: Option<i64>,
}

impl Interval {
    /// Every time point.
    pub const ALWAYS: Self = Self { start: i64::MIN, end: None };

    /// `None` unless `start < end`.
    pub fn new(start: i64, end: Option<i64>) -> Option<Self> {
        match end {
            Some(e) if e <= start => None,
            _ => Some(Self { start, end }),
        }
    }

    /// The first time point.
    pub fn start(&self) -> i64 {
        self.start
    }

    /// The first time point after the interval, if bounded.
    pub fn end(&self) -> Option<i64> {
        self.end
    }

    /// The validity of a claim stored as optional bounds in Unix
    /// milliseconds, an absent start being unbounded below. `None` if a
    /// bound is beyond the time points or the interval is empty.
    pub fn of_unix_ms(from: Option<u64>, until: Option<u64>) -> Option<Self> {
        let point = |ms: u64| i64::try_from(ms).ok();
        let start = match from {
            Some(ms) => point(ms)?,
            None => i64::MIN,
        };
        let end = match until {
            Some(ms) => Some(point(ms)?),
            None => None,
        };
        Self::new(start, end)
    }

    /// True if the time point `t` lies in the interval.
    pub fn contains(&self, t: i64) -> bool {
        self.start <= t && before_end(t, self.end)
    }

    /// True if the two intervals share a time point.
    pub fn overlaps(&self, other: &Self) -> bool {
        before_end(other.start, self.end) && before_end(self.start, other.end)
    }
}

/// `t < end`, with an unbounded end above every time point.
fn before_end(t: i64, end: Option<i64>) -> bool {
    end.is_none_or(|e| t < e)
}

/// The order of two ends, an unbounded end being the largest.
fn ends(a: Option<i64>, b: Option<i64>) -> Ordering {
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(x), Some(y)) => x.cmp(&y),
    }
}

/// Allen's relations of an interval `a` to an interval `b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Allen {
    Before,
    Meets,
    Overlaps,
    Starts,
    During,
    Finishes,
    Equals,
    FinishedBy,
    Contains,
    StartedBy,
    OverlappedBy,
    MetBy,
    After,
}

impl Allen {
    /// The relation of `b` to `a` when `a` has this relation to `b`.
    pub fn converse(self) -> Self {
        match self {
            Allen::Before => Allen::After,
            Allen::Meets => Allen::MetBy,
            Allen::Overlaps => Allen::OverlappedBy,
            Allen::Starts => Allen::StartedBy,
            Allen::During => Allen::Contains,
            Allen::Finishes => Allen::FinishedBy,
            Allen::Equals => Allen::Equals,
            Allen::FinishedBy => Allen::Finishes,
            Allen::Contains => Allen::During,
            Allen::StartedBy => Allen::Starts,
            Allen::OverlappedBy => Allen::Overlaps,
            Allen::MetBy => Allen::Meets,
            Allen::After => Allen::Before,
        }
    }
}

/// The Allen relation of `a` to `b`.
pub fn relation(a: &Interval, b: &Interval) -> Allen {
    // a ends no later than b starts: before or meets.
    if let Some(e) = a.end.filter(|&e| e <= b.start) {
        return if e == b.start { Allen::Meets } else { Allen::Before };
    }
    if let Some(e) = b.end.filter(|&e| e <= a.start) {
        return if e == a.start { Allen::MetBy } else { Allen::After };
    }
    // The intervals share a time point.
    match (a.start.cmp(&b.start), ends(a.end, b.end)) {
        (Ordering::Equal, Ordering::Equal) => Allen::Equals,
        (Ordering::Equal, Ordering::Less) => Allen::Starts,
        (Ordering::Equal, Ordering::Greater) => Allen::StartedBy,
        (Ordering::Greater, Ordering::Equal) => Allen::Finishes,
        (Ordering::Less, Ordering::Equal) => Allen::FinishedBy,
        (Ordering::Greater, Ordering::Less) => Allen::During,
        (Ordering::Less, Ordering::Greater) => Allen::Contains,
        (Ordering::Less, Ordering::Less) => Allen::Overlaps,
        (Ordering::Greater, Ordering::Greater) => Allen::OverlappedBy,
    }
}

/// A claim's context: the scope it is asserted in and when it holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Validity {
    pub scope: String,
    pub interval: Interval,
}

/// How two claims about one subject and one functional relation stand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Standing {
    /// Same value: the claims agree.
    Agree,
    /// Different scopes: the claims do not meet.
    DifferentContext,
    /// Different values at a shared time point in one scope.
    Contradiction,
    /// Different values at disjoint times in one scope: the earlier claim
    /// (`first` true for the first argument) is succeeded by the later.
    Succession { first_is_earlier: bool },
}

/// How a claim with validity `a` stands to one with validity `b`, given
/// whether they assert the same value, and the Allen relation that decided it.
pub fn compare(a: &Validity, b: &Validity, same_value: bool) -> (Standing, Allen) {
    let allen = relation(&a.interval, &b.interval);
    let standing = if a.scope != b.scope {
        Standing::DifferentContext
    } else if same_value {
        Standing::Agree
    } else if a.interval.overlaps(&b.interval) {
        Standing::Contradiction
    } else {
        Standing::Succession { first_is_earlier: matches!(allen, Allen::Before | Allen::Meets) }
    };
    (standing, allen)
}
