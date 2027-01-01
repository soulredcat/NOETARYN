// SPDX-License-Identifier: Apache-2.0
//! Error maxima that keep NaN. `f64::max` returns its other operand when
//! one is NaN, so a check that takes its worst error with it passes on a
//! NaN it should fail on.

/// The larger of two errors, or NaN when either is.
pub fn worse(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// The largest of nonnegative errors (0 for none), or NaN when any is.
pub fn max_error(errors: impl IntoIterator<Item = f64>) -> f64 {
    errors.into_iter().fold(0.0, worse)
}

/// Whether `error` replaces `worst` as a report's running maximum: it is
/// larger, or NaN, and a NaN already there stays.
pub fn exceeds(error: f64, worst: f64) -> bool {
    !worst.is_nan() && (error.is_nan() || error > worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nan_error_is_the_worst_and_stays() {
        assert_eq!(max_error([]), 0.0);
        assert_eq!(max_error([0.5, 2.0, 1.0]), 2.0);
        assert!(max_error([1.0, f64::NAN, 2.0]).is_nan() && worse(f64::NAN, 3.0).is_nan());
        assert_eq!(max_error([f64::NAN]).partial_cmp(&1.0), None, "a bound on a NaN maximum fails");
        assert!(exceeds(f64::NAN, 1.0) && exceeds(2.0, 1.0) && !exceeds(0.5, 1.0));
        assert!(!exceeds(2.0, f64::NAN), "a later finite error does not hide a NaN");
    }
}
