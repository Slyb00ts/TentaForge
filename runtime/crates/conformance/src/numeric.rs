// =============================================================================
// File: numeric.rs
// Description: Comparing a backend's floats with the reference's, against a tolerance that was
//              written down before the run.
// Example: numeric::agreement(&reference, &observed, tolerance)?
// =============================================================================

//! `ADR-0002` says the contract against the exact CPU reference is *relative to the scale of the
//! answer*, not absolute, and that a threshold is never widened after a result has been seen. Both
//! sentences are types here.
//!
//! The scale is the largest magnitude the reference produced, so the tolerance for a point is
//! computed from that point's own reference values. The relative tolerance is a
//! [`RelativeTolerance`], which can only be built by declaring a number, and declaring one above
//! [`ADR0002_RELATIVE_CEILING`] is refused — the profile's ceiling is the widest anything may be,
//! and a narrower per-operator threshold is the card's business and stays narrower.
//!
//! Every comparison is written as a negated partial order. `difference <= tolerance` is false for a
//! NaN and `!(difference > tolerance)` would be true for one, and the second spelling is how a
//! difference that is not a number passes a test it should fail.

use crate::ConformanceError;
use std::cmp::Ordering;

/// Whether `value` is at most `limit`, answering `false` for anything that is not comparable.
///
/// `ADR-0002` asks for the negated partial order so a NaN cannot pass through an inverted operator.
/// Written through [`f32::partial_cmp`] rather than as `!(value > limit)`: the two mean the same
/// thing for a NaN — both refuse — and the method makes it visible that the two values may simply
/// not be comparable, which is the case the whole rule is about.
fn at_most(value: f32, limit: f32) -> bool {
    matches!(
        value.partial_cmp(&limit),
        Some(Ordering::Less | Ordering::Equal)
    )
}

/// The widest relative tolerance `ADR-0002` allows against the exact CPU reference.
///
/// The ADR states it as `5.0e-2` absolute at a reference scale of order thousands, which is the
/// same statement as `1e-5` relative and is the form a comparison can apply at any scale.
pub const ADR0002_RELATIVE_CEILING: f32 = 1.0e-5;

/// A relative tolerance somebody wrote down.
///
/// The only constructor takes a number and checks it against the profile ceiling, so a tolerance
/// that was widened to fit a result cannot be constructed above the ceiling at all — and one
/// widened below it is still a change to a declared number, which is a change to the card that
/// declared it.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct RelativeTolerance(f32);

impl RelativeTolerance {
    /// Declares a relative tolerance, refusing one that is not a positive number or that is wider
    /// than the correctness profile allows.
    pub fn declared(relative: f32) -> Result<Self, ConformanceError> {
        if !relative.is_finite() || relative <= 0.0 {
            return Err(ConformanceError::ToleranceNotDeclared);
        }
        if !at_most(relative, ADR0002_RELATIVE_CEILING) {
            return Err(ConformanceError::ToleranceAboveProfileCeiling);
        }
        Ok(Self(relative))
    }

    /// The number that was declared.
    #[must_use]
    pub const fn relative(self) -> f32 {
        self.0
    }
}

/// What one comparison found, in the five numbers a report has to carry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatAgreement {
    /// How many values were compared.
    pub elements: usize,
    /// The largest absolute difference between the reference and the observation.
    pub max_abs_error: f32,
    /// The largest magnitude the reference produced. The tolerance is relative to this.
    pub reference_scale: f32,
    /// The tolerance the declared relative number comes to at that scale.
    pub tolerance_at_scale: f32,
    /// How much of the tolerance was left over. Negative means the comparison failed.
    pub headroom: f32,
    /// Whether the observation is within the tolerance that was declared before the run.
    pub within_tolerance: bool,
    /// The index of the largest difference, so a failure names a place rather than a number.
    pub worst_index: usize,
}

/// Compares an observation against the reference at a declared tolerance.
///
/// Refuses rather than answers when the two have different lengths or when either side contains a
/// value that is not a number: chapter 36 requires a difference that is not a number to fail the
/// test always, and the way to make that unconditional is to refuse before any comparison happens.
pub fn agreement(
    reference: &[f32],
    observed: &[f32],
    tolerance: RelativeTolerance,
) -> Result<FloatAgreement, ConformanceError> {
    if reference.is_empty() {
        return Err(ConformanceError::EmptyComparison);
    }
    if reference.len() != observed.len() {
        return Err(ConformanceError::ComparisonLengthMismatch {
            expected: reference.len(),
            actual: observed.len(),
        });
    }
    if reference.iter().any(|value| !value.is_finite())
        || observed.iter().any(|value| !value.is_finite())
    {
        return Err(ConformanceError::NonFiniteComparison);
    }
    let mut reference_scale = 0.0_f32;
    for value in reference {
        let magnitude = value.abs();
        if magnitude > reference_scale {
            reference_scale = magnitude;
        }
    }
    let mut max_abs_error = 0.0_f32;
    let mut worst_index = 0_usize;
    for (index, (expected, actual)) in reference.iter().zip(observed).enumerate() {
        let difference = (expected - actual).abs();
        if difference > max_abs_error {
            max_abs_error = difference;
            worst_index = index;
        }
    }
    let tolerance_at_scale = reference_scale * tolerance.relative();
    Ok(FloatAgreement {
        elements: reference.len(),
        max_abs_error,
        reference_scale,
        tolerance_at_scale,
        headroom: tolerance_at_scale - max_abs_error,
        // A partial order, not an operator: a difference that is not a number is not comparable
        // and therefore not within anything. The refusal above already rules a NaN out; this
        // spelling is what keeps it ruled out if that refusal ever moves.
        within_tolerance: at_most(max_abs_error, tolerance_at_scale),
        worst_index,
    })
}

/// Compares two integer observations, which have no tolerance and no scale.
pub fn exact_words(reference: &[u32], observed: &[u32]) -> Result<usize, ConformanceError> {
    if reference.is_empty() {
        return Err(ConformanceError::EmptyComparison);
    }
    if reference.len() != observed.len() {
        return Err(ConformanceError::ComparisonLengthMismatch {
            expected: reference.len(),
            actual: observed.len(),
        });
    }
    Ok(reference
        .iter()
        .zip(observed)
        .filter(|(expected, actual)| expected != actual)
        .count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tolerance_wider_than_the_profile_ceiling_is_refused() {
        assert_eq!(
            RelativeTolerance::declared(ADR0002_RELATIVE_CEILING * 2.0),
            Err(ConformanceError::ToleranceAboveProfileCeiling)
        );
        assert_eq!(
            RelativeTolerance::declared(0.0),
            Err(ConformanceError::ToleranceNotDeclared)
        );
        assert_eq!(
            RelativeTolerance::declared(f32::NAN),
            Err(ConformanceError::ToleranceNotDeclared)
        );
        assert!(RelativeTolerance::declared(ADR0002_RELATIVE_CEILING).is_ok());
    }

    #[test]
    fn headroom_is_what_is_left_of_the_tolerance() {
        let tolerance = RelativeTolerance::declared(1.0e-6).expect("declared");
        let reference = [1_000.0_f32, -2_000.0, 4.0];
        let observed = [1_000.0_f32, -2_000.001, 4.0];
        let found = agreement(&reference, &observed, tolerance).expect("comparable");
        assert_eq!(found.elements, 3);
        assert_eq!(found.reference_scale, 2_000.0);
        assert_eq!(found.worst_index, 1);
        assert!((found.tolerance_at_scale - 2.0e-3).abs() < 1.0e-9);
        assert!(found.max_abs_error > 0.0);
        assert!(found.within_tolerance);
        assert!((found.headroom - (found.tolerance_at_scale - found.max_abs_error)).abs() < 1.0e-9);
    }

    #[test]
    fn a_difference_past_the_tolerance_is_reported_as_outside_it() {
        let tolerance = RelativeTolerance::declared(1.0e-6).expect("declared");
        let found = agreement(&[1.0, 1.0], &[1.0, 1.5], tolerance).expect("comparable");
        assert!(!found.within_tolerance);
        assert!(found.headroom < 0.0);
        assert_eq!(found.worst_index, 1);
    }

    #[test]
    fn a_value_that_is_not_a_number_refuses_rather_than_compares() {
        let tolerance = RelativeTolerance::declared(1.0e-6).expect("declared");
        assert_eq!(
            agreement(&[1.0, f32::NAN], &[1.0, 1.0], tolerance),
            Err(ConformanceError::NonFiniteComparison)
        );
        assert_eq!(
            agreement(&[1.0, 1.0], &[1.0, f32::INFINITY], tolerance),
            Err(ConformanceError::NonFiniteComparison)
        );
    }

    #[test]
    fn mismatched_lengths_and_empty_comparisons_are_refused() {
        let tolerance = RelativeTolerance::declared(1.0e-6).expect("declared");
        assert_eq!(
            agreement(&[1.0, 2.0], &[1.0], tolerance),
            Err(ConformanceError::ComparisonLengthMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            agreement(&[], &[], tolerance),
            Err(ConformanceError::EmptyComparison)
        );
        assert_eq!(
            exact_words(&[], &[]),
            Err(ConformanceError::EmptyComparison)
        );
    }

    #[test]
    fn exact_words_counts_every_mismatch() {
        assert_eq!(exact_words(&[1, 2, 3], &[1, 9, 9]), Ok(2));
        assert_eq!(exact_words(&[1, 2, 3], &[1, 2, 3]), Ok(0));
    }
}
