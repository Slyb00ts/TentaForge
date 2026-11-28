// =============================================================================
// File: fold.rs
// Description: What each seat of a model that cannot rewind has folded, and the one step base that
//              may continue it: zero, or exactly the position it folded through.
// Example: settle_folds(&mut folded, &folds, completed);
// =============================================================================

use std::io;

/// **A step on a seat of a model that cannot rewind starts its sequence or continues it exactly.**
///
/// The recurrent state and the convolution window of a seat fold every position it took, so a step
/// at any base other than zero — which clears them — or the position the seat has folded through
/// runs over a state that is not the prefix it claims: a gap leaves positions the state never saw,
/// and a repeat folds a position twice. Neither is refused anywhere below, and both answer a
/// plausible, wrong row. A model that rewinds carries nothing across a step but the key and value
/// cache, which the step addresses by position, so any base is its own answer there.
///
/// A free function over the three numbers so the rule is checked without a card.
///
/// # Errors
///
/// `InvalidInput`, naming the seat and what it folded, for a base that neither restarts nor
/// continues it.
pub fn admit_step_base(rewinds: bool, seat: usize, base: usize, folded: usize) -> io::Result<()> {
    if rewinds || base == 0 || (base == folded && folded != FOLDED_UNKNOWN) {
        return Ok(());
    }
    if folded == FOLDED_UNKNOWN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "seat {seat} of a recurrent model holds a state no step can continue: a pass over \
                 it was handed to the card and did not complete, so how far it folded is unknown; \
                 start at zero"
            ),
        ));
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "seat {seat} of a recurrent model has folded {folded} positions and a step cannot \
             start at {base}: its recurrent state holds exactly the positions before {folded}; \
             start at zero or at {folded}"
        ),
    ))
}

/// **A seat whose recurrent state was handed to a pass that did not come back.**
///
/// The pass may have folded none of its positions, all of them, or stopped part-way through a
/// layer; nothing on the host can say which. The one figure that is honest is "unknown", and the
/// only continuation that is honest over it is a restart: [`admit_step_base`] admits base zero and
/// nothing else, and a truncation — `tenta_core_types::truncation_is_exact` against `usize::MAX` —
/// admits zero and nothing else.
pub const FOLDED_UNKNOWN: usize = usize::MAX;

/// **Records what a submitted pass folded: its figures when the device completed it, and
/// [`FOLDED_UNKNOWN`] when the submission failed.**
///
/// `folds` is one `(seat, position + 1)` a row of the pass. Called at the submission and nowhere
/// before it. A pass refused before it reached the device never calls this, so every seat keeps
/// what it held — which is what lets the serving flow answer a refused batched offer by stepping
/// each seat on its own at the position it asked for. Until 2026-09-22 the AMD engine recorded the
/// figures at the top of the pass, before the block mapping a pooled table can refuse, so a refused
/// offer left every seat claiming a fold that never ran and each single step after it was refused
/// as a repeat.
pub fn settle_folds(held: &mut [usize], folds: &[(usize, usize)], completed: bool) {
    for &(seat, folded) in folds {
        if let Some(figure) = held.get_mut(seat) {
            *figure = if completed { folded } else { FOLDED_UNKNOWN };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FOLDED_UNKNOWN, admit_step_base, settle_folds};

    /// **The rule as values**: a rewinding model and base zero always pass; a recurrent seat
    /// continues exactly where it folded; a gap, a repeat and anything after an unknown fold are
    /// refused, naming why.
    ///
    /// **Mutation.** Admit `base == folded` when the fold is unknown, or admit a base one past the
    /// fold: this fails.
    #[test]
    fn a_recurrent_seat_continues_exactly_or_restarts() {
        admit_step_base(true, 0, 17, 3).expect("a model that rewinds steps anywhere");
        admit_step_base(false, 0, 0, 40).expect("a restart");
        admit_step_base(false, 0, 40, 40).expect("an exact continuation");
        for base in [39, 41] {
            let refused = admit_step_base(false, 2, base, 40).expect_err("a gap or a repeat");
            assert!(refused.to_string().contains("seat 2"), "{refused}");
        }
        let unknown = admit_step_base(false, 1, FOLDED_UNKNOWN, FOLDED_UNKNOWN)
            .expect_err("an unknown fold is continued from nowhere, even at its own figure");
        assert!(unknown.to_string().contains("unknown"), "{unknown}");
    }

    /// **A completed pass records its folds, a failed one records them unknown, a seat outside the
    /// ledger is ignored.**
    #[test]
    fn settling_records_a_completed_pass_and_marks_a_lost_one() {
        let folds = [(1, 41), (3, 18), (9, 5)];
        let mut completed = vec![0, 40, 5, 17];
        settle_folds(&mut completed, &folds, true);
        assert_eq!(completed, vec![0, 41, 5, 18]);
        let mut lost = vec![0, 40, 5, 17];
        settle_folds(&mut lost, &folds, false);
        assert_eq!(lost, vec![0, FOLDED_UNKNOWN, 5, FOLDED_UNKNOWN]);
    }
}
