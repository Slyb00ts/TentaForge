// =============================================================================
// File: pass_cost.rs
// Description: What each kind of pass costs on an NVIDIA card, the row the host's pass planner prices the hold by
//              (ADR-0069 step 6, slice S6-1d, the design note's D2): no row is fitted yet on any architecture.
// Example: assert_eq!(pass_cost_of(Target::Sm121a, 1), None);
// =============================================================================

use tenta_execution_artifact::pass_cost::PassCostRow;

use crate::kernel::Target;

/// **What each kind of pass costs on a card of `target` over a tensor group of `ranks` cards** ([`PassCostRow`]: a
/// prompt pass, a step and a verify round, each in units of the call's fixed part, that part in milliseconds), or
/// `None` where no row was fitted on the architecture (the host's planner then prices whether the next prompt fits the
/// hold by what ran, `ObservedCost`, as before).
///
/// **No row is stated yet, and none is guessed.** The sm_121a row is fitted on the GB10 in the end-run window; the
/// sm_86 and sm_89 rows by the RTX 3090 and the RTX 4090. A row is a function of the architecture and the group's size
/// alone (a per-architecture constant table, as `flash_split_rule` is), never of a family name or a variable.
#[must_use]
pub const fn pass_cost_of(target: Target, ranks: usize) -> Option<PassCostRow> {
    let _ = ranks;
    match target {
        Target::Sm86 | Target::Sm89 | Target::Sm121a => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **No architecture states a row yet** (S6-1d): every target and group size answers `None`.
    #[test]
    fn no_architecture_states_a_pass_cost_row_yet() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for ranks in 1..=8 {
                assert_eq!(pass_cost_of(target, ranks), None, "{target:?} x {ranks}");
            }
        }
    }
}
