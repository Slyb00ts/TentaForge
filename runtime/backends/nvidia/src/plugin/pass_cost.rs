// =============================================================================
// File: pass_cost.rs
// Description: What each kind of pass costs on an NVIDIA card, the row the host's pass planner prices the hold by
//              (ADR-0069 step 6, slice S6-1d, the design note's D2): no row is fitted yet on any architecture; and the
//              verify rows and round cost of Muse Glimmer's DFlash 2 drafter, fitted on the GB10 (TF-P02-141).
// Example: assert_eq!(pass_cost_of(Target::Sm121a, 1), None);
// =============================================================================

use tenta_device::plugin::repr::ModelShapeRepr;
use tenta_execution_artifact::DSPINE_VERIFY_SEATS;
use tenta_execution_artifact::pass_cost::{PassCost, PassCostRow};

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

/// **Muse Glimmer's DFlash 2 drafter beside its dense program on one card, by target** (TF-P02-141, the coordinator's
/// rulings of 2026-12-19): the verify rows a request's run carries beside `n` live requests (entry `n - 1`, its next
/// token and `rows - 1` proposals, a ceiling the round's cost chooses under) and the verify round's cost
/// ([`PassCost`], in units of the round's own fixed part), the width `adaptive_verify_rows` prices at a request's own
/// acceptance.
///
/// **sm_121a, from the GB10 sweep of 2026-12-19 at 850795473** (`evidence/TF-P02-141/raw/gb10-width-sweep-20261219/`,
/// Meta's drafter, T=0, every text speculation off's):
/// - **Rows.** Entry 1 measured: one client at low effort drafted best at 16 rows (34.50 and 34.41 t/s at chat-1k and
///   chat-8k, 59.69 at a 32,824-token prompt, against 30.82, 30.54 and 47.03 at 8 and 29.60, 27.94 and 36.36 at 4).
///   Entry 8 measured: eight clients at the default effort drafted best at 16 rows a seat (231.92 t/s over the wall,
///   the median client 110.07, against 225.84 and 84.05 at 12, 218.05 and 65.98 at 8 and 174.22 and 38.29 at 4; the
///   shared cap's share, about three proposals a seat, read 169.58 and 36.78). Entry 4 measured on the GB10 of
///   2026-12-20 (`evidence/TF-P02-141/raw/gb10-table-and-probes-20261220/`): four clients at the default effort drafted
///   best at 16 rows a seat (167.28 t/s over the wall, the median client 100.09, against 165.12 and 91.11 at 12). Entries
///   2, 3 and 5 to 7 are interpolated between the measured 1, 4 and 8, all 16: unmeasured.
/// - **Cost.** A lone seat's round time over its rows `w` at 10, 12 and 16 (the products' one tiling past 9 tokens,
///   `dense_muse_glimmer::product_tiling`) and three contexts (k = 1.1, 8.2 and 32.9 thousand positions: the prompt and
///   half its 256 outputs): 80.2, 80.7, 81.7 ms; 80.7, 83.2, 82.3; 88.1, 88.9, 91.4. Least squares a context gives the
///   fixed part 77.70, 79.58 and 82.36 ms and a row 0.250, 0.196 and 0.561 ms; over the contexts the fixed part is
///   77.94 ms + 0.1377 ms a thousand positions and a row 0.1798 ms + 0.01108 ms a thousand, so in units of 77.94 ms
///   `base_per_k` 0.00177, `row` 0.00231, `row_per_k` 0.000142. The rounds of 4 to 8 rows (84.8 to 89.8 ms at 1K and
///   8K) ran the products' narrower tiling then and are left out (sm_121a's products run one tiling to 16 tokens since,
///   `dense_muse_glimmer::MUSE_DECODE_TILINGS`): a row is nearly free past the round's fixed part, so the cost narrows
///   only a request whose own acceptance is low.
pub const MUSE_GLIMMER_DFLASH_VERIFY: [(Target, [usize; DSPINE_VERIFY_SEATS], PassCost); 1] = [(
    Target::Sm121a,
    [16; DSPINE_VERIFY_SEATS],
    PassCost {
        base_per_k: 0.00177,
        row: 0.00231,
        row_per_k: 0.000142,
    },
)];

/// **[`MUSE_GLIMMER_DFLASH_VERIFY`]'s row for a model of `shape` on a card of `target` over `ranks` cards**: the rows
/// and the cost for Muse Glimmer's text shape (`packs_rewinding_prompts`) on one card of a measured target; `None`
/// elsewhere (another model, a group, which drafts with no drafter, or a target not measured: sm_86 and sm_89 wait for
/// their cards), where the serving policy shapes the run as before.
#[must_use]
pub fn muse_glimmer_dflash_verify(
    shape: &ModelShapeRepr,
    target: Target,
    ranks: usize,
) -> Option<([usize; DSPINE_VERIFY_SEATS], PassCost)> {
    if ranks != 1 || !super::packs_rewinding_prompts(shape) {
        return None;
    }
    MUSE_GLIMMER_DFLASH_VERIFY
        .iter()
        .find(|(measured, ..)| *measured == target)
        .map(|&(_, rows, cost)| (rows, cost))
}

/// **Muse Glimmer 30B's wire shape** as its block states it (`tenta_execution_artifact::muse_glimmer_30b_block`): the
/// shape [`muse_glimmer_dflash_verify`] answers for, which the host's tests compose a served Muse's rules from.
#[must_use]
pub fn muse_glimmer_30b_shape() -> ModelShapeRepr {
    let shape = tenta_execution_artifact::muse_glimmer_30b_block()
        .model_shape()
        .expect("the 30B block states its shape");
    super::model_load::shape_repr(&shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Muse Glimmer's drafter states its rows and its round cost on one GB10 card alone** (TF-P02-141): sixteen rows
    /// beside one to eight live requests and the fitted cost on sm_121a; nothing on sm_86 or sm_89 (not measured) or over a
    /// group (another model's shape is not Muse's: `muse_glimmer_packs_eight_chunks_a_call_on_one_card`). At a lone seat's measured acceptance (2.82 tokens a round of 16 rows, about
    /// 0.645 a token) the cost chooses 10 to 16 rows, where the round's time is flat; a request that keeps little is
    /// narrowed, and one that keeps nearly everything takes the ceiling.
    ///
    /// **Mutation caught:** a row stated for an unmeasured target or a group; the cost's row figure scaled
    /// up tenfold (the lone seat would verify 6 rows).
    #[test]
    fn muse_glimmers_drafter_states_its_gb10_rows_and_cost_alone() {
        let muse = muse_glimmer_30b_shape();
        let (rows, cost) =
            muse_glimmer_dflash_verify(&muse, Target::Sm121a, 1).expect("the GB10's row");
        assert_eq!(rows, [16; DSPINE_VERIFY_SEATS]);
        for target in [Target::Sm86, Target::Sm89] {
            assert_eq!(muse_glimmer_dflash_verify(&muse, target, 1), None);
        }
        assert_eq!(muse_glimmer_dflash_verify(&muse, Target::Sm121a, 2), None);
        let width = |acceptance: f64, context: u64| {
            tenta_schedule::planner::adaptive_verify_rows(16, acceptance, context, cost)
        };
        let lone = width(0.645, 1_100);
        assert!((10..=16).contains(&lone), "{lone}");
        assert_eq!(width(0.97, 1_100), 16);
        assert!(width(0.2, 1_100) < 6, "{}", width(0.2, 1_100));
        assert!((10..=16).contains(&width(0.645, 32_900)));
    }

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
