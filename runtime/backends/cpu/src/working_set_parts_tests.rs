// =============================================================================
// File: working_set_parts_tests.rs
// Description: The CPU's half of the memory contract's C6 (ABI 51): the rule every family's test holds the planning word's working-set parts to, against what the CPU's own memory ledger says a load holds with `P` at the smallest its begin admits.
// Example: crate::working_set_parts_tests::hold_the_parts_to_the_ledger("qwen35-hybrid", weights, &planned, named, held);
// =============================================================================

//! **The rule** (`evidence/TF-P02-104/memory-contract-every-backend-20261116.md`, C6; ADR-0013 amendment of 2026-11-16, point
//! 5): the parts the planning word answers (`pass_scratch`, `graphs`, `code`, `exchange`, and `weights_prepared` beside them)
//! plus the weights and what they leave `unattributed` add up to what the CPU's ledger charges the load, within a page a part,
//! and `unattributed` is at most 64 MiB. The CPU holds itself to more: the sum equals the ledger exactly (gap 0), and every
//! byte is a named part (nothing unattributed; a second layout of the weights the load holds with the model, Whisper's 8-bit
//! encoder planes, is named as `weights_prepared`, which the planning word answers zero, ABI 51). A part dropped or moved is caught
//! by the `Named` equalities (`pass_scratch` and `code` each equal the allocation list the family names for it, and what is
//! left unattributed is zero); a part inflated is caught by `admit` (the four parts pass `budgeted`) or by those equalities.
//! The sum against the ledger catches a fixed reservation that is in no part of C1 (a seat's record reserved at the begin, a
//! state): the parts always add to `budgeted`, so it is the ledger that moves.

use tenta_device::plugin::repr::WorkingSetRepr;
use tenta_device::plugin::repr::WorkspacePolicyRepr;

/// **What a family's own allocation lists name of each part** of a working set, and of a load's charge beyond it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Named {
    /// The pass buffers (C1.3).
    pub pass_scratch: u64,
    /// The tables an id bound sizes (C1.4).
    pub code: u64,
    /// **A second layout of the weights the load holds with the model** (C1.1; the line's `weights_prepared`): Whisper's 8-bit
    /// encoder planes, a text encoder's prepared Q8 tiles. Sized at the load, so the planning word answers it zero (ABI 51)
    /// and the test names what the load's own figures hold for it.
    pub weights_prepared: u64,
}

/// **Holds `planned`'s parts to `named` and their sum to `held`** (the ledger's model and workspace charge with `P` at the
/// smallest the begin admits) exactly, `weights` being the model's own charge (its weights arena and what the seal copied
/// out of the constants span, which a decoder's seal then gives back).
pub(crate) fn hold_the_parts_to_the_ledger(
    what: &str,
    weights: u64,
    planned: &WorkingSetRepr,
    named: Named,
    held: u64,
) {
    planned
        .admit()
        .unwrap_or_else(|refusal| panic!("{what}: a report the host admits: {refusal:?}"));
    assert_eq!(
        (planned.graph_bytes, planned.exchange_bytes),
        (0, 0),
        "{what}: the CPU records no graph and has no exchange"
    );
    assert_eq!(
        planned.pass_scratch_bytes, named.pass_scratch,
        "{what}: pass scratch is the family's pass buffers (C1.3)"
    );
    assert_eq!(
        planned.code_bytes, named.code,
        "{what}: code is the id-bound tables (C1.4)"
    );
    assert_eq!(
        planned.weights_prepared_bytes, 0,
        "{what}: a second weight layout is sized at the load, never priced by the planning word (ABI 51)"
    );
    let unattributed = planned.budgeted - planned.attributed_bytes();
    assert_eq!(
        unattributed, 0,
        "{what}: every byte the working set charges is a named part"
    );
    let parts = weights
        .checked_add(named.weights_prepared)
        .and_then(|sum| sum.checked_add(planned.attributed_bytes()))
        .and_then(|sum| sum.checked_add(unattributed))
        .expect("the parts' sum");
    let gap = i128::from(held) - i128::from(parts);
    assert_eq!(
        gap, 0,
        "{what}: the ledger holds {held} bytes, the parts add to {parts}"
    );
    println!(
        "tenta-cpu memory_parts {what} weights={weights} weights_prepared={} pass_scratch={} graphs=0 code={} exchange=0 \
         unattributed={unattributed} held={held} gap={gap}",
        named.weights_prepared, planned.pass_scratch_bytes, planned.code_bytes,
    );
}

/// The policy's `P` written as the smallest a one-budget begin admits: one seat's record.
pub(crate) const fn smallest_p(policy: WorkspacePolicyRepr, seat: u64) -> WorkspacePolicyRepr {
    WorkspacePolicyRepr {
        pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
        pool_value: seat,
        ..policy
    }
}
