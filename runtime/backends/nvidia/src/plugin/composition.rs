// =============================================================================
// File: composition.rs
// Description: ABI 24 group 26 on the NVIDIA engine: what a sealed model is composed as (its tensor group's size,
//              the query-head split attention, the rank-tree sum, canonical depth 3, the exchange each pass class
//              runs and the wire the partials cross as), and the one C word that answers it.
// Example: let composition = composition::of_group(4, 5120, ExchangeWire::Bf16);
// =============================================================================

//! Every figure is a constant of the engine and the group's size, except the exchange's wire (BF16 by default, `f32`
//! when the plan asks, answered as `exchange_encoding`); the rest are never a
//! choice made at load: the MXFP4
//! contractions are cut into the canonical eight pieces (depth 3) on one card and on every group; a rank of `N`
//! holds `8 / N` whole pieces and the exchange adds the `N` partial subtrees by the rank tree of `N`
//! (`tenta_tensor_parallel::partition::rank_tree_adds`), a pair's tree being its one add. Past a pair the all-reduce
//! kernel runs one-shot below `PUSH_TWO_SHOT_FROM` elements and two-shot from there, each adding by the same tree,
//! so the algorithm a pass class names is the one its widest pass runs (a step's one row, a verify pass's longest
//! run, a prompt pass's chunk) and the bits are the same either way.

use crate::emitter::kernels::mxfp4_gemm_s8::CANONICAL_PIECES;
use crate::engine::VERIFY_MAX_TOKENS;
use crate::plugin::error::NvidiaResult;
use crate::plugin::ffi;
use crate::plugin::models::on_served;
use crate::plugin::placement::NVIDIA_PROMPT_PASS;
use tenta_device::plugin::api::TensorCompositionApi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{SeatContextRepr, TensorCompositionRepr, TensorPlacementRepr};
use tenta_device::plugin::status::Status;

/// The canonical depth of every MXFP4 contraction: `2^3` pieces.
pub(crate) const NVIDIA_CANONICAL_DEPTH: u32 = CANONICAL_PIECES.trailing_zeros();
const _: () = assert!(1 << NVIDIA_CANONICAL_DEPTH == CANONICAL_PIECES);

/// The exchange algorithm an all-reduce of `rows` rows of `hidden` runs in a group past a pair.
const fn algorithm(rows: u64, hidden: u64) -> u32 {
    if crate::tp::two_shot(rows * hidden) {
        TensorCompositionRepr::EXCHANGE_TWO_SHOT
    } else {
        TensorCompositionRepr::EXCHANGE_ONE_SHOT
    }
}

/// **The composition of a tensor group of `ranks` over a model of `hidden` width.**
pub(crate) const fn of_group(
    ranks: u32,
    hidden: u32,
    wire: crate::tp::ExchangeWire,
) -> TensorCompositionRepr {
    let hidden = hidden as u64;
    let pair = ranks == 2;
    let (sum_rule, step, verify, chunk) = if pair {
        (
            TensorCompositionRepr::SUM_PAIR,
            TensorCompositionRepr::EXCHANGE_PAIR,
            TensorCompositionRepr::EXCHANGE_PAIR,
            TensorCompositionRepr::EXCHANGE_PAIR,
        )
    } else {
        (
            TensorCompositionRepr::SUM_RANK_TREE,
            algorithm(1, hidden),
            algorithm(VERIFY_MAX_TOKENS as u64, hidden),
            algorithm(NVIDIA_PROMPT_PASS, hidden),
        )
    };
    TensorCompositionRepr {
        struct_size: std::mem::size_of::<TensorCompositionRepr>(),
        ranks,
        layout: TensorPlacementRepr::LAYOUT_KEY_HEADS,
        key_groups: 1,
        slices: 1,
        sum_rule,
        canonical_depth: NVIDIA_CANONICAL_DEPTH,
        step_exchange: step,
        verify_exchange: verify,
        chunk_exchange: chunk,
        exchange_encoding: wire.plan_encoding(),
        exchange_block: 0,
        reserved: 0,
    }
}

/// The composition of a model on one card.
pub(crate) const fn of_one_card() -> TensorCompositionRepr {
    TensorCompositionRepr::single(NVIDIA_CANONICAL_DEPTH)
}

/// `get_tensor_composition` of the model a seat names.
fn composition_of_seat(seat: &SeatContextRepr) -> NvidiaResult<TensorCompositionRepr> {
    crate::plugin::executor::backend().admit_function(GroupFunction::GetTensorComposition)?;
    on_served(
        GroupFunction::GetTensorComposition,
        |state| {
            let dev = state.device_of_model(seat.model)?;
            Ok((
                state.served(&dev, seat, GroupFunction::GetTensorComposition)?,
                (),
            ))
        },
        |served, ()| Ok(served.engine().composition()),
    )
}

extern "C" fn get_tensor_composition(
    seat: *const SeatContextRepr,
    out: *mut TensorCompositionRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match composition_of_seat(&seat) {
            Ok(value) if ffi::write_out(out, value) => Status::OK,
            Ok(_) => Status::INVALID,
            Err(refusal) => refusal.cross(),
        }
    })
}

/// The tensor-composition group, complete (ABI 24 group 26).
pub(crate) fn tensor_composition_table() -> TensorCompositionApi {
    TensorCompositionApi {
        struct_size: std::mem::size_of::<TensorCompositionApi>(),
        get_tensor_composition: Some(get_tensor_composition),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four ranks of the 27B: the rank tree, one-shot for a step's one row of 5120, two-shot for a verify pass of 32
    /// rows and a prompt chunk of 256; a pair keeps the pair's sum and road by rule; one card answers one rank and
    /// depth 3 only. Every answer is one the ABI's own admission takes.
    #[test]
    fn the_composition_is_the_engines_constants_and_the_abi_admits_it() {
        use crate::tp::ExchangeWire;
        let four = of_group(4, 5120, ExchangeWire::F32);
        assert_eq!(four.ranks, 4);
        assert_eq!(four.layout, TensorPlacementRepr::LAYOUT_KEY_HEADS);
        assert_eq!(four.sum_rule, TensorCompositionRepr::SUM_RANK_TREE);
        assert_eq!(four.canonical_depth, 3);
        assert_eq!(four.step_exchange, TensorCompositionRepr::EXCHANGE_ONE_SHOT);
        assert_eq!(
            four.verify_exchange,
            TensorCompositionRepr::EXCHANGE_TWO_SHOT
        );
        assert_eq!(
            four.chunk_exchange,
            TensorCompositionRepr::EXCHANGE_TWO_SHOT
        );
        assert_eq!(
            TensorCompositionRepr::precision_name(four.exchange_encoding, four.exchange_block),
            Some("f32")
        );
        four.admit().unwrap();
        for (wire, name) in [(ExchangeWire::Bf16, "bf16"), (ExchangeWire::F16, "f16")] {
            let narrow = of_group(4, 5120, wire);
            assert_eq!(
                TensorCompositionRepr::precision_name(
                    narrow.exchange_encoding,
                    narrow.exchange_block
                ),
                Some(name)
            );
            narrow.admit().unwrap();
        }
        let pair = of_group(2, 5120, ExchangeWire::F32);
        assert_eq!(pair.sum_rule, TensorCompositionRepr::SUM_PAIR);
        assert_eq!(pair.chunk_exchange, TensorCompositionRepr::EXCHANGE_PAIR);
        pair.admit().unwrap();
        let one = of_one_card();
        assert!(!one.is_group());
        assert_eq!(one.canonical_depth, 3);
        one.admit().unwrap();
        assert_eq!(std::mem::size_of::<TensorCompositionRepr>(), 56);
    }
}
