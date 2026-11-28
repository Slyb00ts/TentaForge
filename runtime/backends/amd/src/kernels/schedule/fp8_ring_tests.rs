// =============================================================================
// File: fp8_ring_tests.rs
// Description: Host tests of the streamed KV ring's dispatch plan (`fp8_dispatches_ring`): a layer
//              whose oldest positions are staged in the ring attends them as a ring span and the
//              rest as a resident span, with the first-slice word and the fold unchanged. No card.
// Example: cargo test -p tenta-backend-amd --lib fp8_ring_tests
// =============================================================================

use super::*;
use crate::kernels::chunk::RowVa;
use crate::kernels::kv_ring::{RingTable, ring_boundary_slices};

const KV_HEADS: usize = 4;
const HEADS: usize = KV_HEADS * FP8_GROUP;
const CACHE_ROW: usize = KV_HEADS * 256;

fn partials() -> Fp8Partials {
    Fp8Partials {
        accumulators: 0xa000,
        maxima: 0xb000,
        slicing: Fp8Slicing::Rows,
    }
}

fn run(first_position: usize, rows: usize) -> Fp8Run {
    Fp8Run {
        first_row: 0,
        rows,
        first_position,
        block_row: RowVa::flat(0xd000),
    }
}

fn plan(run: Fp8Run, ring: Option<&Fp8Ring>) -> Vec<Dispatch> {
    fp8_dispatches_ring(
        &[run],
        partials(),
        [0x1000, 0x2000, 0x3000, 0x4000],
        HEADS,
        KV_HEADS,
        CACHE_ROW,
        run.rows,
        FP8_SHARED_WAVES_MOST,
        &[ring.copied()],
    )
}

/// Two plans are the same dispatch for dispatch (a `Dispatch` has no equality of its own).
fn same(a: &[Dispatch], b: &[Dispatch]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.program == y.program
                && x.workgroups == y.workgroups
                && x.barrier == y.barrier
                && x.arguments == y.arguments
        })
}

fn argument(dispatch: &Dispatch, offset: usize) -> u64 {
    dispatch
        .arguments
        .iter()
        .find(|(at, _)| *at == offset)
        .map_or(u64::MAX, |(_, value)| *value)
}

fn ring(host_positions: usize) -> Fp8Ring {
    let table = RingTable {
        va: 0xe000,
        row_bytes: 64,
    };
    Fp8Ring {
        keys: 0x5000,
        values: 0x6000,
        row: RowVa::staged(table.row(1)),
        host_positions,
    }
}

/// With no ring the plan is the whole plan, dispatch for dispatch.
#[test]
fn no_ring_is_the_plain_plan() {
    let one = run(10_000, 1);
    assert!(same(
        &plan(one, None),
        &fp8_dispatches_at(
            &[one],
            partials(),
            [0x1000, 0x2000, 0x3000, 0x4000],
            HEADS,
            KV_HEADS,
            CACHE_ROW,
            1,
            FP8_SHARED_WAVES_MOST
        )
    ));
}

/// A step over 10,000 positions is 20 slices of 512; a prefix of 4,096 positions (8 slices) is a ring
/// span read from the ring, the other 12 a resident span from the layer's arena, from slice 8; the
/// grids add up to the whole dispatch's; the fold is untouched.
#[test]
fn a_streamed_layer_is_a_ring_span_and_a_resident_span() {
    let one = run(9_999, 1);
    let whole = plan(one, None);
    let split = plan(one, Some(&ring(4_096)));
    let (whole_attention, whole_fold): (Vec<_>, Vec<_>) = whole
        .iter()
        .partition(|dispatch| dispatch.program != Program::AttentionFp8Fold);
    let (attention, fold): (Vec<_>, Vec<_>) = split
        .iter()
        .partition(|dispatch| dispatch.program != Program::AttentionFp8Fold);
    let (fold, whole_fold): (Vec<Dispatch>, Vec<Dispatch>) = (
        fold.into_iter().cloned().collect(),
        whole_fold.into_iter().cloned().collect(),
    );
    assert!(same(&fold, &whole_fold), "the fold is the one fold");
    assert_eq!(whole_attention.len(), 1);
    assert_eq!(attention.len(), 2);
    let (ring_span, resident) = (attention[0], attention[1]);
    // the ring span: the ring's keys, values and row, from slice zero, 8 of 20 slices
    assert_eq!(argument(ring_span, 16), 0x5000);
    assert_eq!(argument(ring_span, 24), 0x6000);
    assert_eq!(argument(ring_span, 32), 0xe000 + 64);
    assert_eq!(argument(ring_span, FP8_FIRST_SLICE_ARGUMENT), 0);
    // the resident span: the layer's arena and the pool's row, from slice 8
    assert_eq!(argument(resident, 16), 0x3000);
    assert_eq!(argument(resident, 24), 0x4000);
    assert_eq!(argument(resident, 32), 0xd000);
    assert_eq!(argument(resident, FP8_FIRST_SLICE_ARGUMENT), 8);
    assert_eq!(
        ring_span.workgroups + resident.workgroups,
        whole_attention[0].workgroups
    );
    assert_eq!(ring_span.workgroups * 20, whole_attention[0].workgroups * 8);
    // the barrier stays at the head
    assert!(ring_span.barrier && !resident.barrier);
    // every other argument is the whole dispatch's
    for (offset, value) in &whole_attention[0].arguments {
        if ![16, 24, 32, FP8_FIRST_SLICE_ARGUMENT].contains(offset) {
            assert_eq!(argument(ring_span, *offset), *value, "word {offset}");
            assert_eq!(argument(resident, *offset), *value, "word {offset}");
        }
    }
}

/// A prefix that is the whole row is one ring span; a prefix that ends inside a slice keeps the
/// one dispatch.
#[test]
fn whole_row_prefixes_and_unaligned_prefixes() {
    let one = run(2_047, 1);
    let all = plan(one, Some(&ring(2_048)));
    let attention: Vec<_> = all
        .iter()
        .filter(|dispatch| dispatch.program != Program::AttentionFp8Fold)
        .collect();
    assert_eq!(attention.len(), 1);
    assert_eq!(argument(attention[0], 16), 0x5000);
    assert!(same(&plan(one, Some(&ring(1_000))), &plan(one, None)));
    assert_eq!(ring_boundary_slices(1_000, 9), None);
}

/// A run straddling the split doubling is two parts, each cut at its own shift: the prefix of 65,536
/// positions is 128 slices of 512 for the first part and 64 of 1,024 for the second, and both ring
/// spans end where the prefix does.
#[test]
fn a_run_straddling_the_doubling_cuts_each_part_at_its_own_shift() {
    let straddle = run(65_533, 5);
    let split = plan(straddle, Some(&ring(65_536)));
    let spans: Vec<_> = split
        .iter()
        .filter(|dispatch| dispatch.program != Program::AttentionFp8Fold)
        .collect();
    // part one (shift 9) reaches 65,536 positions = 128 slices, all in the ring; part two (shift 10)
    // reaches 65,538 = 65 slices: 64 in the ring and one resident
    assert_eq!(spans.len(), 3);
    assert_eq!(argument(spans[0], 84), 9);
    assert_eq!(argument(spans[0], 16), 0x5000);
    assert_eq!(argument(spans[1], 84), 10);
    assert_eq!(argument(spans[1], 16), 0x5000);
    assert_eq!(argument(spans[2], 84), 10);
    assert_eq!(argument(spans[2], FP8_FIRST_SLICE_ARGUMENT), 64);
    assert_eq!(argument(spans[2], 16), 0x3000);
}
