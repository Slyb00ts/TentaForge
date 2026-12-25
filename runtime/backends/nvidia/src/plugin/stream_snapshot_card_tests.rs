// =============================================================================
// File: stream_snapshot_card_tests.rs
// Description: The permanent card test of the Stream engine's published prefixes: a snapshot page copied into page-locked
//              memory without waiting while the seat's next pass is already queued behind it, and a seat restored from it
//              the same way, on one card and over a span by layers: the page and every row after it, bit for bit.
//              Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia stream_snapshot_card_tests -- --ignored --nocapture
// =============================================================================

use super::stream_chunk_run_card_tests::{
    Spread, chunks_of, differing, tokens, with_sealed_qwen4_on,
};
use super::stream_cut_card_tests::{step, write};
use tenta_device::plugin::repr::{ModelHandle, PrefixShareRepr, SecurityEnvelope, WorkspaceHandle};

/// The served window and the seats: the publisher, the seat that attaches, the seat nothing is published of.
const POSITIONS: u64 = 4_096;
const SEATS: u64 = 3;
/// The published prefix, on the snapshot grid, the chunk every seat writes behind it and the decode steps after that.
const PREFIX: usize = 1_024;
const CHUNK: usize = 128;
const STEPS: usize = 3;
/// The published handle.
const HANDLE: u64 = 7;

/// The word of the handle's prefix of `positions` for `slot`.
fn share_of(slot: u32, positions: u64) -> PrefixShareRepr {
    PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        model: ModelHandle::new(1, 1),
        workspace: WorkspaceHandle::new(1, 1),
        slot,
        scope: PrefixShareRepr::SCOPE_TENANT,
        handle: HANDLE,
        positions,
        owner_tenant: 5,
        owner_context: 9,
    }
}

/// **A page copied without waiting is the state the seat stood at, and a seat restored from it goes on as the seat that
/// was never published** ([`crate::stream::serve`]'s `queue_page`, both ways).
///
/// Qwen4-35B-A3B laid over the cards as `spread` names. Seats 0 and 2 write one prefix of 1,024 tokens; seat 0's is
/// published and its next chunk of 128 rows is written at once, so the pass that overwrites the seat's state is queued
/// while the page may still be copied. Seat 1 attaches the prefix, writes the same chunk and decodes. Held bit for bit:
/// the store's page against seat 2's state read synchronously at the prefix; the deciding row and three decode rows of
/// seats 0 and 1 against seat 2's. The store page-locked every page of its budget, so the copies were the queued ones.
fn published_and_restored(spread: Spread<'_>) {
    let ran = with_sealed_qwen4_on(
        (POSITIONS, SEATS, 0),
        spread,
        |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(40_517, PREFIX + CHUNK + STEPS, vocabulary as u64);
            served
                .with(|model| {
                    for _ in 0..SEATS {
                        let acquired = model.acquire_seat()?;
                        assert_eq!(acquired.exhausted, 0, "a seat id is free");
                        model.reserve_seat(acquired.seat, POSITIONS)?;
                    }
                    let page = model.snapshot_state(2).len();
                    model.set_snapshot_budget(0, 2 * page as u64)?;
                    let filled = model.snapshot_fill().expect("a fill");
                    assert_eq!(
                        (filled.pages, filled.registered),
                        (2, 2),
                        "{:?}",
                        filled.reason
                    );
                    let prefix = [CHUNK; PREFIX / CHUNK];
                    let end = PREFIX + CHUNK;
                    for slot in [2_u32, 0] {
                        for chunk in chunks_of(slot, &text, 0, &prefix, false, end) {
                            assert!(write(model, &mut side, &chunk, None, 0)?, "a whole pass");
                        }
                    }
                    // what the seat stands at, read with the card at rest, of the seat that is never published
                    let want = model.snapshot_state(2);
                    assert_eq!(model.publish_prefix(&share_of(0, PREFIX as u64))?, 1);
                    let mut rows = vec![vec![vec![0.0_f32; vocabulary]]; SEATS as usize];
                    let chunk_of = |slot: u32| {
                        let mut chunk = chunks_of(slot, &text, PREFIX, &[CHUNK], true, end);
                        chunk.pop().expect("the chunk")
                    };
                    let one = &mut rows[0][0];
                    assert!(
                        write(model, &mut side, &chunk_of(0), Some(one), 0)?,
                        "whole"
                    );
                    let held = model
                        .snapshot_page(HANDLE, page)
                        .expect("the handle's page");
                    assert_eq!(differing(&held, &want), 0, "the published page");
                    // the seat that attaches: its history the host's record of the prefix
                    assert_eq!(
                        model.attach_prefix(&share_of(1, PREFIX as u64))?,
                        PREFIX as u64
                    );
                    side.attach_tokens(1, &text[..PREFIX]);
                    for slot in [1_u32, 2] {
                        let row = &mut rows[slot as usize][0];
                        assert!(
                            write(model, &mut side, &chunk_of(slot), Some(row), 0)?,
                            "whole"
                        );
                    }
                    for (at, &token) in text.iter().enumerate().skip(end) {
                        for slot in 0..SEATS as u32 {
                            let row = step(model, &mut side, vocabulary, slot, token, at)?;
                            rows[slot as usize].push(row);
                        }
                    }
                    for (slot, name) in [(0_usize, "the publisher"), (1, "the attached seat")] {
                        for (at, (got, want)) in rows[slot].iter().zip(&rows[2]).enumerate() {
                            let off = got
                                .iter()
                                .zip(want)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                            assert_eq!(off, 0, "{name}: row {at}");
                        }
                    }
                    assert_eq!(model.drop_prefix(&share_of(0, 0))?, 1);
                    Ok(())
                })
                .expect("the words run");
        },
    );
    if ran.is_some() {
        eprintln!(
            "stream snapshot: {spread:?}: the page, two seats' chunk and {STEPS} decode rows, bit for bit"
        );
    }
}

#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_stream_snapshot_copied_without_waiting_is_the_state_it_was_asked_at() {
    published_and_restored(Spread::One);
}

#[test]
#[ignore = "a GPU process: opens cards 0 and 1 and loads the whole Qwen4-35B-A3B Q4_K_M file over them (21 GB)"]
fn a_spans_snapshot_copied_without_waiting_is_the_state_it_was_asked_at() {
    published_and_restored(Spread::Layers(&[20, 40]));
}
