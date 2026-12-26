// =============================================================================
// File: transfer_async/stream_card_tests.rs
// Description: The permanent card test of the Stream engine's images (groups 30, 43 and 44): Qwen4-35B-A3B's published
//              prefix and a seat's whole context, past the indexer's budget, moved between card 0 and registered host
//              regions while the seats step, and stepped from the images bit for bit. Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia transfer_async::stream_card_tests -- --ignored
// =============================================================================

use super::card_tests::{
    Region, collect_landed, seat_image, seat_image_asynchronously, seat_image_synchronously,
    share_of, transfer_of,
};
use crate::plugin::stream_chunk_run_card_tests::{chunks_of, tokens, with_sealed_qwen4};
use crate::plugin::stream_cut_card_tests::{Served, step, write};
use crate::plugin::stream_store_card_tests::{HOST_STORE, prompt_on, spill};
use tenta_device::plugin::repr::{
    PREFIX_TRANSFER_WINDOW_BYTES, TRANSFER_KIND_EXPORT, TRANSFER_KIND_IMPORT,
};

/// The served window and the seats: the publisher, the seat the images land in, the seat that never leaves.
const POSITIONS: u64 = 8_192;
const SEATS: u64 = 3;
/// The published prefix: past the indexer's budget of 2,048 positions, so a step reads the blocks' indexer lanes.
const PREFIX: usize = 3_072;
/// One word of the floor's rows, the chunk every seat writes behind the prefix and the decode steps after it.
const CHUNK: usize = 128;
const STEPS: usize = 4;
const HANDLE: u64 = 7;

/// **The first byte two images differ at**, `None` for equal ones.
fn first_difference(one: &[u8], other: &[u8]) -> Option<usize> {
    if one.len() == other.len() {
        one.iter().zip(other).position(|(a, b)| a != b)
    } else {
        Some(one.len().min(other.len()))
    }
}

/// **A prefix and a seat of the Stream engine moved asynchronously are the synchronous images, and a seat stepped from
/// them answers the rows of a seat that never left.**
///
/// Seats 0 and 2 write one prefix of 3,072 tokens; seat 0's is published. Its image is read through group 30's windows,
/// then exported through group 44 into two registered regions at odd lengths while seat 0 writes its next chunk: the same
/// bytes. The handle is dropped and the image imported through group 44 into seat 1, which writes the same chunk and
/// decodes. Then seat 0's whole context, at a position inside a block, leaves through groups 43 and 44, the same bytes
/// from both; seat 1 is released and promised again, and the image lands in it through group 44 for further steps.
///
/// **Held bit for bit:** every deciding row and decode row of seats 0 and 1 against seat 2's. **Mutations caught**
/// (reasoned): an image without the indexer lanes, or with a lane at a pool's block bytes, selects other blocks past the
/// budget; a state part in another order than the snapshot's changes the recurrence.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_stream_prefix_and_seat_moved_asynchronously_step_the_rows_of_a_seat_that_never_left() {
    let ran = with_sealed_qwen4((POSITIONS, SEATS, 0), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let text = tokens(40_517, PREFIX + CHUNK + 2 * STEPS, vocabulary as u64);
        served
            .with(|model| {
                for _ in 0..SEATS {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                }
                let page = model.snapshot_state(2).len() as u64;
                model.set_snapshot_budget(0, 2 * page)?;
                let end = PREFIX + CHUNK;
                for slot in [2_u32, 0] {
                    for chunk in chunks_of(slot, &text, 0, &[CHUNK; PREFIX / CHUNK], false, end) {
                        assert!(write(model, &mut side, &chunk, None, 0)?, "a whole pass");
                    }
                }
                let share = share_of(0, HANDLE, PREFIX as u64);
                assert_eq!(model.publish_prefix(&share)?, 1, "the handle published");

                let size = model.export_prefix(&transfer_of(share, 0, 0), &mut [])?;
                assert!(size > page, "the prefix exports its blocks beside its page");
                let mut windows = vec![0_u8; size as usize];
                for (index, window) in windows.chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES).enumerate()
                {
                    let at = (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64;
                    assert_eq!(
                        model.export_prefix(&transfer_of(share, at, size), window)?,
                        size
                    );
                }

                // the same image through group 44, the publisher's next chunk queued beside the copies
                let whole = size as usize;
                let first = whole / 2 + 1_000;
                let regions = [
                    Region::register(model, first),
                    Region::register(model, whole - first),
                ];
                let segments = [
                    regions[0].segment(0, first),
                    regions[1].segment(0, whole - first),
                ];
                model.enqueue_export_prefix(&transfer_of(share, 0, size), &segments, 11)?;
                let mut rows = vec![vec![vec![0.0_f32; vocabulary]]; SEATS as usize];
                let chunk_of = |slot: u32| {
                    let mut chunk = chunks_of(slot, &text, PREFIX, &[CHUNK], true, end);
                    chunk.pop().expect("the chunk")
                };
                let row = &mut rows[0][0];
                assert!(
                    write(model, &mut side, &chunk_of(0), Some(row), 0)?,
                    "whole"
                );
                let answer = collect_landed(model, 11, size);
                assert_eq!(
                    (answer.kind, answer.image_bytes, answer.length),
                    (TRANSFER_KIND_EXPORT, size, size)
                );
                let mut moved = regions[0].read(model, 0, first);
                moved.extend(regions[1].read(model, 0, whole - first));
                assert_eq!(
                    first_difference(&moved, &windows),
                    None,
                    "the asynchronous image against group 30's"
                );
                assert_eq!(model.drop_prefix(&share)?, 1, "the handle dropped");

                // the image back into a seat that holds nothing, its history the host's record of the prefix
                let into = share_of(1, HANDLE + 1, PREFIX as u64);
                model.enqueue_import_prefix(&transfer_of(into, 0, size), &segments, 12)?;
                let answer = collect_landed(model, 12, size);
                assert_eq!(
                    (answer.kind, answer.positions),
                    (TRANSFER_KIND_IMPORT, PREFIX as u64)
                );
                for region in regions {
                    region.unregister(model);
                }
                side.attach_tokens(1, &text[..PREFIX]);
                for slot in [1_u32, 2] {
                    let row = &mut rows[slot as usize][0];
                    assert!(
                        write(model, &mut side, &chunk_of(slot), Some(row), 0)?,
                        "whole"
                    );
                }
                for (at, &token) in text.iter().enumerate().skip(end).take(STEPS) {
                    for slot in 0..SEATS as u32 {
                        let row = step(model, &mut side, vocabulary, slot, token, at)?;
                        rows[slot as usize].push(row);
                    }
                }

                // seat 0's whole context, its end inside a block, by both roads and into a seat taken again
                let held = (end + STEPS) as u64;
                let image = seat_image_synchronously(model, 0, held, 0);
                let size = image.len() as u64;
                let moved = seat_image_asynchronously(model, (0, held, 0), size, 21);
                assert_eq!(
                    first_difference(&moved, &image),
                    None,
                    "the asynchronous seat image against group 43's"
                );
                model.release_seat(1)?;
                model.reserve_seat(1, POSITIONS)?;
                let region = Region::register(model, image.len());
                region.write(model, 0, &moved);
                model.enqueue_import_seat(
                    &seat_image(1, held, 0, size, 0),
                    &[region.segment(0, image.len())],
                    22,
                )?;
                let answer = collect_landed(model, 22, size);
                assert_eq!(answer.positions, held, "the seat stands at the image's end");
                region.unregister(model);
                side.attach_tokens(1, &text[..held as usize]);
                for (at, &token) in text.iter().enumerate().skip(end + STEPS) {
                    for slot in 0..SEATS as u32 {
                        let row = step(model, &mut side, vocabulary, slot, token, at)?;
                        rows[slot as usize].push(row);
                    }
                }

                for (slot, name) in [(0_usize, "the exporting seat"), (1, "the imported seat")] {
                    for (at, (got, want)) in rows[slot].iter().zip(&rows[2]).enumerate() {
                        assert!(want.iter().all(|value| value.is_finite()), "row {at}");
                        let off = got
                            .iter()
                            .zip(want)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        assert_eq!(off, 0, "{name}: row {at}");
                    }
                }
                Ok::<(), crate::plugin::error::NvidiaRefusal>(())
            })
            .expect("the words run");
    });
    if ran.is_some() {
        eprintln!(
            "stream moves: a prefix, a seat and {} rows a seat, bit for bit",
            1 + 2 * STEPS
        );
    }
}

/// The image of the handle `share` names, read through group 30's windows; empty for a miss.
fn prefix_image(
    model: &mut Served,
    share: tenta_device::plugin::repr::PrefixShareRepr,
) -> crate::plugin::error::NvidiaResult<Vec<u8>> {
    let size = model.export_prefix(&transfer_of(share, 0, 0), &mut [])?;
    let mut image = vec![0_u8; size as usize];
    for (index, window) in image.chunks_mut(PREFIX_TRANSFER_WINDOW_BYTES).enumerate() {
        let at = (index * PREFIX_TRANSFER_WINDOW_BYTES) as u64;
        assert_eq!(
            model.export_prefix(&transfer_of(share, at, size), window)?,
            size
        );
    }
    Ok(image)
}

/// **A prefix whose oldest blocks lie in the host store is published, attached and moved as one whole on the card.**
///
/// Seats 0 and 1 write one prefix of 3,072 tokens; seat 0 stays on the card and its prefix is published. Seat 1's is
/// published, then its blocks spill (its handle renamed to the store's slots), then it is published a second time, over
/// the stored blocks: the word a new chat meets when the card is full. The image of both of seat 1's handles is seat 0's.
/// Seat 1 is released, its handles attached to seats 2 and 1, and every seat decodes the same tokens.
///
/// **Held bit for bit:** the three images, and each attached seat's decode rows against seat 0's. **Mutations caught**
/// (reasoned): the publication refused for a stored block (the fault found on 2026-12-26: a new chat's snapshot lost), a
/// handle not renamed at the spill (it reads the card blocks given back), a stored block's image read from the card.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_stream_prefix_with_stored_blocks_is_published_attached_and_moved_as_one_on_the_card() {
    let ran = with_sealed_qwen4(
        (POSITIONS, SEATS, HOST_STORE),
        |served, model, vocabulary| {
            let mut side = tenta_serving::side_rows::side_rows_of(model, None)
                .expect("the side rows")
                .expect("a qwen4exp model reads side rows");
            let text = tokens(71_203, PREFIX + STEPS, vocabulary as u64);
            served
                .with(|model| {
                    for _ in 0..SEATS {
                        let acquired = model.acquire_seat()?;
                        assert_eq!(acquired.exhausted, 0, "a seat id is free");
                        model.reserve_seat(acquired.seat, POSITIONS)?;
                    }
                    let page = model.snapshot_state(2).len() as u64;
                    model.set_snapshot_budget(0, 4 * page)?;
                    for slot in [0_u32, 1] {
                        prompt_on(model, &mut side, slot, &text, PREFIX)?;
                    }
                    let on_card = share_of(0, HANDLE, PREFIX as u64);
                    let before = share_of(1, HANDLE + 1, PREFIX as u64);
                    let after = share_of(1, HANDLE + 2, PREFIX as u64);
                    assert_eq!(model.publish_prefix(&on_card)?, 1, "the resident prefix");
                    assert_eq!(model.publish_prefix(&before)?, 1, "before the spill");
                    let stored = spill(model, 1)?;
                    assert_eq!(
                        model.publish_prefix(&after)?,
                        1,
                        "over {stored} stored blocks"
                    );

                    let resident = prefix_image(model, on_card)?;
                    assert!(resident.len() as u64 > page, "blocks beside the page");
                    for (share, name) in [(before, "published before"), (after, "published after")]
                    {
                        assert_eq!(
                            first_difference(&prefix_image(model, share)?, &resident),
                            None,
                            "the image of the prefix {name} the spill"
                        );
                    }

                    model.release_seat(1)?;
                    model.reserve_seat(1, POSITIONS)?;
                    for (slot, handle) in [(2_u32, HANDLE + 1), (1, HANDLE + 2)] {
                        let share = share_of(slot, handle, PREFIX as u64);
                        assert_eq!(model.attach_prefix(&share)?, PREFIX as u64, "seat {slot}");
                        side.attach_tokens(slot, &text[..PREFIX]);
                    }
                    // (a diagnostic beside the rows: what a decode step costs over the link for the stored blocks it reads)
                    let mut spent = [std::time::Duration::ZERO; 3];
                    for (at, &token) in text.iter().enumerate().skip(PREFIX) {
                        let began = std::time::Instant::now();
                        let want = step(model, &mut side, vocabulary, 0, token, at)?;
                        spent[0] += began.elapsed();
                        assert!(want.iter().all(|value| value.is_finite()), "position {at}");
                        for slot in [1_u32, 2] {
                            let began = std::time::Instant::now();
                            let got = step(model, &mut side, vocabulary, slot, token, at)?;
                            spent[slot as usize] += began.elapsed();
                            let off = got
                                .iter()
                                .zip(&want)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                            assert_eq!(off, 0, "seat {slot}: the row at position {at}");
                        }
                    }
                    eprintln!(
                        "stream stored prefix: a step on the card, over the attached prefixes: {:?}",
                        spent.map(|all| all / STEPS as u32)
                    );
                    for handle in [HANDLE, HANDLE + 1, HANDLE + 2] {
                        let share = share_of(0, handle, PREFIX as u64);
                        assert_eq!(model.drop_prefix(&share)?, 1, "handle {handle} dropped");
                    }
                    Ok::<u64, crate::plugin::error::NvidiaRefusal>(stored)
                })
                .expect("the words run")
        },
    );
    if let Some(stored) = ran {
        eprintln!(
            "stream stored prefix: {stored} stored blocks, three images and {STEPS} rows of two attached seats, bit for bit"
        );
    }
}
