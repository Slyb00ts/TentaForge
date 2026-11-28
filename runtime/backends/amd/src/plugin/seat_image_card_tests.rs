// =============================================================================
// File: seat_image_card_tests.rs
// Description: ABI 49 group 43 on the card (ADR-0013 amendment of 2026-11-14): a hybrid seat exported in windows, retired, acquired again and imported window by window steps the row of a twin seat that never left, alone and in a batch, on one card and on the tensor pair; the windows tile the image whatever their width; a range the seat cannot give is a miss, and a query's zero (a range, a seat holding no position) leaves its own seat-image-none record; an import into a seat that is not empty is the caller's INVALID, a header miss and a refused take each leave their own group 39 record, and a refused take leaves nothing taken.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::seat_image_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::async_card_tests::try_load_qwen_spanning;
use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use tenta_device::plugin::Status;
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    BatchedStepRepr, RefusalReasonRepr, SeatImageAnswerRepr, SeatImageRepr,
};

/// The device's last group 39 record: its code and its detail.
fn last_record(host: &mut Host) -> (u32, String) {
    let record = host
        .adapter
        .refusal_reason(host.device)
        .expect("the device's reason");
    (record.code, record.text().unwrap_or("").to_owned())
}

/// Group 30's window, which a seat image moves in too.
const WINDOW: u64 = tenta_device::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES as u64;

fn image(
    host: &Host,
    text: &Resident,
    slot: u32,
    len: u64,
    offset: u64,
    bytes: u64,
) -> SeatImageRepr {
    SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat: host.seat(text, slot),
        start: 0,
        len,
        offset,
        image_bytes: bytes,
        flags: 0,
        reserved: 0,
    }
}

/// The seat's image read in windows of `window` bytes.
fn export(host: &mut Host, text: &Resident, slot: u32, len: u64, window: u64) -> Vec<u8> {
    let bytes = host
        .adapter
        .export_seat(&image(host, text, slot, len, 0, 0), &mut [])
        .expect("the query");
    assert!(bytes > 0, "a seat standing at {len} gives an image");
    let mut out = vec![0_u8; bytes as usize];
    let mut offset = 0;
    while offset < bytes {
        let length = window.min(bytes - offset);
        let read = host
            .adapter
            .export_seat(
                &image(host, text, slot, len, offset, bytes),
                &mut out[offset as usize..(offset + length) as usize],
            )
            .expect("a window");
        assert_eq!(read, bytes);
        offset += length;
    }
    out
}

fn rows(
    host: &mut Host,
    text: &Resident,
    at: &[(u32, u32, u64)],
    vocabulary: usize,
) -> Vec<Vec<f32>> {
    let seat = host.seat(text, 0);
    let entries: Vec<BatchedStepRepr> = at
        .iter()
        .map(|&(slot, token, position)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position,
        })
        .collect();
    let mut rows = vec![vec![0.0_f32; vocabulary]; at.len()];
    let mut presence = vec![0_u8; at.len()];
    {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .step_rows(text.executable, &seat, &entries, &mut views, &mut presence)
            .expect("a batched step");
    }
    rows
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

fn round_trip(pair: bool) {
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let lock = executor::plugin_lock();
    executor::reset();
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    let (text, vocabulary, prompts) =
        try_load_qwen_spanning(&mut host, &qwen, 4, 2_048, pair, 2_048)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let workspace = host.seat(&text, 0);
    for slot in 0..2 {
        assert_eq!(
            host.adapter
                .acquire_seat(&workspace)
                .expect("an answer")
                .seat,
            slot
        );
    }
    let limits = host
        .adapter
        .get_seat_image_limits(&workspace)
        .expect("the limits");
    assert_eq!(
        (
            limits.ranged,
            limits.carries_drafter,
            limits.seat_reads_unfenced
        ),
        (0, 0, 0)
    );
    assert_eq!(limits.window_bytes, WINDOW);
    // seat 0 and its twin, seat 1, walk the same prompt and the same steps
    let prompt = prompts[1].clone();
    let mut next = 0_u32;
    for slot in 0..2 {
        host.fresh_seat(&text, slot, prompt.len() as u64 + 64);
        let row = host
            .prompt(&text, slot, &prompt, 2_048, vocabulary)
            .expect("a prompt");
        next = argmax(&row);
    }
    let mut at = prompt.len() as u64;
    for _ in 0..3 {
        let stepped = rows(
            &mut host,
            &text,
            &[(0, next, at), (1, next, at)],
            vocabulary,
        );
        assert_eq!(bits(&stepped[0]), bits(&stepped[1]), "the twins step alike");
        next = argmax(&stepped[0]);
        at += 1;
    }
    // ---- a range a hybrid seat cannot give is a miss ---------------------------------------------
    let ranged = SeatImageRepr {
        start: 16,
        len: at - 16,
        ..image(&host, &text, 0, at, 0, 0)
    };
    assert_eq!(
        host.adapter.export_seat(&ranged, &mut []).expect("asked"),
        0
    );
    // the query's zero leaves its own record, never an earlier word's
    assert_eq!(
        last_record(&mut host),
        (
            RefusalReasonRepr::OTHER,
            "seat-image-none: range".to_owned()
        )
    );
    // ---- export in windows: the windows tile the image whatever their width ----------------------
    let whole = export(&mut host, &text, 0, at, WINDOW);
    // (a second pass in the same windows is the timed one: the first also opens the card's queue)
    let exported = std::time::Instant::now();
    let again = export(&mut host, &text, 0, at, WINDOW);
    let export_seconds = exported.elapsed().as_secs_f64();
    assert!(whole == again, "the image is the same read twice");
    let narrow = export(&mut host, &text, 0, at, 1 << 20);
    assert!(
        whole == narrow,
        "the image is the same in windows of 32 MiB and of 1 MiB"
    );
    let bytes = whole.len() as u64;
    let first = &whole[..WINDOW.min(bytes) as usize];
    // ---- an image into a seat that is not empty is the caller's `INVALID`, never a lost device ---
    // (it crossed as `DEVICE_LOST` and fenced the card); seat 1 keeps every position, which the
    // twin's rows below prove
    let held = host
        .adapter
        .import_seat(&image(&host, &text, 1, at, 0, bytes), first)
        .expect_err("seat 1 holds positions");
    assert_eq!(held.status(), Status::INVALID, "{held:?}");
    let (code, detail) = last_record(&mut host);
    assert_eq!(code, RefusalReasonRepr::OTHER, "{detail}");
    assert!(
        detail.starts_with("the import was refused: seat 1 takes an image only empty"),
        "{detail}"
    );
    // ---- seat 0 leaves and comes back -----------------------------------------------------------
    host.adapter
        .release_seat(&host.seat(&text, 0))
        .expect("released");
    host.adapter
        .retire_seat(&host.seat(&text, 0))
        .expect("retired");
    assert_eq!(
        host.adapter
            .acquire_seat(&workspace)
            .expect("an answer")
            .seat,
        0
    );
    // ---- a seat holding no position answers a zero and names why ----------------------------------
    assert_eq!(
        host.adapter
            .export_seat(&image(&host, &text, 0, at, 0, 0), &mut [])
            .expect("asked"),
        0
    );
    assert_eq!(
        last_record(&mut host),
        (
            RefusalReasonRepr::OTHER,
            "seat-image-none: no-positions".to_owned()
        )
    );
    // ---- a header that is not this model's: a miss with its own record (`other`), nothing taken --
    let mut forged = whole[..192].to_vec();
    forged[0] ^= 0xff;
    let missed = host
        .adapter
        .import_seat(&image(&host, &text, 0, at, 0, 192), &forged)
        .expect("a miss answers OK");
    assert_eq!((missed.positions, missed.exhausted), (0, 0), "{missed:?}");
    let (code, detail) = last_record(&mut host);
    assert_eq!(code, RefusalReasonRepr::OTHER, "{detail}");
    assert!(
        detail.starts_with("the import missed: the seat image's header"),
        "{detail}"
    );
    // ---- a take a card refuses (its room, after the seat's promise and record): the word refused, and
    // nothing of it stays taken on any card (the `?` that skipped the give-back) ------------------
    let before = executor::seat_blocks_for_a_test(text.model.0.raw, 0).expect("the blocks");
    let free_before = executor::card_free_blocks_for_a_test(text.model.0.raw);
    {
        let _armed = crate::kernels::schedule::room_short_for_tests::arm(&lock, 0, 0);
        let refused = host
            .adapter
            .import_seat(&image(&host, &text, 0, at, 0, bytes), first)
            .expect_err("the card's room refused");
        assert_eq!(refused.status(), Status::BUSY, "{refused:?}");
    }
    let after = executor::seat_blocks_for_a_test(text.model.0.raw, 0).expect("the blocks");
    assert!(
        after.iter().all(|(blocks, _)| blocks.is_empty()),
        "the refused take left seat 0 holding {after:?}"
    );
    assert_eq!(
        after.iter().map(|card| card.1).collect::<Vec<_>>(),
        before.iter().map(|card| card.1).collect::<Vec<_>>(),
        "the blocks in use on every card are as before the take"
    );
    assert_eq!(
        executor::card_free_blocks_for_a_test(text.model.0.raw),
        free_before,
        "the free blocks on every card are as before the take"
    );
    let mut answer = SeatImageAnswerRepr::nothing();
    let mut offset = 0;
    let imported = std::time::Instant::now();
    while offset < bytes {
        let length = WINDOW.min(bytes - offset);
        answer = host
            .adapter
            .import_seat(
                &image(&host, &text, 0, at, offset, bytes),
                &whole[offset as usize..(offset + length) as usize],
            )
            .expect("a window");
        offset += length;
    }
    let import_seconds = imported.elapsed().as_secs_f64();
    assert_eq!(
        answer.positions, at,
        "the seat stands where it left: {answer:?}"
    );
    assert_eq!(answer.exhausted, 0);
    // ---- its next step is the twin's, in a batch and alone --------------------------------------
    let stepped = rows(
        &mut host,
        &text,
        &[(0, next, at), (1, next, at)],
        vocabulary,
    );
    assert_eq!(
        bits(&stepped[0]),
        bits(&stepped[1]),
        "an imported seat steps the row of a seat that never left, in a batch"
    );
    next = argmax(&stepped[0]);
    at += 1;
    let alone = rows(&mut host, &text, &[(0, next, at)], vocabulary);
    let twin = rows(&mut host, &text, &[(1, next, at)], vocabulary);
    assert_eq!(bits(&alone[0]), bits(&twin[0]), "and alone");
    // the image of the imported seat is the twin's
    assert!(
        export(&mut host, &text, 0, at + 1, WINDOW) == export(&mut host, &text, 1, at + 1, WINDOW),
        "the imported seat's image is its twin's"
    );
    eprintln!(
        "seat image ({}): {bytes} bytes at {at} positions, rows bit for bit; diagnostic rates: \
         export {:.2} GB/s, import {:.2} GB/s",
        if pair { "pair" } else { "one card" },
        bytes as f64 / 1e9 / export_seconds,
        bytes as f64 / 1e9 / import_seconds,
    );
    drop(host);
    executor::reset();
}

/// **One card**: the served 27B MXFP4 file.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn an_imported_seat_steps_the_row_of_a_seat_that_never_left() {
    round_trip(false);
}

/// **The tensor pair**: every card's part moves with the seat.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf (TENTA_QWEN38_MXFP4)"]
fn an_imported_seat_steps_the_row_of_a_seat_that_never_left_on_the_pair() {
    round_trip(true);
}
