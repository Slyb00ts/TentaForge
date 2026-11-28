// =============================================================================
// File: decode_activation_card_tests.rs
// Description: The one-path rule under the decode-activation FP8 option (TF-P02-104, ADR-0050 amendment of
//              2026-11-08): on the 27B MXFP4 W4A4 model loaded with a plan that requires E4M3 decode
//              activations, a seat's logits rows have the same bits when it steps alone and inside batches of
//              2 to 64 seats (as many as the state pool holds), on one card and on the tensor pair.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::decode_activation_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Twin seats**, as `exchange_bf16_card_tests`: seat 0 and seat 1 hold the same prompt; every step seat 0
//! steps alone (the single-row pass, its quantizations in the row layout) and seat 1 among `size - 1`
//! others (passes of 16, 32, 48 and 64 rows, the sixteen-token tile layout); their rows must be equal bit
//! for bit and both take seat 0's pick. The per-token scale is a function of the token's own row, and the
//! products' contraction order of nothing but the plane, so nothing of the batch may reach a row.

use super::async_card_tests::{step, try_load_qwen_spanning};
use super::executor;
use super::vision_card_tests::{Host, path};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    BatchedStepRepr, GreedyPickRepr, PrecisionRoleRepr, PrefillChunkInput, precision_role,
};

/// The plan that asks for the option: `decode-activation` required, E4M3, one scale a token.
fn fp8_decode_plan() -> Vec<PrecisionRoleRepr> {
    vec![PrecisionRoleRepr::request(
        precision_role::DECODE_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_FP8_E4M3,
        [0; 4],
    )]
}

/// Twin rows under the option, alone and in batches, on one card or on the pair (`tensor`).
fn twin_rows_alone_and_in_batches(tensor: bool) {
    /// The id range asked for; the seats used are what the state pool gives (27 of the 27B on one card).
    const IDS: u32 = 65;
    const STEPS: usize = 21;
    let _lock = executor::plugin_lock();
    executor::reset();
    let qwen = path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    );
    let mut host = if tensor {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = Some(fp8_decode_plan());
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        &qwen,
        IDS,
        512,
        tensor,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let seat = host.seat(&text, 0);
    // **The seats the state pool holds** (ADR-0067): a seat past them is refused BUSY at its first word,
    // so the twin, the lone seat and the widest batch are cut from what the pool gives, one held back
    let supply = host.adapter.get_seat_supply(&seat).expect("a supply");
    let seats = u32::try_from(supply.free_seats.min(u64::from(IDS)))
        .expect("a seat count")
        .saturating_sub(1);
    assert!(
        seats >= 17,
        "the pool holds a sixteen-row batch beside the lone seat: {supply:?}"
    );
    let sizes: Vec<usize> = [2_usize, 9, 16, 23, 32, 48, 64]
        .into_iter()
        .filter(|size| *size < seats as usize)
        .chain(std::iter::once(seats as usize - 1))
        .collect();
    println!("decode-activation-fp8 supply={supply:?} seats={seats} batches={sizes:?}");
    let mut answer = vec![fp8_decode_plan()[0]; 32];
    let answered = host
        .adapter
        .get_precision_plan(&seat, &mut answer)
        .expect("the effective plan");
    let effective = answer[..answered as usize]
        .iter()
        .find(|entry| entry.role == precision_role::DECODE_ACTIVATION)
        .expect("a decode-activation entry");
    assert_eq!(
        effective.encoding,
        tenta_core_types::encoding_code::PLAN_FP8_E4M3,
        "the model computes E4M3 decode activations"
    );
    let prompt_of = |slot: u32| {
        &prompts[if slot <= 1 {
            0
        } else {
            slot as usize % prompts.len()
        }]
    };
    let mut next = vec![0_u32; seats as usize];
    let mut at = vec![0_u64; seats as usize];
    for slot in 0..seats {
        host.fresh_seat(&text, slot, prompt_of(slot).len() as u64 + STEPS as u64 + 8);
        let seat = host.seat(&text, 0);
        let chunk = [PrefillChunkInput {
            slot,
            decides: true,
            decode_row: false,
            first_position: 0,
            tokens: prompt_of(slot),
            prompt_end: prompt_of(slot).len() as u64,
        }];
        let mut row = vec![0.0_f32; vocabulary];
        host.adapter
            .prefill_rows(text.executable, &seat, &chunk, &mut [row.as_mut_slice()])
            .unwrap_or_else(|refusal| {
                panic!(
                    "the prompt of seat {slot}: {refusal:?}: {}",
                    host.refusal_detail()
                )
            });
        next[slot as usize] = GreedyPickRepr::of_row(&row).token;
        at[slot as usize] = prompt_of(slot).len() as u64;
    }
    assert_eq!(next[0], next[1], "the twins' prompts answer one pick");
    let rows_of = |host: &mut Host, steps: &[BatchedStepRepr]| -> Vec<Vec<f32>> {
        let seat = host.seat(&text, 0);
        let mut rows = vec![vec![0.0_f32; vocabulary]; steps.len()];
        let mut presence = vec![0_u8; steps.len()];
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .step_rows(text.executable, &seat, steps, &mut views, &mut presence)
                .expect("step_rows");
        }
        rows
    };
    let label = if tensor { "pair" } else { "one-card" };
    for round in 0..STEPS {
        let size = sizes[round % sizes.len()];
        let alone = rows_of(&mut host, &[step(0, next[0], at[0])]);
        let mut batch: Vec<BatchedStepRepr> = (1..=size as u32)
            .map(|slot| step(slot, next[slot as usize], at[slot as usize]))
            .collect();
        if round % 2 == 1 {
            batch.reverse();
        }
        assert_eq!(batch.len(), size);
        let rows = rows_of(&mut host, &batch);
        let twin = batch
            .iter()
            .position(|entry| entry.slot == 1)
            .expect("the twin rides in the batch");
        let differing = alone[0]
            .iter()
            .zip(&rows[twin])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{label} step {round}: seat 1 in a batch of {size} differs from seat 0 alone in {differing} logits"
        );
        assert!(
            alone[0].iter().all(|value| value.is_finite()),
            "{label} step {round}: a finite row"
        );
        let pick = GreedyPickRepr::of_row(&alone[0]).token;
        for (entry, row) in batch.iter().zip(&rows) {
            let slot = entry.slot as usize;
            next[slot] = if slot == 1 {
                pick
            } else {
                GreedyPickRepr::of_row(row).token
            };
            at[slot] += 1;
        }
        next[0] = pick;
        at[0] += 1;
        println!(
            "decode-activation-fp8 {label} step={round} batch={size} twin_row=equal pick={pick}"
        );
    }
    println!("decode-activation-fp8 {label} steps={STEPS} verdict=pass");
    executor::reset();
}

/// **Under the decode-activation FP8 option a row's bits are the same alone and in any batch, on one
/// card**: 21 steps, seat 1 in batches of 2 to 64 seats (up to what the state pool holds) (the order reversed every other step), every row
/// held to seat 0's lone row bit for bit, and the effective plan answering E4M3.
///
/// **Mutation caught:** a token scale over more than its own row (a tile's or a pass's maximum), a scale or
/// rounding that depends on the layout (row against tile), a quantization left folded into the program that
/// wrote its rows (MXFP4 in one pass, E4M3 in another), or a product whose order depends on the width.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf"]
fn a_rows_bits_under_fp8_decode_activations_are_the_same_alone_and_in_any_batch_on_one_card() {
    twin_rows_alone_and_in_batches(false);
}

/// **The same on the tensor pair** (BF16 exchange, the default): each card's row-parallel inputs take the
/// scale of the card's own shard, which is the same in every batch.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf"]
fn a_rows_bits_under_fp8_decode_activations_are_the_same_alone_and_in_any_batch_on_the_pair() {
    twin_rows_alone_and_in_batches(true);
}
