// =============================================================================
// File: async_card_tests.rs
// Description: ABI 36 group 35 (ADR-0064) on the card: enqueue_step_rows + collect_step answer step_rows' rows bit for bit over a random plan on the Qwen 3.8 hybrid model (batches of one to three seats, a pass completed early by another word, a second ticket refused), and the host's work between enqueue and collect overlaps the device step.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::async_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **In-process hosting**, through the adapter's own admission of every word (live tickets, `BUSY`
//! on a seat with one, destinations admitted before a write). The model is the 19 GB Qwen 3.8
//! Q4_K_M the other step-rows card tests load (`TENTA_QWEN38`), on the mixed engine, whose pass
//! the backend leaves in flight.

use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use std::time::{Duration, Instant};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{BatchedStepRepr, STEP_STATE_FAILED, STEP_STATE_PENDING};
use tenta_device::plugin::status::Status;

/// The Qwen 3.8 text model loaded over `seats` seats through the words, and its vocabulary.
pub(super) fn load_qwen(host: &mut Host, seats: u32) -> (Resident, usize, Vec<Vec<u32>>) {
    load_qwen_over(host, seats, 4096)
}

/// [`load_qwen`] with `context` positions a seat (the whole pool is `seats * context`).
pub(super) fn load_qwen_over(
    host: &mut Host,
    seats: u32,
    context: u64,
) -> (Resident, usize, Vec<Vec<u32>>) {
    let qwen = path(
        "TENTA_QWEN38",
        tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf"),
    );
    load_qwen_file(host, &qwen, seats, context)
}

/// A loaded Qwen text model: its resident, its vocabulary and three encoded prompts.
pub(super) type LoadedQwen = (Resident, usize, Vec<Vec<u32>>);

/// A refused seal: the refusal and the device's reason (ABI 42).
pub(super) type SealRefused = (tenta_device::plugin::PluginRefusal, String);

/// [`load_qwen_over`] of the hybrid Qwen file `qwen`.
pub(super) fn load_qwen_file(
    host: &mut Host,
    qwen: &std::path::Path,
    seats: u32,
    context: u64,
) -> (Resident, usize, Vec<Vec<u32>>) {
    try_load_qwen_file(host, qwen, seats, context)
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"))
}

/// [`load_qwen_file`], answering a refused seal with its refusal and the device's reason.
pub(super) fn try_load_qwen_file(
    host: &mut Host,
    qwen: &std::path::Path,
    seats: u32,
    context: u64,
) -> Result<LoadedQwen, SealRefused> {
    try_load_qwen_spanning(
        host,
        qwen,
        seats,
        context,
        false,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
}

/// [`try_load_qwen_file`], and with `tensor` the load is a tensor group over the host's pair.
pub(super) fn try_load_qwen_spanning(
    host: &mut Host,
    qwen: &std::path::Path,
    seats: u32,
    context: u64,
    tensor: bool,
    prefill_chunk: u64,
) -> Result<LoadedQwen, SealRefused> {
    use std::rc::Rc;
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::{PromptEncoder, PromptText};
    use tenta_serving::producer::ManifestProducer;
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, qwen),
        "{:?}",
        original.refusal()
    );
    let model = Rc::clone(original.model().expect("the admitted model"));
    let snapshot = model.snapshot().expect("a snapshot");
    let vocabulary = snapshot.shape().vocabulary;
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a sealed schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let text = host.try_load_spanning(
        produced.manifest(),
        &super::tests::snapshot_repr(&snapshot),
        context,
        vocabulary as u64 * 4,
        seats,
        prefill_chunk,
        tensor,
        |write| {
            produced
                .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk was written");
            Ok(())
        },
    )?;
    let encoder = model.encoder_without_framing().expect("an encoder");
    let prompts = [
        "Explain in two sentences why the sky is blue at noon and red at sunset.",
        "Write a short poem about a lighthouse keeper who counts the waves every night.",
        "List three differences between a compiler and an interpreter, briefly.",
    ]
    .iter()
    .map(|question| {
        encoder
            .encode(&PromptText::markup(&format!(
                "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )))
            .expect("encoded")
    })
    .collect();
    Ok((text, vocabulary, prompts))
}

pub(super) fn step(slot: u32, token: u32, position: u64) -> BatchedStepRepr {
    BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    }
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect())
        .collect()
}

/// `step_rows` of `steps`, its rows and count.
fn step_rows(
    host: &mut Host,
    text: &Resident,
    steps: &[BatchedStepRepr],
    vocabulary: usize,
) -> (Vec<Vec<f32>>, u64) {
    let mut rows = vec![vec![0.0_f32; vocabulary]; steps.len()];
    let mut presence = vec![0_u8; steps.len()];
    let seat = host.seat(text, 0);
    let written = {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .step_rows(text.executable, &seat, steps, &mut views, &mut presence)
            .expect("a synchronous step")
    };
    assert!(presence.iter().all(|mark| *mark == 1));
    (rows, written)
}

/// `collect_step` of `ticket` over `steps` rows.
fn collect(
    host: &mut Host,
    text: &Resident,
    ticket: u64,
    steps: usize,
    vocabulary: usize,
) -> (Vec<Vec<f32>>, u64) {
    let mut rows = vec![vec![0.0_f32; vocabulary]; steps];
    let mut presence = vec![0_u8; steps];
    let written = {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .collect_step(text.executable, ticket, &mut views, &mut presence)
            .expect("the ticket collected")
    };
    assert!(presence.iter().all(|mark| *mark == 1));
    (rows, written)
}

/// **`enqueue_step_rows` + `collect_step` answer `step_rows`' rows bit for bit** (ADR-0064 §1),
/// over a random plan on the Qwen 3.8 hybrid model: three seats stepped synchronously and three
/// more, holding the same prompts, stepped under tickets with the same tokens at the same
/// positions, in batches of one to three seats in a random order. While a ticket is live the poll
/// answers it, an observation word answers, a second ticket of the executable is `BUSY`, a step on
/// one of its seats is `BUSY`; every fourth round a prompt on a spare seat completes the pass
/// early (the rows then come from the model's staging). Every collected row, count and presence
/// byte equals the synchronous word's.
#[test]
#[ignore = "opens /dev/kfd and needs the 19 GB Qwen 3.8 Q4_K_M file"]
fn enqueue_and_collect_answer_step_rows_bit_for_bit() {
    const SIDE: u32 = 3;
    const ROUNDS: u64 = 24;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let spare = 2 * SIDE;
    let (text, vocabulary, prompts) = load_qwen(&mut host, 2 * SIDE + 1);
    // ---- the same prompt on a synchronous seat and its asynchronous twin ---------------------
    let mut next = Vec::new();
    let mut at = Vec::new();
    for index in 0..SIDE {
        let prompt = &prompts[index as usize];
        for slot in [index, index + SIDE] {
            host.fresh_seat(&text, slot, prompt.len() as u64 + ROUNDS + 8);
        }
        let first = host
            .prompt(&text, index, prompt, 64, vocabulary)
            .expect("the synchronous seat's prompt");
        let twin = host
            .prompt(&text, index + SIDE, prompt, 64, vocabulary)
            .expect("the twin's prompt");
        assert_eq!(
            bits(std::slice::from_ref(&first)),
            bits(&[twin]),
            "seat {index}: the twins' prompts agree"
        );
        next.push(argmax(&first));
        at.push(prompt.len() as u64);
    }
    // ---- the plan --------------------------------------------------------------------------
    let mut random = 0x2545_f491_4f6c_dd1d_u64;
    let mut draw = move || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random
    };
    let (mut pending_polls, mut early) = (0_u32, 0_u32);
    for round in 0..ROUNDS {
        let mask = draw() % 7 + 1;
        let mut chosen: Vec<u32> = (0..SIDE).filter(|index| mask & (1 << index) != 0).collect();
        if draw() % 2 == 0 {
            chosen.reverse();
        }
        let synchronous: Vec<BatchedStepRepr> = chosen
            .iter()
            .map(|&index| step(index, next[index as usize], at[index as usize]))
            .collect();
        let twins: Vec<BatchedStepRepr> = chosen
            .iter()
            .map(|&index| step(index + SIDE, next[index as usize], at[index as usize]))
            .collect();
        let (reference, reference_count) = step_rows(&mut host, &text, &synchronous, vocabulary);
        let ticket = 100 + round;
        let seat = host.seat(&text, 0);
        host.adapter
            .enqueue_step_rows(text.executable, &seat, &twins, ticket)
            .expect("enqueued");
        let state = host
            .adapter
            .poll_step(text.executable, ticket)
            .expect("polled");
        assert_ne!(
            state.state, STEP_STATE_FAILED,
            "round {round}: seats {chosen:?}, code {}",
            state.code
        );
        if state.state == STEP_STATE_PENDING {
            pending_polls += 1;
        }
        host.adapter
            .get_seat_capacity(&host.seat(&text, twins[0].slot))
            .expect("an observation word answers while the ticket is live");
        let busy = host
            .adapter
            .enqueue_step_rows(
                text.executable,
                &seat,
                &[step(spare, 1, 0)],
                ticket + 10_000,
            )
            .expect_err("one ticket an executable");
        assert_eq!(busy.status(), Status::BUSY, "a second ticket");
        let mut scratch = vec![0.0_f32; vocabulary];
        let busy = host
            .adapter
            .step_rows(
                text.executable,
                &seat,
                &twins[..1],
                &mut [scratch.as_mut_slice()],
                &mut [0],
            )
            .expect_err("a step on a live seat");
        assert_eq!(busy.status(), Status::BUSY, "a live seat");
        if round % 4 == 3 {
            // another word on the model completes the pass first, into the model's staging
            host.fresh_seat(&text, spare, 128);
            host.prompt(&text, spare, &prompts[(round % 3) as usize], 64, vocabulary)
                .expect("a prompt on the spare seat");
            early += 1;
        }
        let (answered, count) = collect(&mut host, &text, ticket, twins.len(), vocabulary);
        assert_eq!(count, reference_count, "round {round}: the count");
        assert!(
            bits(&answered) == bits(&reference),
            "round {round}: the collected rows are step_rows' bit for bit (seats {chosen:?})"
        );
        let gone = host
            .adapter
            .poll_step(text.executable, ticket)
            .expect_err("a collected ticket is gone");
        assert_eq!(gone.status(), Status::INVALID);
        for (index, row) in chosen.iter().zip(&reference) {
            next[*index as usize] = argmax(row);
            at[*index as usize] += 1;
        }
    }
    println!(
        "async-bits rounds={ROUNDS} pending_at_first_poll={pending_polls} completed_early={early}"
    );
    // ---- a ticket live at close: the pass is waited for as its engine goes, nothing hangs ----
    let seat = host.seat(&text, 0);
    let twins: Vec<BatchedStepRepr> = (0..SIDE)
        .map(|index| step(index + SIDE, next[index as usize], at[index as usize]))
        .collect();
    host.adapter
        .enqueue_step_rows(text.executable, &seat, &twins, 9_999)
        .expect("enqueued and never collected");
    let closing = Instant::now();
    drop(host);
    executor::reset();
    println!(
        "async-close live_ticket=1 closed_ms={:.1}",
        closing.elapsed().as_secs_f64() * 1e3
    );
}

/// Spins on the host for `length`, as a serving loop's sampling and admission would.
fn host_work(length: Duration) -> u64 {
    let began = Instant::now();
    let mut value = 0x9e37_79b9_u64;
    while began.elapsed() < length {
        for _ in 0..1_000 {
            value = value
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
        }
    }
    std::hint::black_box(value)
}

fn median(values: &mut [Duration]) -> Duration {
    values.sort();
    values[values.len() / 2]
}

/// **The host's work between enqueue and collect overlaps the device step** (ADR-0064 §1): three
/// seats decode in turns, the synchronous word followed by host work as long as its median step,
/// against an enqueue, the same host work, and the collect. The overlapped round's median wall must
/// be well under the sum (the device step and the host work), and its rows the same.
#[test]
#[ignore = "opens /dev/kfd and needs the 19 GB Qwen 3.8 Q4_K_M file"]
fn host_work_overlaps_the_device_step() {
    const SEATS: u32 = 3;
    const ROUNDS: usize = 16;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let (text, vocabulary, prompts) = load_qwen(&mut host, 2 * SEATS);
    // seats 0..3 synchronous, 3..6 their asynchronous twins, holding the same prompts
    let mut next = Vec::new();
    let mut at = Vec::new();
    for index in 0..SEATS {
        let prompt = &prompts[index as usize];
        let mut first = None;
        for slot in [index, index + SEATS] {
            host.fresh_seat(&text, slot, prompt.len() as u64 + 2 * ROUNDS as u64 + 8);
            first = Some(
                host.prompt(&text, slot, prompt, 64, vocabulary)
                    .expect("a prompt"),
            );
        }
        next.push(argmax(&first.expect("the prompt's row")));
        at.push(prompt.len() as u64);
    }
    // warm both roads, then price the device step alone
    let mut device = Vec::new();
    let mut synchronous_wall = Vec::new();
    let mut overlapped_wall = Vec::new();
    for round in 0..ROUNDS {
        let steps: Vec<BatchedStepRepr> = (0..SEATS)
            .map(|index| step(index, next[index as usize], at[index as usize]))
            .collect();
        let twins: Vec<BatchedStepRepr> = (0..SEATS)
            .map(|index| step(index + SEATS, next[index as usize], at[index as usize]))
            .collect();
        let began = Instant::now();
        let (reference, _) = step_rows(&mut host, &text, &steps, vocabulary);
        let alone = began.elapsed();
        // the host's work as long as the median device step seen so far (the first round's own)
        let work = if device.is_empty() {
            alone
        } else {
            median(&mut device.clone())
        };
        host_work(work);
        let synchronous = began.elapsed();
        let seat = host.seat(&text, 0);
        let began = Instant::now();
        host.adapter
            .enqueue_step_rows(text.executable, &seat, &twins, 500 + round as u64)
            .expect("enqueued");
        host_work(work);
        let (answered, _) = collect(
            &mut host,
            &text,
            500 + round as u64,
            twins.len(),
            vocabulary,
        );
        let overlapped = began.elapsed();
        assert!(
            bits(&answered) == bits(&reference),
            "round {round}: the overlapped rows are step_rows'"
        );
        device.push(alone);
        // the first two rounds warm both roads
        if round >= 2 {
            synchronous_wall.push(synchronous);
            overlapped_wall.push(overlapped);
        }
        for (index, row) in reference.iter().enumerate() {
            next[index] = argmax(row);
            at[index] += 1;
        }
    }
    let (device, synchronous, overlapped) = (
        median(&mut device),
        median(&mut synchronous_wall),
        median(&mut overlapped_wall),
    );
    println!(
        "async-overlap seats={SEATS} device_step_ms={:.2} sync_plus_work_ms={:.2} \
         enqueue_work_collect_ms={:.2} saved={:.1}%",
        device.as_secs_f64() * 1e3,
        synchronous.as_secs_f64() * 1e3,
        overlapped.as_secs_f64() * 1e3,
        100.0 * (1.0 - overlapped.as_secs_f64() / synchronous.as_secs_f64())
    );
    assert!(
        overlapped.as_secs_f64() < 0.8 * synchronous.as_secs_f64(),
        "the overlapped round ({overlapped:?}) is not well under the device step plus the host \
         work ({synchronous:?})"
    );
    drop(host);
    executor::reset();
}
