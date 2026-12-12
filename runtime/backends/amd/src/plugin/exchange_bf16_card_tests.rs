// =============================================================================
// File: exchange_bf16_card_tests.rs
// Description: The one-path rule on the AMD tensor group's BF16 exchange (TF-P02-104, owner
//              decisions of 2026-11-08: the BF16 exchange on every group size), through the words:
//              a seat's logits rows have the same bits when it steps alone (the single-row pass) and
//              inside batches of 2 to 32 seats (passes of 16 and 32 rows with fewer real ones), on
//              the 27B MXFP4 W4A4 loaded with no plan (the BF16 default) on the real pair and as
//              groups of 3, 4 and 8 rank engines emulated on one card (`tp-emulate`); and under the
//              exact `f32` exchange a group of 2 or 4 (depth-aligned) answers one card's rows bit
//              for bit.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::exchange_bf16_card_tests::a_rows_bits_on_the_bf16_pair_are_the_same_alone_and_in_any_batch -- --ignored --exact --nocapture
//          (each test alone in its own process: tp-emulate is process-wide)
// =============================================================================

//! **Twin seats.** Seat 0 and seat 1 hold the same prompt, each written by its own one-chunk
//! prefill. Every step, seat 0 steps alone and seat 1 steps among `size - 1` other seats; their rows
//! must be equal bit for bit, and both then take seat 0's greedy pick, so the next step starts from
//! the same state. The other seats take their own picks. The test opens both cards and is ignored.

use super::async_card_tests::{step, try_load_qwen_spanning};
use super::executor;
use super::vision_card_tests::{Host, path};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    BatchedStepRepr, GreedyPickRepr, PrecisionRoleRepr, PrefillChunkInput, TensorCompositionRepr,
    precision_role,
};

/// **Where a test's group runs**: the real pair, or `ranks` rank engines emulated on one card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    One,
    Pair,
    Emulated(usize),
}

impl Group {
    fn ranks(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Pair => 2,
            Self::Emulated(ranks) => ranks as u32,
        }
    }

    /// The host of the group's cards, the emulation asked before the load (process-wide).
    fn host(self) -> Host {
        match self {
            Self::One => Host::open(),
            Self::Pair => Host::open_pair(),
            Self::Emulated(ranks) => {
                crate::diagnostics::tp_emulate(ranks).expect("an emulated group");
                Host::open()
            }
        }
    }
}

/// The plan of the exact `f32` exchange (`--exchange-precision f32`).
fn f32_exchange_plan() -> Vec<PrecisionRoleRepr> {
    vec![PrecisionRoleRepr::request(
        precision_role::TENSOR_PARALLEL_EXCHANGE,
        PrecisionRoleRepr::REQUIRED,
        0,
        [0; 4],
    )]
}

fn qwen() -> std::path::PathBuf {
    path(
        "TENTA_QWEN38_MXFP4",
        tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf"),
    )
}

/// The small hybrid file, for the groups the 27B cannot hold emulated on one card (eight ranks).
fn qwen_small() -> std::path::PathBuf {
    path(
        "TENTA_QWEN_SMALL",
        tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf"),
    )
}

/// **A row's bits on the BF16 pair are the same alone and in any batch**: 24 steps, each with seat 1
/// in a batch of 2, 9, 16, 23 or 32 seats (the order of the batch reversed every other step), every
/// row of seat 1 held to seat 0's lone row, bit for bit, and the composition holding BF16.
///
/// **Mutation caught:** a rounding, a sum order or a product shape that depends on the pass's width
/// or on the other rows (the single-row pass's T1 products against the sixteen-token tiles), or a
/// BF16 mirror whose padding tokens reach a real row.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf"]
fn a_rows_bits_on_the_bf16_pair_are_the_same_alone_and_in_any_batch() {
    twin_rows_alone_and_in_batches(Group::Pair, 33, &[2, 9, 16, 23, 32]);
}

/// **The same on a group of three rank engines** (one card, `tp-emulate=3`): the BF16 exchange of
/// a group past a pair, its rank tree `(P0 + P1) + P2`, a row's bits alone and in batches.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf; run alone (tp-emulate is process-wide)"]
fn a_rows_bits_on_a_bf16_group_of_three_are_the_same_alone_and_in_any_batch() {
    twin_rows_alone_and_in_batches(Group::Emulated(3), 17, &[2, 5, 9, 16]);
}

/// **The same on a group of four rank engines** (`tp-emulate=4`): the tree `(P0 + P1) + (P2 + P3)`.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf; run alone (tp-emulate is process-wide)"]
fn a_rows_bits_on_a_bf16_group_of_four_are_the_same_alone_and_in_any_batch() {
    twin_rows_alone_and_in_batches(Group::Emulated(4), 17, &[2, 5, 9, 16]);
}

/// **The same on a group of eight rank engines** (`tp-emulate=8`, the 0.8B: eight ranks of the 27B
/// do not fit one card): seven peers a list copy.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn a_rows_bits_on_a_bf16_group_of_eight_are_the_same_alone_and_in_any_batch() {
    twin_rows_of(&qwen_small(), Group::Emulated(8), 17, &[2, 5, 9, 16]);
}

/// **Twin seats alone and in batches of `sizes`** on `group`, loaded with no plan (the BF16 default):
/// every step seat 0 steps alone and seat 1 among the others; their rows equal bit for bit.
fn twin_rows_alone_and_in_batches(group: Group, seats: u32, sizes: &[usize]) {
    twin_rows_of(&qwen(), group, seats, sizes);
}

/// [`twin_rows_alone_and_in_batches`] over the model at `model`.
fn twin_rows_of(model: &std::path::Path, group: Group, seats: u32, sizes: &[usize]) {
    twin_rows_under(model, group, seats, sizes, &Twins::default());
}

/// How [`twin_rows_under`] runs: the `f32` exchange's plan (`exact`, the BF16 default otherwise), two-shot forced
/// on every card after the load, and the lone rows' digest the run must answer (a golden of gfx1201).
#[derive(Clone, Copy, Debug, Default)]
struct Twins {
    exact: bool,
    two_shot: bool,
    digest: Option<u64>,
}

/// [`twin_rows_of`] as [`Twins`] names it.
fn twin_rows_under(
    model: &std::path::Path,
    group: Group,
    seats: u32,
    sizes: &[usize],
    twins: &Twins,
) {
    let exact = twins.exact;
    const STEPS: usize = 24;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = group.host();
    if exact {
        host.plan = Some(f32_exchange_plan());
    }
    let loaded = if is_gemma4(model) {
        try_load_gemma4_spanning(&mut host, model, seats, 512, group == Group::Pair)
    } else if is_olmoe(model) {
        super::routed_card_tests::try_load_olmoe_spanning(
            &mut host,
            model,
            seats,
            512,
            group == Group::Pair,
        )
    } else {
        try_load_qwen_spanning(
            &mut host,
            model,
            seats,
            512,
            group == Group::Pair,
            crate::kernels::working::CHUNK_TOKENS as u64,
        )
    };
    let (text, vocabulary, prompts) =
        loaded.unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let two_shot_reduces = || {
        crate::kernels::group::frame::TWO_SHOT_REDUCES.load(std::sync::atomic::Ordering::Relaxed)
    };
    let reduces_before = two_shot_reduces();
    if twins.two_shot {
        executor::set_exchange_for_a_test(
            text.model.0.raw,
            tenta_tensor_parallel::partition::ExchangeAlgorithm::TwoShot,
        )
        .expect("two-shot forced");
    }
    let seat = host.seat(&text, 0);
    let composition = host
        .adapter
        .get_tensor_composition(&seat)
        .expect("the composition");
    assert_eq!(composition.ranks, group.ranks(), "{group:?}");
    assert_eq!(
        composition.exchange_encoding,
        if exact {
            TensorCompositionRepr::ENCODING_F32
        } else {
            TensorCompositionRepr::ENCODING_BF16
        },
        "a group exchanges what its plan names ({group:?}, f32 {exact})"
    );
    // seats 0 and 1 the twins, the rest the other prompts in turn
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
            .expect("the prompt");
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
    let mut held = 0;
    // the lone rows' digest (FNV-1a over their bits), printed to hold a refactor to them
    let mut digest = 0xcbf2_9ce4_8422_2325_u64;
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
            "{group:?} step {round}: seat 1 in a batch of {size} differs from seat 0 alone in {differing} logits"
        );
        assert!(
            alone[0].iter().all(|value| value.is_finite()),
            "{group:?} step {round}: a finite row"
        );
        held += 1;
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
        digest = alone[0].iter().fold(digest, |digest, value| {
            (digest ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
        });
        println!(
            "exchange group={group:?} f32={exact} step={round} batch={size} twin_row=equal pick={pick}"
        );
    }
    assert_eq!(held, STEPS);
    // the road forced is the road taken: two-shot cut where it was forced on a group past a pair (unforced, the
    // measured choice may take either)
    let reduces = two_shot_reduces() - reduces_before;
    println!(
        "exchange group={group:?} f32={exact} two_shot={} two_shot_reduces={reduces} steps={STEPS} \
         lone_rows_digest={digest:016x}",
        twins.two_shot
    );
    if twins.two_shot && group.ranks() > 2 {
        assert!(
            reduces > 0,
            "{group:?}: two-shot was forced and no all-reduce took it"
        );
    }
    if let Some(golden) = twins.digest {
        assert_eq!(
            digest, golden,
            "{group:?}: the lone rows' digest is {digest:016x}, the golden {golden:016x}"
        );
    }
    println!("exchange group={group:?} verdict=pass");
    executor::reset();
}

/// **Under the exact exchange a depth-aligned group answers one card's rows** (ADR-0049 rule 3,
/// canonical depth 3; TF-P02-104, the one exchange road): a prompt's deciding row and 16 greedy
/// steps' rows of one seat on a group of `group` ranks loaded under `--exchange-precision f32`,
/// every row bit for bit the rows one card answers for the same seat. Each group runs in a process
/// of its own: the one-card rows are taken first in the same process.
fn solo_rows_equal_one_card(group: Group) {
    solo_rows_of(&qwen(), group);
}

/// [`solo_rows_equal_one_card`] over the model at `model`.
fn solo_rows_of(model: &std::path::Path, group: Group) {
    const STEPS: usize = 16;
    let rows = |group: Group| -> Vec<Vec<f32>> {
        let _lock = executor::plugin_lock();
        executor::reset();
        let mut host = group.host();
        host.plan = Some(f32_exchange_plan());
        let (text, vocabulary, prompts) = try_load_qwen_spanning(
            &mut host,
            model,
            2,
            512,
            group == Group::Pair,
            crate::kernels::working::CHUNK_TOKENS as u64,
        )
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
        if group != Group::One {
            let seat = host.seat(&text, 0);
            let composition = host
                .adapter
                .get_tensor_composition(&seat)
                .expect("the composition");
            assert_eq!(
                composition.exchange_encoding,
                TensorCompositionRepr::ENCODING_F32,
                "{group:?} under the f32 plan"
            );
        }
        let prompt = &prompts[0];
        host.fresh_seat(&text, 0, prompt.len() as u64 + STEPS as u64 + 8);
        let seat = host.seat(&text, 0);
        let mut row = vec![0.0_f32; vocabulary];
        host.adapter
            .prefill_rows(
                text.executable,
                &seat,
                &[PrefillChunkInput {
                    slot: 0,
                    decides: true,
                    decode_row: false,
                    first_position: 0,
                    tokens: prompt,
                    prompt_end: prompt.len() as u64,
                }],
                &mut [row.as_mut_slice()],
            )
            .expect("the prompt");
        let mut held = vec![row.clone()];
        for at in (prompt.len() as u64..).take(STEPS) {
            let token = GreedyPickRepr::of_row(held.last().expect("a row")).token;
            let mut rows = vec![vec![0.0_f32; vocabulary]];
            let mut presence = vec![0_u8; 1];
            {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .step_rows(
                        text.executable,
                        &seat,
                        &[step(0, token, at)],
                        &mut views,
                        &mut presence,
                    )
                    .expect("step_rows");
            }
            held.push(rows.remove(0));
        }
        executor::reset();
        held
    };
    let one = rows(Group::One);
    let grouped = rows(group);
    for (index, (a, b)) in one.iter().zip(&grouped).enumerate() {
        let differing = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{group:?} row {index}: {differing} logits differ from one card's"
        );
    }
    println!(
        "exchange-f32 group={group:?} rows={} equal-to-one-card verdict=pass",
        one.len()
    );
}

/// [`solo_rows_equal_one_card`] on the real pair.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf"]
fn the_f32_pair_answers_one_cards_rows() {
    solo_rows_equal_one_card(Group::Pair);
}

/// [`solo_rows_equal_one_card`] on a group of two rank engines emulated on one card.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_group_of_two_answers_one_cards_rows() {
    solo_rows_equal_one_card(Group::Emulated(2));
}

/// [`solo_rows_equal_one_card`] on a group of four rank engines emulated on one card.
#[test]
#[ignore = "opens /dev/kfd and needs qwen38-27b-mxfp4-w4a4.gguf; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_group_of_four_answers_one_cards_rows() {
    solo_rows_equal_one_card(Group::Emulated(4));
}

/// **A packed prompt pass answers what each chunk's own pass answers on a group** (TF-P02-100,
/// ADR-0058; every group size, TF-P02-104): `seats` prompts prefilled in one `prefill_rows` call
/// (their chunks narrower than a pass, packed into one pass) and the same prompts each in a call of
/// its own on twin seats, every deciding row bit for bit the twin's, under the BF16 default.
fn packed_prompts_equal_their_own_passes(model: &std::path::Path, group: Group, seats: u32) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = group.host();
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        model,
        2 * seats,
        512,
        group == Group::Pair,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let prompt_of = |seat: u32| &prompts[seat as usize % prompts.len()];
    let prefill = |host: &mut Host, slots: &[u32]| -> Vec<Vec<f32>> {
        for slot in slots {
            host.fresh_seat(&text, *slot, prompt_of(*slot).len() as u64 + 16);
        }
        let chunks: Vec<PrefillChunkInput<'_>> = slots
            .iter()
            .map(|slot| PrefillChunkInput {
                slot: *slot,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: prompt_of(*slot),
                prompt_end: prompt_of(*slot).len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
        let seat = host.seat(&text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            host.adapter
                .prefill_rows(text.executable, &seat, &chunks, &mut views)
                .expect("the prompts");
        }
        rows
    };
    // the twins of seat `s` hold seat `s`'s prompt: `prompt_of` cycles over the prompts by seat, so
    // twin `seats + s` is given prompt `s` by a seat whose index cycles alike
    assert_eq!(
        seats as usize % prompts.len(),
        0,
        "the twins' prompts are the seats'"
    );
    let packed = prefill(&mut host, &(0..seats).collect::<Vec<u32>>());
    let mut held = 0;
    for seat in 0..seats {
        let alone = prefill(&mut host, &[seats + seat]);
        let differing = packed[seat as usize]
            .iter()
            .zip(&alone[0])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{group:?} seat {seat}: the packed pass's row differs from its own pass's in {differing} logits"
        );
        assert!(alone[0].iter().all(|value| value.is_finite()));
        held += 1;
    }
    println!("packed-prompts group={group:?} seats={held} equal-to-own-pass verdict=pass");
    executor::reset();
}

/// [`packed_prompts_equal_their_own_passes`] on the real pair (the 0.8B).
#[test]
#[ignore = "opens /dev/kfd on both cards and needs Qwen3.5-0.8B-Q4_K_M.gguf"]
fn a_packed_prompt_pass_answers_its_own_passes_on_the_pair() {
    packed_prompts_equal_their_own_passes(&qwen_small(), Group::Pair, 6);
}

/// [`packed_prompts_equal_their_own_passes`] on three rank engines emulated on one card.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn a_packed_prompt_pass_answers_its_own_passes_on_a_group_of_three() {
    packed_prompts_equal_their_own_passes(&qwen_small(), Group::Emulated(3), 6);
}

/// [`packed_prompts_equal_their_own_passes`] on four rank engines emulated on one card.
#[test]
#[ignore = "opens /dev/kfd and needs Qwen3.5-0.8B-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn a_packed_prompt_pass_answers_its_own_passes_on_a_group_of_four() {
    packed_prompts_equal_their_own_passes(&qwen_small(), Group::Emulated(4), 6);
}

/// **A two-shot forced on the real pair answers one-shot's rows** (TF-P02-104, the one road: two-shot
/// moves which card sums which slice, never a bit): a prompt's deciding row and 16 greedy steps of a
/// seat under the default one-shot, then the same prompt on a fresh seat with two-shot forced on
/// both cards, every row bit for bit, under the BF16 default and the `f32` exchange.
fn forced_two_shot_on_the_pair(model: &std::path::Path, f32_exchange: bool) {
    use tenta_tensor_parallel::partition::ExchangeAlgorithm;
    const STEPS: usize = 16;
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Group::Pair.host();
    if f32_exchange {
        host.plan = Some(f32_exchange_plan());
    }
    let (text, vocabulary, prompts) = try_load_qwen_spanning(
        &mut host,
        model,
        2,
        512,
        true,
        crate::kernels::working::CHUNK_TOKENS as u64,
    )
    .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let raw = text.model.0.raw;
    let rows_of = |host: &mut Host, slot: u32| -> Vec<Vec<f32>> {
        let prompt = &prompts[0];
        host.fresh_seat(&text, slot, prompt.len() as u64 + STEPS as u64 + 8);
        let seat = host.seat(&text, 0);
        let mut row = vec![0.0_f32; vocabulary];
        host.adapter
            .prefill_rows(
                text.executable,
                &seat,
                &[PrefillChunkInput {
                    slot,
                    decides: true,
                    decode_row: false,
                    first_position: 0,
                    tokens: prompt,
                    prompt_end: prompt.len() as u64,
                }],
                &mut [row.as_mut_slice()],
            )
            .expect("the prompt");
        let mut held = vec![row];
        for at in (prompt.len() as u64..).take(STEPS) {
            let token = GreedyPickRepr::of_row(held.last().expect("a row")).token;
            let mut rows = vec![vec![0.0_f32; vocabulary]];
            let mut presence = vec![0_u8; 1];
            {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .step_rows(
                        text.executable,
                        &seat,
                        &[step(slot, token, at)],
                        &mut views,
                        &mut presence,
                    )
                    .expect("step_rows");
            }
            held.push(rows.remove(0));
        }
        held
    };
    let one_shot = rows_of(&mut host, 0);
    executor::set_exchange_for_a_test(raw, ExchangeAlgorithm::TwoShot).expect("two-shot forced");
    let two_shot = rows_of(&mut host, 1);
    for (index, (a, b)) in one_shot.iter().zip(&two_shot).enumerate() {
        let differing = a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "f32={f32_exchange} row {index}: two-shot differs from one-shot in {differing} logits"
        );
    }
    println!(
        "two-shot-pair f32={f32_exchange} rows={} equal-to-one-shot verdict=pass",
        one_shot.len()
    );
    executor::reset();
}

/// [`forced_two_shot_on_the_pair`] under the BF16 default, the 27B MXFP4.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf"]
fn a_two_shot_forced_on_the_bf16_pair_answers_one_shots_rows() {
    forced_two_shot_on_the_pair(&qwen(), false);
}

/// [`forced_two_shot_on_the_pair`] under the `f32` exchange, the 27B MXFP4.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs qwen38-27b-mxfp4-w4a4.gguf"]
fn a_two_shot_forced_on_the_f32_pair_answers_one_shots_rows() {
    forced_two_shot_on_the_pair(&qwen(), true);
}

/// Bielik 7B, the dense engine's group (ADR-0049 S24-5 and S24-7b).
fn bielik() -> std::path::PathBuf {
    std::path::PathBuf::from(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"))
}

/// **The lone rows' digests of Bielik 7B's emulated dense groups under the `f32` exchange** (gfx1201): the rows
/// of [`twin_rows_under`] the dense engine answered before its segment bookkeeping was shared with Gemma 4's
/// engine (`kernels::group::frame`, ADR-0049 amendment of 2026-12-06) and after. A group of three answers the same
/// digest one-shot and two-shot (ADR-0049 S24-9).
const BIELIK_F32_PAIR_DIGEST: u64 = 0xe18e_0a95_0eff_753a;
const BIELIK_F32_THREE_DIGEST: u64 = 0xf37d_5fc2_eb85_21e1;

/// **A dense group of two rank engines emulated on one card answers a row's bits alone and in any
/// batch under the `f32` exchange** (ADR-0049 S24-5, S24-7b: the pair's gather and two-operand
/// sums), Bielik 7B, the twins of [`twin_rows_under`], its lone rows the golden
/// [`BIELIK_F32_PAIR_DIGEST`]. Not one card's bits: the down projection's two partials are summed
/// after their products, where one card's product sums every step in one accumulator.
///
/// **Mutation caught:** a sum order, slot parity or gate that a refactor of the segment
/// bookkeeping moves (the digest), or one that depends on the batch (the twins).
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_dense_pair_answers_a_rows_bits_alone_and_in_any_batch() {
    twin_rows_under(
        &bielik(),
        Group::Emulated(2),
        17,
        &[2, 5, 9, 16],
        &Twins {
            exact: true,
            two_shot: false,
            digest: Some(BIELIK_F32_PAIR_DIGEST),
        },
    );
}

/// **A dense group of three rank engines emulated on one card answers a row's bits alone and in
/// any batch under the `f32` exchange** (ADR-0049 rule 2: the rank tree `(P0 + P1) + P2`, the
/// attention's output projection split by its contraction past a pair): Bielik 7B, its lone rows
/// the golden [`BIELIK_F32_THREE_DIGEST`].
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_dense_group_of_three_answers_a_rows_bits_alone_and_in_any_batch() {
    twin_rows_under(
        &bielik(),
        Group::Emulated(3),
        17,
        &[2, 5, 9, 16],
        &Twins {
            exact: true,
            two_shot: false,
            digest: Some(BIELIK_F32_THREE_DIGEST),
        },
    );
}

/// **The same group with two-shot forced on every card answers one-shot's digest** (ADR-0049
/// S24-9: two-shot moves which card sums which slice, never a bit), which the measured choice may
/// never take on its own.
///
/// **Mutation caught:** a two-shot slice summed in another order, or gathered from the wrong
/// parity.
#[test]
#[ignore = "opens /dev/kfd and needs bielik-7b-Q4_K_M.gguf; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_dense_group_of_three_two_shot_answers_one_shots_rows() {
    twin_rows_under(
        &bielik(),
        Group::Emulated(3),
        17,
        &[2, 5, 9, 16],
        &Twins {
            exact: true,
            two_shot: true,
            digest: Some(BIELIK_F32_THREE_DIGEST),
        },
    );
}

/// **The lone rows' digests of OLMoE's emulated routed pair** (gfx1201), under the `f32` exchange and
/// the BF16 default, as the group first answered them (2026-12-07).
const OLMOE_F32_PAIR_DIGEST: u64 = 0x792b_d135_bd25_5edb;
const OLMOE_BF16_PAIR_DIGEST: u64 = 0x265e_75a5_52e0_41fe;

/// Routed OLMoE, the routed engine's group (ADR-0049 amendment of 2026-12-07).
pub(super) fn olmoe() -> std::path::PathBuf {
    std::path::PathBuf::from(tenta_test_models::path(
        "olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
    ))
}

/// Whether `model` is an OLMoE file (by its name: the twins' loader produces its routed manifest).
pub(super) fn is_olmoe(model: &std::path::Path) -> bool {
    model
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("olmoe-"))
}

/// **A routed group of two rank engines emulated on one card answers a row's bits alone and in
/// any batch under the `f32` exchange** (ADR-0049 amendment of 2026-12-07): OLMoE, every expert
/// split by its width, the routed combine writing each card's partial over a slot of zeros, the
/// attention whole on both cards; the twins of [`twin_rows_under`], its lone rows the golden
/// [`OLMOE_F32_PAIR_DIGEST`]. Not one card's bits: the down products' two partials are summed after
/// the combine.
///
/// **Mutation caught:** a route, sort or tile grid that reads the batch, a combine that adds the
/// residual into the partial (every row doubled), or an expert share at the wrong stride.
#[test]
#[ignore = "opens /dev/kfd and needs olmoe-1b-7b-0924-instruct-q4_k_m.gguf; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_routed_pair_answers_a_rows_bits_alone_and_in_any_batch() {
    twin_rows_under(
        &olmoe(),
        Group::Emulated(2),
        17,
        &[2, 5, 9, 16],
        &Twins {
            exact: true,
            two_shot: false,
            digest: Some(OLMOE_F32_PAIR_DIGEST),
        },
    );
}

/// [`an_emulated_f32_routed_pair_answers_a_rows_bits_alone_and_in_any_batch`] under the BF16
/// exchange, the group's default, its lone rows the golden [`OLMOE_BF16_PAIR_DIGEST`].
#[test]
#[ignore = "opens /dev/kfd and needs olmoe-1b-7b-0924-instruct-q4_k_m.gguf; run alone (tp-emulate is process-wide)"]
fn an_emulated_bf16_routed_pair_answers_a_rows_bits_alone_and_in_any_batch() {
    twin_rows_under(
        &olmoe(),
        Group::Emulated(2),
        17,
        &[2, 5, 9, 16],
        &Twins {
            exact: false,
            two_shot: false,
            digest: Some(OLMOE_BF16_PAIR_DIGEST),
        },
    );
}

/// Whether `model` is a Gemma 4 file (by its name: the twins' loader reads its own snapshot and template).
fn is_gemma4(model: &std::path::Path) -> bool {
    model
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("gemma-4-"))
}

/// **A Gemma 4 file loaded through the words** as the twins' loader loads a decoder (the snapshot Gemma 4's session
/// plans with, `gemma4_artifact::gemma4_load_snapshot`), and three prompts in its own chat turns.
pub(super) fn try_load_gemma4_spanning(
    host: &mut Host,
    file: &std::path::Path,
    seats: u32,
    context: u64,
    tensor: bool,
) -> Result<super::async_card_tests::LoadedQwen, super::async_card_tests::SealRefused> {
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::{PromptEncoder, PromptText};
    use tenta_serving::producer::ManifestProducer;
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, file),
        "{:?}",
        original.refusal()
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let snapshot =
        tenta_serving::gemma4_artifact::gemma4_load_snapshot(&model).expect("the load snapshot");
    let vocabulary = snapshot.shape.vocabulary as usize;
    let schema = ManifestProducer::decoder_binding_schema().expect("the schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let text = host.try_load_spanning(
        produced.manifest(),
        &snapshot,
        context,
        vocabulary as u64 * 4,
        seats,
        crate::kernels::working::CHUNK_TOKENS as u64,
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
                "<bos><|turn>user\n{question}<turn|>\n<|turn>model\n"
            )))
            .expect("encoded")
    })
    .collect();
    Ok((text, vocabulary, prompts))
}

/// A Gemma 4 file of the test models, by its name there.
fn gemma4(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(tenta_test_models::path(name))
}

/// **The lone rows' digest of Gemma 4 E2B's emulated `f32` pair** (gfx1201, frozen on card 0 from finite rows whose
/// prompts and steps [`an_emulated_f32_gemma4_e2b_pair_answers_the_cpu_oracle`] holds to the CPU oracle's bound): a
/// numerics change of the group's road moves it. Frozen again on 2026-12-12 for the sequence slices of ADR-0049's
/// amendment of 2026-12-12 (`d9bf15913`): the digest of 2026-12-07, `67af2acaaf4e3876`, was its one key head cached whole
/// on both ranks, a cut refused since `944204c55`.
const GEMMA4_E2B_F32_PAIR_DIGEST: u64 = 0x5017_ea90_01b0_3419;

/// **A Gemma 4 group of two rank engines emulated on one card answers a row's bits alone and in any batch under the
/// `f32` exchange** (ADR-0049 amendment of 2026-12-06, (b)'s bar): E2B, each rank holding its window of the arena and a
/// pool over its own shape's rows, every layer cut by its own rule (E2B's one key head a kind in two sequence slices,
/// ADR-0049 amendment of 2026-12-12: refused by name until the slice programs run, so this test waits for them), the attention's output projection and the down projection summed by the pair's exchange; the
/// twins of [`twin_rows_under`], its lone rows the golden [`GEMMA4_E2B_F32_PAIR_DIGEST`].
///
/// **Mutation caught:** a sum order, a kernel or a tile that depends on the batch or on the other rows of a rank's
/// pass (the twins), or a numerics change of the group's road (the digest).
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_e2b_pair_answers_a_rows_bits_alone_and_in_any_batch() {
    twin_rows_under(
        &gemma4("bench/gemma-4-E2B_q4_0-it.gguf"),
        Group::Emulated(2),
        17,
        &[2, 5, 9, 16],
        &Twins {
            exact: true,
            two_shot: false,
            digest: Some(GEMMA4_E2B_F32_PAIR_DIGEST),
        },
    );
}

/// **A Gemma 4 group's rows against the CPU oracle** (ADR-0049 amendment of 2026-12-06, (b)'s bar), through the words:
/// each case's prompt written in chunks of the dense pass (the last deciding) and its decode tokens stepped one a step
/// on one seat of the group loaded on `group` (`exact`: the `f32` exchange; the BF16 default otherwise), every row held
/// to the oracle's within twice the oracle's own drift on that row and its greedy token wherever the oracle's top two
/// are no near-tie: the bar one card's rows are held to (`gemma4_engine_device_tests`). Cases: the chat question of
/// `CAPITAL_OF_FRANCE` with the oracle's four greedy tokens, 64 random tokens with four decodes, and 530 (past E2B's and
/// E4B's sliding window of 512 and two passes) with four decodes. Answers how many rows passed the bound and how many
/// greedy tokens differed off a near-tie; the caller asserts both zero.
fn gemma4_group_against_oracle(name: &str, group: Group, exact: bool) -> (usize, usize) {
    use crate::kernels::gemma4_engine_device_tests::{
        CAPITAL_OF_FRANCE, Image, argmax, relative_to, tokens, top_two,
    };
    use tenta_backend_cpu::gemma4_oracle;
    let image = Image::read(name);
    let oracle = |prompt: &[u32], decodes: &[u32], flipped: Option<usize>| {
        let (metadata, constants, weights) = (&image.metadata, &image.constants, &image.weights);
        match flipped {
            None => {
                gemma4_oracle::model_logits(metadata, constants, weights, 2048, prompt, decodes)
            }
            Some(draw) => gemma4_oracle::model_logits_drawn(
                metadata,
                constants,
                weights,
                2048,
                prompt,
                decodes,
                draw,
                gemma4_oracle::declared_arithmetic_of("amd").expect("amd's declared arithmetic"),
            ),
        }
        .expect("the oracle")
    };
    let mut answer = Vec::new();
    for _ in 0..4 {
        let rows = oracle(&CAPITAL_OF_FRANCE, &answer, None);
        answer.push(argmax(rows.last().expect("a row")) as u32);
    }
    let cases: [(&str, Vec<u32>, Vec<u32>); 3] = [
        ("capital-of-france", CAPITAL_OF_FRANCE.to_vec(), answer),
        ("tokens-64", tokens(64, 3), tokens(4, 5)),
        ("tokens-530", tokens(530, 3), tokens(4, 5)),
    ];
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = group.host();
    if exact {
        host.plan = Some(f32_exchange_plan());
    }
    let (text, vocabulary, _) =
        try_load_gemma4_spanning(&mut host, &gemma4(name), 2, 2048, group == Group::Pair)
            .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let pass = crate::kernels::working::CHUNK_TOKENS;
    let (mut past_the_bound, mut greedy_differing, mut near_ties) = (0, 0, 0);
    for (case, prompt, decodes) in &cases {
        host.fresh_seat(&text, 0, (prompt.len() + decodes.len() + 8) as u64);
        let seat = host.seat(&text, 0);
        let mut got = Vec::new();
        let mut at = 0;
        while at < prompt.len() {
            let end = (at + pass).min(prompt.len());
            let decides = end == prompt.len();
            let chunk = [PrefillChunkInput {
                slot: 0,
                decides,
                decode_row: false,
                first_position: at as u64,
                tokens: &prompt[at..end],
                prompt_end: prompt.len() as u64,
            }];
            // (a chunk that decides nothing answers no row)
            let mut row = vec![0.0_f32; vocabulary];
            let mut rows = [row.as_mut_slice()];
            host.adapter
                .prefill_rows(
                    text.executable,
                    &seat,
                    &chunk,
                    if decides { &mut rows } else { &mut [] },
                )
                .expect("the prompt");
            if decides {
                got.push(row);
            }
            at = end;
        }
        for (index, token) in decodes.iter().enumerate() {
            let mut rows = vec![vec![0.0_f32; vocabulary]];
            let mut presence = vec![0_u8];
            {
                let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                host.adapter
                    .step_rows(
                        text.executable,
                        &seat,
                        &[step(0, *token, (prompt.len() + index) as u64)],
                        &mut views,
                        &mut presence,
                    )
                    .expect("step_rows");
            }
            got.extend(rows);
        }
        let want = oracle(prompt, decodes, None);
        let drifted: Vec<Vec<Vec<f32>>> = (0..gemma4_oracle::DRIFT_DRAWS)
            .map(|draw| oracle(prompt, decodes, Some(draw)))
            .collect();
        assert_eq!(got.len(), want.len(), "{case}");
        for (row, (got, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                got.iter().all(|value| value.is_finite()),
                "{case} row {row}"
            );
            let (first, second) = top_two(want);
            let gap = f64::from(want[first]) - f64::from(want[second]);
            let (drift, gap_change) = drifted.iter().map(|run| &run[row]).fold(
                (0.0_f64, 0.0_f64),
                |(drift, change), drifted| {
                    let moved = f64::from(drifted[first]) - f64::from(drifted[second]);
                    (
                        drift.max(relative_to(drifted, want)),
                        change.max((gap - moved).abs()),
                    )
                },
            );
            let error = relative_to(got, want);
            let near_tie = gap < 2.0 * gap_change;
            println!(
                "gemma4_group_against_oracle model={name} group={group:?} f32={exact} case={case} row={row} \
                 relative={error:.3e} oracle_drift={drift:.3e} bound={:.3e} greedy={} oracle_greedy={} \
                 near_tie={near_tie}",
                2.0 * drift,
                argmax(got),
                argmax(want)
            );
            past_the_bound += usize::from(error > 2.0 * drift);
            if near_tie {
                near_ties += 1;
            } else {
                greedy_differing += usize::from(argmax(got) != argmax(want));
            }
        }
    }
    println!(
        "gemma4_group_against_oracle model={name} group={group:?} f32={exact} past_the_bound={past_the_bound} \
         greedy_differing={greedy_differing} near_ties={near_ties}"
    );
    drop(host);
    executor::reset();
    (past_the_bound, greedy_differing)
}

/// **Gemma 4 E2B on an emulated `f32` pair answers the CPU oracle within its tolerance** ([`gemma4_group_against_oracle`]):
/// the bar one card's rows meet, held by the pair's.
///
/// **Mutation caught:** a rank reading another rank's planes, a key head cached on the wrong rank, a partial summed
/// twice or not at all, or an exchange that drops a row's tail (each moves a row far past the bound).
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_e2b_pair_answers_the_cpu_oracle() {
    assert_eq!(
        gemma4_group_against_oracle("bench/gemma-4-E2B_q4_0-it.gguf", Group::Emulated(2), true),
        (0, 0)
    );
}

/// [`an_emulated_f32_gemma4_e2b_pair_answers_a_rows_bits_alone_and_in_any_batch`] on `name`'s pair, its lone rows'
/// digest printed (frozen once its rows meet the oracle's bound).
fn gemma4_pair_twins(name: &str, digest: Option<u64>) {
    twin_rows_under(
        &gemma4(name),
        Group::Emulated(2),
        17,
        &[2, 5, 9, 16],
        &Twins {
            exact: true,
            two_shot: false,
            digest,
        },
    );
}

/// **The same on Gemma 4 31B's emulated `f32` pair**: its sliding layers' sixteen key heads eight a rank, its full
/// layers' four two a rank (key-head shares), its query heads halved.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-31B_q4_0-it.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_31b_pair_answers_a_rows_bits_alone_and_in_any_batch() {
    gemma4_pair_twins("bench/gemma-4-31B_q4_0-it.gguf", None);
}

/// **The same on Gemma 4 12B's emulated `f32` pair**: its sliding layers' eight key heads four a rank, its full layers'
/// one key head in two sequence slices (ADR-0049 amendment of 2026-12-12: refused by name until the slice programs run,
/// so this test waits for them).
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-12b-it-qat-q4_0.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_12b_pair_answers_a_rows_bits_alone_and_in_any_batch() {
    gemma4_pair_twins("bench/gemma-4-12b-it-qat-q4_0.gguf", None);
}

/// **The same on Gemma 4 E4B's emulated `f32` pair**: its two key heads one a rank on every layer.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E4B_q4_0-it.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_e4b_pair_answers_a_rows_bits_alone_and_in_any_batch() {
    gemma4_pair_twins("bench/gemma-4-E4B_q4_0-it.gguf", None);
}

/// **Gemma 4 31B on an emulated `f32` pair answers the CPU oracle within its tolerance**.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-31B_q4_0-it.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_31b_pair_answers_the_cpu_oracle() {
    assert_eq!(
        gemma4_group_against_oracle("bench/gemma-4-31B_q4_0-it.gguf", Group::Emulated(2), true),
        (0, 0)
    );
}

/// **Gemma 4 12B on an emulated `f32` pair answers the CPU oracle within its tolerance**.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-12b-it-qat-q4_0.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_12b_pair_answers_the_cpu_oracle() {
    assert_eq!(
        gemma4_group_against_oracle(
            "bench/gemma-4-12b-it-qat-q4_0.gguf",
            Group::Emulated(2),
            true
        ),
        (0, 0)
    );
}

/// **Gemma 4 E4B on an emulated `f32` pair answers the CPU oracle within its tolerance**.
#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E4B_q4_0-it.gguf; card 0 under its lock; run alone (tp-emulate is process-wide)"]
fn an_emulated_f32_gemma4_e4b_pair_answers_the_cpu_oracle() {
    assert_eq!(
        gemma4_group_against_oracle("bench/gemma-4-E4B_q4_0-it.gguf", Group::Emulated(2), true),
        (0, 0)
    );
}
