// =============================================================================
// File: qwen4_card_tests.rs
// Description: Qwen4-35B-A3B (`qwen4exp`, schedule class 5) through the words on the card: a row's bits are its own,
// a prompt chunk alone and packed with 2 and 8 seats' chunks, a decode row alone and inside steps of 2 and 8 seats,
// the n-gram side rows staged before every word as serving stages them (ABI 78, group 50).
// Example: cargo test --release -p tenta-backend-amd --lib plugin::qwen4_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use std::rc::Rc;

use super::executor;
use super::vision_card_tests::{Host, Resident, argmax};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    BatchedStepRepr, CommitVerifiedRepr, PrecisionRoleRepr, PrefillChunkInput, SideRowKey,
    VerifyRunInput, precision_role,
};
use tenta_pool_runtime::side_rows::NgramSideRows;
use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
use tenta_serving::ports::{PromptEncoder, PromptText};
use tenta_serving::producer::ManifestProducer;

/// Seats the test holds: the widest batch it compares.
const SEATS: usize = 8;

/// Decode steps compared after each prompt.
const STEPS: usize = 6;

const QUESTIONS: [&str; SEATS] = [
    "What is the capital of France?",
    "Explain in two sentences why the sky is blue at noon and red at sunset.",
    "Write a short poem about a lighthouse keeper who counts the waves every night.",
    "List three differences between a compiler and an interpreter, briefly.",
    "A train leaves at 9:40 and arrives at 13:05. How long is the journey? Show the subtraction step by step.",
    "Translate into Polish: The weather was cold, but the children played outside until dinner.",
    "Describe how a hash map resolves collisions with open addressing and with chaining, and when each is \
     the better choice for a cache that is read far more often than it is written.",
    "Summarise the plot of a story in which a clockmaker builds a clock that runs backwards, and the town \
     around it slowly forgets its own history, one day at a time, until only the clockmaker remembers.",
];

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

fn differing(one: &[f32], two: &[f32]) -> usize {
    bits(one)
        .iter()
        .zip(bits(two))
        .filter(|(a, b)| **a != *b)
        .count()
}

/// **The model loaded through the words**, its side rows' reader and the prompts in its chat template.
struct Loaded {
    host: Host,
    text: Resident,
    vocabulary: usize,
    side: NgramSideRows,
    prompts: Vec<Vec<u32>>,
}

/// The model loaded under `plan` (`None` loads with no plan: the exact delta rule) for a window of `context` positions.
fn load(plan: Option<Vec<PrecisionRoleRepr>>, context: u64) -> Option<Loaded> {
    load_asking(plan, context, &QUESTIONS)
}

/// [`load`] with `questions` as its prompts.
fn load_asking(
    plan: Option<Vec<PrecisionRoleRepr>>,
    context: u64,
    questions: &[&str],
) -> Option<Loaded> {
    load_on(plan, context, questions, false)
}

/// [`load_asking`], and with `pair` the load spans the host's two cards as an in-process tensor group, as
/// `tenta --devices 0,1 --span tensor` loads it.
fn load_on(
    plan: Option<Vec<PrecisionRoleRepr>>,
    context: u64,
    questions: &[&str],
    pair: bool,
) -> Option<Loaded> {
    load_pooled(plan, None, context, questions, pair)
}

/// The one byte budget `P` a drafted load takes: the shared DFlash 2 drafter's rings are records of it, so a card whose
/// pool is cut at its size takes no such drafter (the review of `cbf15f7a4`).
const DRAFTED_POOL: u64 = 2 << 30;

/// [`load_on`] under the one byte budget [`DRAFTED_POOL`], as `tenta serve` loads a model its shared drafter attaches to.
fn load_drafted(context: u64, questions: &[&str], pair: bool) -> Option<Loaded> {
    let plan = vec![PrecisionRoleRepr::request(
        precision_role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    )];
    let pool = Some((
        tenta_device::plugin::repr::WorkspacePolicyRepr::POOL_ONE_BUDGET,
        DRAFTED_POOL,
    ));
    load_pooled(Some(plan), pool, context, questions, pair)
}

/// [`load_on`], the workspace's pool kind and bytes `pool` where given (`POOL_ONE_BUDGET` and `P`).
fn load_pooled(
    plan: Option<Vec<PrecisionRoleRepr>>,
    pool: Option<(u32, u64)>,
    context: u64,
    questions: &[&str],
    pair: bool,
) -> Option<Loaded> {
    let file = std::path::PathBuf::from(tenta_test_models::path(
        "qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M.gguf",
    ));
    if !file.exists() {
        eprintln!("SKIPPED: {} is absent", file.display());
        return None;
    }
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, &file),
        "{:?}",
        original.refusal()
    );
    let model = Rc::clone(original.model().expect("the admitted model"));
    let snapshot = tenta_serving::qwen4exp_artifact::qwen4exp_load_snapshot(&model)
        .expect("the load snapshot");
    let vocabulary = snapshot.shape.vocabulary as usize;
    let produced = ManifestProducer::produce_qwen4exp(&model).expect("the stream manifest");
    let side = tenta_serving::side_rows::side_rows_of(&model, None)
        .expect("the side rows' reader")
        .expect("a qwen4exp step reads side rows");
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    host.plan = plan;
    host.pool = pool;
    let text = host.load_spanning(
        produced.manifest(),
        &snapshot,
        context,
        vocabulary as u64 * 4,
        questions.len().max(SEATS) as u32,
        crate::kernels::working::CHUNK_TOKENS as u64,
        pair,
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
    );
    let encoder = model.encoder_without_framing().expect("an encoder");
    let prompts = questions
        .iter()
        .map(|question| {
            encoder
                .encode(&PromptText::markup(&format!(
                    "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
                )))
                .expect("encoded")
        })
        .collect();
    Some(Loaded {
        host,
        text,
        vocabulary,
        side,
        prompts,
    })
}

impl Loaded {
    /// The side rows of `keys` staged on the workspace, as serving stages them before a word; the records the word
    /// advances are committed by the caller once it answered.
    fn stage(&mut self, keys: &[SideRowKey]) -> tenta_pool_runtime::side_rows::PendingHistories {
        let staged = self.side.stage(keys).expect("the side rows");
        let workspace = self.host.seat(&self.text, 0);
        self.host
            .adapter
            .stage_side_rows(&workspace, &staged.rows)
            .expect("staged");
        staged.histories
    }

    /// Every seat of `slots` cut to nothing, then their whole prompts in one `prefill_rows` call (each one chunk from
    /// position zero, deciding), answering each seat's last row.
    fn prompts_packed(&mut self, slots: &[usize]) -> Vec<Vec<f32>> {
        for slot in slots {
            self.side.release(*slot as u32);
            self.host.fresh_seat(&self.text, *slot as u32, 1024);
        }
        let prompts = self.prompts.clone();
        let keys: Vec<SideRowKey> = slots
            .iter()
            .flat_map(|slot| {
                prompts[*slot]
                    .iter()
                    .enumerate()
                    .map(|(position, token)| SideRowKey {
                        slot: *slot as u32,
                        token: *token,
                        position: position as u64,
                    })
            })
            .collect();
        let histories = self.stage(&keys);
        let inputs: Vec<PrefillChunkInput<'_>> = slots
            .iter()
            .map(|slot| PrefillChunkInput {
                slot: *slot as u32,
                decides: true,
                decode_row: false,
                first_position: 0,
                tokens: &prompts[*slot],
                prompt_end: prompts[*slot].len() as u64,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; self.vocabulary]; slots.len()];
        let seat = self.host.seat(&self.text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            self.host
                .adapter
                .prefill_rows(self.text.executable, &seat, &inputs, &mut views)
                .expect("a prefill");
        }
        self.side.commit(histories);
        rows
    }

    /// **One `prefill_rows` call of `chunks`** (slot, first position, tokens, prompt end), in the order given, their side
    /// rows staged first: a chunk decides where it ends its prompt, and each deciding chunk's row is answered in order.
    fn chunk_call(&mut self, chunks: &[(usize, u64, Vec<u32>, u64)]) -> Vec<Vec<f32>> {
        let keys: Vec<SideRowKey> = chunks
            .iter()
            .flat_map(|(slot, first, tokens, _)| {
                tokens
                    .iter()
                    .enumerate()
                    .map(move |(at, token)| SideRowKey {
                        slot: *slot as u32,
                        token: *token,
                        position: first + at as u64,
                    })
            })
            .collect();
        let histories = self.stage(&keys);
        let inputs: Vec<PrefillChunkInput<'_>> = chunks
            .iter()
            .map(|(slot, first, tokens, end)| PrefillChunkInput {
                slot: *slot as u32,
                decides: first + tokens.len() as u64 == *end,
                decode_row: false,
                first_position: *first,
                tokens,
                prompt_end: *end,
            })
            .collect();
        let deciding = inputs.iter().filter(|input| input.decides).count();
        let mut rows = vec![vec![0.0_f32; self.vocabulary]; deciding];
        let seat = self.host.seat(&self.text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            self.host
                .adapter
                .prefill_rows(self.text.executable, &seat, &inputs, &mut views)
                .expect("a prefill");
        }
        self.side.commit(histories);
        rows
    }

    /// One `step_rows` word of `steps` (slot, token, position), its side rows staged first, answering every row.
    fn steps(&mut self, steps: &[(usize, u32, u64)]) -> Vec<Vec<f32>> {
        let keys: Vec<SideRowKey> = steps
            .iter()
            .map(|(slot, token, position)| SideRowKey {
                slot: *slot as u32,
                token: *token,
                position: *position,
            })
            .collect();
        let histories = self.stage(&keys);
        let reprs: Vec<BatchedStepRepr> = keys.iter().map(SideRowKey::step).collect();
        let mut rows = vec![vec![0.0_f32; self.vocabulary]; steps.len()];
        let mut presence = vec![0_u8; steps.len()];
        let seat = self.host.seat(&self.text, 0);
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            self.host
                .adapter
                .step_rows(
                    self.text.executable,
                    &seat,
                    &reprs,
                    &mut views,
                    &mut presence,
                )
                .expect("a step");
        }
        assert!(presence.iter().all(|mark| *mark == 1), "every row written");
        self.side.commit(histories);
        rows
    }
}

/// **A Qwen4 row's bits are its own: a prompt chunk alone and packed with 2 and 8 seats' chunks, a decode row alone
/// and inside steps of 2 and 8 seats** (CLAUDE.md "One path": the permanent solo-versus-N test of the family).
///
/// Eight seats hold chat prompts of different lengths. Alone, each prompt is prefilled in its own call and stepped
/// [`STEPS`] greedy tokens in words of one row, every row kept. Then the seats are cut back to nothing and the same
/// prompts are prefilled in calls of 2 and of 8 chunks and stepped with the same tokens in words of 2 and of 8 rows;
/// every row, prompt and decode, is compared with its lone run bit for bit. The model is recurrent (it cannot rewind a
/// seat), so every batch starts from position zero again.
///
/// **Mutation caught:** a kernel, tile, conversion or sum order chosen by the batch (the several-rows shared expert
/// activation stored half rows a tile road read as its own layout, 46939d8fc), a row reading a neighbour's routing,
/// side rows or state, a decode record of another seat.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_rows_are_their_own_alone_and_in_batches_of_two_and_eight() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(None, 2_048) else {
        return;
    };
    let lengths: Vec<usize> = loaded.prompts.iter().map(Vec::len).collect();
    println!("qwen4 prompt lengths={lengths:?}");
    // ---- alone ------------------------------------------------------------------------------
    let mut prompt_rows = Vec::with_capacity(SEATS);
    let mut decode_rows: Vec<Vec<Vec<f32>>> = Vec::with_capacity(SEATS);
    let mut tokens: Vec<Vec<u32>> = Vec::with_capacity(SEATS);
    for (slot, length) in lengths.iter().enumerate() {
        let row = loaded
            .prompts_packed(&[slot])
            .into_iter()
            .next()
            .expect("a row");
        assert!(
            row.iter().all(|value| value.is_finite()),
            "a row of numbers"
        );
        let mut token = argmax(&row);
        prompt_rows.push(row);
        let mut seat_tokens = Vec::with_capacity(STEPS);
        let mut seat_rows = Vec::with_capacity(STEPS);
        for step in 0..STEPS {
            seat_tokens.push(token);
            let row = loaded
                .steps(&[(slot, token, (length + step) as u64)])
                .into_iter()
                .next()
                .expect("a row");
            token = argmax(&row);
            seat_rows.push(row);
        }
        tokens.push(seat_tokens);
        decode_rows.push(seat_rows);
    }
    println!("qwen4 greedy tokens alone={tokens:?}");
    // ---- in batches ---------------------------------------------------------------------------
    for count in [2_usize, 8] {
        let mut prompt_differing = 0;
        let mut decode_differing = 0;
        for group in (0..SEATS).collect::<Vec<_>>().chunks(count) {
            let rows = loaded.prompts_packed(group);
            prompt_differing += group
                .iter()
                .zip(&rows)
                .map(|(slot, row)| differing(row, &prompt_rows[*slot]))
                .sum::<usize>();
            for step in 0..STEPS {
                let steps: Vec<(usize, u32, u64)> = group
                    .iter()
                    .map(|slot| (*slot, tokens[*slot][step], (lengths[*slot] + step) as u64))
                    .collect();
                let rows = loaded.steps(&steps);
                decode_differing += group
                    .iter()
                    .zip(&rows)
                    .map(|(slot, row)| differing(row, &decode_rows[*slot][step]))
                    .sum::<usize>();
            }
        }
        println!(
            "qwen4 batch={count} prompt_differing={prompt_differing} decode_differing={decode_differing}"
        );
        assert_eq!(
            prompt_differing, 0,
            "a prompt row packed with {count} chunks"
        );
        assert_eq!(
            decode_differing, 0,
            "a decode row inside a step of {count} rows"
        );
    }
    drop(loaded);
    executor::reset();
}

/// **A decode row's bits are its own beside any number of others** (2026-12-25): a step is a power of two of rows wide
/// and only the rows of a request run experts, so 9, 12, 17, 33 and 34 requests take every road of the routed block, a pair
/// a tile and sixteen rows a tile, over a number of rows that is no whole tile. Each seat is stepped alone first, then
/// with the same tokens beside the others.
///
/// **Mutation caught:** the routed block told one row less than the step has.
fn rows_beside_any_number(pair: bool) {
    const COUNTS: [usize; 7] = [2, 8, 9, 12, 17, 33, 34];
    const STEPS: usize = 3;
    let _lock = executor::plugin_lock();
    executor::reset();
    let questions: Vec<String> = (0..34)
        .map(|seat| format!("{} Begin with the number {seat}.", QUESTIONS[seat % SEATS]))
        .collect();
    let questions: Vec<&str> = questions.iter().map(String::as_str).collect();
    let Some(mut loaded) = load_on(None, 512, &questions, pair) else {
        return;
    };
    let slots: Vec<usize> = (0..questions.len()).collect();
    let lengths: Vec<usize> = loaded.prompts.iter().map(Vec::len).collect();
    let mut alone: Vec<Vec<(u32, Vec<f32>)>> = Vec::new();
    for slot in &slots {
        let mut token = argmax(&loaded.prompts_packed(&[*slot])[0]);
        let mut steps = Vec::new();
        for step in 0..STEPS {
            let row = loaded.steps(&[(*slot, token, (lengths[*slot] + step) as u64)]);
            let row = row.into_iter().next().expect("a row");
            assert!(row.iter().all(|value| value.is_finite()), "numbers");
            let next = argmax(&row);
            steps.push((token, row));
            token = next;
        }
        alone.push(steps);
    }
    for count in COUNTS {
        for group in slots[..count].chunks(SEATS) {
            loaded.prompts_packed(group);
        }
        let mut wrong = 0;
        for step in 0..STEPS {
            let steps: Vec<(usize, u32, u64)> = slots[..count]
                .iter()
                .map(|slot| (*slot, alone[*slot][step].0, (lengths[*slot] + step) as u64))
                .collect();
            let rows = loaded.steps(&steps);
            wrong += rows
                .iter()
                .zip(&alone)
                .map(|(row, alone)| differing(row, &alone[step].1))
                .sum::<usize>();
        }
        println!("qwen4 pair={pair} rows={count} differing={wrong}");
        assert_eq!(wrong, 0, "a decode row beside {} others", count - 1);
    }
    drop(loaded);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_rows_beside_any_number_are_their_own() {
    rows_beside_any_number(false);
}

#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; both cards under their locks"]
fn qwen4_rows_beside_any_number_are_their_own_on_a_pair() {
    rows_beside_any_number(true);
}

/// Positions a prompt of [`qwen4_rows_past_several_slices_are_their_own_alone_and_in_batches_of_two_and_eight`] takes,
/// a seat a slot: decode rows cut into 2 to 8 slices a head (`schedule::wide_row_slices`), past the dense length (2,050)
/// under the indexer's masks.
const SLICED_PROMPTS: [usize; SEATS] = [2_100, 600, 8_200, 1_100, 4_100, 700, 2_600, 520];

/// The window [`qwen4_rows_past_several_slices_are_their_own_alone_and_in_batches_of_two_and_eight`] loads.
const SLICED_WINDOW: u64 = 8_448;

/// **A Qwen4 decode row cut into several slices is its own alone and inside steps of 2 and 8 seats** (TF-P02-140,
/// 2026-12-15: the decode attention cut by the square root of a row's reach, `schedule::wide_row_slices`; CLAUDE.md "One
/// path"). Eight seats hold prompts of 520 to 8,200 tokens (rows of 2 to 8 slices, five past the indexer's dense
/// length). Alone, each prompt is prefilled one 256-token chunk a call and stepped [`STEPS`] greedy tokens in words of
/// one row, every row kept; then the seats are cut back, prefilled again, and stepped with the same tokens in words of
/// 2 and of 8 rows: every decode row is its lone run's, bit for bit. The reader's answer against the binary64 reference
/// at those cuts is `the_qwen4_decode_reader_cut_by_its_reach_answers_the_reference`.
///
/// **Mutation caught:** a batched step's rows cut by its longest row's slices rather than each by its own reach:
/// 5,959,520 decode values of the steps of 2 differ.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_rows_past_several_slices_are_their_own_alone_and_in_batches_of_two_and_eight() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(None, SLICED_WINDOW) else {
        return;
    };
    let chunk = crate::kernels::working::CHUNK_TOKENS;
    // a long prompt: the questions' tokens one after another, from the slot's own question on
    let prompts: Vec<Vec<u32>> = (0..SEATS)
        .map(|slot| {
            (0..)
                .flat_map(|at| loaded.prompts[(slot + at) % SEATS].clone())
                .take(SLICED_PROMPTS[slot])
                .collect()
        })
        .collect();
    let prefill = |loaded: &mut Loaded, slot: usize| -> Vec<f32> {
        loaded.side.release(slot as u32);
        loaded
            .host
            .fresh_seat(&loaded.text, slot as u32, SLICED_WINDOW);
        let prompt = &prompts[slot];
        let mut last = Vec::new();
        for (at, tokens) in prompt.chunks(chunk).enumerate() {
            last = loaded.chunk_call(&[(
                slot,
                (at * chunk) as u64,
                tokens.to_vec(),
                prompt.len() as u64,
            )]);
        }
        last.into_iter().next().expect("the prompt's last row")
    };
    // ---- alone ------------------------------------------------------------------------------
    let mut decode_rows: Vec<Vec<Vec<f32>>> = Vec::with_capacity(SEATS);
    let mut tokens: Vec<Vec<u32>> = Vec::with_capacity(SEATS);
    for (slot, length) in SLICED_PROMPTS.iter().enumerate() {
        let mut token = argmax(&prefill(&mut loaded, slot));
        let mut seat_tokens = Vec::with_capacity(STEPS);
        let mut seat_rows = Vec::with_capacity(STEPS);
        for step in 0..STEPS {
            seat_tokens.push(token);
            let row = loaded
                .steps(&[(slot, token, (length + step) as u64)])
                .into_iter()
                .next()
                .expect("a row");
            assert!(
                row.iter().all(|value| value.is_finite()),
                "a row of numbers"
            );
            token = argmax(&row);
            seat_rows.push(row);
        }
        tokens.push(seat_tokens);
        decode_rows.push(seat_rows);
    }
    println!("qwen4 sliced greedy tokens alone={tokens:?}");
    // ---- in batches ---------------------------------------------------------------------------
    for count in [2_usize, 8] {
        let mut decode_differing = 0;
        for group in (0..SEATS).collect::<Vec<_>>().chunks(count) {
            for slot in group {
                prefill(&mut loaded, *slot);
            }
            for step in 0..STEPS {
                let steps: Vec<(usize, u32, u64)> = group
                    .iter()
                    .map(|slot| {
                        (
                            *slot,
                            tokens[*slot][step],
                            (SLICED_PROMPTS[*slot] + step) as u64,
                        )
                    })
                    .collect();
                let rows = loaded.steps(&steps);
                decode_differing += group
                    .iter()
                    .zip(&rows)
                    .map(|(slot, row)| differing(row, &decode_rows[*slot][step]))
                    .sum::<usize>();
            }
        }
        println!("qwen4 sliced batch={count} decode_differing={decode_differing}");
        assert_eq!(
            decode_differing, 0,
            "a decode row inside a step of {count} rows"
        );
    }
    drop(loaded);
    executor::reset();
}

/// Positions a long prompt of [`qwen4_whole_chunks_packed_in_one_pass_answer_their_own_passes`] takes, a seat a slot.
const LONG_PROMPTS: [usize; SEATS] = [700, 300, 1_000, 520, 1_300, 260, 900, 600];

/// The order the packed calls name the seats in: none in slot order.
const PACKED_ORDER: [usize; SEATS] = [5, 2, 7, 0, 3, 6, 1, 4];

/// **Several seats' whole prompt chunks run as one pass, each seat's rows its own** (the routed-stream model's packed
/// pass, `schedule::PACKED_PROMPT_ROWS`): eight seats hold prompts of 260 to 1,300 tokens. Alone, each is prefilled one
/// 256-token chunk a call and stepped [`STEPS`] greedy tokens. Then every seat is cut back and the prompts are prefilled
/// round by round, each round one call of every seat's next chunk named out of slot order: the first round's eight
/// whole chunks are one 2,048-row pass, the later rounds' whole chunks passes of four and two at positions 256 to 1,024
/// beside tails of 4 to 276 tokens; then the same steps run. Every prompt row and every decode row after it is its lone
/// run's, bit for bit.
///
/// **Mutation caught:** the routed block run in sub-passes of 256 rows under a wider pass (the shared expert gated by
/// another sub-pass's logit: every prompt and decode row differed, 1,986,559 of 1,986,560 prompt values), a plan past
/// one submission's arena (refused at the first round), a packed run read at another run's rows or positions, a
/// recurrence or key cache written over a neighbour's (each seat's next decode rows read the state and keys its packed
/// chunks left).
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_whole_chunks_packed_in_one_pass_answer_their_own_passes() {
    packed_bits(false);
}

/// **[`qwen4_whole_chunks_packed_in_one_pass_answer_their_own_passes`] on an in-process tensor pair**: every rank runs
/// the same packed pass of the same chunks, its share of every product, and meets the other at its exchanges; every
/// prompt and decode row is the pair's own chunk-a-call run's, bit for bit.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; both cards under their locks"]
fn qwen4_whole_chunks_packed_in_one_pass_answer_their_own_passes_on_a_pair() {
    packed_bits(true);
}

/// The body of [`qwen4_whole_chunks_packed_in_one_pass_answer_their_own_passes`], on one card or the pair.
fn packed_bits(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load_on(None, 2_048, &QUESTIONS, pair) else {
        return;
    };
    let chunk = crate::kernels::working::CHUNK_TOKENS;
    // a long prompt: the questions' tokens one after another, from the slot's own question on
    let prompts: Vec<Vec<u32>> = (0..SEATS)
        .map(|slot| {
            (0..)
                .flat_map(|at| loaded.prompts[(slot + at) % SEATS].clone())
                .take(LONG_PROMPTS[slot])
                .collect()
        })
        .collect();
    let chunks_of = |slot: usize| -> Vec<(usize, u64, Vec<u32>, u64)> {
        prompts[slot]
            .chunks(chunk)
            .enumerate()
            .map(|(at, tokens)| {
                (
                    slot,
                    (at * chunk) as u64,
                    tokens.to_vec(),
                    prompts[slot].len() as u64,
                )
            })
            .collect()
    };
    let fresh = |loaded: &mut Loaded, slot: usize| {
        loaded.side.release(slot as u32);
        loaded.host.fresh_seat(&loaded.text, slot as u32, 2_048);
    };
    let run_steps = |loaded: &mut Loaded, slot: usize, first: u32| -> (Vec<u32>, Vec<Vec<f32>>) {
        let mut token = first;
        let mut tokens = Vec::with_capacity(STEPS);
        let mut rows = Vec::with_capacity(STEPS);
        for step in 0..STEPS {
            tokens.push(token);
            let row = loaded
                .steps(&[(slot, token, (prompts[slot].len() + step) as u64)])
                .into_iter()
                .next()
                .expect("a row");
            token = argmax(&row);
            rows.push(row);
        }
        (tokens, rows)
    };
    // ---- alone: one chunk a call --------------------------------------------------------------
    let mut alone_prompt = Vec::with_capacity(SEATS);
    let mut alone_decode = Vec::with_capacity(SEATS);
    let mut alone_tokens = Vec::with_capacity(SEATS);
    for slot in 0..SEATS {
        fresh(&mut loaded, slot);
        let mut last = Vec::new();
        for piece in chunks_of(slot) {
            last = loaded.chunk_call(std::slice::from_ref(&piece));
        }
        let row = last.into_iter().next().expect("the prompt's row");
        assert!(
            row.iter().all(|value| value.is_finite()),
            "a row of numbers"
        );
        let (tokens, rows) = run_steps(&mut loaded, slot, argmax(&row));
        alone_prompt.push(row);
        alone_tokens.push(tokens);
        alone_decode.push(rows);
    }
    println!("qwen4 packed-pass greedy tokens alone={alone_tokens:?}");
    // ---- packed: one call a round, every seat's next chunk, out of slot order ------------------
    for slot in 0..SEATS {
        fresh(&mut loaded, slot);
    }
    let mut packed_prompt: Vec<Option<Vec<f32>>> = vec![None; SEATS];
    let rounds = LONG_PROMPTS
        .iter()
        .map(|length| length.div_ceil(chunk))
        .max()
        .unwrap_or(0);
    for round in 0..rounds {
        let call: Vec<(usize, u64, Vec<u32>, u64)> = PACKED_ORDER
            .iter()
            .filter_map(|slot| chunks_of(*slot).into_iter().nth(round))
            .collect();
        let deciding: Vec<usize> = call
            .iter()
            .filter(|(_, first, tokens, end)| first + tokens.len() as u64 == *end)
            .map(|(slot, ..)| *slot)
            .collect();
        let whole = call
            .iter()
            .filter(|(_, _, tokens, _)| tokens.len() == chunk)
            .count();
        println!(
            "qwen4 packed round={round} chunks={} whole={whole} deciding={deciding:?}",
            call.len()
        );
        for (slot, row) in deciding.iter().zip(loaded.chunk_call(&call)) {
            packed_prompt[*slot] = Some(row);
        }
    }
    let mut prompt_differing = 0;
    let mut decode_differing = 0;
    for slot in 0..SEATS {
        let row = packed_prompt[slot].take().expect("every prompt decided");
        prompt_differing += differing(&row, &alone_prompt[slot]);
        for step in 0..STEPS {
            let rows = loaded.steps(&[(
                slot,
                alone_tokens[slot][step],
                (prompts[slot].len() + step) as u64,
            )]);
            decode_differing += differing(&rows[0], &alone_decode[slot][step]);
        }
    }
    println!(
        "qwen4 packed-pass pair={pair} prompt_differing={prompt_differing} decode_differing={decode_differing}"
    );
    assert_eq!(prompt_differing, 0, "a prompt row of a packed pass");
    assert_eq!(decode_differing, 0, "a decode row after a packed pass");
    drop(loaded);
    executor::reset();
}

/// Positions each seat's prompt of [`qwen4_rows_bits_do_not_depend_on_the_prompt_pass`] takes: a joined pass and a
/// tail of 552 (its rows past 2,051 select their blocks), a joined pass whole, four words and a tail of 76 joined, a
/// joined pass and a tail of 52, three words and a tail of 32 joined, and less than one 256-row word (2,048-row passes
/// since 2026-12-19, each read cut in chunks of 512 rows, and the passes of 1,100 and 800 rows in a short last chunk).
const PASS_PROMPTS: [usize; 6] = [2_600, 2_048, 1_100, 2_100, 800, 200];

/// **A Qwen4 row's bits do not depend on the prompt pass**: a lone prompt's group 48 run joins its 256-row words eight
/// a pass (`ScheduleEngine::joined_prompt_words`, 2,048 rows), and every row answers what its words' own `prefill_rows`
/// calls answer. Six seats' prompts of 200 to 2,600 tokens are each prefilled one 256-token chunk a call and stepped
/// [`STEPS`] greedy tokens, every row kept; then each seat is cut back, its prompt prefilled in one `prefill_chunk_run`
/// word of the same chunks, and the same steps run. Every prompt row and every decode row after it is the chunk-a-call
/// run's, bit for bit: the routed experts' product, the delta rule over its 16-position grid, the sparse indexer's
/// selection and the attention answer a row by its own position and its seat's state, never by the pass that holds it.
/// The runs' times are printed beside the calls'.
///
/// **Mutation caught:** the sparse attention hiding a key by `-inf` rather than the finite start of a row's maximum
/// (the 2,100-token prompt's last row is NaN one chunk a call, and a joined pass's rows differ from it).
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_rows_bits_do_not_depend_on_the_prompt_pass() {
    pass_width_bits(false);
}

/// **[`qwen4_rows_bits_do_not_depend_on_the_prompt_pass`] on an in-process tensor pair**: every rank joins the same
/// words into one 2,048-row pass and the ranks meet at its exchanges; every row is the pair's one-chunk-a-call run's.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; both cards under their locks"]
fn qwen4_rows_bits_do_not_depend_on_the_prompt_pass_on_a_pair() {
    pass_width_bits(true);
}

/// **A Qwen4 prompt computes the rows that hold a token, and its padding moves no bit** (TF-P02-142): each length is
/// prefilled with its padding computed (`working::KEEPS_PADDING`) and without, the reads, the products and the experts
/// alike, and answers the same row and the same [`STEPS`] rows behind it. The lengths end in a read's first chunk, in a
/// later one, a few rows into a tile (the narrow tiles) and far into one, within one pass and behind a whole one.
///
/// **Mutations caught:** a read's chunk split as if it were the pass (800 rows: the chunk of 512 ran two tiles past its
/// rows), and a narrow tile without its contraction's slices (every length whose last tile is half empty).
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_prompts_leave_their_padding_out() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load_on(None, 4_096, &QUESTIONS, false) else {
        return;
    };
    let mut moved = Vec::new();
    for length in [40, 72, 136, 160, 300, 552, 600, 800, 1_100, 1_300, 2_600] {
        let prompt: Vec<u32> = (0..)
            .flat_map(|at| loaded.prompts[at % SEATS].clone())
            .take(length)
            .collect();
        let (mut answers, mut least) = (Vec::new(), [f64::MAX; 2]);
        for (at, keeps) in [true, false, false, true].into_iter().enumerate() {
            crate::kernels::working::KEEPS_PADDING
                .store(keeps, std::sync::atomic::Ordering::Relaxed);
            let began = std::time::Instant::now();
            let row = loaded.prompt_run(0, &prompt);
            let took = began.elapsed().as_secs_f64() * 1e3;
            least[usize::from(!keeps)] = least[usize::from(!keeps)].min(took);
            assert!(
                row.iter().all(|value| value.is_finite()),
                "a row of numbers: start {at}"
            );
            let (mut token, mut rows) = (argmax(&row), vec![row]);
            for step in 0..STEPS {
                let row = loaded
                    .steps(&[(0, token, (length + step) as u64)])
                    .into_iter()
                    .next()
                    .expect("a row");
                token = argmax(&row);
                rows.push(row);
            }
            answers.push(rows);
        }
        crate::kernels::working::KEEPS_PADDING.store(false, std::sync::atomic::Ordering::Relaxed);
        let differ: usize = answers[1..]
            .iter()
            .flat_map(|rows| rows.iter().zip(&answers[0]))
            .map(|(row, first)| differing(row, first))
            .sum();
        println!(
            "qwen4 padding length={length} padded_ms={:.1} live_ms={:.1} values_apart={differ}",
            least[0], least[1]
        );
        if differ > 0 {
            moved.push(length);
        }
    }
    drop(loaded);
    executor::reset();
    assert!(moved.is_empty(), "another bit at {moved:?} tokens");
}

/// The body of [`qwen4_rows_bits_do_not_depend_on_the_prompt_pass`], on one card or the pair.
fn pass_width_bits(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let context = 4_096_u64;
    let Some(mut loaded) = load_on(None, context, &QUESTIONS, pair) else {
        return;
    };
    let chunk = crate::kernels::working::CHUNK_TOKENS;
    // a long prompt: the questions' tokens one after another, from the slot's own question on
    let prompts: Vec<Vec<u32>> = PASS_PROMPTS
        .iter()
        .enumerate()
        .map(|(slot, length)| {
            (0..)
                .flat_map(|at| loaded.prompts[(slot + at) % SEATS].clone())
                .take(*length)
                .collect()
        })
        .collect();
    let mut prompt_differing = 0;
    let mut decode_differing = 0;
    for (slot, prompt) in prompts.iter().enumerate() {
        // ---- one chunk a call, its greedy tokens kept ------------------------------------------
        loaded.side.release(slot as u32);
        loaded.host.fresh_seat(&loaded.text, slot as u32, context);
        let began = std::time::Instant::now();
        let mut last = Vec::new();
        for (at, tokens) in prompt.chunks(chunk).enumerate() {
            last = loaded.chunk_call(&[(
                slot,
                (at * chunk) as u64,
                tokens.to_vec(),
                prompt.len() as u64,
            )]);
        }
        let calls = began.elapsed();
        let narrow_widths: Vec<usize> = prompt
            .chunks(chunk)
            .map(|tokens| crate::kernels::schedule::prefill_width(tokens.len(), chunk))
            .collect();
        for (rank, widths) in loaded.widths().into_iter().enumerate() {
            assert_eq!(
                widths, narrow_widths,
                "rank {rank}: one chunk a call runs the plan's passes"
            );
        }
        let narrow = last.into_iter().next().expect("the prompt's row");
        assert!(
            narrow.iter().all(|value| value.is_finite()),
            "a row of numbers: slot {slot}, {} tokens",
            prompt.len()
        );
        let mut token = argmax(&narrow);
        let mut tokens = Vec::with_capacity(STEPS);
        let mut narrow_steps = Vec::with_capacity(STEPS);
        for step in 0..STEPS {
            tokens.push(token);
            let row = loaded
                .steps(&[(slot, token, (prompt.len() + step) as u64)])
                .into_iter()
                .next()
                .expect("a row");
            token = argmax(&row);
            narrow_steps.push(row);
        }
        // ---- one run, its words joined -----------------------------------------------------------
        let began = std::time::Instant::now();
        let joined = loaded.prompt_run(slot, prompt);
        let run = began.elapsed();
        // (every card ran the joined passes, so a silent fall back to the plan's pass fails here)
        for (rank, widths) in loaded.widths().into_iter().enumerate() {
            assert_eq!(
                widths,
                joined_widths(prompt.len()),
                "rank {rank}: the run's words joined"
            );
        }
        let prompt_rows = differing(&joined, &narrow);
        let decode_rows: usize = tokens
            .iter()
            .enumerate()
            .map(|(step, token)| {
                let row = loaded
                    .steps(&[(slot, *token, (prompt.len() + step) as u64)])
                    .into_iter()
                    .next()
                    .expect("a row");
                differing(&row, &narrow_steps[step])
            })
            .sum();
        println!(
            "qwen4 pass-width pair={pair} slot={slot} length={} tokens={tokens:?} calls_ms={:.1} run_ms={:.1} \
             prompt_differing={prompt_rows} decode_differing={decode_rows}",
            prompt.len(),
            calls.as_secs_f64() * 1e3,
            run.as_secs_f64() * 1e3,
        );
        prompt_differing += prompt_rows;
        decode_differing += decode_rows;
    }
    assert_eq!(prompt_differing, 0, "a prompt row of a joined run");
    assert_eq!(decode_differing, 0, "a decode row after a joined run");
    drop(loaded);
    executor::reset();
}

/// **The passes a lone prompt's run of `length` tokens from position zero dispatches**: its 256-row words joined four a
/// [`crate::kernels::schedule::JOINED_PROMPT_PASS`]-row pass, a group of one word its own pass, each padded as the
/// engine pads it.
fn joined_widths(length: usize) -> Vec<usize> {
    let chunk = crate::kernels::working::CHUNK_TOKENS;
    let joined = crate::kernels::schedule::JOINED_PROMPT_PASS;
    let mut widths = Vec::new();
    let mut at = 0;
    while at < length {
        let group = (length - at).min(joined);
        widths.push(crate::kernels::schedule::prefill_width(
            group,
            if group > chunk { joined } else { chunk },
        ));
        at += group;
    }
    widths
}

/// The one byte budget `P` the bounds test loads its pool under: a pool of some hundreds of blocks, so the other seats'
/// promises can leave the seat under test the room it needs.
const BOUNDS_POOL: u64 = 1 << 30;

/// The one byte budget of the bounds test's room-short half: the pool's floor (103 blocks a card on one card, 207 on the
/// pair, measured), which the other seats' prompts then fill.
const BOUNDS_SHORT_POOL: u64 = 400 << 20;

/// **A lone prompt's run joins its words only where the joined pass fits, on one card and on every rank of a pair** (the
/// review of the pair's wide passes, its two Highs). Under a 4,096-position window, a prompt resumed at 3,328 with
/// chunks of 256, 256 and 128 tokens fits chunk by chunk, but joined whole it pads to 1,024 rows, past the cache's
/// 4,112 positions: the run joins two words (512 rows) and runs the last chunk alone, and its row is the chunk-a-call
/// run's. A seat holding one word (its state page taken) and three whole words to come, with 48 to 63 blocks of room
/// (the narrow passes' 48, short of the joined pass's 64): the joined pass is refused for room before any card writes
/// or meets (the ordinary `BUSY`; on a pair, the rehearsal of the joined width), the words run one a pass, and the row is
/// the chunk-a-call run's.
///
/// **Mutation caught:** the join admitted at the narrow width (the resumed run refused as past the cache, a refusal
/// after earlier chunks wrote, never `BUSY`), a group's rehearsal reach at the narrow width (the pair's pass refused
/// for room after a card met, the model fenced), the join or its fall back dispatching other widths.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_joined_pass_holds_its_cache_and_its_room() {
    joined_bounds(false);
}

/// [`qwen4_joined_pass_holds_its_cache_and_its_room`] on an in-process tensor pair.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; both cards under their locks"]
fn qwen4_joined_pass_holds_its_cache_and_its_room_on_a_pair() {
    joined_bounds(true);
}

/// The body of [`qwen4_joined_pass_holds_its_cache_and_its_room`], on one card or the pair.
fn joined_bounds(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let context = 4_096_u64;
    // a load under the one byte budget `P = pool`
    let load = |pool: u64| {
        let plan = vec![PrecisionRoleRepr::request(
            precision_role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        )];
        let pool = Some((
            tenta_device::plugin::repr::WorkspacePolicyRepr::POOL_ONE_BUDGET,
            pool,
        ));
        load_pooled(Some(plan), pool, context, &QUESTIONS, pair)
    };
    let Some(mut loaded) = load(BOUNDS_POOL) else {
        return;
    };
    let chunk = crate::kernels::working::CHUNK_TOKENS;
    let prompt: Vec<u32> = (0..)
        .flat_map(|at| loaded.prompts[at % SEATS].clone())
        .take(3_968)
        .collect();
    // the chunk-a-call run's last row of `prompt[..end]` on seat 0, promised `promise` positions
    let narrow = |loaded: &mut Loaded, end: usize, promise: u64| {
        loaded.side.release(0);
        loaded.host.fresh_seat(&loaded.text, 0, promise);
        let mut last = Vec::new();
        for (at, tokens) in prompt[..end].chunks(chunk).enumerate() {
            last = loaded.chunk_call(&[(0, (at * chunk) as u64, tokens.to_vec(), end as u64)]);
        }
        loaded.widths();
        last.into_iter().next().expect("the prompt's row")
    };
    // seat 0 cut to nothing, promised `promise` positions, holding the prompt's first word: the blocks it may map then
    let one_word = |loaded: &mut Loaded, promise: u64| {
        loaded.side.release(0);
        loaded.host.fresh_seat(&loaded.text, 0, promise);
        loaded.run_from(0, &prompt[..chunk], 0);
        loaded.widths();
        loaded.room(0).into_iter().min().expect("a card")
    };
    // ---- resumed near the window's end: the join shrinks to what the cache holds ----------------------------------
    let reference = narrow(&mut loaded, 3_968, context);
    loaded.prompt_run(0, &prompt[..3_328]);
    loaded.widths();
    let resumed = loaded.run_from(0, &prompt, 3_328);
    for (rank, widths) in loaded.widths().into_iter().enumerate() {
        assert_eq!(
            widths,
            [512, 128],
            "rank {rank}: two words joined, the last chunk alone"
        );
    }
    let near_end = differing(&resumed, &reference);
    println!("qwen4 joined-bounds pair={pair} near_end_differing={near_end}");
    assert_eq!(near_end, 0, "the resumed run's row");
    // ---- a seat short of the joined pass's room: the words run one a pass ------------------------------------------
    // (a small `P`, and the other seats' prompts held, so seat 0, holding one word, may map the narrow passes' 48
    // blocks and fewer than the joined pass's 64: the pool backs whole granules, so `P` alone cannot place it there)
    drop(loaded);
    executor::reset();
    let mut loaded = load(BOUNDS_SHORT_POOL).expect("the model");
    let promise = 1_024_u64;
    let reference = narrow(&mut loaded, 1_024, promise);
    let mut room = one_word(&mut loaded, promise);
    for other in 1..SEATS {
        if room <= 63 {
            break;
        }
        let tokens = ((room - 55) * 16).min(3_968);
        loaded.side.release(other as u32);
        loaded
            .host
            .fresh_seat(&loaded.text, other as u32, tokens as u64);
        for (at, piece) in prompt[..tokens].chunks(chunk).enumerate() {
            loaded.chunk_call(&[(other, (at * chunk) as u64, piece.to_vec(), tokens as u64)]);
        }
        loaded.widths();
        room = loaded.room(0).into_iter().min().expect("a card");
        println!(
            "qwen4 joined-bounds pair={pair} seat {other} holds {tokens} positions: room {room}"
        );
    }
    assert!(
        (48..=63).contains(&room),
        "seat 0's room is {room} blocks: the budget or the other seats want sizing"
    );
    let short = loaded.run_from(0, &prompt[..1_024], chunk);
    for (rank, widths) in loaded.widths().into_iter().enumerate() {
        assert_eq!(widths, [256, 256, 256], "rank {rank}: the words one a pass");
    }
    let room_short = differing(&short, &reference);
    println!("qwen4 joined-bounds pair={pair} room={room} room_short_differing={room_short}");
    assert_eq!(room_short, 0, "the room-short run's row");
    drop(loaded);
    executor::reset();
}

/// Decode steps of eight rows [`qwen4_rows_under_the_acquire_walk_are_the_rows_with_every_acquire_kept`] compares, then lone steps.
const GUARD_STEPS: usize = 64;
const GUARD_LONE_STEPS: usize = 8;

/// A row's bits, folded to one word.
fn digest(row: &[f32]) -> u64 {
    row.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100_0000_01b3)
    })
}

/// **Every row under the acquire walk is the row with every acquire kept** (TF-P02-140 lever B, the design's third
/// test layer: `kernels::fresh_reads` derives each dispatch's ranges and `kernels::fences` drops the acquires it proves
/// unnecessary).
///
/// Eight seats' prompts are prefilled in one packed call, then stepped [`GUARD_STEPS`] greedy tokens in words of eight
/// rows and seat 0 [`GUARD_LONE_STEPS`] more alone (the one-row plan), every row's bits kept: once under the walk, once
/// with every packet acquiring at system scope (`qwen::WIDEN_EVERY_ACQUIRE`), on the same tokens. A stale line a
/// skipped acquire read moves some row; the long run gives a line time to outlive its write. Every row must agree bit
/// for bit.
///
/// **Mutation caught:** a derived table naming a written word as read only, a walk that forgets the reads since the
/// last acquire, or a word's allocation cut short: a decode row reads a previous layer's or step's activation.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_rows_under_the_acquire_walk_are_the_rows_with_every_acquire_kept() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(None, 2_048) else {
        return;
    };
    let lengths: Vec<usize> = loaded.prompts.iter().map(Vec::len).collect();
    let slots: Vec<usize> = (0..SEATS).collect();
    let run = |loaded: &mut Loaded, tokens: Option<&[Vec<u32>]>| -> (Vec<u64>, Vec<Vec<u32>>) {
        let mut digests = Vec::new();
        let rows = loaded.prompts_packed(&slots);
        digests.extend(rows.iter().map(|row| digest(row)));
        let mut picked: Vec<Vec<u32>> = rows.iter().map(|row| vec![argmax(row)]).collect();
        for step in 0..GUARD_STEPS + GUARD_LONE_STEPS {
            let seats = if step < GUARD_STEPS { SEATS } else { 1 };
            let steps: Vec<(usize, u32, u64)> = (0..seats)
                .map(|slot| {
                    let token = tokens.map_or(picked[slot][step], |tokens| tokens[slot][step]);
                    (slot, token, (lengths[slot] + step) as u64)
                })
                .collect();
            let rows = loaded.steps(&steps);
            for (slot, row) in rows.iter().enumerate() {
                assert!(
                    row.iter().all(|value| value.is_finite()),
                    "a row of numbers"
                );
                digests.push(digest(row));
                picked[slot].push(argmax(row));
            }
        }
        (digests, picked)
    };
    let (walked, tokens) = run(&mut loaded, None);
    crate::kernels::qwen::WIDEN_EVERY_ACQUIRE.store(true, std::sync::atomic::Ordering::Relaxed);
    let (kept, _) = run(&mut loaded, Some(&tokens));
    crate::kernels::qwen::WIDEN_EVERY_ACQUIRE.store(false, std::sync::atomic::Ordering::Relaxed);
    let differing = walked.iter().zip(&kept).filter(|(a, b)| a != b).count();
    println!(
        "qwen4 acquire walk rows={} differing={differing} tokens seat0={:?}",
        walked.len(),
        &tokens[0][..16]
    );
    assert_eq!(walked.len(), kept.len());
    assert_eq!(
        differing, 0,
        "a row under the walk differs from the row with every acquire kept"
    );
    drop(loaded);
    executor::reset();
}

/// Lone decode steps the persistent program's test compares.
const PHASE_STEPS: usize = 48;

/// **A lone row's routed blocks run as one persistent dispatch answer their seven launches bit for bit** (TF-P02-140
/// stage 1, `kernels::phases`): seat 0's prompt is prefilled, then stepped [`PHASE_STEPS`] greedy tokens alone (the
/// one-row plan, whose routed blocks the runner folds), every row's bits kept: once with every run launched
/// (`phases::LAUNCHES_ONLY`), once folded, on the same tokens. Every row must agree, the folded run must have folded,
/// and its tables must be written in its first step and reused after (a step's tables repeat). On a pair the card must
/// run the folded handoff once a handoff, on one wave (the driver's count of its one-wave phases, read from the runner's
/// record, equals the host's count of the handoffs it cut). A third run folds into half the card's grid and must answer
/// the same bits (no body's order depends on the grid). The runs' step times are printed (a diagnostic, not a gate
/// figure).
///
/// **Mutation caught:** a body called over another launch's workgroups or argument block, a phase run before the one it
/// waits for (a missing grid barrier), a scalar line read stale across a barrier, a narrow body's local memory shared
/// between two pairs of waves, a body under the other denormal mode, a one-wave body run by both waves of its pair.
fn phases_bits(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load_on(None, 2_048, &QUESTIONS, pair) else {
        return;
    };
    let length = loaded.prompts[0].len();
    let run = |loaded: &mut Loaded, tokens: Option<&[u32]>| -> (Vec<u64>, Vec<u32>, f64, usize) {
        let rows = loaded.prompts_packed(&[0]);
        let mut digests = vec![digest(&rows[0])];
        let mut picked = vec![argmax(&rows[0])];
        let mut tables_after_first = 0;
        let began = std::time::Instant::now();
        for step in 0..PHASE_STEPS {
            let token = tokens.map_or(picked[step], |tokens| tokens[step]);
            let rows = loaded.steps(&[(0, token, (length + step) as u64)]);
            assert!(
                rows[0].iter().all(|value| value.is_finite()),
                "a row of numbers"
            );
            digests.push(digest(&rows[0]));
            picked.push(argmax(&rows[0]));
            if step == 0 {
                tables_after_first = crate::kernels::phases::TABLES_WRITTEN
                    .load(std::sync::atomic::Ordering::Relaxed);
            }
        }
        let step_ms = began.elapsed().as_secs_f64() * 1e3 / PHASE_STEPS as f64;
        (digests, picked, step_ms, tables_after_first)
    };
    crate::kernels::phases::LAUNCHES_ONLY.store(true, std::sync::atomic::Ordering::Relaxed);
    let (launched, tokens, launched_ms, _) = run(&mut loaded, None);
    crate::kernels::phases::LAUNCHES_ONLY.store(false, std::sync::atomic::Ordering::Relaxed);
    let handed_off =
        || crate::kernels::phases::HANDED_OFF.load(std::sync::atomic::Ordering::Relaxed);
    let launched_handoffs = handed_off();
    let folded_before = crate::kernels::phases::FOLDED.load(std::sync::atomic::Ordering::Relaxed);
    let one_wave =
        || crate::kernels::phases::DEVICE_ONE_WAVE_CALLS.load(std::sync::atomic::Ordering::Relaxed);
    let folded_one_wave =
        || crate::kernels::phases::FOLDED_ONE_WAVE.load(std::sync::atomic::Ordering::Relaxed);
    let (one_wave_before, folded_one_wave_before) = (one_wave(), folded_one_wave());
    let (folded, _, folded_ms, tables_after_first) = run(&mut loaded, Some(&tokens));
    let one_wave_calls = one_wave() - one_wave_before;
    let one_wave_folded = folded_one_wave() - folded_one_wave_before;
    let folds =
        crate::kernels::phases::FOLDED.load(std::sync::atomic::Ordering::Relaxed) - folded_before;
    let handoffs = handed_off() - launched_handoffs;
    let tables = crate::kernels::phases::TABLES_WRITTEN.load(std::sync::atomic::Ordering::Relaxed);
    let differing = launched.iter().zip(&folded).filter(|(a, b)| a != b).count();
    println!(
        "qwen4 phases pair={pair} rows={} differing={differing} folds={folds} in_kernel_handoffs={handoffs} \
         device_one_wave_calls={one_wave_calls} folded_one_wave={one_wave_folded} tables={tables} \
         tables_after_first_step={tables_after_first} step_ms launched={launched_ms:.3} folded={folded_ms:.3} \
         tokens={:?}",
        launched.len(),
        &tokens[..16]
    );
    assert!(folds > 0, "the lone steps' routed blocks folded");
    // the launched road hands off behind its gates alone; a folded pair's routed exchanges in the kernel
    assert_eq!(
        launched_handoffs, 0,
        "a launched road handed off in the kernel"
    );
    assert_eq!(
        handoffs > 0,
        pair,
        "a pair's routed exchanges hand off in the kernel, one card's none"
    );
    // a handoff's raise ends a persistent dispatch and its wait opens the next, each folded or launched with its run
    assert!(
        one_wave_folded >= handoffs && one_wave_folded <= 2 * handoffs,
        "a handoff folded other than its raise and its wait"
    );
    assert_eq!(
        one_wave_calls, one_wave_folded,
        "the card ran a folded raise or wait other than once"
    );
    assert_eq!(tables, tables_after_first, "a step's tables are reused");
    assert_eq!(differing, 0, "a folded row differs from its launched row");
    // half the card's grid: the same bits
    crate::kernels::phases::GRID_OVERRIDE.store(32, std::sync::atomic::Ordering::Relaxed);
    let folds_before = crate::kernels::phases::FOLDED.load(std::sync::atomic::Ordering::Relaxed);
    let (halved, _, halved_ms, _) = run(&mut loaded, Some(&tokens));
    crate::kernels::phases::GRID_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
    let halved_folds =
        crate::kernels::phases::FOLDED.load(std::sync::atomic::Ordering::Relaxed) - folds_before;
    let halved_differing = launched.iter().zip(&halved).filter(|(a, b)| a != b).count();
    println!(
        "qwen4 phases pair={pair} grid=32 differing={halved_differing} folds={halved_folds} step_ms={halved_ms:.3}"
    );
    assert!(halved_folds > 0, "the half grid's routed blocks folded");
    assert_eq!(
        halved_differing, 0,
        "a row folded into half the grid differs"
    );
    drop(loaded);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_phases_answer_the_launches_bits() {
    phases_bits(false);
}

#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; both cards under their locks"]
fn qwen4_phases_answer_the_launches_bits_on_a_pair() {
    phases_bits(true);
}

/// Greedy picks a prompt makes on the card before the oracle checks them.
const ORACLE_PICKS: usize = 16;

/// Prompts of [`QUESTIONS`] the oracle check runs.
const ORACLE_PROMPTS: usize = 2;

/// `log softmax` of a row, in `f64`.
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let peak = row
        .iter()
        .fold(f64::NEG_INFINITY, |peak, value| peak.max(f64::from(*value)));
    let sum: f64 = row
        .iter()
        .map(|value| (f64::from(*value) - peak).exp())
        .sum();
    row.iter()
        .map(|value| f64::from(*value) - peak - sum.ln())
        .collect()
}

/// **Every greedy pick Qwen4-35B-A3B makes on the card is the CPU oracle's, or a near tie of it** (the AMD twin of the
/// Apple GPU's `qwen4_35b_a3b_answers_the_oracles_tokens_on_the_stream_program`).
///
/// [`ORACLE_PROMPTS`] chat prompts are prefilled alone and stepped [`ORACLE_PICKS`] greedy picks on the card, every row
/// kept, on both of the prompt's delta rules: the exact one and the split `bf16` one of plan role 25 (ADR-0050 amendment
/// of 2026-12-10), each held to the rule on its own tokens. The card is then let go and `tenta_reference::qwen4_exp::teacher_forced` runs over the same file
/// (`tenta_reference::qwen4_exp_gguf::Qwen4ExpGgufStore`: every weight the card reads, dequantized exactly, the activations
/// `f32`), teacher-forced on the card's own tokens. **The rule**: each pick is the oracle's argmax at its position, or a
/// near tie of it: the oracle's margin of its own pick over the card's is within twice that row's largest logit
/// difference (a routed model's rows move by a router's near tie, an expert of the eight swapped where the oracle's two
/// candidates lie within the rounding); at most one pick in eight is a near tie, each prompt's first pick is the
/// oracle's, and the mean KL divergence of the card's rows from the oracle's is under 0.05. Every pick's KL, margin and
/// largest difference are printed, then the agreement count and the mean KL.
///
/// **Mutation caught:** a kernel that answers another number than the definition (a value head read in the wrong
/// order, a norm's gain taken as `w` where it is `1 + w`, a router's top-k not renormalised, a side row of the wrong
/// n-gram), which a bits-alone-and-in-a-batch test cannot see.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock; the f32 oracle runs \
            on the host for about ten minutes"]
#[allow(clippy::too_many_lines)]
fn qwen4_greedy_picks_are_the_oracles() {
    let _lock = executor::plugin_lock();
    // ---- the card: the exact delta rule, then the split one (role 25, ADR-0050 amendment of 2026-12-10) ----------
    let split = PrecisionRoleRepr::request(
        precision_role::DELTA_RULE_PRODUCT,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [0; 4],
    );
    let mut roads = Vec::with_capacity(2 * ORACLE_PROMPTS);
    let mut prompts = Vec::with_capacity(2 * ORACLE_PROMPTS);
    let mut card_rows: Vec<Vec<Vec<f32>>> = Vec::with_capacity(2 * ORACLE_PROMPTS);
    let mut picks: Vec<Vec<u32>> = Vec::with_capacity(2 * ORACLE_PROMPTS);
    for (road, plan) in [("exact", None), ("split", Some(vec![split]))] {
        executor::reset();
        let Some(mut loaded) = load(plan, 2_048) else {
            return;
        };
        for slot in 0..ORACLE_PROMPTS {
            let prompt = loaded.prompts[slot].clone();
            let mut rows = Vec::with_capacity(ORACLE_PICKS);
            let mut tokens = Vec::with_capacity(ORACLE_PICKS);
            let row = loaded
                .prompts_packed(&[slot])
                .into_iter()
                .next()
                .expect("a row");
            tokens.push(argmax(&row));
            rows.push(row);
            for step in 1..ORACLE_PICKS {
                let token = tokens[step - 1];
                let row = loaded
                    .steps(&[(slot, token, (prompt.len() + step - 1) as u64)])
                    .into_iter()
                    .next()
                    .expect("a row");
                tokens.push(argmax(&row));
                rows.push(row);
            }
            assert!(
                rows.iter().flatten().all(|value| value.is_finite()),
                "rows of numbers"
            );
            println!(
                "qwen4 oracle check: {road} prompt {slot} of {} tokens, card picks {tokens:?}",
                prompt.len()
            );
            roads.push(road);
            prompts.push(prompt);
            card_rows.push(rows);
            picks.push(tokens);
        }
        drop(loaded);
        executor::reset();
    }
    // ---- the oracle, teacher-forced on the card's tokens -----------------------------------------
    let store = tenta_reference::qwen4_exp_gguf::Qwen4ExpGgufStore::open(tenta_test_models::path(
        "qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M.gguf",
    ))
    .expect("the oracle's store");
    let sequences: Vec<Vec<u32>> = prompts
        .iter()
        .zip(&picks)
        .map(|(prompt, tokens)| {
            let mut sequence = prompt.clone();
            sequence.extend_from_slice(&tokens[..ORACLE_PICKS - 1]);
            sequence
        })
        .collect();
    let started = std::time::Instant::now();
    let oracle = tenta_reference::qwen4_exp::teacher_forced(
        store.config(),
        &store,
        &sequences,
        &mut |layer| {
            println!(
                "oracle layer {layer} at {:.0} s",
                started.elapsed().as_secs_f64()
            );
        },
    )
    .expect("the oracle");
    // ---- the rule ------------------------------------------------------------------------------
    for road in ["exact", "split"] {
        let (mut agree, mut kl_sum, mut total) = (0_usize, 0.0_f64, 0_usize);
        for (slot, ((prompt, rows), tokens)) in
            prompts.iter().zip(&card_rows).zip(&picks).enumerate()
        {
            if roads[slot] != road {
                continue;
            }
            for (step, (row, picked)) in rows.iter().zip(tokens).enumerate() {
                let want = &oracle[slot][prompt.len() - 1 + step];
                let peak = want
                    .iter()
                    .fold(0.0_f32, |peak, value| peak.max(value.abs()));
                let worst = row
                    .iter()
                    .zip(want)
                    .fold(0.0_f32, |worst, (got, want)| worst.max((got - want).abs()));
                let oracle_pick = argmax(want);
                let margin = want[oracle_pick as usize] - want[*picked as usize];
                let (own, theirs) = (log_softmax(row), log_softmax(want));
                let kl: f64 = theirs
                    .iter()
                    .zip(&own)
                    .map(|(o, c)| o.exp() * (o - c))
                    .sum();
                kl_sum += kl;
                total += 1;
                println!(
                    "{road} prompt {slot} step {step}: card {picked} oracle {oracle_pick} (the oracle's margin over the card's \
                 pick {margin:.4}), worst |d| {worst:.4} of peak {peak:.2}, KL {kl:.5}"
                );
                if oracle_pick == *picked {
                    agree += 1;
                } else {
                    assert!(
                        step > 0,
                        "prompt {slot}: the first pick {picked} is not the oracle's {oracle_pick}"
                    );
                    assert!(
                        margin <= 2.0 * worst,
                        "prompt {slot} step {step}: the card's pick {picked} is no near tie of the oracle's {oracle_pick}"
                    );
                }
            }
        }
        let mean_kl = kl_sum / total as f64;
        println!(
            "qwen4 oracle check: {road} {agree} of {total} picks the oracle's, mean KL {mean_kl:.5}"
        );
        assert!(
            8 * agree >= 7 * total,
            "{} near ties in {total} picks",
            total - agree
        );
        assert!(mean_kl < 0.05, "{road}: mean KL {mean_kl}");
    }
}

impl Loaded {
    /// One chunk of `tokens` on `slot` from `first` under a cut budget of `cut_ms` milliseconds (ABI 80), its side rows
    /// staged first and committed only where the call answered: `None` where the pass was cut at a layer's end.
    fn cut_chunk(
        &mut self,
        slot: usize,
        first: usize,
        tokens: &[u32],
        cut_ms: u16,
    ) -> Option<Vec<f32>> {
        let keys: Vec<SideRowKey> = tokens
            .iter()
            .enumerate()
            .map(|(at, token)| SideRowKey {
                slot: slot as u32,
                token: *token,
                position: (first + at) as u64,
            })
            .collect();
        let histories = self.stage(&keys);
        let answered = self.host.prefill_cut(
            &self.text,
            slot as u32,
            first as u64,
            tokens,
            cut_ms,
            self.vocabulary,
        );
        if answered.is_some() {
            self.side.commit(histories);
        }
        answered
    }
}

/// How a cut run treats its chunk ([`qwen4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum CutRun {
    Whole,
    Cut,
    /// Cut, and given up after its third segment by another seat's cut call.
    Abandoned,
}

/// **A Qwen4 prompt pass cut at its layers' ends answers the uncut bits, and so do the decode rows run between its
/// segments** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers; the mixed engine's road,
/// `ScheduleEngine::cut_segment_of`). Card 0, the served default (the split delta rule, plan role 25).
///
/// Seat 0 writes the seventh chat prompt (cut to the delta rule's 16-position grid), then a chunk of [`CUT_CHUNK`] tokens from where it ends; seat 1 writes its own
/// prompt and decodes [`CUT_DECODES`] teacher-forced tokens. Whole: the chunk in one call, then the decodes. Cut: the
/// chunk under a budget of one millisecond, a layer or a few a segment, one decode of seat 1 between every two
/// segments (the passes between overwrite the stream, `hidden` and mix rows the cut keeps), the rest after it. Abandoned:
/// the same, but after the third segment seat 2 runs its own prompt under the budget, whose first segment gives seat
/// 0's cut up (one set of kept rows): seat 0's call then runs again from its first layer, over the record its last
/// committed pass left (the cut pass walked a copy). Every row is compared with the whole run's, bit for bit.
///
/// **Mutation caught:** a segment that goes on without the kept stream rows or the pending write (the decoder's rows
/// read instead), a cut pass that walks the seat's own record (an abandoned cut leaves the recurrence advanced through
/// its first layers, and the rerun folds them twice), a counter of the attention or recurrent layers not stepped past
/// the layers a segment skips.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    prompt_cut_bits(false);
}

/// **[`qwen4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`] on an in-process tensor pair** (ABI 80 on a
/// group, the pair scaling series of 2026-12-12): every rank runs the layers its rank 0 chose
/// (`tensor::order_group_cut`), walks its own heads' record copy and stops at the same layer's end, the call answering
/// the group's ordinary `BUSY`; every prompt and decode row is the pair's whole run's, bit for bit.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; both cards under their locks"]
fn qwen4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits_on_a_pair() {
    prompt_cut_bits(true);
}

/// The body of [`qwen4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`], on one card or the pair.
fn prompt_cut_bits(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let split = PrecisionRoleRepr::request(
        precision_role::DELTA_RULE_PRODUCT,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [0; 4],
    );
    let Some(mut loaded) = load_on(Some(vec![split]), 2_048, &QUESTIONS, pair) else {
        return;
    };
    let chunk: Vec<u32> = loaded.prompts[7]
        .iter()
        .chain(loaded.prompts[6].iter())
        .cycle()
        .take(CUT_CHUNK)
        .copied()
        .collect();
    let decodes: Vec<u32> = loaded.prompts[2]
        .iter()
        .cycle()
        .take(CUT_DECODES)
        .copied()
        .collect();
    let run = |loaded: &mut Loaded, how: CutRun| -> (Vec<f32>, Vec<Vec<f32>>, usize) {
        // (a recurrent model's prompt chunk starts on the delta rule's 16-position grid)
        let prefix = loaded.prompts[6].len() / 16 * 16;
        let decoder = loaded.prompts[1].len();
        loaded.side.release(0);
        loaded.host.fresh_seat(&loaded.text, 0, 1024);
        let written = loaded.prompts[6][..prefix].to_vec();
        loaded
            .cut_chunk(0, 0, &written, 0)
            .expect("the prefix, whole");
        loaded.prompts_packed(&[1]);
        let mut rows = Vec::with_capacity(CUT_DECODES);
        let mut next = 0;
        let mut segments = 0;
        let decode = |loaded: &mut Loaded, rows: &mut Vec<Vec<f32>>, next: &mut usize| {
            let row = loaded
                .steps(&[(1, decodes[*next], (decoder + *next) as u64)])
                .pop()
                .expect("a row");
            rows.push(row);
            *next += 1;
        };
        let answered = loop {
            let budget = if how == CutRun::Whole { 0 } else { 1 };
            if let Some(row) = loaded.cut_chunk(0, prefix, &chunk, budget) {
                break row;
            }
            segments += 1;
            if how == CutRun::Abandoned && segments == 3 {
                loaded.side.release(2);
                loaded.host.fresh_seat(&loaded.text, 2, 1024);
                let prompt = loaded.prompts[2].clone();
                let _ = loaded.cut_chunk(2, 0, &prompt, 1);
            }
            decode(loaded, &mut rows, &mut next);
        };
        while next < CUT_DECODES {
            decode(loaded, &mut rows, &mut next);
        }
        (answered, rows, segments)
    };
    let (whole, whole_rows, none) = run(&mut loaded, CutRun::Whole);
    let (cut, cut_rows, segments) = run(&mut loaded, CutRun::Cut);
    let (abandoned, abandoned_rows, again) = run(&mut loaded, CutRun::Abandoned);
    let rows_differing = |a: &[Vec<f32>], b: &[Vec<f32>]| -> usize {
        a.iter().zip(b).map(|(x, y)| differing(x, y)).sum()
    };
    println!(
        "qwen4_prompt_cut pair={pair} segments={segments} abandoned_segments={again} prompt_cut={} prompt_abandoned={} \
         decode_cut={} decode_abandoned={}",
        differing(&whole, &cut),
        differing(&whole, &abandoned),
        rows_differing(&whole_rows, &cut_rows),
        rows_differing(&whole_rows, &abandoned_rows),
    );
    assert_eq!(none, 0, "no budget, no cut");
    assert!(segments >= 4, "{segments}");
    assert!(
        again > 3,
        "{again}: the abandoned call ran again from its first layer"
    );
    assert!(
        whole.iter().all(|value| value.is_finite()),
        "a row of numbers"
    );
    assert_eq!(
        (
            differing(&whole, &cut),
            differing(&whole, &abandoned),
            rows_differing(&whole_rows, &cut_rows),
            rows_differing(&whole_rows, &abandoned_rows),
        ),
        (0, 0, 0, 0)
    );
    drop(loaded);
    executor::reset();
}

impl Loaded {
    /// One `prefill_rows` call of `chunks` (slot, first position, tokens, prompt end) under a cut budget of `cut_ms`
    /// milliseconds (ABI 80 and 82), their side rows staged first and committed only where the call answered: each
    /// deciding chunk's row, or `None` where the pass was cut at a layer's end.
    fn cut_call(
        &mut self,
        chunks: &[(usize, u64, Vec<u32>, u64)],
        cut_ms: u16,
    ) -> Option<Vec<Vec<f32>>> {
        let keys: Vec<SideRowKey> = chunks
            .iter()
            .flat_map(|(slot, first, tokens, _)| {
                tokens
                    .iter()
                    .enumerate()
                    .map(move |(at, token)| SideRowKey {
                        slot: *slot as u32,
                        token: *token,
                        position: first + at as u64,
                    })
            })
            .collect();
        let histories = self.stage(&keys);
        let inputs: Vec<PrefillChunkInput<'_>> = chunks
            .iter()
            .map(|(slot, first, tokens, end)| PrefillChunkInput {
                slot: *slot as u32,
                decides: first + tokens.len() as u64 == *end,
                decode_row: false,
                first_position: *first,
                tokens,
                prompt_end: *end,
            })
            .collect();
        let deciding = inputs.iter().filter(|input| input.decides).count();
        let mut rows = vec![vec![0.0_f32; self.vocabulary]; deciding];
        let seat = self.host.seat(&self.text, 0);
        let answered = {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            self.host.adapter.prefill_rows_cut(
                self.text.executable,
                &seat,
                &inputs,
                &mut views,
                cut_ms,
            )
        };
        match answered {
            Ok(_) => {
                self.side.commit(histories);
                Some(rows)
            }
            Err(refusal) => {
                let reason = self
                    .host
                    .adapter
                    .refusal_reason(self.host.device)
                    .ok()
                    .and_then(|record| record.text().map(str::to_owned))
                    .unwrap_or_default();
                assert!(
                    refusal.status() == tenta_device::plugin::status::Status::BUSY
                        && reason == tenta_device::plugin::repr::PROMPT_PASS_CUT,
                    "a cut prompt call: {refusal:?}: {reason}"
                );
                None
            }
        }
    }
}

/// **A call that does not run as one packed pass is offered no cut, so it runs whole and answers `OK` under a budget**
/// (ABI 82, the review of the packed cut, its High): a chunk of one token beside two packable ones runs on its own
/// road after the packed group committed, and a budget there would stop it after that commit (the call `PARTIAL`, the
/// host abandoning every seat). Under a budget of one millisecond the call answers every deciding row, each the bits of
/// the same call with no budget. Card 0, the served default.
///
/// **Mutation caught:** the budget kept for a call of several groups or lone chunks (`packs_as_one_cut_pass` dropped
/// from `prefill_answers`): the lone chunk's pass is cut after the group committed and the call answers `PARTIAL`.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_call_of_no_one_packed_pass_runs_whole_under_a_cut_budget() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(None, 2_048) else {
        return;
    };
    let lengths = [256_usize, 200, 1];
    let call = |loaded: &mut Loaded, cut_ms: u16| -> Vec<Vec<f32>> {
        let chunks: Vec<(usize, u64, Vec<u32>, u64)> = lengths
            .iter()
            .enumerate()
            .map(|(seat, length)| {
                loaded.side.release(seat as u32);
                loaded.host.fresh_seat(&loaded.text, seat as u32, 1024);
                let tokens: Vec<u32> = loaded.prompts[seat]
                    .iter()
                    .cycle()
                    .take(*length)
                    .copied()
                    .collect();
                (seat, 0, tokens, *length as u64)
            })
            .collect();
        loaded
            .cut_call(&chunks, cut_ms)
            .expect("a call of no one packed pass runs whole")
    };
    let whole = call(&mut loaded, 0);
    let budgeted = call(&mut loaded, 1);
    assert_eq!(whole.len(), lengths.len());
    let differing: usize = whole
        .iter()
        .zip(&budgeted)
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        })
        .sum();
    println!(
        "qwen4_no_one_packed_pass rows={} differing={differing}",
        whole.len()
    );
    assert_eq!(
        differing, 0,
        "the budgeted call's rows are not the whole call's"
    );
}

/// **A packed Qwen4 prompt pass cut at its layers' ends answers the uncut bits, and so do the decode rows run between
/// its segments and each seat's steps after it** (ABI 82, ADR-0013 amendment of 2026-12-11 on a packed call's cut; the
/// mixed engine's road, `ScheduleEngine::cut_segment_of` over every run's walked record). Card 0, the served default.
///
/// Seats 0 to 3 each write a prompt's first part (on the delta rule's 16-position grid); seat 4 writes its own prompt
/// and decodes [`CUT_DECODES`] teacher-forced tokens. The call is [`PACKED_CUT_CHUNKS`]: seat 0's and seat 1's next whole
/// chunks, seat 2's first chunk from position zero (a run whose walked copy is cleared, not its record), and seats 3's
/// shorter chunk, every one deciding. Whole: the call with no budget (the engine's own packing), then the decodes, then
/// [`AFTER_CUT_STEPS`] steps of each of seats 0 to 3. Cut: the call under a budget of one millisecond, a layer or a few
/// a segment, one decode of seat 4 between every two segments, the rest after it. Abandoned: the same, but after the
/// third segment seat 5 runs its own prompt under the budget, whose first segment gives the packed cut up; the packed
/// call then runs again from its first layer, over the records the seats' last committed passes left. Every row is
/// compared with the whole run's, bit for bit.
///
/// **Mutation caught:** a run's convolution or delta rule addressing its seat's own record in place of its walked copy
/// (an abandoned cut leaves the recurrence advanced, and the rerun folds it twice), the last segment copying back one
/// run's record alone, a starting run's own record cleared in place of its copy.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_packed_prompt_pass_cut_at_its_layers_answers_the_uncut_bits() {
    packed_cut_bits(false);
}

/// **[`qwen4_packed_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`] with the shared DFlash 2 drafter attached**
/// (the default start's): the cut pass's taps go to the drafter's cut capture (`pass_tap`'s second lane) and are
/// appended at the last segment, while the decoder's steps between the segments capture on the first lane. Besides
/// every row, each seat's draft from its deciding row's pick after the call is the uncut call's, proposal for proposal.
///
/// **Mutation caught:** a cut segment's taps written to the first lane (the decoder's steps overwrite them, and the
/// drafts differ).
#[test]
#[ignore = "opens /dev/kfd, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; card 0 under its lock"]
fn qwen4_packed_prompt_pass_cut_feeds_the_shared_drafter_the_uncut_context() {
    packed_cut_bits(true);
}

/// The packed cut's comparison, `drafted` with the shared drafter attached.
#[allow(clippy::too_many_lines, clippy::type_complexity)]
fn packed_cut_bits(drafted: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let dir = std::path::PathBuf::from(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    ));
    if drafted && !dir.join("model.safetensors").exists() {
        eprintln!("SKIPPED: {} is absent", dir.display());
        return;
    }
    // (a drafted load under the one budget: the shared drafter's rings are records of it)
    let loaded = if drafted {
        load_drafted(4_096, &QUESTIONS, false)
    } else {
        load(None, 4_096)
    };
    let Some(mut loaded) = loaded else {
        return;
    };
    if drafted {
        let target = loaded.host.seat(&loaded.text, 0);
        let (drafter, _) = executor::load_shared_dflash_for_a_test(&target, &dir, SEATS, 4_096)
            .expect("the drafter");
        executor::backend()
            .attach_drafter(&target, &drafter)
            .expect("the drafter attached");
    }
    let prompt = |loaded: &Loaded, seat: usize, length: usize| -> Vec<u32> {
        loaded.prompts[seat]
            .iter()
            .chain(loaded.prompts[(seat + 3) % 8].iter())
            .cycle()
            .take(length)
            .copied()
            .collect()
    };
    let decodes: Vec<u32> = loaded.prompts[2]
        .iter()
        .cycle()
        .take(CUT_DECODES + VERIFY_RUN)
        .copied()
        .collect();
    let run = |loaded: &mut Loaded,
               how: CutRun|
     -> (Vec<Vec<f32>>, Vec<Vec<f32>>, usize, Vec<Vec<u32>>) {
        let decoder = loaded.prompts[4].len();
        let mut call = Vec::new();
        for (seat, (prefix, chunk)) in PACKED_CUT_CHUNKS.iter().enumerate() {
            loaded.side.release(seat as u32);
            loaded.host.fresh_seat(&loaded.text, seat as u32, 1024);
            let whole = prompt(loaded, seat, prefix + chunk);
            if *prefix > 0 {
                loaded
                    .cut_call(&[(seat, 0, whole[..*prefix].to_vec(), *prefix as u64)], 0)
                    .expect("the prefix, whole");
            }
            call.push((
                seat,
                *prefix as u64,
                whole[*prefix..].to_vec(),
                (prefix + chunk) as u64,
            ));
        }
        loaded.prompts_packed(&[4]);
        let mut rows = Vec::with_capacity(CUT_DECODES);
        let mut next = 0;
        let mut segments = 0;
        // **a drafted decoder drafts and verifies between two segments** (the default start's interleaving): at its
        // second step it drafts from the token it feeds and verifies its next run, every token kept, the same steps
        // whole or cut, so its rows and its draft are the same calls' in every run
        let mut decoder_drafts = Vec::new();
        let mut decode = |loaded: &mut Loaded, rows: &mut Vec<Vec<f32>>, next: &mut usize| {
            if drafted && *next == DRAFTED_DECODE_AT {
                decoder_drafts.push(loaded.draft(4, decodes[*next]));
                let run = decodes[*next..*next + VERIFY_RUN].to_vec();
                rows.extend(loaded.verify(&[(4, (decoder + *next) as u64, run)]));
                loaded.commit(&[(4, VERIFY_RUN)]);
                *next += VERIFY_RUN;
                return;
            }
            let row = loaded
                .steps(&[(4, decodes[*next], (decoder + *next) as u64)])
                .pop()
                .expect("a row");
            rows.push(row);
            *next += 1;
        };
        let mut answered = loop {
            let budget = if how == CutRun::Whole { 0 } else { 1 };
            if let Some(answered) = loaded.cut_call(&call, budget) {
                break answered;
            }
            segments += 1;
            if how == CutRun::Abandoned && segments == 3 {
                loaded.side.release(5);
                loaded.host.fresh_seat(&loaded.text, 5, 1024);
                let prompt = loaded.prompts[5].clone();
                let _ = loaded.cut_call(&[(5, 0, prompt.clone(), prompt.len() as u64)], 1);
            }
            decode(loaded, &mut rows, &mut next);
        };
        while next < CUT_DECODES {
            decode(loaded, &mut rows, &mut next);
        }
        // each seat's draft from its pick: the context the cut pass appended
        let drafts: Vec<Vec<u32>> = if drafted {
            call.iter()
                .zip(&answered)
                .map(|((seat, ..), row)| loaded.draft(*seat, argmax(row)))
                .chain(decoder_drafts)
                .collect()
        } else {
            Vec::new()
        };
        // each seat's own steps after the call read the record its last segment copied back
        for step in 0..AFTER_CUT_STEPS {
            let steps: Vec<(usize, u32, u64)> = call
                .iter()
                .map(|(seat, _, tokens, end)| {
                    (*seat, tokens[step % tokens.len()], end + step as u64)
                })
                .collect();
            answered.extend(loaded.steps(&steps));
        }
        (answered, rows, segments, drafts)
    };
    let (whole, whole_rows, none, whole_drafts) = run(&mut loaded, CutRun::Whole);
    let (cut, cut_rows, segments, cut_drafts) = run(&mut loaded, CutRun::Cut);
    let (abandoned, abandoned_rows, again, abandoned_drafts) = run(&mut loaded, CutRun::Abandoned);
    if drafted {
        println!(
            "qwen4_packed_cut drafts whole={whole_drafts:?} cut={cut_drafts:?} abandoned={abandoned_drafts:?}"
        );
        assert!(
            whole_drafts.iter().any(|draft| !draft.is_empty()),
            "the drafter proposes"
        );
        assert_eq!(
            whole_drafts.len(),
            PACKED_CUT_CHUNKS.len() + 1,
            "the decoder drafted once"
        );
        assert_eq!(cut_drafts, whole_drafts);
        assert_eq!(abandoned_drafts, whole_drafts);
    }
    let rows_differing = |a: &[Vec<f32>], b: &[Vec<f32>]| -> usize {
        a.iter().zip(b).map(|(x, y)| differing(x, y)).sum()
    };
    println!(
        "qwen4_packed_cut segments={segments} abandoned_segments={again} prompt_cut={} prompt_abandoned={} \
         decode_cut={} decode_abandoned={}",
        rows_differing(&whole, &cut),
        rows_differing(&whole, &abandoned),
        rows_differing(&whole_rows, &cut_rows),
        rows_differing(&whole_rows, &abandoned_rows),
    );
    assert_eq!(none, 0, "no budget, no cut");
    assert!(segments >= 4, "{segments}");
    assert!(
        again > 3,
        "{again}: the abandoned call ran again from its first layer"
    );
    assert_eq!(whole.len(), PACKED_CUT_CHUNKS.len() * (1 + AFTER_CUT_STEPS));
    assert!(
        whole.iter().flatten().all(|value| value.is_finite()),
        "rows of numbers"
    );
    assert_eq!(
        (
            rows_differing(&whole, &cut),
            rows_differing(&whole, &abandoned),
            rows_differing(&whole_rows, &cut_rows),
            rows_differing(&whole_rows, &abandoned_rows),
        ),
        (0, 0, 0, 0)
    );
    drop(loaded);
    executor::reset();
}

/// The packed cut call's chunks ([`qwen4_packed_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`]), a seat each:
/// (the prefix written before it, the chunk's tokens).
const PACKED_CUT_CHUNKS: [(usize, usize); 4] = [(512, 256), (256, 256), (0, 256), (768, 144)];

/// The decode step at which a drafted packed cut test's decoder drafts and verifies instead (its second: between the
/// cut call's first segments).
const DRAFTED_DECODE_AT: usize = 1;

/// The steps each seat of the packed cut call runs after it.
const AFTER_CUT_STEPS: usize = 4;

/// The chunk [`qwen4_prompt_pass_cut_at_its_layers_answers_the_uncut_bits`] cuts: within one pass of the load's 256.
const CUT_CHUNK: usize = 200;

/// The decode steps of the seat beside the cut chunk: more than its segments.
const CUT_DECODES: usize = 64;

/// Tokens a verify run of [`qwen4_stream_verify_answers_the_plain_steps_and_commits_their_record`] carries.
const VERIFY_RUN: usize = 8;

/// Plain steps that follow each commit there.
const AFTER_COMMIT: usize = 3;

/// Prompt lengths of the verify test's seats: one alone, three batched, their ends at every place of a four-position
/// index block (the ring a commit writes), every row past the sparse attention's dense rows (`qsa::DENSE_LAST_POSITION`,
/// 2,050), so every row selects its blocks by the keys the rings close.
const VERIFY_PROMPTS: [usize; 3] = [2_101, 2_098, 2_107];

impl Loaded {
    /// Seat `slot` cut to nothing and `prompt` prefilled one chunk a call, answering the prompt's last row.
    fn prompt_chunks(&mut self, slot: usize, prompt: &[u32]) -> Vec<f32> {
        self.side.release(slot as u32);
        self.host.fresh_seat(&self.text, slot as u32, 4_096);
        let chunk = crate::kernels::working::CHUNK_TOKENS;
        let mut last = Vec::new();
        for (at, tokens) in prompt.chunks(chunk).enumerate() {
            last = self.chunk_call(&[(
                slot,
                (at * chunk) as u64,
                tokens.to_vec(),
                prompt.len() as u64,
            )]);
        }
        last.pop().expect("the prompt's row")
    }

    /// **One `verify_rows` word of `runs`** (slot, first position, tokens), its side rows staged as serving stages a
    /// verify's, answering every row.
    fn verify(&mut self, runs: &[(usize, u64, Vec<u32>)]) -> Vec<Vec<f32>> {
        let keys: Vec<SideRowKey> = runs
            .iter()
            .flat_map(|(slot, first, tokens)| {
                tokens
                    .iter()
                    .enumerate()
                    .map(move |(at, token)| SideRowKey {
                        slot: *slot as u32,
                        token: *token,
                        position: first + at as u64,
                    })
            })
            .collect();
        let staged = self.side.stage_verify(&keys).expect("the side rows");
        let seat = self.host.seat(&self.text, 0);
        self.host
            .adapter
            .stage_side_rows(&seat, &staged)
            .expect("staged");
        let inputs: Vec<VerifyRunInput<'_>> = runs
            .iter()
            .map(|(slot, first, tokens)| VerifyRunInput {
                slot: *slot as u32,
                first_position: *first,
                tokens,
            })
            .collect();
        let mut rows = vec![vec![0.0_f32; self.vocabulary]; keys.len()];
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            self.host
                .adapter
                .verify_rows(self.text.executable, &seat, &inputs, &mut views)
                .expect("a verify");
        }
        rows
    }

    /// What later reads use of seat `slot`'s routed-stream record at `positions` held: its n-gram history and its
    /// sparse layers' open ring slots.
    fn record(&mut self, slot: usize, positions: usize) -> Vec<f32> {
        let seat = self.host.seat(&self.text, slot as u32);
        executor::backend().stream_record_for_a_test(&seat, positions)
    }

    /// The verify's runs on `commits` (slot, kept) committed, and the side rows' records with them.
    fn commit(&mut self, commits: &[(usize, usize)]) {
        let reprs: Vec<CommitVerifiedRepr> = commits
            .iter()
            .map(|(slot, kept)| CommitVerifiedRepr {
                struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                slot: *slot as u32,
                reserved: 0,
                kept: *kept as u64,
            })
            .collect();
        let seat = self.host.seat(&self.text, 0);
        self.host
            .adapter
            .commit_verified(&seat, &reprs)
            .expect("committed");
        for (slot, kept) in commits {
            self.side.commit_kept(*slot as u32, *kept);
        }
    }
}

/// **A routed stream's verify answers its plain steps' rows, and a commit of any part of its run leaves the record
/// those plain steps leave** (group 22 on the routed stream: the n-gram history and the sparse layers' rings walk the
/// shadow, and a commit of part of a run replays the history and writes the open block's ring).
///
/// Each seat holds a prompt of about 2,100 tokens (past the dense rows, its end at every place of a four-position index
/// block) and is stepped
/// plainly [`VERIFY_RUN`] + [`AFTER_COMMIT`] greedy tokens as the reference. Then, for every `kept` of 0 to
/// [`VERIFY_RUN`], the seat is prefilled again and verifies a run of [`VERIFY_RUN`] tokens whose first `kept` are the
/// reference's and the rest other tokens (a draft rejected after them), commits `kept`, and steps [`AFTER_COMMIT`]
/// reference tokens on: every verify row of a kept token and every step after the commit is the reference's row, and
/// the committed record's n-gram history and open ring slots are the record of `kept` plain steps, bit for bit (a
/// ring's keys reach a row only through the blocks it selects, which a wrong key seldom moves). Alone on one seat, and three seats in one verify word (each keeping another count) and one step word.
///
/// **Mutation caught:** a verify run's n-gram rows each convolved alone over the seat's own history (its rows chain
/// wrong and a rejected row stays in the history), a run's index keys written into the seat's own ring, a commit that
/// keeps the n-gram history or the ring of the rows it did not keep, or keeps none of the ones it did.
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_stream_verify_answers_the_plain_steps_and_commits_their_record() {
    stream_verify_bits(false);
}

/// [`qwen4_stream_verify_answers_the_plain_steps_and_commits_their_record`] on the in-process tensor pair: every
/// verify row is the pair's own plain step, and every rank's committed record (its share of the state and the n-gram
/// history) is the record of the pair's plain steps.
#[test]
#[ignore = "opens /dev/kfd on both cards and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; both cards under their locks"]
fn qwen4_stream_verify_answers_the_plain_steps_and_commits_their_record_on_a_pair() {
    stream_verify_bits(true);
}

#[allow(clippy::too_many_lines)]
fn stream_verify_bits(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load_on(None, 4_096, &QUESTIONS, pair) else {
        return;
    };
    let vocabulary = loaded.vocabulary as u32;
    let prompts: Vec<Vec<u32>> = VERIFY_PROMPTS
        .iter()
        .enumerate()
        .map(|(slot, length)| {
            (0..)
                .flat_map(|at| loaded.prompts[(slot + at) % SEATS].clone())
                .take(*length)
                .collect()
        })
        .collect();
    // ---- the reference: plain steps --------------------------------------------------------------
    let mut tokens: Vec<Vec<u32>> = Vec::new();
    let mut reference: Vec<Vec<Vec<f32>>> = Vec::new();
    // each seat's record after its prompt and after each of the run's steps
    let mut records: Vec<Vec<Vec<f32>>> = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate() {
        let row = loaded.prompt_chunks(slot, prompt);
        assert!(
            row.iter().all(|value| value.is_finite()),
            "a row of numbers"
        );
        let mut token = argmax(&row);
        let mut seat_tokens = Vec::new();
        let mut rows = Vec::new();
        let mut seat_records = vec![loaded.record(slot, prompt.len())];
        for step in 0..VERIFY_RUN + AFTER_COMMIT {
            seat_tokens.push(token);
            let row = loaded
                .steps(&[(slot, token, (prompt.len() + step) as u64)])
                .pop()
                .expect("a row");
            token = argmax(&row);
            rows.push(row);
            if step < VERIFY_RUN {
                seat_records.push(loaded.record(slot, prompt.len() + step + 1));
            }
        }
        tokens.push(seat_tokens);
        reference.push(rows);
        records.push(seat_records);
    }
    println!("qwen4 stream verify reference tokens={tokens:?}");
    // a run whose first `kept` tokens are the reference's and the rest a draft rejected after them
    let run_of = |slot: usize, kept: usize| -> Vec<u32> {
        (0..VERIFY_RUN)
            .map(|at| {
                let token = tokens[slot][at];
                if at < kept {
                    token
                } else {
                    (token + 7_919 + at as u32) % vocabulary
                }
            })
            .collect()
    };
    let mut verify_rows = 0;
    let mut verify_differing = 0;
    let mut after_rows = 0;
    let mut after_differing = 0;
    let mut record_values = 0;
    let mut record_differing = 0;
    for kept in 0..=VERIFY_RUN {
        for seats in [1_usize, 3] {
            // each seat of a batched word keeps another count
            let kept_of = |slot: usize| (kept + 3 * slot) % (VERIFY_RUN + 1);
            for (slot, prompt) in prompts.iter().enumerate().take(seats) {
                loaded.prompt_chunks(slot, prompt);
            }
            let runs: Vec<(usize, u64, Vec<u32>)> = (0..seats)
                .map(|slot| {
                    (
                        slot,
                        prompts[slot].len() as u64,
                        run_of(slot, kept_of(slot)),
                    )
                })
                .collect();
            let rows = loaded.verify(&runs);
            for slot in 0..seats {
                for at in 0..kept_of(slot) {
                    verify_rows += 1;
                    let difference = differing(&rows[slot * VERIFY_RUN + at], &reference[slot][at]);
                    if difference > 0 {
                        println!(
                            "qwen4 stream verify seats={seats} slot={slot} kept={} row={at} differing={difference}",
                            kept_of(slot)
                        );
                    }
                    verify_differing += usize::from(difference > 0);
                }
            }
            let commits: Vec<(usize, usize)> =
                (0..seats).map(|slot| (slot, kept_of(slot))).collect();
            loaded.commit(&commits);
            for (slot, prompt) in prompts.iter().enumerate().take(seats) {
                let kept = kept_of(slot);
                let record = loaded.record(slot, prompt.len() + kept);
                record_values += record.len();
                let difference = differing(&record, &records[slot][kept]);
                if difference > 0 {
                    println!(
                        "qwen4 stream verify seats={seats} slot={slot} kept={kept} record_differing={difference}"
                    );
                }
                record_differing += usize::from(difference > 0);
            }
            for step in 0..AFTER_COMMIT {
                let steps: Vec<(usize, u32, u64)> = (0..seats)
                    .map(|slot| {
                        let at = kept_of(slot) + step;
                        (slot, tokens[slot][at], (prompts[slot].len() + at) as u64)
                    })
                    .collect();
                let rows = loaded.steps(&steps);
                for (slot, row) in rows.iter().enumerate() {
                    after_rows += 1;
                    let at = kept_of(slot) + step;
                    let difference = differing(row, &reference[slot][at]);
                    if difference > 0 {
                        println!(
                            "qwen4 stream verify seats={seats} slot={slot} kept={} after={step} differing={difference}",
                            kept_of(slot)
                        );
                    }
                    after_differing += usize::from(difference > 0);
                }
            }
        }
    }
    println!(
        "qwen4 stream verify rows={verify_rows} differing={verify_differing} after_commit rows={after_rows} \
         differing={after_differing} records={} values={record_values} differing={record_differing}",
        (VERIFY_RUN + 1) * 4
    );
    assert_eq!(
        verify_differing, 0,
        "a verify row differs from its plain step"
    );
    assert_eq!(
        record_differing, 0,
        "a committed record differs from the plain steps' record"
    );
    assert_eq!(
        after_differing, 0,
        "a step after a commit differs from the plain steps' step"
    );
    drop(loaded);
    executor::reset();
}

// ---- the shared DFlash 2 drafter on the routed stream (ADR-0016 amendment of 2026-12-09) ---------------------------

/// Greedy steps a drafted continuation runs, a draft before each.
const DRAFTED_STEPS: usize = 160;

/// Proposals a draft asks: the drafter's block of eight less its anchor.
const DRAFT_WANT: usize = 7;

/// The drafter's seats in the test: the three prompts, alone and together.
const DRAFT_SEATS: [usize; 3] = [0, 1, 2];

/// The test's prompts, one a kind: code, mathematics and prose, each several hundred tokens.
const DRAFT_QUESTIONS: [&str; 3] = [
    "Here is a Rust function that parses a list of key=value pairs separated by semicolons into a map:\n\n\
     ```rust\nuse std::collections::HashMap;\n\nfn parse(input: &str) -> HashMap<String, String> {\n    \
     let mut map = HashMap::new();\n    for part in input.split(';') {\n        let part = part.trim();\n        \
     if part.is_empty() {\n            continue;\n        }\n        let mut pieces = part.splitn(2, '=');\n        \
     let key = pieces.next().unwrap().trim().to_string();\n        let value = pieces.next().unwrap_or(\"\").trim()\
     .to_string();\n        map.insert(key, value);\n    }\n    map\n}\n```\n\nRewrite it so that it returns a \
     `Result<HashMap<String, String>, ParseError>`, where `ParseError` is an enum with the variants `EmptyKey`, \
     `MissingValue { key: String }` and `DuplicateKey { key: String }`. Keep the trimming rules, reject a part \
     whose key is empty, reject a part with no `=`, and reject a key that appears twice. Implement `Display` and \
     `std::error::Error` for `ParseError`. Then write five unit tests with `#[test]`: one for a valid input of \
     three pairs, one for each of the three errors, and one for an input made only of separators and spaces. \
     Show the whole file.",
    "Solve the following problems step by step, showing every intermediate result.\n\n\
     1. A tank holds 1,200 litres. Pipe A fills it in 6 hours and pipe B in 9 hours, while a drain empties a full \
     tank in 12 hours. Starting from empty with all three open, how long does the tank take to fill?\n\
     2. Find all real solutions of x^4 - 5x^2 + 4 = 0, and verify each one by substitution.\n\
     3. The sum of the first n terms of an arithmetic sequence is 3n^2 + 2n. Find the first term, the common \
     difference and the 20th term.\n\
     4. A box contains 5 red, 4 blue and 3 green balls. Three balls are drawn without replacement. What is the \
     probability that all three have different colours? Give the answer as a reduced fraction.\n\
     5. Compute the derivative of f(x) = x^3 * ln(x) - e^(2x) / (x + 1), and evaluate it at x = 1, to four \
     decimal places.\n\nNumber each answer as the problem it solves and end each with a line that states the \
     result alone.",
    "Continue the following story for about six paragraphs, keeping its tone, its tense and its narrator.\n\n\
     The lighthouse on Kerr Point had not been lit for eleven years when my aunt left it to me. I remember the \
     letter better than the funeral: a single page in her slanting hand, telling me that the keys were under the \
     third stone of the garden wall, that the lamp still turned if you oiled it, and that I was to be careful of \
     the ninth step of the stair, which had never been right since the storm of the year I was born. I took the \
     night ferry from the mainland with one suitcase and a box of her books, and the captain, who had known her, \
     would not take my money. The island was smaller than I had imagined it from her stories, a long grey back of \
     rock with a village of perhaps forty houses at one end and the lighthouse at the other, and between them \
     nothing but heather, a road of crushed shells and the wind, which did not stop once in all the time I lived \
     there. The keys were where she said. The ninth step creaked under my foot the first evening and I laughed \
     out loud in the empty tower, and then, from somewhere above me, something laughed back.",
];

impl Loaded {
    /// One draft of seat `slot` after `anchor` (the token at the position it holds, not yet fed): the proposals.
    fn draft(&mut self, slot: usize, anchor: u32) -> Vec<u32> {
        let seat = self.host.seat(&self.text, slot as u32);
        let mut proposals = vec![0_u32; DRAFT_WANT];
        let written = self
            .host
            .adapter
            .draft(self.text.executable, &seat, anchor, &mut proposals)
            .expect("a draft");
        proposals.truncate(written as usize);
        proposals
    }

    /// Seat `slot` cut to nothing and `prompt` prefilled in one `prefill_chunk_run` word of chunks of
    /// [`crate::kernels::working::CHUNK_TOKENS`], answering the prompt's last row.
    fn prompt_run(&mut self, slot: usize, prompt: &[u32]) -> Vec<f32> {
        self.side.release(slot as u32);
        self.host.fresh_seat(&self.text, slot as u32, 4_096);
        self.run_from(slot, prompt, 0)
    }

    /// `prompt`'s tokens from position `from` on prefilled on seat `slot`, which holds the ones before, in one
    /// `prefill_chunk_run` word of chunks of [`crate::kernels::working::CHUNK_TOKENS`], answering the prompt's last row.
    fn run_from(&mut self, slot: usize, prompt: &[u32], from: usize) -> Vec<f32> {
        let chunk = crate::kernels::working::CHUNK_TOKENS;
        let keys: Vec<SideRowKey> = prompt
            .iter()
            .enumerate()
            .skip(from)
            .map(|(position, token)| SideRowKey {
                slot: slot as u32,
                token: *token,
                position: position as u64,
            })
            .collect();
        let histories = self.stage(&keys);
        let inputs: Vec<PrefillChunkInput<'_>> = prompt[from..]
            .chunks(chunk)
            .enumerate()
            .map(|(at, tokens)| PrefillChunkInput {
                slot: slot as u32,
                decides: from + at * chunk + tokens.len() == prompt.len(),
                decode_row: false,
                first_position: (from + at * chunk) as u64,
                tokens,
                prompt_end: prompt.len() as u64,
            })
            .collect();
        let mut row = vec![0.0_f32; self.vocabulary];
        let mut completed = 0_u64;
        let seat = self.host.seat(&self.text, 0);
        self.host
            .adapter
            .prefill_chunk_run(
                self.text.executable,
                &seat,
                &inputs,
                &mut [row.as_mut_slice()],
                &mut completed,
            )
            .expect("the run");
        assert_eq!(completed, inputs.len() as u64, "every chunk written");
        self.side.commit(histories);
        row
    }

    /// The widths of the prompt passes every card of the model dispatched since the last call (rank order), taken.
    fn widths(&mut self) -> Vec<Vec<usize>> {
        let seat = self.host.seat(&self.text, 0);
        executor::backend().prompt_widths_for_a_test(&seat)
    }

    /// The blocks seat `slot` may map now on every card of the model (rank order).
    fn room(&mut self, slot: usize) -> Vec<usize> {
        let seat = self.host.seat(&self.text, slot as u32);
        executor::backend().mapping_room_for_a_test(&seat)
    }
}

/// **A drafted continuation**: every seat's greedy tokens from its prompt's row on, and the draft asked before each
/// step (`seats[i]`'s drafts, a step's in order).
struct Drafted {
    tokens: Vec<Vec<u32>>,
    drafts: Vec<Vec<Vec<u32>>>,
}

/// **`seats` stepped [`DRAFTED_STEPS`] greedy tokens together**, one word of every seat's row a step, a draft of each
/// seat asked before each word; `rows` are the seats' prompts' last rows.
fn drafted_steps(
    loaded: &mut Loaded,
    seats: &[usize],
    rows: &[Vec<f32>],
    prompts: &[Vec<u32>],
) -> Drafted {
    let mut tokens: Vec<Vec<u32>> = rows.iter().map(|row| vec![argmax(row)]).collect();
    let mut drafts: Vec<Vec<Vec<u32>>> = vec![Vec::new(); seats.len()];
    for step in 0..DRAFTED_STEPS {
        for (index, slot) in seats.iter().enumerate() {
            let anchor = tokens[index][step];
            drafts[index].push(loaded.draft(*slot, anchor));
        }
        let words: Vec<(usize, u32, u64)> = seats
            .iter()
            .enumerate()
            .map(|(index, slot)| {
                (
                    *slot,
                    tokens[index][step],
                    (prompts[index].len() + step) as u64,
                )
            })
            .collect();
        let rows = loaded.steps(&words);
        for (index, row) in rows.iter().enumerate() {
            tokens[index].push(argmax(row));
        }
    }
    Drafted { tokens, drafts }
}

/// **The leading proposals of each draft its seat's greedy continuation takes**: a draft before step `i` proposes the
/// tokens after `tokens[i]`, held to `tokens[i + 1..]`.
fn accepted(drafted: &Drafted, seat: usize) -> Vec<usize> {
    let tokens = &drafted.tokens[seat];
    drafted.drafts[seat]
        .iter()
        .enumerate()
        .filter(|(step, _)| step + DRAFT_WANT < tokens.len())
        .map(|(step, proposals)| {
            proposals
                .iter()
                .zip(&tokens[step + 1..])
                .take_while(|(proposed, taken)| proposed == taken)
                .count()
        })
        .collect()
}

/// **The shared DFlash 2 drafter drafts on the routed stream: a draft is its seat's own, alone and beside two other
/// seats, after a packed prompt pass and after a chunk run, and its proposals are the target's greedy continuation**
/// (ADR-0016 amendment of 2026-12-09; NVIDIA measured about 3.5 tokens a round pooled).
///
/// RadixArk's Qwen4-35B-A3B DFlash 2 drafter is converted as the server converts it, loaded as the drafter load seals it
/// and attached through group 22's word. Three prompts (code, mathematics, prose) are each prefilled alone in one
/// `prefill_rows` call and stepped [`DRAFTED_STEPS`] greedy tokens in plain words of one row, a draft asked before each
/// step; then the three are prefilled together in one packed `prefill_rows` call and stepped in words of three rows,
/// and then each is prefilled again in one `prefill_chunk_run` word of 256-token chunks and stepped alone. Every
/// target row and every draft must be the lone run's, and every draft's leading proposals that the continuation takes
/// are counted: the acceptance printed is the mean taken a draft, and the tokens a verify round would commit (one more).
/// Last, each prompt is drafted as serving drafts it: a draft, its verify word, a commit of what the target takes and
/// the next draft; the continuation must be the greedy one and every draft the plain steps' draft at that position.
///
/// **Mutation caught:** a tap taken from the wrong layer or before the read (acceptance near zero), a capture or an
/// append that reads another seat's rows or another pass's (a batched or chunk-run draft unlike the lone one), a
/// context the append leaves behind its seat's position (every draft empty).
///
/// **On a pair** (`..._on_a_pair`) the drafter is split by key heads, each rank drafting its share in one frame with the
/// other: every draft must be the pair's own lone draft alike, the verified continuation the pair's greedy one and
/// every draft after a commit the plain steps' draft; the acceptance it prints is compared with one card's.
#[test]
#[ignore = "opens /dev/kfd, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; card 0 under its lock"]
fn qwen4_shared_drafter_drafts_its_seats_own_continuation() {
    shared_drafter_bits(false);
}

#[test]
#[ignore = "opens /dev/kfd on both cards, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; both \
            cards under their locks"]
fn qwen4_shared_drafter_drafts_its_seats_own_continuation_on_a_pair() {
    shared_drafter_bits(true);
}

/// **A seat the host's gate let go drafts nothing, and a word of another incarnation lets nothing go** (ABI 86, the
/// review of 736e5e318's two Highs). Two seats prefilled together and each drafted after its greedy token; then:
///
/// - `let_go_drafting` called on the table's own entry (no adapter in between) with seat 0's context at a wrong
///   non-zero incarnation is refused, and seat 0 drafts the same proposals again: its context is intact;
/// - through the adapter, seat 0 let go: its draft at the same position writes nothing, before any pass forgot its
///   context, and seat 1 drafts what it drafted before; after a step of both, seat 0 still drafts nothing and seat 1's
///   draft is its own;
/// - seat 0 prefilled again from position zero (its next request) drafts as before.
///
/// **Mutation caught:** the entry admitting a stale incarnation (seat 0's draft then writes nothing after the refused
/// word), a let-go that waits for the next pass (seat 0's first draft after it is not empty), or a mark kept past the
/// seat's next request (its last draft empty).
#[test]
#[ignore = "opens /dev/kfd, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; card 0 under its lock"]
fn qwen4_a_seat_let_go_drafts_nothing_and_a_stale_word_lets_nothing_go() {
    let_go_bits(false);
}

/// [`qwen4_a_seat_let_go_drafts_nothing_and_a_stale_word_lets_nothing_go`] on the tensor pair: every rank's mixed engine
/// lets the seat go and takes it back in at its next request.
#[test]
#[ignore = "opens /dev/kfd on both cards, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; both \
            cards under their locks"]
fn qwen4_a_seat_let_go_drafts_nothing_and_a_stale_word_lets_nothing_go_on_a_pair() {
    let_go_bits(true);
}

#[allow(clippy::too_many_lines)]
fn let_go_bits(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let dir = std::path::PathBuf::from(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    ));
    if !dir.join("model.safetensors").exists() {
        eprintln!("SKIPPED: {} is absent", dir.display());
        return;
    }
    let Some(mut loaded) = load_drafted(4_096, &DRAFT_QUESTIONS, pair) else {
        return;
    };
    let target = loaded.host.seat(&loaded.text, 0);
    let (drafter, _) =
        executor::load_shared_dflash_for_a_test(&target, &dir, SEATS, 4_096).expect("the drafter");
    executor::backend()
        .attach_drafter(&target, &drafter)
        .expect("the drafter attached");
    let prompts = loaded.prompts.clone();
    let rows = loaded.prompts_packed(&[0, 1]);
    let anchors: Vec<u32> = rows.iter().map(|row| argmax(row)).collect();
    let first: Vec<Vec<u32>> = (0..2)
        .map(|slot| loaded.draft(slot, anchors[slot]))
        .collect();
    assert!(first.iter().all(|draft| !draft.is_empty()), "{first:?}");

    // the table's own entry: a context of another incarnation is refused and lets nothing go
    let seat = loaded.host.seat(&loaded.text, 0);
    let stale = tenta_device::plugin::repr::SeatContextRepr {
        device_incarnation: seat.device_incarnation.wrapping_add(1).max(1),
        ..seat
    };
    let let_go = crate::plugin::tables::speculative_verify_table()
        .let_go_drafting
        .expect("the word is offered");
    assert_ne!(let_go(&stale), tenta_device::plugin::status::Status::OK);
    assert_eq!(
        loaded.draft(0, anchors[0]),
        first[0],
        "a stale word let seat 0 go"
    );

    // seat 0 let go: it drafts nothing at once, and seat 1 drafts its own
    loaded
        .host
        .adapter
        .let_go_drafting(&seat)
        .expect("seat 0 let go");
    assert!(
        loaded.draft(0, anchors[0]).is_empty(),
        "seat 0 drafted after its let-go"
    );
    assert_eq!(loaded.draft(1, anchors[1]), first[1]);
    let rows = loaded.steps(&[
        (0, anchors[0], prompts[0].len() as u64),
        (1, anchors[1], prompts[1].len() as u64),
    ]);
    let next: Vec<u32> = rows.iter().map(|row| argmax(row)).collect();
    assert!(
        loaded.draft(0, next[0]).is_empty(),
        "seat 0 drafted after a step"
    );
    assert!(
        !loaded.draft(1, next[1]).is_empty(),
        "seat 1 lost its drafts"
    );

    // its next request drafts again
    let again = loaded.prompts_packed(&[0]).remove(0);
    assert_eq!(argmax(&again), anchors[0]);
    assert_eq!(
        loaded.draft(0, anchors[0]),
        first[0],
        "seat 0's next request drafts as before"
    );
}

#[allow(clippy::too_many_lines)]
fn shared_drafter_bits(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let dir = std::path::PathBuf::from(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    ));
    if !dir.join("model.safetensors").exists() {
        eprintln!("SKIPPED: {} is absent", dir.display());
        return;
    }
    let Some(mut loaded) = load_drafted(4_096, &DRAFT_QUESTIONS, pair) else {
        return;
    };
    let target = loaded.host.seat(&loaded.text, 0);
    let (drafter, shape) =
        executor::load_shared_dflash_for_a_test(&target, &dir, SEATS, 4_096).expect("the drafter");
    eprintln!(
        "drafter layers={} heads={}/{} block={} taps={:?}",
        shape.layers, shape.heads, shape.kv_heads, shape.block_size, shape.target_layers
    );
    executor::backend()
        .attach_drafter(&target, &drafter)
        .expect("the drafter attached");
    let encoder_prompts = loaded.prompts.clone();
    eprintln!(
        "prompts tokens={:?}",
        encoder_prompts.iter().map(Vec::len).collect::<Vec<_>>()
    );
    // alone: each prompt in its own call, its steps in words of one row
    let mut alone = Drafted {
        tokens: Vec::new(),
        drafts: Vec::new(),
    };
    for (index, slot) in DRAFT_SEATS.iter().enumerate() {
        let row = loaded.prompts_packed(&[*slot]).remove(0);
        let one = drafted_steps(
            &mut loaded,
            &[*slot],
            &[row],
            &encoder_prompts[index..=index],
        );
        alone.tokens.extend(one.tokens);
        alone.drafts.extend(one.drafts);
    }
    // together: one packed prompt call of the three, steps in words of three rows
    let rows = loaded.prompts_packed(&DRAFT_SEATS);
    let together = drafted_steps(&mut loaded, &DRAFT_SEATS, &rows, &encoder_prompts);
    // each again through one chunk run, alone
    let mut run = Drafted {
        tokens: Vec::new(),
        drafts: Vec::new(),
    };
    for (index, slot) in DRAFT_SEATS.iter().enumerate() {
        let row = loaded.prompt_run(*slot, &encoder_prompts[index]);
        let one = drafted_steps(
            &mut loaded,
            &[*slot],
            &[row],
            &encoder_prompts[index..=index],
        );
        run.tokens.extend(one.tokens);
        run.drafts.extend(one.drafts);
    }
    // each again, alone, as serving drafts: a draft, its verify, a commit of what the target takes, the next draft
    let mut verified = (0_usize, 0_usize, 0_usize);
    for (index, slot) in DRAFT_SEATS.iter().enumerate() {
        let prompt = &encoder_prompts[index];
        let row = loaded.prompts_packed(&[*slot]).remove(0);
        let mut tokens = vec![argmax(&row)];
        while tokens.len() < DRAFTED_STEPS {
            let step = tokens.len() - 1;
            let anchor = tokens[step];
            let proposals = loaded.draft(*slot, anchor);
            verified.0 += usize::from(proposals != alone.drafts[index][step]);
            let mut run = vec![anchor];
            run.extend(&proposals);
            let rows = loaded.verify(&[(*slot, (prompt.len() + step) as u64, run.clone())]);
            let mut kept = 1;
            while kept < run.len() && argmax(&rows[kept - 1]) == run[kept] {
                kept += 1;
            }
            loaded.commit(&[(*slot, kept)]);
            tokens.extend(&run[1..kept]);
            tokens.push(argmax(&rows[kept - 1]));
            verified.1 += 1;
            verified.2 += kept;
        }
        let compared = tokens.len().min(alone.tokens[index].len());
        assert_eq!(
            tokens[..compared],
            alone.tokens[index][..compared],
            "a verified continuation is not the greedy one"
        );
    }
    eprintln!(
        "verified: rounds={} tokens_a_round={:.3} drafts_unlike_alone={}",
        verified.1,
        verified.2 as f64 / verified.1.max(1) as f64,
        verified.0
    );
    assert_eq!(
        verified.0, 0,
        "a draft after a verify's commit is not the plain steps' draft"
    );
    let kinds = ["code", "maths", "prose"];
    let mut pooled = (0_usize, 0_usize);
    let mut differing_drafts = (0_usize, 0_usize);
    for (index, kind) in kinds.iter().enumerate() {
        let taken = accepted(&alone, index);
        let empty = alone.drafts[index]
            .iter()
            .filter(|draft| draft.is_empty())
            .count();
        let sum: usize = taken.iter().sum();
        pooled.0 += sum;
        pooled.1 += taken.len();
        let unlike = |other: &Drafted| {
            other.drafts[index]
                .iter()
                .zip(&alone.drafts[index])
                .filter(|(one, two)| one != two)
                .count()
        };
        differing_drafts.0 += unlike(&together);
        differing_drafts.1 += unlike(&run);
        eprintln!(
            "{kind}: drafts={} empty={empty} mean_taken={:.3} round={:.3} batched_tokens_equal={} run_tokens_equal={} \
             batched_drafts_differing={} run_drafts_differing={}",
            taken.len(),
            sum as f64 / taken.len().max(1) as f64,
            1.0 + sum as f64 / taken.len().max(1) as f64,
            together.tokens[index] == alone.tokens[index],
            run.tokens[index] == alone.tokens[index],
            unlike(&together),
            unlike(&run),
        );
        assert!(empty == 0, "{kind}: a seat drafted nothing");
    }
    let mean = pooled.0 as f64 / pooled.1.max(1) as f64;
    eprintln!(
        "pooled: drafts={} mean_taken={mean:.3} round={:.3}",
        pooled.1,
        1.0 + mean
    );
    for index in 0..DRAFT_SEATS.len() {
        assert_eq!(
            together.tokens[index], alone.tokens[index],
            "a batched target row moved"
        );
        assert_eq!(
            run.tokens[index], alone.tokens[index],
            "a chunk run's target row moved"
        );
    }
    assert_eq!(differing_drafts, (0, 0), "a draft is not its seat's own");
    assert!(
        mean > 1.0,
        "the drafter's proposals are not the target's continuation"
    );
    drop(loaded);
    executor::reset();
}

/// Plain steps a seat takes without an ask before it drafts again on the parked road: past the drafter's idle passes, so
/// the rows after them are parked, within its parked rows.
const PARKED_STEPS: usize = 64;
const _: () = assert!(
    PARKED_STEPS > tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize
        && PARKED_STEPS
            < tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize
                + tenta_pool_runtime::draft_contexts::PARKED_ROWS
);
/// Drafts compared after the parked road's catch-up, each before a fed step.
const AFTER_CATCH_UP: usize = 3;
/// **The parked test's prompt length**: its parked rows (positions `PARKED_PROMPT + 33` to `PARKED_PROMPT + 63`) cross
/// the drafter rings' wrap at [`RING_POSITIONS`], so the catch-up writes both ends of a ring.
const PARKED_PROMPT: usize = RING_POSITIONS - 48;
/// The positions a drafter ring holds before it wraps (`tenta_pool_runtime::draft_contexts::RING_BLOCKS` blocks).
const RING_POSITIONS: usize = tenta_pool_runtime::draft_contexts::RING_BLOCKS
    * tenta_pool_runtime::draft_contexts::DRAFT_BLOCK;
const _: () = assert!(
    PARKED_PROMPT + tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize + 1
        < RING_POSITIONS
        && PARKED_PROMPT + PARKED_STEPS > RING_POSITIONS
);

/// **A seat held plain past the drafter's idle passes keeps its rows parked, and the draft that catches them up reads
/// the context of a seat fed throughout, bit for bit** (`tenta_pool_runtime::draft_contexts::ParkedLane`, the lone gate's
/// late probes; the review of 1f6c40054, its Medium 5).
///
/// A prompt of [`PARKED_PROMPT`] tokens is prefilled alone and drafted before each of [`PARKED_STEPS`] +
/// [`AFTER_CATCH_UP`] plain one-row steps (the reference: fed throughout), every draft's proposal logits kept (the
/// head's `f32` rows over the whole vocabulary, `LAST_DRAFT_LOGITS`). Then it is prefilled again, drafted once, and
/// stepped [`PARKED_STEPS`] plain steps with no ask: the drafter feeds it for its idle passes, then parks each step's taps,
/// the parked rows crossing the rings' wrap at [`RING_POSITIONS`]. The next draft catches them up first
/// (`PARKED_CATCH_UPS` counts it once, so the test cannot pass on a road that never parked), and its logits must be the
/// reference's at that position, bit for bit, and so must the drafts' of [`AFTER_CATCH_UP`] fed steps after it; every
/// proposal and step token the reference's.
///
/// **Mutation caught:** the parked rows appended at the wrong positions or ring rows (the logits after the catch-up
/// differ, though the winning tokens may not), the context released at the idle passes as before (the draft is empty), or
/// a catch-up that leaves the lane holding its rows (a later draft appends them twice).
#[test]
#[ignore = "opens /dev/kfd, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; card 0 under its lock"]
#[allow(clippy::too_many_lines)]
fn qwen4_parked_drafter_rows_catch_up_to_a_fed_seats_draft() {
    use crate::kernels::schedule::shared_drafter::{LAST_DRAFT_LOGITS, PARKED_CATCH_UPS};
    use std::sync::atomic::Ordering;
    let _lock = executor::plugin_lock();
    executor::reset();
    let dir = std::path::PathBuf::from(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    ));
    if !dir.join("model.safetensors").exists() {
        eprintln!("SKIPPED: {} is absent", dir.display());
        return;
    }
    let Some(mut loaded) = load_drafted(4_096, &DRAFT_QUESTIONS, false) else {
        return;
    };
    let target = loaded.host.seat(&loaded.text, 0);
    let (drafter, _) =
        executor::load_shared_dflash_for_a_test(&target, &dir, SEATS, 4_096).expect("the drafter");
    executor::backend()
        .attach_drafter(&target, &drafter)
        .expect("the drafter attached");
    let slot = DRAFT_SEATS[0];
    // a prompt whose parked rows cross the rings' wrap: the questions' tokens over and over
    let prompt: Vec<u32> = (0..)
        .flat_map(|at| loaded.prompts[at % loaded.prompts.len()].clone())
        .take(PARKED_PROMPT)
        .collect();
    loaded.prompts[slot] = prompt.clone();
    let logits = || LAST_DRAFT_LOGITS.lock().expect("the logits' lock").clone();
    let steps = PARKED_STEPS + AFTER_CATCH_UP;
    // the reference: a draft before every plain step, fed throughout
    let row = loaded.prompts_packed(&[slot]).remove(0);
    let mut tokens = vec![argmax(&row)];
    let mut drafts = Vec::new();
    let mut reference = Vec::new();
    for step in 0..=steps {
        drafts.push(loaded.draft(slot, tokens[step]));
        reference.push(logits());
        if step < steps {
            let rows = loaded.steps(&[(slot, tokens[step], (prompt.len() + step) as u64)]);
            tokens.push(argmax(&rows[0]));
        }
    }
    assert!(
        !drafts[PARKED_STEPS].is_empty() && !reference[PARKED_STEPS].is_empty(),
        "the reference's draft after the parked steps is empty"
    );
    // the parked road: one draft, then plain steps with no ask past the idle passes
    let row = loaded.prompts_packed(&[slot]).remove(0);
    let mut parked = vec![argmax(&row)];
    assert_eq!(
        loaded.draft(slot, parked[0]),
        drafts[0],
        "the first draft is not the reference's"
    );
    assert!(
        logits() == reference[0],
        "the first draft's logits are not the reference's"
    );
    let caught_before = PARKED_CATCH_UPS.load(Ordering::Relaxed);
    for step in 0..=steps {
        if step >= PARKED_STEPS {
            assert_eq!(
                loaded.draft(slot, parked[step]),
                drafts[step],
                "the draft at step {step} (after the catch-up) is not the reference's"
            );
            let differing = logits()
                .as_chunks::<4>()
                .0
                .iter()
                .zip(reference[step].as_chunks::<4>().0)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                differing, 0,
                "the draft at step {step} (after the catch-up) reads other logits than the fed seat's"
            );
        }
        if step < steps {
            let rows = loaded.steps(&[(slot, parked[step], (prompt.len() + step) as u64)]);
            parked.push(argmax(&rows[0]));
        }
    }
    assert_eq!(
        parked, tokens,
        "the parked road's tokens are not the reference's"
    );
    let caught = PARKED_CATCH_UPS.load(Ordering::Relaxed) - caught_before;
    assert_eq!(
        caught, 1,
        "the parked rows were caught up {caught} times: the test never took the road it holds, or took it twice"
    );
    eprintln!(
        "parked: a {}-token prompt, {PARKED_STEPS} steps unasked across the rings' wrap at {RING_POSITIONS}, caught up \
         once, drafts after it {:?}, their logits the fed seat's bit for bit ({} bytes a draft)",
        prompt.len(),
        drafts[PARKED_STEPS..]
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        reference[PARKED_STEPS].len()
    );
    drop(loaded);
    executor::reset();
}

mod prefix;

/// Plain steps before a seat's draft is compared on the chained road (fewer than the drafter's idle limit).
const CHAINED_AHEAD: usize = 12;

/// **A seat drafted once keeps its drafter context through chained steps planned ahead, and drafts again after them**
/// (ABI 44 group 41; `ScheduleEngine::prebuild_chained` and `submit_prebuilt`).
///
/// The code prompt is prefilled alone and drafted before each of [`CHAINED_AHEAD`] plain one-row steps (the reference
/// drafts and tokens). Then it is prefilled again, drafted once (so the seat has asked and keeps feeding the drafter),
/// and stepped [`CHAINED_AHEAD`] greedy tokens in chained rounds of one step, each enqueued with the token the round
/// before picked, its side rows staged first: the card plans each round's successor while it runs, and the successor is
/// the kept plan. After them a draft must be the reference's draft at that position: non-empty, its proposals the same.
/// The chained picks must be the plain steps' tokens, and at least one round must have been the kept plan carrying a
/// drafter append (`PREBUILT_DRAFTER_APPENDS`), so the test cannot pass on rounds that were all planned at submission.
///
/// **Mutation caught:** a kept plan's drafter append left in the drafter and dropped by the next pass planned (the
/// seat's context falls behind its first chained step and every draft after it is empty: served one-card Qwen4 drafted
/// nothing past its first plain round from `08c482cca` on).
#[test]
#[ignore = "opens /dev/kfd, needs the 21 GB Qwen4-35B-A3B Q4_K_M file and the RadixArk DFlash 2 drafter; card 0 under its lock"]
fn qwen4_shared_drafter_keeps_up_with_chained_steps_planned_ahead() {
    use tenta_device::plugin::repr::{CHAINED_TOKEN_GIVEN, ChainedStepRepr, GreedyPickRepr};
    let _lock = executor::plugin_lock();
    executor::reset();
    let dir = std::path::PathBuf::from(tenta_test_models::path(
        "drafter-cache/radixark-qwen4-35b-a3b-dflash2",
    ));
    if !dir.join("model.safetensors").exists() {
        eprintln!("SKIPPED: {} is absent", dir.display());
        return;
    }
    let Some(mut loaded) = load_drafted(4_096, &DRAFT_QUESTIONS, false) else {
        return;
    };
    let target = loaded.host.seat(&loaded.text, 0);
    let (drafter, _) =
        executor::load_shared_dflash_for_a_test(&target, &dir, SEATS, 4_096).expect("the drafter");
    executor::backend()
        .attach_drafter(&target, &drafter)
        .expect("the drafter attached");
    let slot = DRAFT_SEATS[0];
    let prompt = loaded.prompts[slot].clone();
    // the reference: a draft before every plain step
    let row = loaded.prompts_packed(&[slot]).remove(0);
    let mut tokens = vec![argmax(&row)];
    let mut drafts = Vec::new();
    for step in 0..=CHAINED_AHEAD {
        drafts.push(loaded.draft(slot, tokens[step]));
        if step < CHAINED_AHEAD {
            let rows = loaded.steps(&[(slot, tokens[step], (prompt.len() + step) as u64)]);
            tokens.push(argmax(&rows[0]));
        }
    }
    assert!(
        !drafts[CHAINED_AHEAD].is_empty(),
        "the plain road's draft after its steps is empty"
    );
    // the chained road: one draft, then chained rounds of one step, each the plan kept while the round before ran
    let row = loaded.prompts_packed(&[slot]).remove(0);
    let mut chained = vec![argmax(&row)];
    assert_eq!(
        loaded.draft(slot, chained[0]),
        drafts[0],
        "the first draft is not the plain road's"
    );
    let kept_before = crate::kernels::schedule::PREBUILT_DRAFTER_APPENDS
        .load(std::sync::atomic::Ordering::Relaxed);
    for step in 0..CHAINED_AHEAD {
        let position = (prompt.len() + step) as u64;
        let histories = loaded.stage(&[SideRowKey {
            slot: slot as u32,
            token: chained[step],
            position,
        }]);
        let seat = loaded.host.seat(&loaded.text, 0);
        let ticket = 7_000 + step as u64;
        loaded
            .host
            .adapter
            .enqueue_step_greedy(
                loaded.text.executable,
                &seat,
                &[ChainedStepRepr {
                    struct_size: std::mem::size_of::<ChainedStepRepr>(),
                    slot: slot as u32,
                    token: chained[step],
                    position,
                    token_source: CHAINED_TOKEN_GIVEN,
                    reserved: 0,
                }],
                ticket,
            )
            .unwrap_or_else(|refusal| panic!("round {step} enqueued: {refusal:?}"));
        let mut picks = [GreedyPickRepr::default()];
        let written = loaded
            .host
            .adapter
            .collect_step_greedy(loaded.text.executable, ticket, &mut picks)
            .unwrap_or_else(|refusal| panic!("round {step} collected: {refusal:?}"));
        assert_eq!(written, 1);
        loaded.side.commit(histories);
        chained.push(picks[0].token);
    }
    assert_eq!(
        chained, tokens,
        "the chained picks are not the plain steps' tokens"
    );
    let kept = crate::kernels::schedule::PREBUILT_DRAFTER_APPENDS
        .load(std::sync::atomic::Ordering::Relaxed)
        - kept_before;
    assert!(
        kept > 0,
        "no chained round was the kept plan with a drafter append in it: the test never took the road it holds"
    );
    let after = loaded.draft(slot, chained[CHAINED_AHEAD]);
    eprintln!(
        "chained ahead: {CHAINED_AHEAD} rounds, {kept} of them the kept plan with its append, draft after them {} \
         proposals, the plain road's {}",
        after.len(),
        drafts[CHAINED_AHEAD].len()
    );
    assert_eq!(
        after, drafts[CHAINED_AHEAD],
        "the draft after chained steps planned ahead is not the plain road's"
    );
    drop(loaded);
    executor::reset();
}

/// **Seats' tails past one shared prefix past the head-rows cut, packed in one call, answer their own calls** (the
/// shared-64K cell's refusal of 2026-12-15: a packed call of seven tails at 65,024 answered an entry a row of no
/// number). Seats 1 to 3 each run the 4,096-token prefix (sixteen chunks, so every tail row is past
/// `QSA_HEAD_ROWS_FROM`) and their own tail of 212, 214 and 216 tokens cold, one chunk a
/// call; then seat 0 runs the prefix, publishes it with its snapshot and writes its own tail past it, as serving's
/// prefix leader does, and seats 1 to 3 attach the prefix and run their tails as one call named out of slot order.
/// Every tail's row is finite and its cold run's, bit for bit.
///
/// The fault it holds: a run of 212 real rows is 224 wide, and the indexer selects for its real rows alone, so its
/// padding rows read mask rows no pass wrote (a later entry's sit past any row an earlier 256-row chunk wrote). The
/// head-rows reader's pair of padding tokens walked no tile and answered NaN, the next layer appended those NaN values
/// past the run's real positions, and its real rows' last key tile weighed them zero. A padding row now reads its run's
/// last real row's mask (`kernels::qwen4_attention_device_tests`).
#[test]
#[ignore = "opens /dev/kfd and needs the 21 GB Qwen4-35B-A3B Q4_K_M file; card 0 under its lock"]
fn qwen4_tails_packed_past_a_shared_prefix_answer_their_own_calls() {
    let faults = tails_packed(16, &[1, 3, 2]);
    assert!(
        faults.is_empty(),
        "packed tails past a shared prefix: {faults:?}"
    );
}

/// The body of [`qwen4_tails_packed_past_a_shared_prefix_answer_their_own_calls`]: a prefix of `chunks` whole chunks,
/// the followers attaching it, their tails one call in `order`; answers each faulty entry's (entry, slot, values not
/// finite, values differing).
fn tails_packed(chunks: usize, order: &[usize]) -> Vec<(usize, usize, usize, usize)> {
    // seat 0 the leader's tail, seats 1 to 3 the followers' (212, 214 and 216: runs padded past their real rows)
    let lengths = [215_usize, 212, 216, 214];
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(None, 8_192) else {
        return Vec::new();
    };
    let chunk = crate::kernels::working::CHUNK_TOKENS;
    let prefix: Vec<u32> = (0..)
        .flat_map(|at| loaded.prompts[at % SEATS].clone())
        .take(chunks * chunk)
        .collect();
    let tails: Vec<Vec<u32>> = lengths
        .iter()
        .enumerate()
        .map(|(slot, length)| {
            (0..)
                .flat_map(|at| loaded.prompts[(slot + 3 + at) % SEATS].clone())
                .take(*length)
                .collect()
        })
        .collect();
    let start = prefix.len() as u64;
    let end_of = |slot: usize| start + tails[slot].len() as u64;
    let seat_prefix = |loaded: &mut Loaded, slot: usize, end: u64| {
        loaded.side.release(slot as u32);
        loaded.host.fresh_seat(&loaded.text, slot as u32, 8_192);
        for (at, piece) in prefix.chunks(chunk).enumerate() {
            loaded.chunk_call(&[(slot, (at * chunk) as u64, piece.to_vec(), end)]);
        }
    };
    let followers = [1_usize, 2, 3];
    let mut cold = vec![Vec::new(); tails.len()];
    for slot in followers {
        seat_prefix(&mut loaded, slot, end_of(slot));
        cold[slot] = loaded
            .chunk_call(&[(slot, start, tails[slot].clone(), end_of(slot))])
            .into_iter()
            .next()
            .expect("a row");
    }
    // the leader: its prefix published with its snapshot, then its own tail written past it
    let workspace = loaded.host.seat(&loaded.text, 0);
    loaded
        .host
        .adapter
        .set_snapshot_budget(&workspace, 4 << 30)
        .expect("the snapshot budget");
    seat_prefix(&mut loaded, 0, end_of(0));
    let published = loaded
        .host
        .adapter
        .publish_prefix(&super::host_tier_card_tests::share(
            &loaded.host,
            &loaded.text,
            0,
            1,
            start,
        ))
        .expect("publish_prefix");
    assert_eq!(published, 1, "the prefix publishes");
    assert!(loaded.side.publish(0, start, 1), "the side rows publish");
    let leader = loaded
        .chunk_call(&[(0, start, tails[0].clone(), end_of(0))])
        .into_iter()
        .next()
        .expect("the leader's row");
    assert!(
        leader.iter().all(|value| value.is_finite()),
        "the leader's row"
    );
    // the followers attach the prefix, as serving's prefix cache attaches it, and run their tails as one call
    for slot in followers {
        loaded.side.release(slot as u32);
        loaded.host.fresh_seat(&loaded.text, slot as u32, 8_192);
        let attached = loaded
            .host
            .adapter
            .attach_prefix(&super::host_tier_card_tests::share(
                &loaded.host,
                &loaded.text,
                slot as u32,
                1,
                start,
            ))
            .expect("attach_prefix");
        assert_eq!(attached, start, "seat {slot} attaches the prefix");
        assert!(
            loaded.side.attach(slot as u32, 1, start),
            "the side rows attach"
        );
    }
    let call: Vec<(usize, u64, Vec<u32>, u64)> = order
        .iter()
        .map(|slot| (*slot, start, tails[*slot].clone(), end_of(*slot)))
        .collect();
    let packed = loaded.chunk_call(&call);
    let mut faults = Vec::new();
    for (entry, slot) in order.iter().enumerate() {
        let not_finite = packed[entry]
            .iter()
            .filter(|value| !value.is_finite())
            .count();
        let differ = differing(&packed[entry], &cold[*slot]);
        println!("qwen4 tail entry={entry} slot={slot} not_finite={not_finite} differing={differ}");
        if not_finite + differ > 0 {
            faults.push((entry, *slot, not_finite, differ));
        }
    }
    drop(loaded);
    executor::reset();
    faults
}
