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
use tenta_device::plugin::hosting::TrustedModelTransport;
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
    let side = tenta_serving::side_rows::side_rows_of(&model)
        .expect("the side rows' reader")
        .expect("a qwen4exp step reads side rows");
    let mut host = Host::open();
    host.plan = plan;
    let text = host.load_spanning(
        produced.manifest(),
        &snapshot,
        context,
        vocabulary as u64 * 4,
        SEATS as u32,
        crate::kernels::working::CHUNK_TOKENS as u64,
        false,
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
    let prompts = QUESTIONS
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
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(None, 2_048) else {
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
        "qwen4 packed-pass prompt_differing={prompt_differing} decode_differing={decode_differing}"
    );
    assert_eq!(prompt_differing, 0, "a prompt row of a packed pass");
    assert_eq!(decode_differing, 0, "a decode row after a packed pass");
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
    let _lock = executor::plugin_lock();
    executor::reset();
    let split = PrecisionRoleRepr::request(
        precision_role::DELTA_RULE_PRODUCT,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [0; 4],
    );
    let Some(mut loaded) = load(Some(vec![split]), 2_048) else {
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
        "qwen4_prompt_cut segments={segments} abandoned_segments={again} prompt_cut={} prompt_abandoned={} \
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
#[allow(clippy::too_many_lines)]
fn qwen4_stream_verify_answers_the_plain_steps_and_commits_their_record() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(None, 4_096) else {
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
