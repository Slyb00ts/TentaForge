// =============================================================================
// File: gemma4_verify_card_tests.rs
// Description: Group 22 on Gemma's program, through the words: a verify run's rows and device picks are the plain
//              steps', a commit of any part of the run leaves the seat the plain steps leave (every step after it
//              their row, bit for bit), on Gemma 4 E2B and on Muse Glimmer 30B (exact and INT8); and Muse Glimmer's
//              own DFlash2 drafter (Meta's `Q4_K` GGUF) drafts its greedy continuation. A prompt call that carries a cut
//              budget stops at a layer's end as it is served, behind the wide wave of a prompt written alone.
// Example: cargo test --release -p tenta-backend-amd --lib plugin::gemma4_verify_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **In-process hosting**, the adapter admitting every word. Speculation at `T = 0` is byte for byte speculation off
//! only where a verify row is its plain step's row and a commit leaves what the plain steps leave; these tests hold
//! both on Gemma's program, the run's first `kept` tokens the plain continuation's and the rest a draft rejected after
//! them.

use super::executor;
use super::vision_card_tests::{Host, Resident};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{
    BatchedStepRepr, CommitVerifiedRepr, GreedyPickRepr, PrecisionRoleRepr, PrefillChunkInput,
    VerifyRunInput, WorkspacePolicyRepr, precision_role,
};

/// Tokens a verify run holds.
const VERIFY_RUN: usize = 8;

/// Plain steps after a commit, each held to the reference's row.
const AFTER_COMMIT: usize = 4;

/// The prose the prompts are cut from: a short one, and one long enough to pass E2B's sliding window of 512.
const PROSE: &str = "The lighthouse on Kerr Point had not been lit for eleven years when my aunt left it to me. I \
     remember the letter better than the funeral: a single page in her slanting hand, telling me that the keys were \
     under the third stone of the garden wall, that the lamp still turned if you oiled it, and that I was to be careful \
     of the ninth step of the stair, which had never been right since the storm of the year I was born. I took the \
     night ferry from the mainland with one suitcase and a box of her books, and the captain, who had known her, would \
     not take my money. ";

/// The start of a code answer, a prompt the drafter follows.
const CODE: &str = "Here is a Rust function that parses a list of key=value pairs separated by semicolons into a map:\n\n\
     ```rust\nuse std::collections::HashMap;\n\nfn parse(input: &str) -> HashMap<String, String> {\n    \
     let mut map = HashMap::new();\n    for part in input.split(';') {\n        let part = part.trim();\n        \
     if part.is_empty() {\n            continue;\n        }\n";

/// The start of a list, a prompt the drafter follows.
const LIST: &str = "The planets of the solar system in order from the Sun, each with its number of known moons:\n\n1. Mercury";

/// **How a test loads its model**: under no plan (the exact road, a pool cut at its size), or as `tenta serve` loads
/// its models: under the one byte budget a drafter's rings are records of, Muse Glimmer with its per-token `INT8`
/// activations on both passes, Gemma 4 with its `FP8` prompt.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Road {
    Exact,
    Served,
}

/// The one byte budget `P` a served load takes.
const SERVED_POOL: u64 = 2 << 30;

/// A model of Gemma's program loaded through the words on one card for `seats` seats of `context` positions on `road`,
/// with its vocabulary and the token ids of `PROSE` repeated.
struct Loaded {
    host: Host,
    text: Resident,
    vocabulary: usize,
    prose: Vec<u32>,
    /// [`CODE`]'s and [`LIST`]'s token ids.
    others: Vec<Vec<u32>>,
}

fn load(file: &std::path::Path, seats: u32, context: u64, road: Road) -> Option<Loaded> {
    load_on(file, (seats, context), road, false)
}

/// [`load`] on one card, or as a tensor pair of cards 0 and 1 (`pair`).
fn load_on(
    file: &std::path::Path,
    (seats, context): (u32, u64),
    road: Road,
    pair: bool,
) -> Option<Loaded> {
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::ports::{PromptEncoder, PromptText};
    use tenta_serving::producer::ManifestProducer;
    if !file.exists() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: {} is absent\n",
            file.display()
        );
        return None;
    }
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, file),
        "{:?}",
        original.refusal()
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let schema = ManifestProducer::decoder_binding_schema().expect("the schema");
    let muse = model.recognised().family == tenta_serving::ModelFamily::MuseGlimmerText;
    let (snapshot, produced) = if muse {
        (
            tenta_serving::muse_glimmer_artifact::muse_glimmer_load_snapshot(&model)
                .expect("the load snapshot"),
            ManifestProducer::produce_muse_glimmer(&model, &schema).expect("a manifest"),
        )
    } else {
        (
            tenta_serving::gemma4_artifact::gemma4_load_snapshot(&model)
                .expect("the load snapshot"),
            ManifestProducer::produce(&model, &schema).expect("a manifest"),
        )
    };
    let vocabulary = snapshot.shape.vocabulary as usize;
    let mut host = if pair {
        Host::open_pair()
    } else {
        Host::open()
    };
    if road == Road::Served {
        use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PLAN_INT8};
        let required = |role: u32, encoding: u32, parameters: [u64; 4]| {
            PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, encoding, parameters)
        };
        // (the roles in increasing order, as the plan's word takes them)
        let activations: &[(u32, u32)] = if muse {
            &[
                (precision_role::PROMPT_ACTIVATION, PLAN_INT8),
                (precision_role::DECODE_ACTIVATION, PLAN_INT8),
            ]
        } else {
            &[(precision_role::PROMPT_ACTIVATION, PLAN_FP8_E4M3)]
        };
        let mut plan = activations
            .iter()
            .map(|&(role, encoding)| required(role, encoding, [0; 4]))
            .collect::<Vec<_>>();
        plan.push(required(
            precision_role::POOL_ACCOUNTING,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0],
        ));
        host.plan = Some(plan);
        host.pool = Some((WorkspacePolicyRepr::POOL_ONE_BUDGET, SERVED_POOL));
    }
    let text = host
        .try_load_spanning(
            produced.manifest(),
            &snapshot,
            context,
            vocabulary as u64 * 4,
            seats,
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
        )
        .unwrap_or_else(|(refusal, detail)| panic!("sealed: {refusal:?}: {detail}"));
    let encoder = model.encoder_without_framing().expect("an encoder");
    let encode = |text: &str| encoder.encode(&PromptText::markup(text)).expect("encoded");
    let prose = encode(&PROSE.repeat(8));
    let others = [CODE, LIST].map(encode).to_vec();
    Some(Loaded {
        host,
        text,
        vocabulary,
        prose,
        others,
    })
}

impl Loaded {
    /// Seat `slot` cut to nothing and `prompt` prefilled in calls of one chunk each, answering its last row.
    fn prompt(&mut self, slot: usize, prompt: &[u32], positions: u64) -> Vec<f32> {
        self.host.fresh_seat(&self.text, slot as u32, positions);
        let seat = self.host.seat(&self.text, slot as u32);
        let pass = crate::kernels::working::CHUNK_TOKENS;
        let mut row = vec![0.0_f32; self.vocabulary];
        let mut at = 0;
        while at < prompt.len() {
            let end = (at + pass).min(prompt.len());
            let decides = end == prompt.len();
            let chunk = [PrefillChunkInput {
                slot: slot as u32,
                decides,
                decode_row: false,
                first_position: at as u64,
                tokens: &prompt[at..end],
                prompt_end: prompt.len() as u64,
            }];
            let mut rows = [row.as_mut_slice()];
            self.host
                .adapter
                .prefill_rows(
                    self.text.executable,
                    &seat,
                    &chunk,
                    if decides { &mut rows } else { &mut [] },
                )
                .expect("the prompt");
            at = end;
        }
        row
    }

    /// One plain step of seat `slot`: `token` at `position`, its row.
    fn step(&mut self, slot: usize, token: u32, position: u64) -> Vec<f32> {
        let seat = self.host.seat(&self.text, slot as u32);
        let mut rows = vec![vec![0.0_f32; self.vocabulary]];
        let mut presence = vec![0_u8];
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            self.host
                .adapter
                .step_rows(
                    self.text.executable,
                    &seat,
                    &[BatchedStepRepr {
                        struct_size: std::mem::size_of::<BatchedStepRepr>(),
                        slot: slot as u32,
                        token,
                        position,
                    }],
                    &mut views,
                    &mut presence,
                )
                .expect("a step");
        }
        assert_eq!(presence, [1], "the row written");
        rows.remove(0)
    }

    /// One verify run of seat `slot` from `first`, every row.
    fn verify(&mut self, slot: usize, first: u64, tokens: &[u32]) -> Vec<Vec<f32>> {
        let seat = self.host.seat(&self.text, slot as u32);
        let mut rows = vec![vec![0.0_f32; self.vocabulary]; tokens.len()];
        {
            let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
            self.host
                .adapter
                .verify_rows(
                    self.text.executable,
                    &seat,
                    &[VerifyRunInput {
                        slot: slot as u32,
                        first_position: first,
                        tokens,
                    }],
                    &mut views,
                )
                .expect("the verify");
        }
        rows
    }

    /// One verify run of seat `slot` from `first` answered by the device's picks (`verify_greedy`, the run flagged).
    fn verify_picks(&mut self, slot: usize, first: u64, tokens: &[u32]) -> Vec<GreedyPickRepr> {
        let seat = self.host.seat(&self.text, slot as u32);
        // (armed with a record no backend answers, so one left unwritten is seen)
        let mut picks = vec![
            GreedyPickRepr {
                token: 7,
                candidates: 7,
                value: 7,
                reserved: 7,
            };
            tokens.len()
        ];
        let answered = self
            .host
            .adapter
            .verify_greedy(
                self.text.executable,
                &seat,
                &[VerifyRunInput {
                    slot: slot as u32,
                    first_position: first,
                    tokens,
                }],
                &[1],
                &mut [],
                &mut picks,
            )
            .expect("the verify's picks");
        assert_eq!(answered, tokens.len() as u64, "every row picked");
        picks
    }

    /// One draft of seat `slot` after `anchor` (the token at the position it holds, not yet fed): the proposals.
    fn draft(&mut self, slot: usize, anchor: u32) -> Vec<u32> {
        let seat = self.host.seat(&self.text, slot as u32);
        let mut proposals = vec![0_u32; DRAFT_WANT];
        let written = self
            .host
            .adapter
            .draft(self.text.executable, &seat, anchor, &mut proposals)
            .unwrap_or_else(|refusal| {
                panic!("a draft: {refusal:?}: {}", self.host.refusal_detail())
            });
        proposals.truncate(written as usize);
        proposals
    }

    /// The pending verify of seat `slot` ended, its first `kept` tokens kept.
    fn commit(&mut self, slot: usize, kept: usize) {
        let seat = self.host.seat(&self.text, 0);
        self.host
            .adapter
            .commit_verified(
                &seat,
                &[CommitVerifiedRepr {
                    struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
                    slot: slot as u32,
                    reserved: 0,
                    kept: kept as u64,
                }],
            )
            .expect("committed");
    }
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(best, value), (index, &got)| {
            if got > value {
                (index, got)
            } else {
                (best, value)
            }
        })
        .0 as u32
}

fn differing(got: &[f32], want: &[f32]) -> usize {
    got.iter()
        .zip(want)
        .filter(|(got, want)| got.to_bits() != want.to_bits())
        .count()
}

/// **A verify run's rows are the plain steps' rows, its device picks (`verify_greedy`) their rows' picks, and a commit of any part of it leaves the seat the plain steps
/// leave**: for each prompt (a short one, and one past E2B's sliding window), seat 0 steps [`VERIFY_RUN`] +
/// [`AFTER_COMMIT`] greedy tokens plainly as the reference; then for every `kept` of 0 to [`VERIFY_RUN`], the prompt
/// again, a verify run (answered as rows, then as picks) whose first `kept` tokens are the reference's and the rest other
/// tokens, a commit of `kept`, and
/// [`AFTER_COMMIT`] + the rest of the run's reference tokens stepped plainly: every verify row of a kept token and every
/// step after the commit must be the reference's row, bit for bit.
fn verify_answers_the_plain_steps(file: &std::path::Path, road: Road) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(file, 1, 4_096, road) else {
        return;
    };
    let vocabulary = loaded.vocabulary as u32;
    let prompts: Vec<Vec<u32>> = [41_usize, 600]
        .iter()
        .map(|length| loaded.prose[..*length].to_vec())
        .collect();
    let (mut verify_rows, mut verify_differing, mut after_rows, mut after_differing) = (0, 0, 0, 0);
    for prompt in &prompts {
        let positions = (prompt.len() + VERIFY_RUN + AFTER_COMMIT + 16) as u64;
        let row = loaded.prompt(0, prompt, positions);
        let mut token = argmax(&row);
        let (mut tokens, mut reference) = (Vec::new(), Vec::new());
        for step in 0..VERIFY_RUN + AFTER_COMMIT {
            tokens.push(token);
            let row = loaded.step(0, token, (prompt.len() + step) as u64);
            token = argmax(&row);
            reference.push(row);
        }
        println!(
            "gemma4_verify prompt={} reference tokens={tokens:?}",
            prompt.len()
        );
        for (kept, picked) in (0..=VERIFY_RUN).flat_map(|kept| [(kept, false), (kept, true)]) {
            loaded.prompt(0, prompt, positions);
            let run: Vec<u32> = (0..VERIFY_RUN)
                .map(|at| {
                    if at < kept {
                        tokens[at]
                    } else {
                        (tokens[at] + 7_919 + at as u32) % vocabulary
                    }
                })
                .collect();
            if picked {
                let picks = loaded.verify_picks(0, prompt.len() as u64, &run);
                for at in 0..kept {
                    verify_rows += 1;
                    let want = GreedyPickRepr::of_row(&reference[at]);
                    if picks[at] != want {
                        println!(
                            "gemma4_verify prompt={} kept={kept} pick={at} {:?} want {want:?}",
                            prompt.len(),
                            picks[at]
                        );
                    }
                    verify_differing += usize::from(picks[at] != want);
                }
            }
            let rows = if picked {
                Vec::new()
            } else {
                loaded.verify(0, prompt.len() as u64, &run)
            };
            for at in (0..kept).filter(|_| !picked) {
                verify_rows += 1;
                let difference = differing(&rows[at], &reference[at]);
                if difference > 0 {
                    println!(
                        "gemma4_verify prompt={} kept={kept} row={at} differing={difference} greedy={} want={}",
                        prompt.len(),
                        argmax(&rows[at]),
                        argmax(&reference[at])
                    );
                }
                verify_differing += usize::from(difference > 0);
            }
            loaded.commit(0, kept);
            for at in kept..VERIFY_RUN + AFTER_COMMIT {
                after_rows += 1;
                let row = loaded.step(0, tokens[at], (prompt.len() + at) as u64);
                let difference = differing(&row, &reference[at]);
                if difference > 0 {
                    println!(
                        "gemma4_verify prompt={} kept={kept} after={at} differing={difference} greedy={} want={}",
                        prompt.len(),
                        argmax(&row),
                        argmax(&reference[at])
                    );
                }
                after_differing += usize::from(difference > 0);
            }
        }
    }
    println!(
        "gemma4_verify file={} verify_rows={verify_rows} differing={verify_differing} after_commit_rows={after_rows} \
         differing={after_differing}",
        file.display()
    );
    assert_eq!(
        verify_differing, 0,
        "a verify row differs from its plain step"
    );
    assert_eq!(
        after_differing, 0,
        "a step after a commit differs from the plain steps' step"
    );
    drop(loaded);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-E2B_q4_0-it.gguf; card 0 under its lock"]
fn a_gemma4_verify_answers_the_plain_steps_and_a_commit_leaves_their_seat() {
    verify_answers_the_plain_steps(
        std::path::Path::new(&tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")),
        Road::Exact,
    );
}

#[test]
#[ignore = "opens /dev/kfd and needs Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; card 0 under its lock"]
fn a_muse_glimmer_verify_answers_the_plain_steps_and_a_commit_leaves_their_seat() {
    for road in [Road::Exact, Road::Served] {
        verify_answers_the_plain_steps(std::path::Path::new(&muse_glimmer()), road);
    }
}

/// **A prompt call takes its cut budget as a server offers it** (ABI 80): behind a prompt written alone, whose wide wave
/// leaves its buffers mapped, every word of another prompt stops at layers' ends under a budget of a millisecond, a
/// decoder's step between every two parts, and both answer the bits of the same prompt written whole and of the same steps
/// taken alone.
///
/// **Mutation caught:** the mapped buffers asked for the cut (no call stops); the kept rows read from the wide wave's
/// buffers.
fn a_budget_is_taken_behind_a_wide_wave(file: &str) {
    use crate::kernels::gemma4::{GEMMA4_WAVE_ROWS, WIDE_WAVES_RUN};
    const DECODES: usize = 24;
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = load(std::path::Path::new(file), 2, 4_096, Road::Served) else {
        return;
    };
    let length = 2 * GEMMA4_WAVE_ROWS + 40;
    let positions = (length + DECODES + 64) as u64;
    let prompt = loaded.prose.iter().copied().cycle().take(length);
    let prompt = prompt.collect::<Vec<_>>();
    let words = || {
        let first = (0..length).step_by(GEMMA4_WAVE_ROWS);
        first.zip(prompt.chunks(GEMMA4_WAVE_ROWS))
    };
    let whole = bits(&loaded.prompt(1, &prompt, positions));
    let tokens = loaded.prose[..DECODES].to_vec();
    let steps = |loaded: &mut Loaded, slot: usize, at: usize| {
        bits(&loaded.step(slot, tokens[at], (length + at) as u64))
    };
    let alone = (0..DECODES).map(|at| steps(&mut loaded, 1, at));
    let alone = alone.collect::<Vec<_>>();

    loaded.host.fresh_seat(&loaded.text, 0, positions);
    let chunks = words()
        .map(|(first, tokens)| PrefillChunkInput {
            slot: 0,
            decides: first + tokens.len() == length,
            decode_row: false,
            first_position: first as u64,
            tokens,
            prompt_end: length as u64,
        })
        .collect::<Vec<_>>();
    let waves = || WIDE_WAVES_RUN.load(std::sync::atomic::Ordering::Relaxed);
    let (before, mut written) = (waves(), 0);
    let mut row = vec![0.0_f32; loaded.vocabulary];
    let seat = loaded.host.seat(&loaded.text, 0);
    loaded
        .host
        .adapter
        .prefill_chunk_run(
            loaded.text.executable,
            &seat,
            &chunks,
            &mut [row.as_mut_slice()],
            &mut written,
        )
        .expect("the prompt written alone");
    assert_eq!(written, chunks.len() as u64);
    assert!(waves() > before, "{file}: no wide wave ran");
    assert_eq!(bits(&row), whole, "{file}: the prompt written alone");

    loaded.host.fresh_seat(&loaded.text, 1, positions);
    let (mut stops, mut taken, mut last) = (Vec::new(), 0, Vec::new());
    for (first, tokens) in words() {
        let mut stopped = 0;
        last = loop {
            let answered = loaded.host.prefill_cut(
                &loaded.text,
                1,
                first as u64,
                tokens,
                1,
                loaded.vocabulary,
            );
            if let Some(row) = answered {
                break bits(&row);
            }
            stopped += 1;
            if taken < DECODES {
                let row = steps(&mut loaded, 0, taken);
                assert_eq!(row, alone[taken], "{file}: decode step {taken}");
                taken += 1;
            }
        };
        stops.push(stopped);
    }
    println!("gemma4_cut_behind_a_wide_wave file={file} stops={stops:?} decode_steps={taken}");
    assert!(stops.iter().all(|&stops| stops >= 8), "{file}: {stops:?}");
    assert_eq!(last, whole, "{file}: the prompt written in parts");
    drop(loaded);
    executor::reset();
}

#[test]
#[ignore = "opens /dev/kfd and needs gemma-4-31B_q4_0-it.gguf; card 0 under its lock"]
fn a_gemma4_prompt_call_takes_its_budget_behind_a_wide_wave() {
    a_budget_is_taken_behind_a_wide_wave(tenta_test_models::path("bench/gemma-4-31B_q4_0-it.gguf"));
}

#[test]
#[ignore = "opens /dev/kfd and needs Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf; card 0 under its lock"]
fn a_muse_glimmer_prompt_call_takes_its_budget_behind_a_wide_wave() {
    a_budget_is_taken_behind_a_wide_wave(&muse_glimmer());
}

/// Meta's Muse Glimmer 30B file of the test models.
fn muse_glimmer() -> String {
    tenta_test_models::path("muse-glimmer/meta-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf").into()
}

/// The fewest tokens of the greedy continuation a draft of Muse Glimmer's drafter proposes on average (the Apple GPU's
/// floor: 2.44 there, 1.27 where its query and key rows were rotated by adjacent pairs, 1.60 where its head read the
/// target's scaled logits `m · W h`).
const GLIMMER_DRAFTED_FLOOR: f64 = 2.0;

/// Greedy steps a prompt is followed, and every how many a draft is asked.
const DRAFTED_STEPS: usize = 64;
const DRAFT_EVERY: usize = 4;

/// Proposals a draft asks: the drafter's block of sixteen less its anchor.
const DRAFT_WANT: usize = 15;

/// **Muse Glimmer's own DFlash2 drafter drafts its greedy continuation** (Meta's `Q4_K` GGUF drafter kept in its
/// blocks, the catalogue's `SERVING_MUSE_GLIMMER_DFLASH`, its head the target's `W · h` before the logit scale, never
/// capped): sealed beside the served road (`INT8` activations under the one budget) and attached through group 22's word,
/// it follows three prompts (prose, code, and a list; raw text, no turn) and the greedy steps after each; a draft before every
/// [`DRAFT_EVERY`]th step proposes on average at least [`GLIMMER_DRAFTED_FLOOR`] tokens of the continuation, and every
/// draft proposes at least one token.
///
/// **Mutation caught:** a draft that proposes nothing; on the Apple GPU the head reading the target's scaled logits
/// `m · W h` and the query and key rows rotated by adjacent pairs fell under the floor (1.60 and 1.27 a draft).
#[test]
#[ignore = "opens /dev/kfd and needs Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf and Meta's drafter beside it (muse-glimmer/meta-gguf); card 0 under its lock"]
fn muse_glimmers_drafter_proposes_the_greedy_continuation() {
    muse_drafter_follows(false);
}

/// **The same on a tensor pair, the drafter split by key heads** (each rank its sixteen query heads over four key heads,
/// its rows of every `Q4_K` plane, the two partials of a layer summed over the pair, every rank's head the whole one):
/// the floor and every draft's one token hold as on one card.
///
/// **Mutation caught:** a rank's image cut as `Q8_0` or by the layered shape's layout (a memory fault at the cut), a
/// rank attending under the whole drafter's program, a layer's partials not summed.
#[test]
#[ignore = "opens /dev/kfd on cards 0 and 1 and needs Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf and Meta's drafter beside it (muse-glimmer/meta-gguf); both cards under their locks"]
fn muse_glimmers_drafter_split_over_a_pair_proposes_the_greedy_continuation() {
    muse_drafter_follows(true);
}

/// Muse Glimmer on the served road with one seat, its own drafter attached; nothing where the file or the cards are not.
fn muse_with_its_drafter(pair: bool) -> Option<Loaded> {
    let directory = std::path::PathBuf::from(tenta_test_models::path("muse-glimmer/meta-gguf"));
    let loaded = load_on(
        std::path::Path::new(&muse_glimmer()),
        (1, 4_096),
        Road::Served,
        pair,
    )?;
    let target = loaded.host.seat(&loaded.text, 0);
    let (drafter, shape) = executor::load_pinned_dflash_for_a_test(
        &target,
        (
            tenta_serving::dflash::SERVING_MUSE_GLIMMER_DFLASH,
            &directory,
        ),
        1,
        4_096,
    )
    .expect("the drafter");
    println!(
        "muse_drafter layers={} heads={}/{} block={} taps={:?}",
        shape.layers, shape.heads, shape.kv_heads, shape.block_size, shape.target_layers
    );
    executor::backend()
        .attach_drafter(&target, &drafter)
        .expect("the drafter attached");
    Some(loaded)
}

fn muse_drafter_follows(pair: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = muse_with_its_drafter(pair) else {
        return;
    };
    // (the prose once, never its repetition: a repeated text is copied, not drafted)
    let prompts: Vec<Vec<u32>> = std::iter::once(loaded.prose[..100].to_vec())
        .chain(loaded.others.iter().cloned())
        .collect();
    let (mut drafts, mut proposed) = (0_usize, 0_usize);
    for (index, prompt) in prompts.iter().enumerate() {
        let positions = (prompt.len() + DRAFTED_STEPS + 64) as u64;
        let mut row = loaded.prompt(0, prompt, positions);
        let mut continuation = Vec::with_capacity(DRAFTED_STEPS + 1);
        let mut asked = Vec::new();
        for step in 0..DRAFTED_STEPS {
            let token = argmax(&row);
            continuation.push(token);
            if step % DRAFT_EVERY == 0 {
                let proposals = loaded.draft(0, token);
                assert!(
                    !proposals.is_empty(),
                    "prompt {index} step {step}: no proposal"
                );
                asked.push((step, proposals));
            }
            row = loaded.step(0, token, (prompt.len() + step) as u64);
        }
        continuation.push(argmax(&row));
        let mut prompt_proposed = 0;
        for (step, proposals) in &asked {
            prompt_proposed += proposals
                .iter()
                .zip(&continuation[step + 1..])
                .take_while(|(proposal, token)| proposal == token)
                .count();
        }
        println!(
            "muse_drafter prompt={index} tokens={} proposed={prompt_proposed} drafts={}",
            prompt.len(),
            asked.len()
        );
        drafts += asked.len();
        proposed += prompt_proposed;
    }
    let mean = proposed as f64 / drafts as f64;
    println!(
        "muse_drafter pair={pair} mean={mean:.3} tokens of the continuation a draft over {drafts} drafts"
    );
    assert!(
        mean >= GLIMMER_DRAFTED_FLOOR,
        "{mean:.3} tokens a draft, under {GLIMMER_DRAFTED_FLOOR}"
    );
    drop(loaded);
    executor::reset();
}

/// **A seat cut back over a step the host throws away drafts what it drafted before that step.** A request's end leaves the
/// seats beside it one chained step too far, and the host cuts them back to where their requests stand.
///
/// **Mutation caught:** the key and value cut alone, the drafter's context left a position longer than its seat: the draft
/// is empty.
#[test]
#[ignore = "opens /dev/kfd and needs Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf and Meta's drafter beside it (muse-glimmer/meta-gguf); card 0 under its lock"]
fn a_seat_cut_back_over_a_step_drafts_as_before_it() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let Some(mut loaded) = muse_with_its_drafter(false) else {
        return;
    };
    let prompt = loaded.prose[..100].to_vec();
    let row = loaded.prompt(0, &prompt, (prompt.len() + 64) as u64);
    let (token, stands) = (argmax(&row), prompt.len() as u64);
    let before = loaded.draft(0, token);
    assert!(!before.is_empty(), "no proposal behind the prompt");
    let kept = loaded.step(0, token, stands);
    let seat = loaded.host.seat(&loaded.text, 0);
    loaded
        .host
        .adapter
        .truncate_seat(&seat, stands)
        .expect("the step cut off");
    assert_eq!(loaded.draft(0, token), before, "the draft behind the cut");
    assert_eq!(
        bits(&loaded.step(0, token, stands)),
        bits(&kept),
        "the step run again"
    );
    drop(loaded);
    executor::reset();
}
