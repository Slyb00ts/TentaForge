// =============================================================================
// File: prompt_class_tests.rs
// Description: Card tests of the prompt delta rule's class road (the FLA/WY design note of 2026-11-21, step 2b-1): a
//              prompt row takes `delta_group_f32` whatever its pass's width (a one-token tail included) and a decode row
//              the per-token rule, by the step's class, never its width. A one-token prompt tail equals the same token
//              inside a wider prompt pass and differs from a decode step of it; a 1,024-row pass equals four 256-row
//              passes, rows and stored state; a prompt start off a group origin is refused by name; a decode step and a
//              verify run from one state answer the same per-token rows; a mixed pass's prompt run equals the same run
//              in a plain prompt pass and its marked decode row a decode step; a mixed pass's greedy picks on the card are
//              the host's picks of its rows. On the first four layers of the 27B
//              MXFP4 file (three recurrent, one attention). Ignored: a GPU process on card 0.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --lib prompt_class -- --ignored --nocapture --test-threads 1
// =============================================================================

use super::*;

/// The layers the tests load: three recurrent layers and the first attention layer.
const LAYERS: usize = 4;
const SEATS: usize = 4;
const MAX_BLOCKS: usize = 80;
const MAX_ROWS: usize = 1_024;

fn model_path() -> std::path::PathBuf {
    std::env::var_os("TENTA_NVIDIA_TP_MODEL").map_or_else(
        || tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf").into(),
        std::path::PathBuf::from,
    )
}

fn open() -> Engine {
    let card = crate::driver::Driver::load()
        .expect("the driver")
        .open(0)
        .expect("a card");
    let limits = EngineLimits {
        seats: SEATS,
        pool_blocks: SEATS * MAX_BLOCKS,
        max_blocks: MAX_BLOCKS,
        max_rows: MAX_ROWS,
        verify_lanes: 1,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut file = crate::loader::GgufFile::open(model_path()).expect("the model file");
    let mut engine = Engine::from_gguf(&card, &mut file, limits, Some(LAYERS)).expect("the engine");
    assert!(engine.recurrent(), "the test's layers hold a recurrence");
    for slot in 0..SEATS {
        let row: Vec<u32> = (0..MAX_BLOCKS)
            .map(|b| (slot * MAX_BLOCKS + b) as u32)
            .collect();
        engine.set_table_row(slot, &row).expect("a table row");
    }
    engine
}

/// The prompt's token at `position` (one text for every seat).
fn token(position: u32) -> u32 {
    1_000 + (position * 7_919) % 30_000
}

fn rows(slot: u32, from: u32, to: u32) -> Vec<StepRow> {
    (from..to)
        .map(|position| StepRow {
            slot,
            token: token(position),
            position,
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A prompt pass of one seat's rows `from..to` (the prompt word's road), answering its last row's logits.
fn prompt(engine: &mut Engine, slot: u32, from: u32, to: u32) -> Vec<u32> {
    let pass = rows(slot, from, to);
    engine
        .step_prompt(&pass, pass.len(), false)
        .expect("a prompt pass");
    let logits = engine.logits(pass.len() - 1).expect("logits");
    assert!(logits.iter().all(|v| v.is_finite()), "a row of no number");
    bits(&logits)
}

/// A decode step of one row (the decode word's road).
fn decode(engine: &mut Engine, slot: u32, position: u32) -> Vec<u32> {
    engine
        .step(
            &[StepRow {
                slot,
                token: token(position),
                position,
            }],
            1,
        )
        .expect("a decode step");
    bits(&engine.logits(0).expect("logits"))
}

fn reset(engine: &Engine) {
    for slot in 0..SEATS {
        engine.reset_slot(slot).expect("reset");
    }
}

fn state(engine: &Engine, slot: u32) -> Vec<u8> {
    engine.snapshot_slot(slot as usize).expect("the state")
}

/// **A one-token prompt tail is a prompt row**: a 257-token prompt cut at 256 (its tail a prompt pass of one) answers
/// its last row and stored state bit for bit as one pass of 257 rows, and the row as the same token inside a 1,024-row
/// prompt run (read through a mixed pass's head row, since a plain prompt pass reads only its last row); a decode step
/// of the same token after the same 256 rows answers other bits (the per-token rule). **Mutation:** route a one-row
/// prompt pass to the per-token kernel (drop `prompt_class` from the plain pass's branch): the tail equals the decode
/// step and differs from the 257-row pass.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn a_one_token_prompt_tail_is_the_same_row_inside_a_wider_prompt_pass() {
    let mut engine = open();
    reset(&engine);
    prompt(&mut engine, 0, 0, 256);
    let tail = prompt(&mut engine, 0, 256, 257);
    let tail_state = state(&engine, 0);
    let whole = prompt(&mut engine, 1, 0, 257);
    let whole_state = state(&engine, 1);
    assert_eq!(
        tail, whole,
        "the tail of one row differs from the 257-row pass"
    );
    assert_eq!(tail_state, whole_state, "the tail's stored state differs");
    let tokens: Vec<u32> = (0..1_024).map(token).collect();
    engine
        .step_runs(
            &[MixedRun {
                slot: 2,
                first: 0,
                tokens: &tokens,
                decode: false,
            }],
            &[256],
        )
        .expect("a 1,024-row prompt run");
    let inside = bits(&engine.logits(0).expect("logits"));
    assert_eq!(
        tail, inside,
        "the tail differs from its row inside a 1,024-row pass"
    );
    prompt(&mut engine, 3, 0, 256);
    let decoded = decode(&mut engine, 3, 256);
    assert_ne!(
        tail, decoded,
        "the one-token prompt tail answered the decode step's bits: it took the per-token rule"
    );
    eprintln!(
        "prompt_class: a 257-token prompt cut at 256 = one pass of 257 = row 256 of a 1,024-row run, rows and state; \
         a decode step of the tail differs in {} of {} logits",
        tail.iter().zip(&decoded).filter(|(a, b)| a != b).count(),
        tail.len()
    );
}

/// **A 1,024-row prompt pass equals four 256-row passes**, the last row's logits and every recurrent layer's stored
/// state and window, bit for bit: the groups and the state's roundings at their ends are the same, whatever cut carries
/// them.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn a_1024_row_prompt_pass_equals_four_256_row_passes() {
    let mut engine = open();
    reset(&engine);
    let whole = prompt(&mut engine, 0, 0, 1_024);
    let whole_state = state(&engine, 0);
    let mut cut = Vec::new();
    for first in (0..1_024).step_by(256) {
        cut = prompt(&mut engine, 1, first, first + 256);
    }
    assert_eq!(whole, cut, "the last row of four 256-row passes differs");
    assert_eq!(whole_state, state(&engine, 1), "the stored state differs");
    eprintln!(
        "prompt_class: one 1,024-row pass = four 256-row passes, the last row and {} state bytes",
        whole_state.len()
    );
}

/// **A prompt start off a group origin is refused by name, before anything moves**: a plain prompt pass, a pass of a
/// prompt word of one row and a mixed pass's prompt run starting at a position that is not a multiple of 16, each
/// refused naming `group-origin`; the seat answers afterwards as if nothing had been asked (its next on-origin pass
/// equals a fresh seat's). A decode row at any position is no prompt start.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn a_prompt_pass_off_a_group_origin_is_refused_by_name() {
    let mut engine = open();
    reset(&engine);
    prompt(&mut engine, 0, 0, 256);
    let refused = |result: R<()>, what: &str| {
        let error = result.expect_err(what);
        assert!(error.0.starts_with("group-origin"), "{what}: {}", error.0);
    };
    let off = rows(0, 260, 300);
    refused(engine.step(&off, off.len()), "a plain pass at 260");
    refused(
        engine.step_prompt(&rows(0, 257, 258), 1, false),
        "a one-row prompt pass at 257",
    );
    let tail: Vec<u32> = (264..280).map(token).collect();
    refused(
        engine.step_runs(
            &[MixedRun {
                slot: 0,
                first: 264,
                tokens: &tail,
                decode: false,
            }],
            &[15],
        ),
        "a mixed pass's prompt run at 264",
    );
    // the refusals moved nothing: the seat's next pass is a fresh seat's
    let after = prompt(&mut engine, 0, 256, 304);
    prompt(&mut engine, 1, 0, 256);
    assert_eq!(
        after,
        prompt(&mut engine, 1, 256, 304),
        "a refusal moved the seat"
    );
    assert_eq!(state(&engine, 0), state(&engine, 1));
    // a decode row anywhere, alone or as a mixed pass's marked run, is no prompt start
    decode(&mut engine, 2, 7);
    engine
        .step_runs(
            &[MixedRun {
                slot: 3,
                first: 9,
                tokens: &[token(9)],
                decode: true,
            }],
            &[0],
        )
        .expect("a decode row off the grid");
}

/// **The decode road keeps the per-token rule**: from one state (the same 256-row prompt on two seats) four decode steps
/// of one seat and a verify run of the same four tokens on the other answer the same rows bit for bit, and the decode
/// steps' states equal the committed verify's. Neither word reaches the prompt rule.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn a_decode_step_and_a_verify_run_from_one_state_answer_the_per_token_rows() {
    let mut engine = open();
    engine.enable_verify(1).expect("verification");
    reset(&engine);
    prompt(&mut engine, 0, 0, 256);
    prompt(&mut engine, 1, 0, 256);
    let stepped: Vec<Vec<u32>> = (256..260).map(|p| decode(&mut engine, 0, p)).collect();
    engine
        .verify_step(&[SpeculativeRun {
            slot: 1,
            first: 256,
            tokens: (256..260).map(token).collect(),
        }])
        .expect("a verify run");
    let verified: Vec<Vec<u32>> = (0..4)
        .map(|row| bits(&engine.logits(row).expect("logits")))
        .collect();
    engine.commit_verified(&[(1, 4)]).expect("the commit");
    assert_eq!(
        stepped, verified,
        "a verify row differs from its decode step"
    );
    assert_eq!(
        state(&engine, 0),
        state(&engine, 1),
        "the committed state differs"
    );
}

/// **A mixed pass takes each run's class**: beside a marked decode row, a prompt run of 48 rows and a one-token prompt
/// run answer bit for bit (rows and state) what the same runs answer as plain prompt passes, and the marked decode row
/// what a decode step answers (an unmarked one-token run would be a prompt row).
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn a_mixed_pass_answers_each_runs_class_as_its_own_pass() {
    let mut engine = open();
    reset(&engine);
    // the plain passes: seat 0 a run of 48 after 256, seat 1 a tail of one after 256, seat 2 a decode step after 256
    for slot in 0..3 {
        prompt(&mut engine, slot, 0, 256);
    }
    let run = prompt(&mut engine, 0, 256, 304);
    let tail = prompt(&mut engine, 1, 256, 257);
    let stepped = decode(&mut engine, 2, 256);
    let plain = [state(&engine, 0), state(&engine, 1), state(&engine, 2)];
    // the same rows as one mixed pass, on fresh seats
    reset(&engine);
    for slot in 0..3 {
        prompt(&mut engine, slot, 0, 256);
    }
    let run_tokens: Vec<u32> = (256..304).map(token).collect();
    let one = [token(256)];
    engine
        .step_runs(
            &[
                MixedRun {
                    slot: 0,
                    first: 256,
                    tokens: &run_tokens,
                    decode: false,
                },
                MixedRun {
                    slot: 1,
                    first: 256,
                    tokens: &one,
                    decode: false,
                },
                MixedRun {
                    slot: 2,
                    first: 256,
                    tokens: &one,
                    decode: true,
                },
            ],
            &[47, 48, 49],
        )
        .expect("a mixed pass");
    let mixed: Vec<Vec<u32>> = (0..3)
        .map(|row| bits(&engine.logits(row).expect("logits")))
        .collect();
    assert_eq!(
        mixed[0], run,
        "the mixed pass's prompt run differs from its plain pass"
    );
    assert_eq!(
        mixed[1], tail,
        "the mixed pass's one-token prompt run differs from its plain pass"
    );
    assert_eq!(
        mixed[2], stepped,
        "the mixed pass's decode row differs from a decode step"
    );
    assert_ne!(
        mixed[1], mixed[2],
        "the prompt tail and the decode row of one token answered alike"
    );
    for (slot, plain) in plain.iter().enumerate() {
        assert_eq!(
            &state(&engine, slot as u32),
            plain,
            "seat {slot}'s state differs"
        );
    }
}

/// **A mixed pass's greedy picks on the card are the host's picks of its rows** (ABI 32 group 33, ADR-0062 amendment of
/// 2026-12-05): beside a prompt run of 48 rows and a one-token prompt run, two marked decode rows; the pick kernel over
/// the pass's four head rows answers, record for record, `GreedyPickRepr::of_row` of the full row `logits` reads back
/// (token, candidates, value bits and the zero word), so a rider picked on the card answers what its row scanned on the
/// host answers; so do a following decode step's two rows, picked in the step's own wait (`step_picks`, a decode pass
/// by length).
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B file"]
fn a_mixed_passs_card_picks_are_the_host_picks_of_its_rows() {
    use tenta_device::plugin::repr::GreedyPickRepr;
    let mut engine = open();
    reset(&engine);
    for slot in 0..SEATS as u32 {
        prompt(&mut engine, slot, 0, 256);
    }
    let run_tokens: Vec<u32> = (256..304).map(token).collect();
    let one = [token(256)];
    let other = [token(300)];
    engine
        .step_runs(
            &[
                MixedRun {
                    slot: 0,
                    first: 256,
                    tokens: &run_tokens,
                    decode: false,
                },
                MixedRun {
                    slot: 1,
                    first: 256,
                    tokens: &one,
                    decode: false,
                },
                MixedRun {
                    slot: 2,
                    first: 256,
                    tokens: &one,
                    decode: true,
                },
                MixedRun {
                    slot: 3,
                    first: 256,
                    tokens: &other,
                    decode: true,
                },
            ],
            &[47, 48, 49, 50],
        )
        .expect("a mixed pass");
    let picks = engine.greedy_picks(4).expect("the card's picks");
    assert_eq!(picks.len(), 4);
    for (row, card) in picks.iter().enumerate() {
        let logits = engine.logits(row).expect("logits");
        assert!(logits.iter().all(|v| v.is_finite()), "a row of no number");
        let host = GreedyPickRepr::of_row(&logits);
        assert_eq!(
            *card,
            [host.token, host.candidates, host.value, host.reserved],
            "head row {row}: the card's pick differs from the host's pick of its row"
        );
    }
    // a decode pass by length (one row a seat, the plugin's road where no mixed pass runs): its picks made in the
    // step's own wait are the host's picks of its rows too
    let decode = [
        StepRow {
            slot: 2,
            token: token(257),
            position: 257,
        },
        StepRow {
            slot: 3,
            token: token(301),
            position: 257,
        },
    ];
    let picks = engine.step_picks(&decode).expect("a decode step's picks");
    assert_eq!(picks.len(), 2);
    for (row, card) in picks.iter().enumerate() {
        let logits = engine.logits(row).expect("logits");
        let host = GreedyPickRepr::of_row(&logits);
        assert_eq!(
            *card,
            [host.token, host.candidates, host.value, host.reserved],
            "decode row {row}: the card's pick differs from the host's pick of its row"
        );
    }
}

/// **A BF16-stored state keeps today's chain for its prompt rows** (the group kernel stores its state f16 or `f32`
/// only, and the plan still offers BF16): an engine of the first four layers over a BF16 state loads with no group
/// kernel, and a one-token prompt tail answers a decode step's bits, since today's chain is the per-token rule's
/// order (the road carries no prompt/decode exception). **Mutation.** Build the group kernel for a BF16 state: the
/// engine does not load.
#[test]
#[ignore = "a GPU process: opens card 0 and reads the Qwen 3.8 27B file"]
fn a_bf16_state_keeps_todays_prompt_chain() {
    let card = crate::driver::Driver::load()
        .expect("the driver")
        .open(0)
        .expect("a card");
    let limits = EngineLimits {
        seats: 2,
        pool_blocks: 2 * MAX_BLOCKS,
        max_blocks: MAX_BLOCKS,
        max_rows: MAX_ROWS,
        verify_lanes: 1,
        state_pages: 0,
        attention_accumulate: None,
    };
    let mut file = crate::loader::GgufFile::open(model_path()).expect("the model file");
    let shape = Engine::shape_of(&file).expect("the shape");
    let mut engine = Engine::from_source_in(
        &card,
        &shape,
        &mut GgufSource(&mut file),
        limits,
        Some(LAYERS),
        recurrence::StateFormat::Bf16,
    )
    .expect("a BF16-state engine loads");
    assert!(
        engine.kernels.delta_group.is_none(),
        "no group kernel for a BF16 state"
    );
    assert!(
        engine.kernels.delta_chunk.is_some(),
        "today's chain is its prompt rule"
    );
    for slot in 0..2 {
        let row: Vec<u32> = (0..MAX_BLOCKS)
            .map(|b| (slot * MAX_BLOCKS + b) as u32)
            .collect();
        engine.set_table_row(slot, &row).expect("a table row");
    }
    // seat 0: 256 prompt rows, then the tail as a one-token prompt pass; seat 1: the same 256, then the tail decoded
    prompt(&mut engine, 0, 0, 256);
    let tail_prompt = prompt(&mut engine, 0, 256, 257);
    prompt(&mut engine, 1, 0, 256);
    let tail_decode = decode(&mut engine, 1, 256);
    assert_eq!(
        tail_prompt, tail_decode,
        "a BF16 state's prompt tail is a decode step's bits"
    );
}
