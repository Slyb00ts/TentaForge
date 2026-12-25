// =============================================================================
// File: prompt_cuts.rs
// Description: A prompt pass of the hybrid engine and of the dense engine's Llama-family program stopped at its layers' ends (ABI 80) held to the pass run whole: the prompt's row, the decode rows after it, what a drafter kept of it, and the rows of a seat that decodes between its stops.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib a_prompt_pass_cut -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::nemochonk_group31::stopped;
use super::*;
use crate::hybrid::DrafterHost as _;
use crate::platform::PlatformEngine;
use tenta_device::plugin::repr::PrefillChunkInput;

/// The chunks of the prompt: two whole passes and a short one.
const CHUNKS: [(usize, usize); 3] = [(0, 512), (512, 1_024), (1_024, 1_100)];
/// The seats: the prompt written whole, the prompt cut, the prompt whose cuts are given up, and the one that decodes.
const WHOLE: u32 = 0;
const CUT: u32 = 1;
const GIVEN_UP: u32 = 2;
const DECODES: u32 = 3;

/// The drafter that follows the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Follows {
    Nothing,
    Mtp,
    DFlash,
}

/// What a seat answered: its rows, in order, and the pick after each.
#[derive(Default)]
struct Answered {
    rows: Vec<Vec<u8>>,
    picks: Vec<u32>,
}

/// One prompt chunk's word, whose pass may stop at a layer's end after `cut_ms` milliseconds, never for zero.
fn chunk_word(
    stepping: &mut Stepping,
    slot: u32,
    prompt: &[u32],
    (first, end): (usize, usize),
    cut_ms: u16,
) -> PluginResult<Vec<Vec<u8>>> {
    let decides = end == prompt.len();
    let input = PrefillChunkInput {
        slot,
        decides,
        decode_row: false,
        first_position: first as u64,
        tokens: &prompt[first..end],
        prompt_end: prompt.len() as u64,
    };
    let mut rows = vec![vec![0_f32; stepping.row_bytes / 4]; usize::from(decides)];
    let seat = stepping.seat(slot);
    let mut lent: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    stepping
        .adapter
        .prefill_rows_cut(stepping.executable, &seat, &[input], &mut lent, cut_ms)?;
    let bytes = |row: &Vec<f32>| row.iter().flat_map(|value| value.to_le_bytes()).collect();
    Ok(rows.iter().map(bytes).collect())
}

/// The greedy pick of a row, which holds a number everywhere.
fn pick_of(row: &[u8]) -> u32 {
    let mut best = (f32::NEG_INFINITY, 0_u32);
    for (index, value) in row.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_le_bytes(*value);
        assert!(value.is_finite(), "a row holds a value that is no number");
        if value > best.0 {
            best = (value, index as u32);
        }
    }
    best.1
}

/// One decode row of `slot` after its last pick.
fn decode(
    stepping: &mut Stepping,
    slot: u32,
    at: usize,
    answered: &mut Answered,
    intent: &mut u64,
) {
    let token = *answered.picks.last().expect("a pick to go on from");
    *intent += 1;
    let (event, _, row) = stepping
        .seat_row(slot, at as u64, &[token], *intent)
        .expect("a decode row");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    answered.picks.push(pick_of(&row));
    answered.rows.push(row);
}

/// What the drafter kept of `slot`, as words: the tokens a DFlash drafter proposes, or the MTP head's rows and proposals.
fn kept_of(stepping: &Stepping, slot: u32, token: u32, follows: Follows) -> Vec<Vec<u32>> {
    let model = stepping.seat(0).model.0.raw;
    let seat = slot as usize;
    let kept = executor::backend().with_engine(model, |engine, device, arena| match follows {
        Follows::Nothing => Ok(Vec::new()),
        Follows::Mtp => engine
            .draft_tokens(device, arena, seat, token, 3)
            .map(|tokens| vec![tokens]),
        Follows::DFlash => engine
            .dflash_batch(device, arena, &[(seat, token)], 6)
            .map(|drafts| drafts.into_iter().collect()),
    });
    kept.expect("an engine").expect("the drafter answers")
}

/// **A prompt pass stopped at its layers' ends answers what the pass run whole answers.** The prompt of [`CHUNKS`] is
/// written whole into one seat, stopped at every layer's end into another while a third decodes at each stop, and into a
/// fourth with passes given up on the way: by the same chunk run whole, by another seat's cut pass, and by the seat's own
/// return to nothing. The deciding row, six decode rows and the drafter's proposals are the same bits everywhere, and the
/// decoding seat's rows are its rows alone.
///
/// **Mutation:** let a segment walk the seat's own record in place of the copy: a pass given up moves the seat. Leave the
/// kept rows in the scratch: the decode rows between the stops write over them. Take the live capture for a cut pass's taps:
/// the proposals of the seat behind it move.
fn cut_passes_answer_the_whole_ones(path: &std::path::Path, fp8: bool, follows: Follows) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let seating = Seating::Windowed {
        seats: 4,
        pool_positions: 8_192,
        window: 2_048,
    };
    let mut stepping = if fp8 {
        Stepping::open_seated_planned(path, seating, &fp8_cache_plan())
    } else {
        Stepping::open_seated(path, seating)
    };
    let model = stepping.seat(0).model.0.raw;
    match follows {
        Follows::Nothing => {}
        Follows::Mtp => attach_synthetic_mtp(model, SyntheticHead::Finite),
        Follows::DFlash => {
            let (vocabulary, width) = executor::backend()
                .with_engine(model, |engine, _, _| {
                    (engine.dflash_vocabulary(), engine.dflash_hidden())
                })
                .expect("an engine");
            let (mut shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, width);
            shape.mask_token = shape.mask_token.min(vocabulary as u32 - 1);
            executor::backend()
                .with_engine(model, |engine, device, _| {
                    engine.attach_dflash_ring(device, &image, &shape, 2_048, 1_280)
                })
                .expect("an engine")
                .expect("the drafter attaches");
        }
    }
    // one layer a segment, whatever the budget fits
    let layers = executor::backend()
        .with_engine(model, |engine, _, _| match engine {
            PlatformEngine::Dense(dense) => {
                dense.set_cut_segment_layers(Some(1));
                dense.drafter_target_layers()
            }
            PlatformEngine::Hybrid(hybrid) => {
                hybrid.set_cut_segment_layers(Some(1));
                hybrid.drafter_target_layers()
            }
            _ => panic!("no text engine"),
        })
        .expect("an engine");
    let name = format!("{} fp8={fp8} {follows:?}", path.display());
    let prompt: Vec<u32> = (0..CHUNKS[2].1)
        .map(|index| 1 + (index as u32 * 13) % 5_000)
        .collect();
    let beside: Vec<u32> = (0..300).map(|index| 7 + (index * 11) % 4_000).collect();
    let mut intent = 90_000_u64;
    let ran = |answer: PluginResult<Vec<Vec<u8>>>| {
        answer.unwrap_or_else(|refused| {
            let reason = crate::reason::of_the_open_device();
            panic!(
                "a prompt word: {refused:?} {}",
                String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize])
            )
        })
    };
    // the decoding seat alone, as many rows as the cut prompt will make stops
    let alone = {
        let row = ran(chunk_word(&mut stepping, DECODES, &beside, (0, 300), 0)).remove(0);
        let mut answered = Answered {
            picks: vec![pick_of(&row)],
            rows: vec![row],
        };
        for step in 0..3 * layers {
            decode(
                &mut stepping,
                DECODES,
                300 + step,
                &mut answered,
                &mut intent,
            );
        }
        stepping
            .adapter
            .truncate_seat(&stepping.seat(DECODES), 0)
            .expect("the seat cut to nothing");
        answered
    };
    let finish = |stepping: &mut Stepping, slot: u32, row: Vec<u8>, intent: &mut u64| {
        let mut answered = Answered {
            picks: vec![pick_of(&row)],
            rows: vec![row],
        };
        let first = kept_of(stepping, slot, answered.picks[0], follows);
        for step in 0..6 {
            decode(stepping, slot, prompt.len() + step, &mut answered, intent);
        }
        let last = *answered.picks.last().expect("a pick");
        let then = kept_of(stepping, slot, last, follows);
        (answered.rows, first, then)
    };
    let mut row = Vec::new();
    for chunk in CHUNKS {
        row = ran(chunk_word(&mut stepping, WHOLE, &prompt, chunk, 0));
    }
    let whole = finish(&mut stepping, WHOLE, row.remove(0), &mut intent);
    // the prompt stopped at every layer's end, the other seat decoding at each stop
    let row = ran(chunk_word(&mut stepping, DECODES, &beside, (0, 300), 0)).remove(0);
    let mut between = Answered {
        picks: vec![pick_of(&row)],
        rows: vec![row],
    };
    let mut stops = [0_usize; 3];
    let mut row = Vec::new();
    for (chunk, stops) in CHUNKS.into_iter().zip(&mut stops) {
        loop {
            let answer = chunk_word(&mut stepping, CUT, &prompt, chunk, 1);
            if !stopped(&answer) {
                row = ran(answer);
                break;
            }
            *stops += 1;
            let at = 300 + between.rows.len() - 1;
            decode(&mut stepping, DECODES, at, &mut between, &mut intent);
        }
    }
    eprintln!("{name}: stops {stops:?}");
    assert_eq!(
        stops,
        [layers - 1; 3],
        "{name}: a stop at every layer's end"
    );
    let cut = finish(&mut stepping, CUT, row.remove(0), &mut intent);
    assert!(cut.0 == whole.0, "{name}: the cut prompt's rows moved");
    assert!(
        cut.1 == whole.1 && cut.2 == whole.2,
        "{name}: what the drafter kept of the cut prompt moved: {:?} {:?} against {:?} {:?}",
        cut.1,
        cut.2,
        whole.1,
        whole.2
    );
    let differing = (0..between.rows.len()).find(|row| between.rows[*row] != alone.rows[*row]);
    assert_eq!(differing, None, "{name}: a row beside the stops is its own");
    // passes given up: by the chunk run whole, by another seat's cut pass, by the seat's return to nothing
    let gives_up = |stepping: &mut Stepping, chunk: (usize, usize)| {
        for _ in 0..3 {
            let answer = chunk_word(stepping, GIVEN_UP, &prompt, chunk, 1);
            assert!(stopped(&answer), "{name}: a stop on the way");
        }
    };
    gives_up(&mut stepping, CHUNKS[0]);
    stepping
        .adapter
        .truncate_seat(&stepping.seat(GIVEN_UP), 0)
        .expect("the seat cut to nothing");
    ran(chunk_word(&mut stepping, GIVEN_UP, &prompt, CHUNKS[0], 0));
    gives_up(&mut stepping, CHUNKS[1]);
    for slot in [WHOLE, CUT] {
        stepping
            .adapter
            .truncate_seat(&stepping.seat(slot), 0)
            .expect("the seat cut to nothing");
    }
    let other = chunk_word(&mut stepping, CUT, &prompt, CHUNKS[0], 1);
    assert!(stopped(&other), "{name}: another seat's cut pass");
    gives_up(&mut stepping, CHUNKS[1]);
    ran(chunk_word(&mut stepping, GIVEN_UP, &prompt, CHUNKS[1], 0));
    let row = ran(chunk_word(&mut stepping, GIVEN_UP, &prompt, CHUNKS[2], 0)).remove(0);
    let given_up = finish(&mut stepping, GIVEN_UP, row, &mut intent);
    assert!(given_up == whole, "{name}: a pass given up moved its seat");
    executor::reset();
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_prompt_pass_cut_at_its_layers_answers_the_whole_passs_rows() {
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    for follows in [Follows::Nothing, Follows::Mtp, Follows::DFlash] {
        cut_passes_answer_the_whole_ones(&path, false, follows);
    }
    cut_passes_answer_the_whole_ones(&path, true, Follows::Nothing);
}

#[test]
#[ignore = "reads the 17 GB stock Qwen3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_a_prompt_pass_cut_at_its_layers_answers_the_whole_passs_rows() {
    let path = qwen35(QWEN38_27B_STOCK);
    cut_passes_answer_the_whole_ones(&path, false, Follows::Nothing);
    cut_passes_answer_the_whole_ones(&path, true, Follows::DFlash);
}

#[test]
#[ignore = "reads the frozen 27B MXFP4 file; run with --ignored"]
fn qwen38_27b_mxfp4_a_prompt_pass_cut_at_its_layers_answers_the_whole_passs_rows() {
    let path = qwen35("fp4/qwen38-27b-mxfp4-w4a4.gguf");
    cut_passes_answer_the_whole_ones(&path, false, Follows::Mtp);
}

/// The Llama-family program of the dense engine: a drafter attached reads the taps of every segment, and the FP8 cache's rows
/// are the ones a pass run whole writes.
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B Q4_K_M file; run with --ignored"]
fn bielik_7b_a_prompt_pass_cut_at_its_layers_answers_the_whole_passs_rows() {
    let path = bielik_7b();
    cut_passes_answer_the_whole_ones(&path, false, Follows::Nothing);
    cut_passes_answer_the_whole_ones(&path, false, Follows::DFlash);
    cut_passes_answer_the_whole_ones(&path, true, Follows::DFlash);
}
