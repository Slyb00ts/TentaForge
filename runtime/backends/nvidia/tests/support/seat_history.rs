// =============================================================================
// File: seat_history.rs
// Description: The one statement of the served burst a dense program's card tests replay (TF-P02-141, a lone prompt's T=0
//              text seen to move after eight clients): seats joining a packed burst a call apart or together, their
//              chunks grouped into passes as the device groups a packed call's, decode passes between, each seat's
//              last prompt row and decode digests; shared by the Muse Glimmer and Gemma 4 card tests, which include it
//              by path.
// Example: #[path = "support/seat_history.rs"] mod seat_history; seat_history::burst_of(&mut engine, &pick, &[1], &[p], &[0])
// =============================================================================

#![allow(dead_code)]

use tenta_backend_nvidia::dense::DenseEngine;
use tenta_backend_nvidia::engine::StepRow;

/// The chunk a served prompt is written in (`prefill_chunk=256` on the GB10's start lines).
pub(crate) const CHUNK: usize = 256;

/// The rows a packed prompt pass holds on the GB10's served engine (`PACKED_PROMPT_ROWS`): four chunks of 256.
pub(crate) const PASS_ROWS: usize = 1024;

/// The greedy decode steps each seat takes after its prompt.
pub(crate) const STEPS: usize = 8;

/// The served lengths of the eight clients' prompts of the chat set's `cchat8` (TF-P02-141's probes).
pub(crate) const BURST_LENGTHS: [usize; 8] =
    [1_164, 1_015, 1_011, 1_134, 1_225, 1_082, 1_217, 1_156];

/// The lone prompt's length (the chat set's `chat-1k`).
pub(crate) const LONE_LENGTH: usize = 1_185;

/// **What a seat answered**: its prompt's last row's bits and each greedy decode row's digest.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct BurstAnswer {
    pub(crate) last: Vec<u32>,
    pub(crate) decodes: Vec<u64>,
}

fn rows_of(slot: u32, tokens: &[u32], first: usize) -> Vec<StepRow> {
    tokens
        .iter()
        .zip(first..)
        .map(|(&token, position)| StepRow {
            slot,
            token,
            position: position as u32,
        })
        .collect()
}

/// FNV-1a over a row's bits.
fn digest(row: &[f32]) -> u64 {
    row.iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

/// **The prompts of `slots` written and decoded as the served host and device write a burst** (`prefill_call_rows` 2,048
/// on one card, the device's `prefill_greedy_rows`): seat `i` joins at call `starts[i]`; each call carries the next chunk
/// of [`CHUNK`] of every joined seat whose prompt is not written, the call's chunks of one length run as passes of up to
/// [`PASS_ROWS`] rows (a tail chunk of another length its own pass), then one decode pass of every seat whose prompt was
/// written before the call, one row a seat, until each has taken [`STEPS`] steps of `pick`. So a pass mixes seats at
/// different chunks of their prompts where the starts differ, and decode passes run between prompt passes. One slot is
/// that seat's run alone.
pub(crate) fn burst_of(
    engine: &mut DenseEngine,
    pick: &dyn Fn(&[f32]) -> u32,
    slots: &[u32],
    prompts: &[Vec<u32>],
    starts: &[usize],
) -> Vec<BurstAnswer> {
    let seats = slots.len();
    let mut written = vec![0_usize; seats];
    let mut last: Vec<Option<Vec<u32>>> = vec![None; seats];
    let mut picks = vec![0_u32; seats];
    let mut decodes: Vec<Vec<u64>> = vec![Vec::new(); seats];
    let mut call = 0;
    while (0..seats).any(|at| decodes[at].len() < STEPS) {
        // the seats that decode this call: their prompt written before it
        let decoding: Vec<usize> = (0..seats)
            .filter(|&at| last[at].is_some() && decodes[at].len() < STEPS)
            .collect();
        // the call's chunks, seat order: (seat index, first position, tokens)
        let chunks: Vec<(usize, usize, &[u32])> = (0..seats)
            .filter(|&at| starts[at] <= call && written[at] < prompts[at].len())
            .map(|at| {
                let first = written[at];
                let end = prompts[at].len().min(first + CHUNK);
                (at, first, &prompts[at][first..end])
            })
            .collect();
        // groups of equal chunks, each at most a pass's rows (the device's grouping, in chunk order)
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for (place, (_, _, tokens)) in chunks.iter().enumerate() {
            let len = tokens.len();
            let room = (PASS_ROWS / len).max(1);
            match groups
                .iter_mut()
                .find(|(l, members)| *l == len && members.len() < room)
            {
                Some((_, members)) => members.push(place),
                None => groups.push((len, vec![place])),
            }
        }
        for (len, members) in groups {
            let rows: Vec<StepRow> = members
                .iter()
                .flat_map(|&place| {
                    let (at, first, tokens) = chunks[place];
                    rows_of(slots[at], tokens, first)
                })
                .collect();
            engine.step_prompt(&rows, len).expect("a prompt pass");
            for (index, &place) in members.iter().enumerate() {
                let (at, first, tokens) = chunks[place];
                written[at] = first + tokens.len();
                if written[at] == prompts[at].len() {
                    let row = engine
                        .logits(index * len + len - 1)
                        .expect("a seat's last prompt row");
                    picks[at] = pick(&row);
                    last[at] = Some(row.iter().map(|value| value.to_bits()).collect());
                }
            }
        }
        if !decoding.is_empty() {
            let rows: Vec<StepRow> = decoding
                .iter()
                .map(|&at| StepRow {
                    slot: slots[at],
                    token: picks[at],
                    position: (prompts[at].len() + decodes[at].len()) as u32,
                })
                .collect();
            engine.step(&rows, 1).expect("a decode pass");
            for (index, &at) in decoding.iter().enumerate() {
                let row = engine.logits(index).expect("a seat's decode row");
                picks[at] = pick(&row);
                decodes[at].push(digest(&row));
            }
        }
        call += 1;
    }
    last.into_iter()
        .zip(decodes)
        .map(|(last, decodes)| BurstAnswer {
            last: last.expect("every seat's prompt ended"),
            decodes,
        })
        .collect()
}

/// Compares `got` with `want` for `what`, prints the verdict and adds a failure where they differ.
pub(crate) fn held_to(
    what: &str,
    got: &BurstAnswer,
    want: &BurstAnswer,
    failures: &mut Vec<String>,
) {
    let decodes = got
        .decodes
        .iter()
        .zip(&want.decodes)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "{what}: last prompt row {}, {decodes} of {STEPS} decode rows differ",
        if got.last == want.last {
            "equal"
        } else {
            "DIFFERS"
        }
    );
    if got != want {
        failures.push(format!("{what} differs from its run alone"));
    }
}

/// **A seat's bits are its own beside any burst and after it, whatever the pools and scratch held** (the body both card
/// tests run): `engine_of()` builds an engine of nine seats of 96 blocks (1,536 positions) and passes of [`PASS_ROWS`]
/// rows; `prompt(seed, length)` draws a prompt. On one engine a lone prompt of [`LONE_LENGTH`] on seat 0 cold, then each
/// of eight different prompts of [`BURST_LENGTHS`] alone on seats 1 to 8. On a second engine the eight as one burst
/// joined together (every pass the same chunk of four seats) and joined a call apart (passes mixing chunks at 0, 256,
/// 512 and 768, decode passes between them): every seat's last prompt row and decode rows its run alone, so no seat reads
/// another's context and no composition moves a bit. Then the lone prompt on seat 1 (blocks the bursts wrote), on seat 0
/// (never written), and on seats 2 and 3 after every pool (and the program's step buffers where it names them,
/// [`DenseEngine::poison_unwritten`]) filled with `0xff` (NaN) and with `0x3c`: each the cold run's bits.
pub(crate) fn seats_own_their_bits(
    label: &str,
    engine_of: &dyn Fn() -> DenseEngine,
    prompt: &dyn Fn(u32, usize) -> Vec<u32>,
    pick: &dyn Fn(&[f32]) -> u32,
) -> Vec<String> {
    let lone = prompt(1_185, LONE_LENGTH);
    let burst: Vec<Vec<u32>> = BURST_LENGTHS
        .iter()
        .enumerate()
        .map(|(at, &length)| prompt(501 + at as u32, length))
        .collect();
    let slots: Vec<u32> = (1..=burst.len() as u32).collect();
    let (cold, alone) = {
        let mut engine = engine_of();
        let cold = burst_of(&mut engine, pick, &[0], std::slice::from_ref(&lone), &[0]).remove(0);
        let alone: Vec<BurstAnswer> = slots
            .iter()
            .zip(&burst)
            .map(|(&slot, prompt)| {
                burst_of(
                    &mut engine,
                    pick,
                    &[slot],
                    std::slice::from_ref(prompt),
                    &[0],
                )
                .remove(0)
            })
            .collect();
        (cold, alone)
    };
    let mut engine = engine_of();
    let mut failures = Vec::new();
    for (name, starts) in [
        ("joined together", vec![0_usize; burst.len()]),
        ("joined a call apart", (0..burst.len()).collect()),
    ] {
        let answers = burst_of(&mut engine, pick, &slots, &burst, &starts);
        for (at, (got, want)) in answers.iter().zip(&alone).enumerate() {
            held_to(
                &format!("{label}: burst {name}, seat {}", slots[at]),
                got,
                want,
                &mut failures,
            );
        }
    }
    for (slot, poison) in [
        (1_u32, None),
        (0, None),
        (2, Some(0xff_u8)),
        (3, Some(0x3c)),
    ] {
        if let Some(byte) = poison {
            engine.poison_unwritten(byte).expect("the poison");
        }
        let got = burst_of(
            &mut engine,
            pick,
            &[slot],
            std::slice::from_ref(&lone),
            &[0],
        )
        .remove(0);
        held_to(
            &format!(
                "{label}: the lone prompt on seat {slot} after the bursts{}",
                poison.map_or(String::new(), |byte| format!(", poisoned {byte:#04x}"))
            ),
            &got,
            &cold,
            &mut failures,
        );
    }
    failures
}
