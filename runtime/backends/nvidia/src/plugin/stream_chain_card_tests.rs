// =============================================================================
// File: stream_chain_card_tests.rs
// Description: The permanent card tests of the Stream engine's chained rounds (group 41, ABI 70 and 79): two seats' decode
//              rounds chained given their tokens, then enqueued behind the round on the card with their side rows staged
//              behind it; 32, 16, 9 and 8 seats' rounds, the counts past the recorded graphs refused behind the round on
//              the card and answered given their tokens, every word under a time bound. The rounds are greedy, mixed and
//              drawn in turn, and each pick is held bit for bit to the definition's pick of the plain decode step's row.
//              Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia stream_chain_card_tests -- --ignored --nocapture
// =============================================================================

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::stream_chunk_run_card_tests::{chunks_of, tokens, with_sealed_qwen4};
use super::stream_cut_card_tests::{Served, write};
use crate::engine::{ChainPlan, StepRow};
use crate::plugin::error::NvidiaRefusal;
use crate::stream::SLICED_DECODE_ROWS;
use tenta_device::plugin::repr::{
    BatchedStepRepr, CHAINED_TOKEN_GIVEN, CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr,
    GreedyPickRepr, SampledPickRepr, SamplingParamsRepr, SideRowKey,
};
use tenta_pool_runtime::ChainedWord;
use tenta_pool_runtime::side_rows::NgramSideRows;

/// The served window and the seats of the two-seat chain: two reference seats, two chained seats.
const POSITIONS: u64 = 4_096;
const SEATS: u64 = 4;
/// Each seat's prompt, one word of the floor's 128 rows each.
const PROMPT: usize = 256;
const CHUNK: usize = 128;
/// The rounds chained given their tokens, then the rounds enqueued behind the round on the card.
const GIVEN_ROUNDS: usize = 12;
const BEHIND_ROUNDS: usize = 36;
/// The executable of the tickets (any word: the model names its own).
const EXECUTABLE: u64 = 1;

/// The row counts of the many-seat chain, in its order: three past the recorded graphs, then the most a graph holds.
const COUNTS: [usize; 4] = [32, 16, 9, SLICED_DECODE_ROWS as usize];
/// The rounds of a count: the first given its tokens, each later one asked behind the round on the card.
const COUNT_ROUNDS: usize = 8;
/// Its window and its prompts, one word each.
const COUNT_POSITIONS: u64 = 512;
const COUNT_PROMPT: usize = 128;
/// The longest the many-seat chain may go without a word answering: past it the process ends (a word stuck inside the
/// driver returns to no caller, so no assertion could name it).
const WORD_BOUND: Duration = Duration::from_secs(30);

/// A pick of either kind as its comparable words: the token, the candidates, the value's bits or the draws.
type Words = (u32, u32, u32);

/// **How row `row` of round `round` is picked**: greedy (`None`) or drawn under its own parameters. The rounds go greedy, every
/// second row drawn, every row drawn, and every row drawn under a soft-cap, in turn; the rows differ in temperature,
/// nucleus, top-k bound and seed.
fn draw_of(round: usize, row: usize) -> Option<SamplingParamsRepr> {
    let drawn = match round % 4 {
        0 => false,
        1 => row % 2 == 1,
        _ => true,
    };
    drawn.then(|| SamplingParamsRepr {
        temperature: [0.7, 1.0, 1.3][row % 3],
        top_p: [0.95, 0.8][row % 2],
        top_k: [0, 40, 5][row % 3],
        soft_cap: if round % 4 == 3 { 30.0 } else { 0.0 },
        seed: 0x9E37_79B9 + row as u64,
        position: round as u64,
    })
}

/// The draws of `rows` rows of round `round`, and the word the host asks such a round by.
fn draws_of(round: usize, rows: usize) -> (ChainedWord, Vec<Option<SamplingParamsRepr>>) {
    let draws: Vec<_> = (0..rows).map(|row| draw_of(round, row)).collect();
    if draws.iter().any(Option::is_some) {
        (ChainedWord::Picks, draws)
    } else {
        (ChainedWord::Greedy, Vec::new())
    }
}

/// The definition's pick of a row.
fn picked(row: &[f32], draw: Option<SamplingParamsRepr>) -> Words {
    match draw {
        None => {
            let pick = GreedyPickRepr::of_row(row);
            (pick.token, pick.candidates, pick.value)
        }
        Some(params) => {
            let pick = SampledPickRepr::of_row(row, &params);
            (pick.token, pick.candidates, pick.draws)
        }
    }
}

/// The rounds of `answered` with a pick that differs from `reference`'s.
fn differing_rounds(reference: &[Vec<Words>], answered: &[Vec<Words>]) -> Vec<usize> {
    assert_eq!(reference.len(), answered.len(), "every round answered");
    (0..reference.len())
        .filter(|&round| reference[round] != answered[round])
        .collect()
}

/// The side-row keys of `slots` taking `tokens` at `position`.
fn keys_at(slots: &[u32], tokens: &[u32], position: usize) -> Vec<SideRowKey> {
    slots
        .iter()
        .zip(tokens)
        .map(|(&slot, &token)| SideRowKey {
            slot,
            token,
            position: position as u64,
        })
        .collect()
}

/// The tokens of `picks`.
fn tokens_of(picks: &[Words]) -> Vec<u32> {
    picks.iter().map(|&(token, _, _)| token).collect()
}

/// **The plain road**: one decode step of `slots` at `position`, given `tokens`, its rows picked by the definition as round
/// `round` picks them.
fn plain_round(
    model: &mut Served,
    side: &mut NgramSideRows,
    vocabulary: usize,
    (slots, tokens): (&[u32], &[u32]),
    (round, position): (usize, usize),
) -> Result<Vec<Words>, NvidiaRefusal> {
    let steps: Vec<BatchedStepRepr> = slots
        .iter()
        .zip(tokens)
        .map(|(&slot, &token)| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot,
            token,
            position: position as u64,
        })
        .collect();
    let staged = side
        .stage(&keys_at(slots, tokens, position))
        .expect("the round's side rows");
    model.stage_side_rows(0, staged.rows)?;
    let mut rows = vec![vec![0.0_f32; vocabulary]; slots.len()];
    let mut presence = vec![0_u8; slots.len()];
    {
        let mut outs: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        model.decode_rows(&steps, &mut presence, &mut outs)?;
    }
    assert!(presence.iter().all(|&row| row == 1), "every row answered");
    side.commit(staged.histories);
    Ok((0..)
        .zip(&rows)
        .map(|(at, row)| picked(row, draw_of(round, at)))
        .collect())
}

/// Chained steps of `slots` at `position`: given `tokens`, or each reading the previous pick.
fn chained(slots: &[u32], tokens: Option<&[u32]>, position: usize) -> Vec<ChainedStepRepr> {
    slots
        .iter()
        .enumerate()
        .map(|(row, &slot)| ChainedStepRepr {
            struct_size: std::mem::size_of::<ChainedStepRepr>(),
            slot,
            token: tokens.map_or(0, |tokens| tokens[row]),
            position: position as u64,
            token_source: if tokens.is_some() {
                CHAINED_TOKEN_GIVEN
            } else {
                CHAINED_TOKEN_PREVIOUS_PICK
            },
            reserved: 0,
        })
        .collect()
}

/// **Round `round` chained over `slots` given `tokens`** under `ticket`: its side rows staged, then enqueued.
fn enqueue_given(
    model: &mut Served,
    side: &mut NgramSideRows,
    ticket: u64,
    (slots, tokens): (&[u32], &[u32]),
    (round, position): (usize, usize),
) -> Result<(), NvidiaRefusal> {
    let staged = side
        .stage(&keys_at(slots, tokens, position))
        .expect("the round's side rows");
    model.stage_side_rows(0, staged.rows)?;
    let (word, draws) = draws_of(round, slots.len());
    model.enqueue_chained(
        (EXECUTABLE, ticket),
        word,
        &chained(slots, Some(tokens), position),
        &draws,
    )?;
    side.commit(staged.histories);
    Ok(())
}

/// **Stages the side rows of the round of `ticket`** waiting behind, given the `picks` it reads.
fn stage_behind(
    model: &mut Served,
    side: &mut NgramSideRows,
    ticket: u64,
    (slots, picks): (&[u32], &[Words]),
    position: usize,
) -> Result<(), NvidiaRefusal> {
    let staged = side
        .stage(&keys_at(slots, &tokens_of(picks), position))
        .expect("the round's side rows");
    model.stage_side_rows_behind(ticket, &staged.rows)?;
    side.commit(staged.histories);
    Ok(())
}

/// **Collects ticket `ticket`'s `rows` picks**, round `round`'s, in the rows' order: the greedy rows' records and the drawn
/// rows' come back in two destinations.
fn collect(
    model: &mut Served,
    ticket: u64,
    (round, rows): (usize, usize),
) -> Result<Vec<Words>, NvidiaRefusal> {
    let (word, draws) = draws_of(round, rows);
    let drawn = draws.iter().flatten().count();
    let mut answers = vec![GreedyPickRepr::default(); rows - drawn];
    let mut records = vec![SampledPickRepr::default(); drawn];
    model.collect_chained((EXECUTABLE, ticket), word, &mut answers, &mut records)?;
    let (mut answers, mut records) = (answers.iter(), records.iter());
    Ok((0..rows)
        .map(|row| {
            if draw_of(round, row).is_some() {
                let pick = records.next().expect("a drawn row's record");
                (pick.token, pick.candidates, pick.draws)
            } else {
                let pick = answers.next().expect("a greedy row's record");
                (pick.token, pick.candidates, pick.value)
            }
        })
        .collect())
}

/// The decode rows of `slots` at `position`.
fn step_rows(slots: &[u32], position: usize) -> Vec<StepRow> {
    slots
        .iter()
        .map(|&slot| StepRow {
            slot,
            token: 0,
            position: position as u32,
        })
        .collect()
}

/// **Chained rounds answer the plain step's picks bit for bit** (group 41 on the Stream engine, ABI 70 and 79).
///
/// Qwen4-35B-A3B is loaded as the host loads it, no drafter. Seats 0 and 2 write one prompt of 256 tokens, seats 1 and 3
/// another, one `prefill_rows` word a 128-row chunk. The reference: seats 0 and 1 decode 48 rounds as one plain decode
/// word each, each next token the round's pick of its row, greedy or drawn ([`draw_of`]) by the definition. Seats 2 and 3 then decode the same 48 rounds chained:
/// 12 rounds given their tokens (each staged and enqueued once the round before is collected, the side-reading chain's
/// road), then 36 rounds enqueued behind the round on the card, their tokens read from its picks and their side rows
/// staged behind them once it is collected (ABI 79's road).
///
/// **Held bit for bit:** every chained round's two picks (token, candidates, value or draws) against the plain round's.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_stream_chained_round_answers_the_plain_steps_picks() {
    let Some(()) = with_sealed_qwen4((POSITIONS, SEATS, 0), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let texts = [
            tokens(51_203, PROMPT + 1, vocabulary as u64),
            tokens(90_417, PROMPT + 1, vocabulary as u64),
        ];
        let rounds = GIVEN_ROUNDS + BEHIND_ROUNDS;
        served
            .with(|model| {
                for _ in 0..SEATS {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, POSITIONS)?;
                }
                for (slot, text) in [(0_u32, 0), (2, 0), (1, 1), (3, 1)] {
                    for chunk in chunks_of(slot, &texts[text], 0, &[CHUNK; PROMPT / CHUNK], false, PROMPT) {
                        assert!(write(model, &mut side, &chunk, None, 0)?, "a whole pass");
                    }
                }
                let first = [texts[0][PROMPT], texts[1][PROMPT]];
                // the reference
                let mut reference = Vec::with_capacity(rounds);
                let mut next = first.to_vec();
                for round in 0..rounds {
                    let picks = plain_round(model, &mut side, vocabulary, (&[0, 1], &next), (round, PROMPT + round))?;
                    next = tokens_of(&picks);
                    reference.push(picks);
                }
                let seats = [2_u32, 3];
                assert!(
                    model.stream_engine().chains_behind(&step_rows(&seats, PROMPT)),
                    "the card waits on a host word and two rows' graph is recorded"
                );
                // the chain given its tokens: staged, enqueued, collected, one round at a time
                let mut answered = Vec::with_capacity(rounds);
                let mut next = first.to_vec();
                let mut ticket = 0_u64;
                for round in 0..GIVEN_ROUNDS {
                    ticket += 1;
                    enqueue_given(model, &mut side, ticket, (&seats, &next), (round, PROMPT + round))?;
                    let picks = collect(model, ticket, (round, seats.len()))?;
                    next = tokens_of(&picks);
                    answered.push(picks);
                }
                // the chain behind: the round after enqueued before this one is collected, its side rows staged behind
                ticket += 1;
                enqueue_given(model, &mut side, ticket, (&seats, &next), (GIVEN_ROUNDS, PROMPT + GIVEN_ROUNDS))?;
                let mut live = ticket;
                for round in GIVEN_ROUNDS..rounds {
                    let after = PROMPT + round + 1;
                    let behind = round + 1 < rounds;
                    if behind {
                        ticket += 1;
                        let (word, draws) = draws_of(round + 1, seats.len());
                        model.enqueue_chained(
                            (EXECUTABLE, ticket),
                            word,
                            &chained(&seats, None, after),
                            &draws,
                        )?;
                    }
                    let picks = collect(model, live, (round, seats.len()))?;
                    if behind {
                        stage_behind(model, &mut side, ticket, (&seats, &picks), after)?;
                        live = ticket;
                    }
                    answered.push(picks);
                }
                let differing = differing_rounds(&reference, &answered);
                assert!(
                    differing.is_empty(),
                    "chained rounds {differing:?} differ from the plain road's picks"
                );
                eprintln!(
                    "chain: {rounds} rounds ({GIVEN_ROUNDS} given, {BEHIND_ROUNDS} behind) equal the plain road's picks"
                );
                Ok::<(), NvidiaRefusal>(())
            })
            .expect("the served words");
    }) else {
        return;
    };
}

/// **Ends the process where no word answers for [`WORD_BOUND`]**, naming the word: a launch waiting inside the driver for a
/// queue its own thread was to free returns to nobody.
struct WordClock {
    since: Instant,
    /// Milliseconds after `since` the last word answered; `u64::MAX` once the test is through.
    answered: Arc<AtomicU64>,
}

impl WordClock {
    fn start() -> Self {
        let clock = Self {
            since: Instant::now(),
            answered: Arc::new(AtomicU64::new(0)),
        };
        let (since, answered) = (clock.since, Arc::clone(&clock.answered));
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let last = answered.load(Ordering::Acquire);
                if last == u64::MAX {
                    return;
                }
                let silent = since.elapsed().saturating_sub(Duration::from_millis(last));
                if silent > WORD_BOUND {
                    eprintln!(
                        "no word of the chain answered for {} s: a round waits inside the driver",
                        silent.as_secs()
                    );
                    std::process::abort();
                }
            }
        });
        clock
    }

    /// A word answered.
    fn answered(&self) {
        self.answered
            .store(self.since.elapsed().as_millis() as u64, Ordering::Release);
    }
}

impl Drop for WordClock {
    fn drop(&mut self) {
        self.answered.store(u64::MAX, Ordering::Release);
    }
}

/// **A chained round of more rows than a graph is recorded of never stands behind a host word, and answers all the same**
/// (ABI 79 on the Stream engine).
///
/// Qwen4-35B-A3B is loaded as the host loads it, no drafter, 64 seats: 32 reference seats and 32 chained ones, a pair a
/// prompt of 128 tokens. The reference seats decode 8 rounds at 32 rows, then 8 of the first 16, of the first 9 and of the
/// first 8, a plain decode word each. The chained seats decode the same rounds: the first of a count given its tokens, each
/// later one first asked behind the round on the card.
///
/// **Held:** a round of 32, 16 or 9 rows is refused behind (`a step is in flight`), with no effect: the round on the card
/// collects and the same round given its tokens answers; the engine asked directly refuses it by name before it queues its
/// wait; a round of 8 rows is taken; every pick equals the plain round's bit for bit; no word goes [`WORD_BOUND`] without an
/// answer. The refused asks return at once: the round on the card is not waited for.
#[test]
#[ignore = "a GPU process: opens card 0 and loads the whole Qwen4-35B-A3B Q4_K_M file (21 GB)"]
fn a_round_past_the_recorded_graphs_is_never_queued_behind_a_host_word() {
    let most = COUNTS[0];
    let seats = 2 * most as u64;
    let Some(()) = with_sealed_qwen4((COUNT_POSITIONS, seats, 0), |served, model, vocabulary| {
        let mut side = tenta_serving::side_rows::side_rows_of(model, None)
            .expect("the side rows")
            .expect("a qwen4exp model reads side rows");
        let texts: Vec<Vec<u32>> = (0..most)
            .map(|text| {
                tokens(
                    7_001 + 131 * text as u64,
                    COUNT_PROMPT + 1,
                    vocabulary as u64,
                )
            })
            .collect();
        let slots_from = |first: usize| (first as u32..(first + most) as u32).collect::<Vec<_>>();
        let (plain, chain) = (slots_from(0), slots_from(most));
        served
            .with(|model| {
                let clock = WordClock::start();
                for _ in 0..seats {
                    let acquired = model.acquire_seat()?;
                    assert_eq!(acquired.exhausted, 0, "a seat id is free");
                    model.reserve_seat(acquired.seat, COUNT_POSITIONS)?;
                }
                for slot in plain.iter().chain(&chain) {
                    let text = &texts[*slot as usize % most];
                    for chunk in chunks_of(*slot, text, 0, &[COUNT_PROMPT], false, COUNT_PROMPT) {
                        assert!(write(model, &mut side, &chunk, None, 0)?, "a whole pass");
                        clock.answered();
                    }
                }
                let first: Vec<u32> = texts.iter().map(|text| text[COUNT_PROMPT]).collect();
                let mut reference = Vec::new();
                let mut next = first.clone();
                for (phase, &rows) in COUNTS.iter().enumerate() {
                    next.truncate(rows);
                    for round in 0..COUNT_ROUNDS {
                        let of_all = phase * COUNT_ROUNDS + round;
                        let picks = plain_round(
                            model,
                            &mut side,
                            vocabulary,
                            (&plain[..rows], &next),
                            (of_all, COUNT_PROMPT + of_all),
                        )?;
                        clock.answered();
                        next = tokens_of(&picks);
                        reference.push(picks);
                    }
                }
                let mut answered = Vec::new();
                let mut next = first;
                let mut ticket = 0_u64;
                for (phase, &rows) in COUNTS.iter().enumerate() {
                    next.truncate(rows);
                    let slots = &chain[..rows];
                    let start = COUNT_PROMPT + phase * COUNT_ROUNDS;
                    ticket += 1;
                    let of_all = |round: usize| phase * COUNT_ROUNDS + round;
                    enqueue_given(model, &mut side, ticket, (slots, &next), (of_all(0), start))?;
                    let (mut live, mut taken, mut longest) = (ticket, 0_usize, Duration::ZERO);
                    for round in 0..COUNT_ROUNDS {
                        let after = start + round + 1;
                        let mut behind = None;
                        if round + 1 < COUNT_ROUNDS {
                            ticket += 1;
                            let (word, draws) = draws_of(of_all(round + 1), rows);
                            let asked = Instant::now();
                            let answer = model.enqueue_chained(
                                (EXECUTABLE, ticket),
                                word,
                                &chained(slots, None, after),
                                &draws,
                            );
                            longest = longest.max(asked.elapsed());
                            match answer {
                                Ok(()) => {
                                    behind = Some(ticket);
                                    taken += 1;
                                }
                                Err(NvidiaRefusal::StepInFlight(_)) => {
                                    // the engine asked past the book refuses by name, and queues nothing either
                                    let plan = ChainPlan {
                                        previous_slot: 0,
                                        sources: (0..rows as u32).collect(),
                                    };
                                    let refused = model
                                        .stream_engine()
                                        .chain_submit(&step_rows(slots, after), Some(&plan), &[], 1)
                                        .err()
                                        .expect("a round that is not one graph is refused");
                                    assert!(
                                        refused.0.contains("not one recorded graph"),
                                        "refused by name: {}",
                                        refused.0
                                    );
                                }
                                Err(refusal) => return Err(refusal),
                            }
                        }
                        let picks = collect(model, live, (of_all(round), rows))?;
                        clock.answered();
                        next = tokens_of(&picks);
                        if let Some(ticket) = behind {
                            stage_behind(model, &mut side, ticket, (slots, &picks), after)?;
                        } else if round + 1 < COUNT_ROUNDS {
                            enqueue_given(
                                model,
                                &mut side,
                                ticket,
                                (slots, &next),
                                (of_all(round + 1), after),
                            )?;
                        }
                        live = ticket;
                        answered.push(picks);
                    }
                    let recorded = rows <= SLICED_DECODE_ROWS as usize;
                    let expected = if recorded { COUNT_ROUNDS - 1 } else { 0 };
                    assert_eq!(taken, expected, "{rows} rows: the rounds taken behind");
                    eprintln!(
                        "chain of {rows} rows: {taken} of {} rounds behind, the longest ask {} us",
                        COUNT_ROUNDS - 1,
                        longest.as_micros()
                    );
                }
                let differing = differing_rounds(&reference, &answered);
                assert!(
                    differing.is_empty(),
                    "chained rounds {differing:?} differ from the plain road's picks"
                );
                Ok::<(), NvidiaRefusal>(())
            })
            .expect("the served words");
    }) else {
        return;
    };
}
