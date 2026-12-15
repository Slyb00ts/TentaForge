// =============================================================================
// File: stream_chain_card_tests.rs
// Description: The permanent card test of the Stream engine's chained greedy rounds (group 41, ABI 79): two seats'
//              decode rounds chained given their tokens, then enqueued behind the round on the card with their side
//              rows staged behind it, each pick held bit for bit to the plain decode step's greedy pick of the same
//              rows. Hardware, run by hand.
// Example: cargo test -p tenta-backend-nvidia --lib --features nvidia stream_chain_card_tests -- --ignored --nocapture
// =============================================================================

use super::stream_chunk_run_card_tests::{chunks_of, tokens, with_sealed_qwen4};
use super::stream_cut_card_tests::{Served, write};
use crate::plugin::error::NvidiaRefusal;
use tenta_device::plugin::repr::{
    BatchedStepRepr, CHAINED_TOKEN_GIVEN, CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr,
    GreedyPickRepr, SideRowKey,
};
use tenta_pool_runtime::side_rows::NgramSideRows;

/// The served window and the seats: two reference seats, two chained seats.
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

/// A pick as its comparable words: the token, the candidates, the value's bits.
fn words(pick: &GreedyPickRepr) -> (u32, u32, u32) {
    (pick.token, pick.candidates, pick.value)
}

/// **The plain road**: one decode step of both reference seats at `position`, given `tokens`, its rows' greedy picks.
fn plain_round(
    model: &mut Served,
    side: &mut NgramSideRows,
    vocabulary: usize,
    tokens: [u32; 2],
    position: usize,
) -> Result<[GreedyPickRepr; 2], NvidiaRefusal> {
    let steps: Vec<BatchedStepRepr> = (0..2)
        .map(|seat| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: seat,
            token: tokens[seat as usize],
            position: position as u64,
        })
        .collect();
    let keys: Vec<SideRowKey> = steps
        .iter()
        .map(|step| SideRowKey {
            slot: step.slot,
            token: step.token,
            position: step.position,
        })
        .collect();
    let staged = side.stage(&keys).expect("the round's side rows");
    model.stage_side_rows(0, staged.rows)?;
    let mut rows = vec![vec![0.0_f32; vocabulary]; 2];
    let mut presence = [0_u8; 2];
    {
        let mut outs: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        model.decode_rows(&steps, &mut presence, &mut outs)?;
    }
    assert_eq!(presence, [1, 1], "both rows answered");
    side.commit(staged.histories);
    Ok([
        GreedyPickRepr::of_row(&rows[0]),
        GreedyPickRepr::of_row(&rows[1]),
    ])
}

/// A chained step of `slot` at `position`: given `token`, or reading the previous pick.
fn chained(slot: u32, token: Option<u32>, position: usize) -> ChainedStepRepr {
    ChainedStepRepr {
        struct_size: std::mem::size_of::<ChainedStepRepr>(),
        slot,
        token: token.unwrap_or(0),
        position: position as u64,
        token_source: if token.is_some() {
            CHAINED_TOKEN_GIVEN
        } else {
            CHAINED_TOKEN_PREVIOUS_PICK
        },
        reserved: 0,
    }
}

/// **Collects ticket `ticket`'s two picks.**
fn collect(model: &mut Served, ticket: u64) -> Result<[GreedyPickRepr; 2], NvidiaRefusal> {
    let mut answers = [GreedyPickRepr::default(); 2];
    model.collect_chained((EXECUTABLE, ticket), &mut answers)?;
    Ok(answers)
}

/// **Chained greedy rounds answer the plain step's picks bit for bit** (group 41 on the Stream engine, ABI 79).
///
/// Qwen4-35B-A3B is loaded as the host loads it, no drafter. Seats 0 and 2 write one prompt of 256 tokens, seats 1 and 3
/// another, one `prefill_rows` word a 128-row chunk. The reference: seats 0 and 1 decode 48 rounds as one plain decode
/// word each, each next token the round's greedy pick of its row. Seats 2 and 3 then decode the same 48 rounds chained:
/// 12 rounds given their tokens (each staged and enqueued once the round before is collected, the side-reading chain's
/// road), then 36 rounds enqueued behind the round on the card, their tokens read from its picks and their side rows
/// staged behind them once it is collected (ABI 79's road).
///
/// **Held bit for bit:** every chained round's two picks (token, candidates, value) against the plain round's.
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
                assert!(model.stream_engine().chains_behind(), "the card waits on a host word");
                // the reference
                let mut reference = Vec::with_capacity(rounds);
                let mut next = [texts[0][PROMPT], texts[1][PROMPT]];
                for round in 0..rounds {
                    let picks = plain_round(model, &mut side, vocabulary, next, PROMPT + round)?;
                    next = [picks[0].token, picks[1].token];
                    reference.push(picks);
                }
                // the chain given its tokens: staged, enqueued, collected, one round at a time
                let mut answered: Vec<[GreedyPickRepr; 2]> = Vec::with_capacity(rounds);
                let mut next = [texts[0][PROMPT], texts[1][PROMPT]];
                let mut ticket = 0_u64;
                for round in 0..GIVEN_ROUNDS {
                    let position = PROMPT + round;
                    let keys: Vec<SideRowKey> = [2_u32, 3]
                        .iter()
                        .zip(next)
                        .map(|(&slot, token)| SideRowKey { slot, token, position: position as u64 })
                        .collect();
                    let staged = side.stage(&keys).expect("the round's side rows");
                    model.stage_side_rows(0, staged.rows)?;
                    ticket += 1;
                    let steps = [chained(2, Some(next[0]), position), chained(3, Some(next[1]), position)];
                    model.enqueue_chained((EXECUTABLE, ticket), &steps)?;
                    side.commit(staged.histories);
                    let picks = collect(model, ticket)?;
                    next = [picks[0].token, picks[1].token];
                    answered.push(picks);
                }
                // the chain behind: the round after enqueued before this one is collected, its side rows staged behind
                let position = PROMPT + GIVEN_ROUNDS;
                let keys: Vec<SideRowKey> = [2_u32, 3]
                    .iter()
                    .zip(next)
                    .map(|(&slot, token)| SideRowKey { slot, token, position: position as u64 })
                    .collect();
                let staged = side.stage(&keys).expect("the round's side rows");
                model.stage_side_rows(0, staged.rows)?;
                ticket += 1;
                let steps = [chained(2, Some(next[0]), position), chained(3, Some(next[1]), position)];
                model.enqueue_chained((EXECUTABLE, ticket), &steps)?;
                side.commit(staged.histories);
                let mut live = ticket;
                for round in GIVEN_ROUNDS..rounds {
                    let after = PROMPT + round + 1;
                    let behind = round + 1 < rounds;
                    if behind {
                        ticket += 1;
                        let steps = [chained(2, None, after), chained(3, None, after)];
                        model.enqueue_chained((EXECUTABLE, ticket), &steps)?;
                    }
                    let picks = collect(model, live)?;
                    answered.push(picks);
                    if behind {
                        let keys: Vec<SideRowKey> = [2_u32, 3]
                            .iter()
                            .zip(&picks)
                            .map(|(&slot, pick)| SideRowKey { slot, token: pick.token, position: after as u64 })
                            .collect();
                        let staged = side.stage(&keys).expect("the round's side rows");
                        model.stage_side_rows_behind(ticket, &staged.rows)?;
                        side.commit(staged.histories);
                        live = ticket;
                    }
                }
                let differing: Vec<usize> = (0..rounds)
                    .filter(|&round| {
                        reference[round].iter().map(words).collect::<Vec<_>>()
                            != answered[round].iter().map(words).collect::<Vec<_>>()
                    })
                    .collect();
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
