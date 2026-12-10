// =============================================================================
// File: chained_side_rows.rs
// Description: ABI 44 group 41 (chained greedy steps) beside ABI 78 group 50 (step side rows): a model whose steps
//              read side rows chains each round given the picks the host has just collected, its side rows staged
//              before every call. Fixture only, no card.
// =============================================================================

use super::*;
use crate::execute::DecodedRow;
use tenta_device::plugin::repr::SideRowKey;
use tenta_pool_runtime::side_rows::NgramSideRows;
use tenta_request_runtime::sample::RowPick;

const VOCAB: u32 = 8;

/// A table whose every row is zeros: the fixture keeps what crosses and reads none of it.
struct ZeroTable;

impl tenta_ngram::TableRows for ZeroTable {
    fn read_rows(
        &mut self,
        _indices: &[u64],
        _row_bytes: usize,
        into: &mut [u8],
    ) -> std::io::Result<()> {
        into.fill(0);
        Ok(())
    }
}

fn side_rows() -> NgramSideRows {
    use tenta_model_formats::qwen4exp_fixture::{EOS, RELEASE_TABLE_WIDTH, release_table_config};
    let hash = tenta_ngram::NgramHash::derive(&release_table_config(), EOS).expect("derive");
    let gather = tenta_ngram::NgramGather::new(
        hash,
        tenta_ngram::RowEncoding::Iq4Nl,
        RELEASE_TABLE_WIDTH as usize,
    )
    .expect("gather");
    NgramSideRows::new(gather, Box::new(ZeroTable))
}

/// A bound executor over a fixture whose seats cannot rewind and whose steps read side rows, chaining or not, and
/// chaining given its tokens or (ABI 79) reading them on the device with the side rows staged behind.
fn side_reading(
    seats: u32,
    chained: bool,
    behind: bool,
) -> (ConformingFixture, AdapterModelStepExecutor) {
    let mut behaviour = Behaviour::conforming();
    behaviour.seats_never_rewind = true;
    let (fixture, mut executor, _binding, port, workspace) =
        create_model_bound_parts_seated(VOCAB, behaviour, conforming_tables(), seats, &|_| {});
    std::mem::forget((port, workspace));
    executor.set_rewinds(false);
    executor.set_chained_greedy(chained);
    executor.set_side_rows_for_test(side_rows());
    executor.set_side_rows_behind_for_test(behind);
    (fixture, executor)
}

fn greedy(
    executor: &mut AdapterModelStepExecutor,
    slot: RequestSlotId,
    token: u32,
    position: u64,
) -> RowPick {
    match executor
        .decode_greedy(slot, token, position)
        .expect("a greedy step")
    {
        DecodedRow::Pick(pick) => pick,
        _ => panic!("a marked seat was not answered its pick"),
    }
}

/// Whether the last side rows the executor's workspace staged on the fixture hold `key`'s rows.
fn staged_holds(executor: &AdapterModelStepExecutor, key: SideRowKey) -> bool {
    fixture::staged_side_rows(executor.workspace_model_for_test())
        .is_some_and(|staged| staged.row_of(key).is_some())
}

/// **A model whose steps read side rows chains its rounds, each given the pick just collected, and answers the
/// unchained road's picks** (ABI 44 beside ABI 78): one seat over thirty steps, another seat's prompt chunk every
/// seventh step (a word that settles the chain). After every chained word the round after is in flight at the next
/// position, its side rows were the last staged (the seat at that position, given the word's pick), and the seat's
/// n-gram record stands past it, committed with its enqueue; no position is stepped twice.
///
/// **ABI 79**: the same thirty steps with the round after enqueued before the round is collected, reading its tokens on
/// the device, and its side rows staged behind its ticket once the round before it is collected: the picks are the
/// unchained road's, every round after a chained word was staged behind the ticket left in flight, and the records
/// stand as on the given road.
///
/// **Mutation caught.** The round after enqueued reading the device's pick (`CHAINED_TOKEN_PREVIOUS_PICK`) with no
/// stage: the staged keys are the word's own step, not the next one; the records committed only at collect: the
/// record stands one position short of the step in flight; the behind stage keyed by the round's own picks instead of
/// the round after's positions: the staged keys miss the next position.
#[test]
fn a_side_reading_model_chains_given_its_picks_and_answers_the_unchained_picks() {
    let slot = RequestSlotId::new(0);
    let other = RequestSlotId::new(1);
    let mut runs = Vec::new();
    for (chained, behind) in [(false, false), (true, false), (true, true)] {
        let (fixture, mut executor) = side_reading(2, chained, behind);
        executor.open_request(slot, false);
        executor.select_row_argmax(slot, true);
        executor.open_request(other, false);
        assert_eq!(executor.reserve_seat(other, 64).expect("an answer"), None);
        let mut token = 3_u32;
        let mut prompt_at = 0_u64;
        let mut run = Vec::new();
        for position in 0_u64..30 {
            let pick = greedy(&mut executor, slot, token, position);
            run.push((pick.token, pick.candidates, pick.value.to_bits()));
            token = pick.token;
            if position % 7 == 6 {
                executor
                    .prefill(other, &[1, 2], prompt_at, false)
                    .expect("another seat's prompt chunk");
                prompt_at += 2;
                if chained {
                    assert_eq!(executor.chain_in_flight(), None, "the prefill settled it");
                    assert!(executor.stands_ahead(slot), "the settled step was adopted");
                }
                continue;
            }
            if chained {
                assert_eq!(executor.chain_in_flight(), Some(position + 1));
                let next = SideRowKey {
                    slot: slot.get(),
                    token: pick.token,
                    position: position + 1,
                };
                let own = SideRowKey {
                    slot: slot.get(),
                    token,
                    position,
                };
                assert!(
                    staged_holds(&executor, next),
                    "the round after was staged given the pick"
                );
                assert!(
                    position == 0 || !staged_holds(&executor, own) || own == next,
                    "the last stage is the round after's alone"
                );
                assert_eq!(executor.side_record_next(slot), Some(position + 2));
                let staged_behind = fixture::staged_behind(executor.workspace_model_for_test());
                // the first word after a settle runs its step alone, given its token; every word after it stages behind
                if behind && position % 7 != 0 {
                    assert_eq!(
                        staged_behind.last().copied(),
                        executor.chain_ticket_for_test(),
                        "the round after was staged behind the ticket in flight"
                    );
                } else if !behind {
                    assert!(
                        staged_behind.is_empty(),
                        "nothing is staged behind on the given road"
                    );
                }
            } else {
                assert_eq!(executor.chain_in_flight(), None);
                assert_eq!(executor.side_record_next(slot), Some(position + 1));
            }
        }
        let positions: Vec<u64> = fixture::batched_steps()
            .iter()
            .flatten()
            .filter(|(at, _, _)| *at == 0)
            .map(|(_, _, position)| *position)
            .collect();
        let mut unique = positions.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(
            unique.len(),
            positions.len(),
            "a position stepped twice: {positions:?}"
        );
        runs.push(run);
        drop(executor);
        drop(fixture);
    }
    assert_eq!(
        runs[0], runs[1],
        "the chained picks are the unchained picks"
    );
    assert_eq!(
        runs[0], runs[2],
        "the picks chained behind are the unchained picks"
    );
}
