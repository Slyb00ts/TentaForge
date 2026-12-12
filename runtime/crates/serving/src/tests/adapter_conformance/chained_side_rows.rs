// =============================================================================
// File: chained_side_rows.rs
// Description: ABI 44 group 41 (chained greedy steps) beside ABI 78 group 50 (step side rows): a model whose steps
//              read side rows chains each round given the picks the host has just collected, its side rows staged
//              before every call; a prompt chunk run (ABI 72) reads the side rows of the chunks after it ahead while it
//              runs. Fixture only, no card.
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
    side_rows_over(Box::new(ZeroTable))
}

/// The release fixture's side rows read from `table`.
fn side_rows_over(table: Box<dyn tenta_ngram::TableRows>) -> NgramSideRows {
    use tenta_model_formats::qwen4exp_fixture::{EOS, RELEASE_TABLE_WIDTH, release_table_config};
    let hash = tenta_ngram::NgramHash::derive(&release_table_config(), EOS).expect("derive");
    let gather = tenta_ngram::NgramGather::new(
        hash,
        tenta_ngram::RowEncoding::Iq4Nl,
        RELEASE_TABLE_WIDTH as usize,
    )
    .expect("gather");
    NgramSideRows::new(gather, table)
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

/// **A table that records the thread each read ran on**, its rows zeros: a read ahead runs on its own thread.
struct ThreadedReads(std::sync::Arc<std::sync::Mutex<Vec<ThreadedRead>>>);

/// One read of [`ThreadedReads`]: the thread's name and the rows read.
type ThreadedRead = (Option<String>, usize);

impl tenta_ngram::TableRows for ThreadedReads {
    fn read_rows(
        &mut self,
        indices: &[u64],
        _row_bytes: usize,
        into: &mut [u8],
    ) -> std::io::Result<()> {
        self.0.lock().expect("the record").push((
            std::thread::current().name().map(str::to_owned),
            indices.len(),
        ));
        into.fill(0);
        Ok(())
    }
}

/// **A prompt chunk run reads the side rows of the chunks after it ahead, and the next run takes them** (ABI 72 beside
/// ABI 78): the first run's rows are read before its word, the next run's on the read-ahead thread while the first runs,
/// and the next run's word reads none of its own again; every run's payload is what crossed before (the staged keys
/// are the run's), and the seat's record stands at the end of each run.
///
/// **Mutation caught.** No read ahead (`chunk_run_call` not handed the chunks after it): the second run reads its rows
/// before its word; a read ahead planned over the committed record instead of the run's end: it is refused (the seat
/// does not stand there yet) and the second run reads them again.
#[test]
fn a_chunk_run_reads_the_side_rows_of_the_chunks_after_it_ahead() {
    let slot = RequestSlotId::new(0);
    let (_fixture, mut executor) = side_reading(1, false, false);
    let reads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let side = side_rows_over(Box::new(ThreadedReads(std::sync::Arc::clone(&reads))));
    let heads = side.heads() as usize;
    executor.set_side_rows_for_test(side);
    executor.open_request(slot, false);
    assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    let chunk = |first: u64, length: u64, decides: bool| crate::execute::PrefillChunk {
        slot,
        first_position: first,
        tokens: (first..first + length)
            .map(|at| (at % 7) as u32 + 1)
            .collect(),
        decides,
        prompt_end: 8,
    };
    let first = [chunk(0, 2, false), chunk(2, 2, false)];
    let second = [chunk(4, 2, false), chunk(6, 2, true)];
    assert!(executor.runs_chunk_runs(), "the fixture runs chunk runs");
    assert_eq!(
        executor
            .prepare_chunk_run(&first, &second)
            .expect("the first run"),
        2
    );
    assert_eq!(executor.side_record_next(slot), Some(4));
    for held in &first {
        executor
            .prefill(slot, &held.tokens, held.first_position, false)
            .expect("the first run's chunk taken");
    }
    assert_eq!(
        executor
            .prepare_chunk_run(&second, &[])
            .expect("the second run"),
        2
    );
    assert!(staged_holds(
        &executor,
        SideRowKey {
            slot: slot.get(),
            token: second[1].tokens[1],
            position: 7,
        }
    ));
    assert_eq!(executor.side_record_next(slot), Some(8));
    let reads = reads.lock().expect("the record").clone();
    let threads: Vec<(bool, usize)> = reads
        .iter()
        .map(|(name, rows)| (name.as_deref() == Some("side-rows-ahead"), *rows))
        .collect();
    assert_eq!(
        threads,
        vec![(false, 4 * heads), (true, 4 * heads)],
        "the first run's rows before its word, the second's ahead, and nothing again"
    );
}

/// **A table whose row `r` is its index's bytes over and over**, recording the thread each read ran on: a payload equal
/// to another names the same table rows in the same order.
struct IndexedReads(std::sync::Arc<std::sync::Mutex<Vec<ThreadedRead>>>);

impl tenta_ngram::TableRows for IndexedReads {
    fn read_rows(
        &mut self,
        indices: &[u64],
        row_bytes: usize,
        into: &mut [u8],
    ) -> std::io::Result<()> {
        self.0.lock().expect("the record").push((
            std::thread::current().name().map(str::to_owned),
            indices.len(),
        ));
        for (index, row) in indices.iter().zip(into.chunks_exact_mut(row_bytes)) {
            for (at, byte) in row.iter_mut().enumerate() {
                *byte = index.to_le_bytes()[at % 8];
            }
        }
        Ok(())
    }
}

/// **A prompt run nobody read ahead is cut at its head, and the two words stage the serial road's rows** (ABI 72
/// beside ABI 78, `tenta_pool_runtime::side_rows::run_head`): an eight-chunk run offered with nothing read ahead runs
/// its head's chunks alone, their rows read before the word, while the rest's rows are read on the reader thread; the
/// rest's run then reads none of its own again. The two payloads, joined, are byte for byte the one payload the whole
/// run stages on the serial road, and the seat's n-gram record stands at the prompt's end.
///
/// **Mutation caught.** No cut (`side_run_head` answering the whole run): the first word carries every chunk and its
/// rows are all read on the loop; the rest not read ahead: the second run reads its rows on the loop; the rest read ahead
/// over the committed record: refused, and read on the loop.
#[test]
fn a_run_nobody_read_ahead_is_cut_at_its_head_and_stages_the_serial_rows() {
    let slot = RequestSlotId::new(0);
    let (_fixture, mut executor) = side_reading(1, false, false);
    let reads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let side = side_rows_over(Box::new(IndexedReads(std::sync::Arc::clone(&reads))));
    let heads = side.heads() as usize;
    executor.set_side_rows_for_test(side);
    executor.open_request(slot, false);
    assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    let chunks: Vec<crate::execute::PrefillChunk> = (0_u64..8)
        .map(|at| crate::execute::PrefillChunk {
            slot,
            first_position: 2 * at,
            tokens: (2 * at..2 * at + 2).map(|p| (p % 7) as u32 + 1).collect(),
            decides: at == 7,
            prompt_end: 16,
        })
        .collect();
    // a host that reads slowly beside its passes (the Apple GPU's share, 0.17): a fast one is never cut
    executor.set_read_per_pass_for_test(0.25);
    let head = tenta_pool_runtime::side_rows::run_head(&[2; 8], 0, Some(0.25));
    assert!((2..8).contains(&head), "the run is cut: head {head}");
    assert_eq!(
        executor.prepare_chunk_run(&chunks, &[]).expect("the head"),
        head,
        "the head's chunks alone"
    );
    let first =
        fixture::staged_side_rows(executor.workspace_model_for_test()).expect("the head's rows");
    assert_eq!(executor.side_record_next(slot), Some(2 * head as u64));
    for held in &chunks[..head] {
        executor
            .prefill(slot, &held.tokens, held.first_position, false)
            .expect("the head's chunk taken");
    }
    assert_eq!(
        executor
            .prepare_chunk_run(&chunks[head..], &[])
            .expect("the rest"),
        8 - head,
        "the rest, read ahead whole, is one word"
    );
    let second =
        fixture::staged_side_rows(executor.workspace_model_for_test()).expect("the rest's rows");
    assert_eq!(executor.side_record_next(slot), Some(16));
    // the serial road: the whole run staged before one word
    let mut serial = side_rows_over(Box::new(IndexedReads(std::sync::Arc::default())));
    let keyed: Vec<Vec<SideRowKey>> = chunks
        .iter()
        .map(|chunk| {
            chunk
                .tokens
                .iter()
                .zip(chunk.first_position..)
                .map(|(token, position)| SideRowKey {
                    slot: slot.get(),
                    token: *token,
                    position,
                })
                .collect()
        })
        .collect();
    let views: Vec<&[SideRowKey]> = keyed.iter().map(Vec::as_slice).collect();
    let whole = serial.stage_run(&views).expect("the serial run");
    let mut joined = first.bytes().to_vec();
    joined.extend_from_slice(second.bytes());
    assert_eq!(
        joined,
        whole.rows.bytes(),
        "byte for byte the serial road's rows"
    );
    let mut keys = first.keys().to_vec();
    keys.extend_from_slice(second.keys());
    assert_eq!(keys, whole.rows.keys());
    let threads: Vec<(bool, usize)> = reads
        .lock()
        .expect("the record")
        .iter()
        .map(|(name, rows)| (name.as_deref() == Some("side-rows-ahead"), *rows))
        .collect();
    assert_eq!(
        threads,
        vec![(false, 2 * head * heads), (true, 2 * (8 - head) * heads)],
        "the head's rows before its word, the rest's on the reader, and nothing again"
    );
}

/// **A model whose steps read side rows is verified only where its plan answered verify lanes** (group 22 beside ABI 78):
/// the conforming fixture declares group 22 for its whole device and answers no `verify-lanes` row, so a side-reading
/// model it serves does not speculate, while a plain model on it still verifies; a plan that answers lanes (NVIDIA's
/// `Stream` engine) verifies, and zero lanes or no group 22 never do. Qwen4-35B-A3B's default start speculated on the
/// Apple GPU, whose Stream program refuses a verify, and on AMD, whose verify answered other text than speculation off.
///
/// **Mutation caught.** `side_reading_model_verifies` answering `verify_offered` (the rule before this test): the
/// side-reading fixture verifies and a lane-less plan is offered group 22.
#[test]
fn a_side_reading_model_verifies_only_where_its_plan_answers_verify_lanes() {
    use crate::execute::side_reading_model_verifies;
    {
        // (one fixture at a time: the conforming fixture is one process-wide plugin)
        let (_fixture, plain, _binding) = create_model_bound_executor(8);
        assert!(
            plain.verifies_rows(),
            "the conforming fixture declares group 22"
        );
    }
    let (_fixture, executor) = side_reading(2, false, false);
    assert!(
        !executor.verifies_rows(),
        "a side-reading model whose plan answers no verify lanes is not verified"
    );
    assert!(side_reading_model_verifies(true, Some(8)));
    assert!(!side_reading_model_verifies(true, None));
    assert!(!side_reading_model_verifies(true, Some(0)));
    assert!(!side_reading_model_verifies(false, Some(8)));
}
