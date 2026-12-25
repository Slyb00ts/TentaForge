// =============================================================================
// File: chained_side_rows.rs
// Description: ABI 44 group 41 (chained steps, greedy or drawn) beside ABI 78 group 50 (step side rows): a model whose steps
//              read side rows chains each round given the picks the host has just collected, its side rows staged
//              before every call; a prompt chunk run (ABI 72) reads the side rows of the chunks after it ahead while it
//              runs. Fixture only, no card.
// =============================================================================

use super::*;
use crate::execute::DecodedRow;
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SideRowKey};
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
    side_reading_with(seats, chained, behind, Behaviour::conforming())
}

/// [`side_reading`] over the fixture's `behaviour`.
fn side_reading_with(
    seats: u32,
    chained: bool,
    behind: bool,
    behaviour: Behaviour,
) -> (ConformingFixture, AdapterModelStepExecutor) {
    let mut behaviour = behaviour;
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

/// **A client that draws rides a side-reading model's chain as a greedy one does** (ABI 70 beside ABI 78 and 79): two
/// seats, one drawing and one greedy, over thirty rounds of the pair, the drawing seat alone and the greedy one alone.
/// Every pick is the unchained road's, the round after is in flight behind every chained round, and the model is never
/// read as one that draws nothing in the chain.
///
/// **Mutation caught.** A drawing seat's live entry refused (`!entry.sampled`): the round settles and no round is in
/// flight; the round after enqueued with no draw, given its tokens or reading them on the device: its picks are greedy
/// ones.
#[test]
fn a_side_reading_round_that_draws_chains_and_answers_the_unchained_picks() {
    use crate::execute::SampledSeat;
    let slots = [RequestSlotId::new(0), RequestSlotId::new(1)];
    let drawing_with = |seed: u64| SampledSeat {
        draw: tenta_request_runtime::sample::DeviceDraw {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed,
        },
        offset: 0,
    };
    // a seed whose twenty draws meet no row of the fixture with a `NaN` in it: such a row draws no token and ends the seat
    let drawing = (0..100_000)
        .map(drawing_with)
        .find(|drawing| {
            let mut token = 3;
            (0..20).all(|position| {
                let row = expected_row(VOCAB, slots[0].get(), token, position);
                token = SampledPickRepr::of_row(&row, &drawing.params(position)).token;
                token != SampledPickRepr::NONE_TOKEN
            })
        })
        .expect("a seed of twenty tokens");
    let mut runs = Vec::new();
    for (chained, behind) in [(false, false), (true, false), (true, true)] {
        let (fixture, mut executor) = side_reading(2, chained, behind);
        for slot in slots {
            executor.open_request(slot, false);
        }
        executor.select_sampled_picks(slots[0], Some(drawing));
        executor.select_row_argmax(slots[1], true);
        let mut state = [(3_u32, 0_u64), (4_u32, 0_u64)];
        let mut run = Vec::new();
        let mut rode = 0;
        for round in 0..30_usize {
            // rounds of both, then of the drawing seat alone, then of the greedy one alone
            let named: &[usize] = match round / 10 {
                0 => &[0, 1],
                1 => &[0],
                _ => &[1],
            };
            let steps: Vec<BatchedStep> = named
                .iter()
                .map(|seat| BatchedStep {
                    slot: slots[*seat],
                    token: state[*seat].0,
                    position: state[*seat].1,
                })
                .collect();
            if steps.len() > 1 {
                executor.decode_batched(&steps).expect("the batch");
            }
            for (seat, step) in named.iter().zip(&steps) {
                let token = if *seat == 0 {
                    match executor
                        .decode_sampled(step.slot, step.token, step.position)
                        .expect("a drawn step")
                    {
                        DecodedRow::Sampled(pick) => {
                            run.push((pick.token, pick.candidates, pick.draws));
                            pick.token
                        }
                        other => panic!("a drawing seat was answered {other:?}"),
                    }
                } else {
                    let pick = greedy(&mut executor, step.slot, step.token, step.position);
                    run.push((pick.token, pick.candidates, pick.value.to_bits()));
                    pick.token
                };
                state[*seat] = (token, step.position + 1);
            }
            rode += usize::from(executor.chain_in_flight().is_some());
        }
        assert_eq!(rode, if chained { 30 } else { 0 }, "rounds with one behind");
        if chained {
            assert_eq!(executor.chained_sampled_discovery(), Some(true));
        }
        runs.push(run);
        drop(executor);
        drop(fixture);
    }
    assert_eq!(runs[0], runs[1], "the chained picks, given their tokens");
    assert_eq!(runs[0], runs[2], "the picks chained behind");
}

/// **A side-reading round of a pick with no candidate stages the keys of the seats whose picks choose a token, and a
/// round none of whose picks does poisons its seats** (the review of `9edf74d9b`): seat 0's rows masked from position 6
/// (ABI 85: word zero at negative infinity, nothing else a number), seat 1's plain. On the given road and behind the
/// ticket (ABI 79), the round that answers seat 0's pick with no candidate stages exactly the production key set of the
/// round after, the keys of the picks `GreedyPickRepr::chosen` reads as a token (seat 1's alone, never seat 0 at word
/// zero), and seat 1 answers the unchained road's picks. Then one seat alone behind the ticket: its masked round stages
/// no key, the round after it ran on the device on word zero and is discarded, and the seat's next step refuses as a poisoned seat.
///
/// **Mutation caught.** Keying the round after by the pick's token word (`pick.token` beside no candidate): seat 0's key
/// at word zero is staged. No poison where no key is left: the lone seat's next step is refused by the device (its
/// position already folded) instead of as a poisoned seat.
#[test]
fn a_side_round_with_no_candidate_stages_the_chosen_keys_and_a_round_of_none_poisons() {
    let masked = RequestSlotId::new(0);
    let plain = RequestSlotId::new(1);
    let masked_from = 6_u64;
    let behaviour = || {
        let mut behaviour = Behaviour::conforming();
        behaviour.nan_rows_of_seat = Some((masked.get(), masked_from));
        behaviour.nan_rows_keep_a_masked_word = true;
        behaviour
    };
    let mut runs = Vec::new();
    for (chained, behind) in [(false, false), (true, false), (true, true)] {
        let (fixture, mut executor) = side_reading_with(2, chained, behind, behaviour());
        for slot in [masked, plain] {
            executor.open_request(slot, false);
            executor.select_row_argmax(slot, true);
        }
        let mut state = [Some((3_u32, 0_u64)), Some((4_u32, 0_u64))];
        let mut run = Vec::new();
        let mut checked = false;
        for _round in 0..12 {
            let steps: Vec<BatchedStep> = [masked, plain]
                .iter()
                .zip(&state)
                .filter_map(|(slot, next)| {
                    next.map(|(token, position)| BatchedStep {
                        slot: *slot,
                        token,
                        position,
                    })
                })
                .collect();
            executor.decode_batched(&steps).expect("the batch");
            // the round after as the batch left it in flight, before a word of a seat it does not carry settles it
            let after = executor.chain_in_flight();
            let mut staged: Vec<SideRowKey> =
                fixture::staged_side_rows(executor.workspace_model_for_test())
                    .map(|staged| staged.keys().to_vec())
                    .unwrap_or_default();
            let mut picks = Vec::new();
            for step in &steps {
                let pick = greedy(&mut executor, step.slot, step.token, step.position);
                picks.push((*step, pick));
            }
            if chained && steps.len() == 2 && after.is_some() {
                // the production key set of the round after: each step's next position, given its pick where the pick
                // chooses a token
                let mut expected: Vec<SideRowKey> = picks
                    .iter()
                    .filter_map(|(step, pick)| {
                        GreedyPickRepr {
                            token: pick.token,
                            candidates: pick.candidates,
                            value: pick.value.to_bits(),
                            reserved: 0,
                        }
                        .chosen()
                        .map(|token| SideRowKey {
                            slot: step.slot.get(),
                            token,
                            position: step.position + 1,
                        })
                    })
                    .collect();
                expected.sort_by_key(|key| (key.slot, key.position, key.token));
                staged.sort_by_key(|key| (key.slot, key.position, key.token));
                staged.dedup();
                assert_eq!(staged, expected, "the round after's keys");
                checked |= picks.iter().any(|(_, pick)| pick.candidates == 0);
            }
            for (step, pick) in picks {
                if pick.candidates == 0 {
                    assert_eq!(step.slot, masked, "another seat's row was masked");
                    executor.release_seat(step.slot).expect("released");
                    state[0] = None;
                } else {
                    if step.slot == plain {
                        run.push((pick.token, pick.candidates, pick.value.to_bits()));
                    }
                    state[step.slot.get() as usize] = Some((pick.token, step.position + 1));
                }
            }
        }
        assert!(
            !chained || checked,
            "no masked round's stage was checked, so this says nothing"
        );
        assert!(state[0].is_none(), "the masked seat never ended");
        runs.push(run);
        drop(executor);
        drop(fixture);
    }
    assert_eq!(runs[0], runs[1], "the plain seat's chained picks");
    assert_eq!(runs[0], runs[2], "the plain seat's picks chained behind");

    // one seat alone behind the ticket: a round of no candidate leaves no key, and the seat is poisoned
    let (fixture, mut executor) = side_reading_with(2, true, true, behaviour());
    executor.open_request(masked, false);
    executor.select_row_argmax(masked, true);
    let mut token = 3_u32;
    let mut ended = false;
    for position in 0_u64..=masked_from {
        let pick = greedy(&mut executor, masked, token, position);
        if pick.candidates == 0 {
            assert_eq!(position, masked_from, "the masked row");
            assert_eq!(
                executor.chain_in_flight(),
                None,
                "no round stands behind it"
            );
            let refused = executor
                .decode_greedy(masked, 0, position + 1)
                .expect_err("the seat behind a pick that chooses no token stepped again");
            assert!(
                format!("{refused:?}").contains("release it"),
                "refused as a poisoned seat: {refused:?}"
            );
            ended = true;
            break;
        }
        token = pick.token;
    }
    assert!(ended, "the masked row never came");
    executor.release_seat(masked).expect("released");
    drop(executor);
    drop(fixture);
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

/// **A prompt's chunk beside decoders whose side rows lie on a disk answers as a pass cut before its first layer**: the
/// device is not called, the seat's record stands where it stood, and the same chunk offered again is written once its
/// rows are here, each read once.
///
/// **Mutation caught.** The chunk staged at its first offer: the call waits for the table, which is let go only behind it
/// (the test hangs).
#[test]
fn a_chunk_whose_side_rows_are_on_their_way_is_offered_again() {
    use crate::execute::PrefillCut;
    /// A table on a disk that gives its rows once it is let go.
    struct Disk(
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<usize>,
    );
    impl tenta_ngram::TableRows for Disk {
        fn read_rows(
            &mut self,
            indices: &[u64],
            _row_bytes: usize,
            into: &mut [u8],
        ) -> std::io::Result<()> {
            self.0.recv().expect("let go");
            self.1.send(indices.len()).expect("counted");
            into.fill(0);
            Ok(())
        }
        fn reads_a_disk(&self) -> bool {
            true
        }
    }
    let slot = RequestSlotId::new(0);
    let (_fixture, mut executor) = side_reading(1, false, false);
    let (go, gone) = std::sync::mpsc::channel();
    let (counted, reads) = std::sync::mpsc::channel();
    let side = side_rows_over(Box::new(Disk(gone, counted)));
    let heads = side.heads() as usize;
    executor.set_side_rows_for_test(side);
    executor.open_request(slot, false);
    assert_eq!(executor.reserve_seat(slot, 64).expect("an answer"), None);
    let chunk = [crate::execute::PrefillChunk {
        slot,
        first_position: 0,
        tokens: vec![1, 2, 3],
        decides: false,
        prompt_end: 8,
    }];
    for _offer in 0..3 {
        let answer = executor.prepare_prefill_cut(&chunk, 40).expect("an answer");
        assert_eq!(answer, PrefillCut::Cut);
        assert_ne!(
            executor.side_record_next(slot),
            Some(3),
            "nothing was written"
        );
    }
    go.send(()).expect("the disk answers");
    let written = (0..1_000)
        .map(|_| executor.prepare_prefill_cut(&chunk, 40).expect("an answer"))
        .find(|answer| *answer != PrefillCut::Cut);
    assert_eq!(written, Some(PrefillCut::Held(1)));
    assert_eq!(executor.side_record_next(slot), Some(3));
    assert_eq!(reads.try_iter().collect::<Vec<_>>(), vec![3 * heads]);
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
