// =============================================================================
// File: tests/mixed_rounds.rs
// Description: Mixed rounds (TF-P02-128, ADR-0062 slice S2): every ready decode row rides the
//              round's prefill call as a one-token chunk, the decode seats advance during the
//              prefill window without decode rounds of their own, and every answer, chunk and
//              region is the one today's round gives.
// Example: cargo test -p tenta-serving mixed_rounds
// =============================================================================

//! The scripted executor defines a one-token chunk of its batched prefill to answer exactly the
//! row its decode step answers ([`super::ScriptedSteps::mixing_decode_rows`]); a real backend must
//! prove that on its hardware before `tenta` declares it (ADR-0062, "The bit-for-bit proof"). What
//! these tests hold is the host's road: which rows ride, which chunks fill the call, that a seat
//! never moves on the device without its flow, and that nothing an answer shows changes.

use super::{
    ConcurrentWorld, SCRIPT_END_OF_SEQUENCE, ScriptedSteps, StepKind, credential, region_of,
};
use crate::concurrent::{MixedRounds, PREFILL_STARVATION_SLICES, Turn};
use crate::fixture::MODEL;
use crate::ports::PromptTurn;
use crate::request::ServingRequest;
use std::time::Duration;

/// A prompt of `words` repetitions: the fixture encodes a byte a token and cuts chunks of 128.
fn prompt_of(words: usize) -> ServingRequest {
    let content = "Witaj ".repeat(words);
    ServingRequest::generation(credential(), MODEL, vec![PromptTurn::of("user", &content)])
}

/// The executor's prefill chunks of `seat`, in the order they ran.
fn chunks_of(steps: &ScriptedSteps, seat: u32) -> Vec<(u64, usize, bool)> {
    steps
        .order
        .iter()
        .filter(|(_, kind)| *kind == StepKind::Prefill)
        .zip(&steps.prefilled)
        .filter(|((held, _), _)| *held == seat)
        .map(|(_, chunk)| *chunk)
        .collect()
}

/// What one run of a mixed-rounds world shows.
#[derive(Debug)]
struct Run {
    /// Every answer's committed tokens, in request order.
    answers: Vec<Vec<u32>>,
    /// Every seat's prefill chunks.
    chunks: Vec<Vec<(u64, usize, bool)>>,
    /// What every seat's region holds.
    regions: Vec<Vec<u32>>,
    /// Every mixed call: its chunks and its riding steps.
    mixed_calls: Vec<super::MixedCall>,
    /// Every ordinary batched prefill call.
    prefill_calls: Vec<Vec<(u32, u64, usize, bool)>>,
    /// Every batched decode offered: a decode round of its own.
    offered: Vec<Vec<(u32, u32, u64)>>,
    /// Decode rounds dispatched on their own while a prompt was still being written.
    decode_rounds_in_prefill: usize,
    /// Decode steps that took a row a mixed call held.
    taken: usize,
    /// The driver's counts.
    counts: crate::concurrent::MixedRoundCounts,
    /// For every prompt, in seating order: the device passes (prefill calls, mixed or not, and
    /// decode rounds of their own) that ran before it committed its first token.
    first_token_passes: Vec<usize>,
}

/// How a run is set up.
#[derive(Clone, Copy)]
struct Setup {
    /// Seats decoding before the prompts arrive.
    decoders: usize,
    /// The prompts, in words, seated once the decoders decode.
    prompts: &'static [usize],
    /// Mixed rounds, or today's round.
    mixed: Option<MixedRounds>,
    /// The rows a call may carry (zero: one chunk's width).
    call_rows: usize,
    /// The prefill slice.
    slice: Duration,
    /// The riding rows answer another token (the mutation).
    wrongly: bool,
    /// How long every prefill chunk takes on the scripted device.
    pause: Duration,
}

impl Setup {
    const fn new(decoders: usize, prompts: &'static [usize], mixed: Option<MixedRounds>) -> Self {
        Self {
            decoders,
            prompts,
            mixed,
            call_rows: 0,
            slice: Duration::ZERO,
            wrongly: false,
            pause: Duration::ZERO,
        }
    }
}

const ON: Option<MixedRounds> = Some(MixedRounds::whole(512));

/// Seats `setup.decoders` short requests, steps until each decodes, then seats the prompts and
/// drains; answers what the executor saw.
fn run(setup: Setup) -> Run {
    let seats = setup.decoders + setup.prompts.len();
    let scripts: Vec<Vec<u32>> = (0..seats)
        .map(|seat| {
            let mut script: Vec<u32> = (0..20).map(|step| ((seat + step) % 2) as u32).collect();
            script.push(SCRIPT_END_OF_SEQUENCE);
            script
        })
        .collect();
    let mut steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .forming_rounds()
        .packing_prefill()
        .pausing_prefill(setup.pause)
        // slices timed by what the chunks took, not by the machine's load (the flake of 2026-11-17)
        .on_virtual_time()
        .strictly();
    steps = if setup.wrongly {
        steps.mixing_decode_rows_wrongly()
    } else {
        steps.mixing_decode_rows()
    };
    let mut world =
        ConcurrentWorld::wide(steps, true, u32::try_from(seats).expect("seats")).expect("a world");
    world.serving.set_prefill_slice(setup.slice);
    world.serving.set_rules(&crate::concurrent::BackendRules {
        prefill_call_rows: setup.call_rows,
        mixed: setup.mixed,
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    for seat in 0..setup.decoders {
        world
            .seat(&prompt_of(1))
            .unwrap_or_else(|refusal| panic!("decoder {seat}: {refusal:?}"));
    }
    // Until every decoder has committed a token or two: the prompts then meet seats decoding.
    for _ in 0..(4 * setup.decoders) {
        world.advance().expect("a decoder's turn");
    }
    for (index, words) in setup.prompts.iter().enumerate() {
        world
            .seat(&prompt_of(*words))
            .unwrap_or_else(|refusal| panic!("prompt {index}: {refusal:?}"));
    }
    let mut decode_rounds_in_prefill = 0;
    let prompt_slots: Vec<u32> = (setup.decoders..seats).map(|seat| seat as u32).collect();
    let mut first_token_passes: Vec<Option<usize>> = vec![None; prompt_slots.len()];
    for _ in 0..10_000 {
        let prefilling = world
            .serving
            .seat_progress()
            .iter()
            .any(|seat| seat.prefilling);
        let offers = world.steps.borrow().offered.len();
        let turn = world.advance().expect("a turn");
        if prefilling && world.steps.borrow().offered.len() > offers {
            decode_rounds_in_prefill += 1;
        }
        let passes = {
            let steps = world.steps.borrow();
            steps.prefill_calls.len() + steps.mixed_calls.len() + steps.offered.len()
        };
        for progress in world.serving.seat_progress() {
            if let Some(at) = prompt_slots
                .iter()
                .position(|slot| *slot == progress.slot.get())
                && progress.generated_tokens > 0
                && first_token_passes[at].is_none()
            {
                first_token_passes[at] = Some(passes);
            }
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers = world.serving.take_answers();
    assert!(world.serving.take_failures().is_empty(), "a request failed");
    assert_eq!(answers.len(), seats, "every request finishes");
    answers.sort_by_key(|answer| answer.request().get());
    let counts = world.serving.mixed_round_counts();
    let steps = world.steps.borrow();
    assert!(steps.mixed_held.is_empty(), "a riding row was never taken");
    assert_eq!(
        steps.mixed_over_held, 0,
        "a boundary came before a riding row was claimed"
    );
    Run {
        answers: answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
        chunks: (0..seats as u32)
            .map(|seat| chunks_of(&steps, seat))
            .collect(),
        regions: (0..seats as u32)
            .map(|seat| region_of(&steps, seat))
            .collect(),
        mixed_calls: steps.mixed_calls.clone(),
        prefill_calls: steps.prefill_calls.clone(),
        offered: steps.offered.clone(),
        decode_rounds_in_prefill,
        taken: steps.mixed_taken,
        counts,
        first_token_passes: first_token_passes
            .into_iter()
            .map(|passes| passes.unwrap_or(usize::MAX))
            .collect(),
    }
}

/// **During the prefill window every decode row rides the round's prefill call**, so the decoding
/// seats advance in the prompt passes and the decode rounds of their own during the window fall to
/// none; every answer, every chunk and every region is today's.
///
/// **Mutation.** Leave the riding seats out of the round that follows (drop `mixed_riding` from
/// the offer block in `advance_once`): the next boundary comes before they claim their rows, the
/// mixed call is refused for rows still held and a request fails; or gather the riding steps
/// without the seats that are ready (`ready()` dropped): a seat still prefilling rides and the
/// strict fixture refuses its write.
#[test]
fn decode_rows_ride_the_prefill_calls_and_no_answer_changes() {
    let today = run(Setup::new(3, &[70, 70], None));
    let mixed = run(Setup::new(3, &[70, 70], ON));
    assert!(
        today.mixed_calls.is_empty(),
        "today's round made a mixed call"
    );
    assert!(
        today.decode_rounds_in_prefill >= 3,
        "too few decode rounds inside today's prefill window to test the rule: {}",
        today.decode_rounds_in_prefill
    );
    assert!(!mixed.mixed_calls.is_empty(), "no decode row rode a call");
    assert!(
        mixed.decode_rounds_in_prefill < today.decode_rounds_in_prefill,
        "the decode rounds inside the prefill window did not drop: {} against {}",
        mixed.decode_rounds_in_prefill,
        today.decode_rounds_in_prefill
    );
    assert_eq!(
        mixed.decode_rounds_in_prefill, 0,
        "a decode round of its own ran beside a prompt still being written"
    );
    assert!(mixed.offered.len() < today.offered.len());
    let rode: usize = mixed.mixed_calls.iter().map(|(_, steps)| steps.len()).sum();
    assert_eq!(rode, mixed.taken, "a riding row was not the step's row");
    assert_eq!(mixed.counts.rounds as usize, mixed.mixed_calls.len());
    assert_eq!(mixed.counts.rows as usize, rode);
    assert_eq!(
        mixed.counts.chunks as usize,
        mixed
            .mixed_calls
            .iter()
            .map(|(chunks, _)| chunks.len())
            .sum::<usize>()
    );
    for (chunks, steps) in &mixed.mixed_calls {
        assert!(!chunks.is_empty() && !steps.is_empty());
        // a riding step is a seat's next position, one a seat, never a prompt chunk's seat
        let mut seats: Vec<u32> = chunks
            .iter()
            .map(|(seat, ..)| *seat)
            .chain(steps.iter().map(|(seat, ..)| *seat))
            .collect();
        let named = seats.len();
        seats.sort_unstable();
        seats.dedup();
        assert_eq!(seats.len(), named, "a seat named twice in one call");
    }
    assert_eq!(mixed.answers, today.answers, "mixing changed an answer");
    assert_eq!(
        mixed.chunks, today.chunks,
        "mixing moved where a prompt is cut"
    );
    assert_eq!(
        mixed.regions, today.regions,
        "mixing changed what a seat holds"
    );
}

/// **A decode row that does not answer its step's bits changes an answer, and the comparison
/// above sees it**: the scripted backend's riding rows answer the next token over.
#[test]
fn a_riding_row_that_is_not_the_step_changes_an_answer() {
    let today = run(Setup::new(3, &[70, 70], None));
    let wrong = run(Setup {
        wrongly: true,
        ..Setup::new(3, &[70, 70], ON)
    });
    assert!(wrong.taken > 0, "no row rode");
    assert_ne!(
        wrong.answers, today.answers,
        "a wrong riding row went unseen by the answers"
    );
}

/// **With no declaration the round is exactly today's**, on a backend that could mix: the same
/// calls, the same offers, the same answers as one that cannot.
///
/// **Mutation.** Mix whatever `set_rules` says (drop the `self.mixed` test in
/// `mixed_turn`): mixed calls appear and this fails.
#[test]
fn without_a_declaration_the_round_is_todays() {
    let off = run(Setup::new(3, &[70, 70], None));
    assert!(off.mixed_calls.is_empty());
    assert_eq!(off.counts, crate::concurrent::MixedRoundCounts::default());
    assert!(
        !off.prefill_calls.is_empty(),
        "today's road wrote no batched call"
    );
}

/// **A declaration over an executor that prepares nothing is today's round**, call for call,
/// counted declined: the refusal path a backend that answers nothing takes.
///
/// **Mutation.** Take a mixed call that prepared nothing as run (`== 0` dropped in
/// `mixed_turn`): the seats take chunks no call held and the strict fixture refuses them.
#[test]
fn a_mixed_call_that_prepares_nothing_runs_todays_round() {
    let today = run(Setup::new(3, &[70, 70], None));
    let declined = {
        let seats = 5;
        let scripts: Vec<Vec<u32>> = (0..seats)
            .map(|seat| {
                let mut script: Vec<u32> = (0..20).map(|step| ((seat + step) % 2) as u32).collect();
                script.push(SCRIPT_END_OF_SEQUENCE);
                script
            })
            .collect();
        // packs prompt chunks, and lets no decode row ride
        let steps = ScriptedSteps::new(Vec::new())
            .holding(scripts)
            .forming_rounds()
            .packing_prefill()
            .strictly();
        let mut world = ConcurrentWorld::wide(steps, true, seats as u32).expect("a world");
        world.serving.set_prefill_slice(Duration::ZERO);
        world.serving.set_rules(&crate::concurrent::BackendRules {
            mixed: ON,
            ..crate::concurrent::BackendRules::UNBATCHED
        });
        for _ in 0..3 {
            world.seat(&prompt_of(1)).expect("a decoder");
        }
        for _ in 0..12 {
            world.advance().expect("a decoder's turn");
        }
        for _ in 0..2 {
            world.seat(&prompt_of(70)).expect("a prompt");
        }
        for _ in 0..10_000 {
            let turn = world.advance().expect("a turn");
            if turn == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        let mut answers = world.serving.take_answers();
        answers.sort_by_key(|answer| answer.request().get());
        let counts = world.serving.mixed_round_counts();
        let steps = world.steps.borrow();
        (
            answers
                .iter()
                .map(|answer| answer.committed_tokens().to_vec())
                .collect::<Vec<_>>(),
            steps.prefill_calls.clone(),
            steps.offered.clone(),
            counts,
        )
    };
    assert!(declined.3.declined > 0, "no declined boundary was counted");
    assert_eq!(declined.3.rounds, 0);
    assert_eq!(declined.0, today.answers);
    assert_eq!(declined.1, today.prefill_calls, "the calls are not today's");
    assert_eq!(
        declined.2, today.offered,
        "the decode rounds are not today's"
    );
}

/// **A mixed call never passes the backend's pass**: the decode rows and the prompt tokens of
/// every mixed call fit `pass_rows`, and as many whole chunks ride as fit beside the decode rows —
/// two 120-token chunks beside four decode rows in a 260-row pass, one in a 200-row pass.
///
/// (Counting the first call's rows without the decode rows is caught by
/// [`a_pass_too_narrow_for_the_head_and_the_riders_declines_by_name`].)
#[test]
fn a_mixed_call_fills_the_pass_and_never_passes_it() {
    let tokens = |chunks: &[(u32, u64, usize, bool)]| -> usize {
        chunks.iter().map(|(_, _, tokens, _)| *tokens).sum()
    };
    let today = run(Setup::new(4, &[20, 20, 20, 20], None));
    for pass_rows in [200, 260] {
        let mixed = run(Setup::new(
            4,
            &[20, 20, 20, 20],
            Some(MixedRounds::whole(pass_rows)),
        ));
        assert!(!mixed.mixed_calls.is_empty());
        for (chunks, steps) in &mixed.mixed_calls {
            assert!(
                tokens(chunks) + steps.len() <= pass_rows,
                "a mixed call passed its {pass_rows}-row pass: {chunks:?} beside {steps:?}"
            );
        }
        let widest = mixed
            .mixed_calls
            .iter()
            .map(|(chunks, _)| chunks.len())
            .max()
            .unwrap_or(0);
        assert_eq!(
            widest,
            if pass_rows == 260 { 2 } else { 1 },
            "{pass_rows} rows: {:?}",
            mixed.mixed_calls
        );
        assert_eq!(mixed.answers, today.answers);
        assert_eq!(mixed.chunks, today.chunks);
    }
}

/// **A pass with no room for the head's chunk beside the decode rows does not mix, and says so**:
/// the round is today's (no call the backend would split), counted `declined_narrow`, and every
/// answer is today's.
///
/// **Mutation.** Send the head beside the riders whatever the room (drop the `tokens > room`
/// test in `mixed_call`): mixed calls appear that pass the pass, and this fails.
#[test]
fn a_pass_too_narrow_for_the_head_and_the_riders_declines_by_name() {
    let today = run(Setup::new(3, &[70, 70], None));
    let narrow = run(Setup::new(3, &[70, 70], Some(MixedRounds::whole(128))));
    assert!(
        narrow.counts.declined_narrow > 0,
        "no narrow pass was counted: {:?}",
        narrow.counts
    );
    for (chunks, steps) in &narrow.mixed_calls {
        let rows: usize = chunks
            .iter()
            .map(|(_, _, tokens, _)| *tokens)
            .sum::<usize>()
            + steps.len();
        assert!(
            rows <= 128,
            "a mixed call passed the pass: {chunks:?} beside {steps:?}"
        );
    }
    assert_eq!(
        narrow.counts.declined,
        narrow.counts.declined_drafts
            + narrow.counts.declined_rows
            + narrow.counts.declined_narrow
            + narrow.counts.declined_refused,
        "a decline went uncounted by reason"
    );
    assert_eq!(narrow.answers, today.answers);
    assert_eq!(narrow.chunks, today.chunks);
}

/// **A zero slice makes a mixed round its one call**: the first call (as many chunks as fit the
/// pass) and nothing after it, so every round is one call.
#[test]
fn a_zero_slice_makes_a_mixed_round_one_call() {
    let zero = run(Setup::new(2, &[20, 20, 20], ON));
    assert!(zero.counts.rounds > 0);
    assert_eq!(zero.counts.calls, zero.counts.rounds, "{:?}", zero.counts);
}

/// **A mixed round writes as many chunks as an ordinary slice, not one** (TF-P02-128b): with a
/// slice several chunks long and a pass that holds one chunk beside the decode rows, each round's
/// mixed call is followed by prompt-only calls until the slice is spent, so a round carries two
/// or more chunks, as today's slice does; the decode rounds of their own inside the prefill window
/// still vanish, and every answer and chunk is today's.
///
/// **Mutation.** End the round after its mixed call (return `SliceStep::Stop` in place of
/// `run_packed_slice` in `mixed_turn`): every round carries one chunk and this fails.
#[test]
fn a_mixed_round_carries_as_many_chunks_as_its_slice() {
    let setup = |mixed| Setup {
        slice: Duration::from_millis(40),
        pause: Duration::from_millis(5),
        ..Setup::new(3, &[70, 70, 70], mixed)
    };
    let today = run(setup(None));
    let mixed = run(setup(Some(MixedRounds::whole(160))));
    assert!(mixed.counts.rounds > 0, "nothing mixed: {:?}", mixed.counts);
    assert!(
        mixed.counts.chunks >= 2 * mixed.counts.rounds,
        "a mixed round carried fewer than two chunks on average: {:?}",
        mixed.counts
    );
    assert!(
        mixed.counts.calls > mixed.counts.rounds,
        "{:?}",
        mixed.counts
    );
    assert_eq!(
        mixed.decode_rounds_in_prefill, 0,
        "a decode round of its own ran inside the prefill window"
    );
    assert!(today.decode_rounds_in_prefill > 0);
    assert_eq!(mixed.answers, today.answers);
    assert_eq!(mixed.chunks, today.chunks);
}

/// **A round that carries a piece** (`MixedRounds::piece`): every mixed call holds at most the piece's prompt rows,
/// whole groups of 16 where it cuts a chunk, no other prompt call runs in its round however long the slice is, every
/// pinned end of today's chunks is an end of the pieces, only the prompt's end decides, and every answer and region is
/// today's.
///
/// **Mutation (run).** Let the slice go on behind the piece (drop `end_after |= pieces` in `mixed_round`): a round makes
/// more than one call and this fails.
#[test]
fn a_round_carries_a_piece_of_a_chunk_and_no_answer_changes() {
    let setup = |mixed| Setup {
        slice: Duration::from_millis(40),
        pause: Duration::from_millis(5),
        ..Setup::new(3, &[70, 50, 3], mixed)
    };
    let today = run(setup(None));
    let pieces = run(setup(Some(MixedRounds {
        pass_rows: 512,
        piece: Some(tenta_schedule::planner::Piece {
            least: 40,
            tile: 16,
            group: 16,
            floor: true,
        }),
    })));
    assert!(pieces.counts.rounds > 0, "nothing mixed");
    assert_eq!(
        pieces.counts.calls, pieces.counts.rounds,
        "a round made another prompt call behind its piece"
    );
    let mut cut = 0;
    for (chunks, _) in &pieces.mixed_calls {
        let rows: usize = chunks.iter().map(|(_, _, rows, _)| *rows).sum();
        assert!(rows <= 40, "a call past the piece: {chunks:?}");
        for &(_, first, rows, decides) in chunks {
            let pinned = decides || (first as usize + rows).is_multiple_of(128);
            assert!(pinned || rows.is_multiple_of(16), "{chunks:?}");
            cut += usize::from(!pinned);
        }
    }
    assert!(cut > 10, "too few chunks were cut to test the rule: {cut}");
    let ends = |chunks: &[(u64, usize, bool)]| -> Vec<(u64, bool)> {
        chunks
            .iter()
            .map(|(first, rows, decides)| (first + *rows as u64, *decides))
            .collect()
    };
    for (seat, (pieces, today)) in pieces.chunks.iter().zip(&today.chunks).enumerate() {
        let of_the_pieces = ends(pieces);
        for end in ends(today) {
            assert!(
                of_the_pieces.contains(&end),
                "seat {seat} lost the pinned end {end:?}"
            );
        }
    }
    assert_eq!(pieces.answers, today.answers);
    assert_eq!(pieces.regions, today.regions);
}

/// **A prompt written in pieces keeps the ring room it was promised, on a full pool with a request waiting**: the lanes of
/// Gemma 4 31B, every count of decode rows beside the pieces, and the pieces of a GB10, an RTX 3090 and an M5 Max. A pool of
/// rings gives back what a decoder does not need behind a decode run; behind a piece the waiting request would take the room, and
/// the prompt's next piece would be refused.
///
/// **Mutation.** Read a run by its rows again (`RunKind` taken out of `SeatLanes::word_of_run`) and let a piece leave 16 rows of
/// its chunk (`DECODE_RUN_ROWS + 1` taken from `Piece::of_chunk`): 240 of 256 rows are written beside 16 decode rows, and the
/// last 16 give the room away.
#[test]
fn a_prompt_in_pieces_gives_no_ring_room_to_the_queue() {
    use tenta_cache::{BlockTable, CacheGeometry};
    use tenta_pool_runtime::{KvRows, RunKind, SeatLanes};
    use tenta_schedule::planner::{ChunkReady, Piece, pack_mixed};
    const BLOCK: usize = 16;
    const PROMPT: usize = 2_048;
    let (shape, _) = tenta_execution_artifact::gemma4_text_shapes()
        .expect("the closed shapes")
        .remove(3);
    let kinds = KvRows::of(&shape).expect("rows").lanes();
    let piece = |least, tile| Piece {
        least,
        tile,
        group: BLOCK,
        floor: true,
    };
    for (chunk, piece) in [
        (256, piece(224, 256)),
        (512, piece(224, 256)),
        (256, piece(64, 64)),
        (512, piece(64, 64)),
        (512, piece(120, 128)),
    ] {
        for riders in 1..=64 {
            let mut lanes = SeatLanes::of(&kinds, BLOCK, 2, chunk).expect("lanes");
            let geometry =
                CacheGeometry::new(2 * PROMPT, lanes.regions(), 8, BLOCK).expect("a geometry");
            let blocks = geometry.whole_blocks().expect("its blocks");
            let mut table = BlockTable::pooled(geometry, blocks).expect("a pool");
            lanes.reserve(&mut table, 0, PROMPT).expect("promised");
            let promised = |lanes: &SeatLanes, table: &BlockTable| -> usize {
                (0..lanes.lanes())
                    .map(|lane| table.promised(lanes.region(0, lane)).expect("a promise"))
                    .sum()
            };
            let room = promised(&lanes, &table);
            table.limit_blocks(room).expect("a full pool");
            let mut at = 0;
            while at < PROMPT {
                let ready = ChunkReady {
                    tokens: chunk - at % chunk,
                    grid: chunk,
                    follows: false,
                };
                let round = Piece {
                    least: piece.beside(riders),
                    ..piece
                };
                let call = pack_mixed([Some(ready)], chunk, Some(round), 64).expect("a chunk");
                let &[(_, rows)] = call.as_slice() else {
                    panic!("no piece of {ready:?} beside {riders} decode rows");
                };
                let end = at + rows;
                lanes
                    .word_of_run(&mut table, 0, rows, RunKind::Prompt)
                    .expect("its room");
                lanes.map_and_rows(&mut table, 0, end).expect("mapped");
                let mark = lanes.mark(0, end, end);
                lanes.commit(&mut table, mark).expect("committed");
                assert_eq!(
                    promised(&lanes, &table),
                    room,
                    "{rows} rows at {at} beside {riders}, chunks of {chunk}"
                );
                assert!(
                    lanes.reserve(&mut table, 1, 256).is_err(),
                    "the queue took a half-written prompt's room at {end}"
                );
                at = end;
            }
        }
    }
}

/// **The starvation guard counts a prompt's chunks, not its pieces**: of four prompts of three chunks, the later the
/// shorter, the shortest is written to its end before a third prompt has its first row, as it is where every slice is a
/// chunk. The call that ends a chunk may start the next prompt with the rows left.
///
/// **Mutation (run).** Put every seat of a mixed call into `slice.written`: the prompts passed over for the shortest go
/// first after three pieces and all four are written in turns.
#[test]
fn pieces_do_not_write_the_prompts_in_turns() {
    let pieces = run(Setup::new(
        3,
        &[50, 48, 46, 44],
        Some(MixedRounds {
            pass_rows: 512,
            piece: Some(tenta_schedule::planner::Piece {
                least: 40,
                tile: 16,
                group: 16,
                floor: true,
            }),
        }),
    ));
    let mut begun = Vec::new();
    let mut ended = false;
    for &(seat, _, _, decides) in pieces.mixed_calls.iter().flat_map(|(chunks, _)| chunks) {
        if !begun.contains(&seat) {
            begun.push(seat);
        }
        ended = decides;
        if ended {
            break;
        }
    }
    assert!(ended, "no prompt ended in a mixed call");
    assert!(begun.len() <= 2, "written in turns: {begun:?}");
    assert_eq!(begun.first(), Some(&6), "the shortest first");
}

/// **First tokens come no later than today's, counted in device passes**: each prompt commits its
/// first token after no more prefill calls and decode rounds than today's round takes, because a
/// mixed round writes a slice's chunks and its decode rows cost no pass of their own.
///
/// A pass here is a call or a decode round of its own, the cost unit the GB10 cell prices them
/// at; the comparison is the shape, not a time.
#[test]
fn first_tokens_are_no_later_than_todays_in_passes() {
    let setup = |mixed| Setup {
        slice: Duration::from_millis(40),
        pause: Duration::from_millis(5),
        ..Setup::new(3, &[70, 70, 70], mixed)
    };
    let today = run(setup(None));
    let mixed = run(setup(Some(MixedRounds::whole(160))));
    assert!(mixed.counts.rounds > 0);
    for (prompt, (mixed_passes, today_passes)) in mixed
        .first_token_passes
        .iter()
        .zip(&today.first_token_passes)
        .enumerate()
    {
        assert!(
            mixed_passes <= today_passes,
            "prompt {prompt} waited {mixed_passes} passes for its first token against today's \
             {today_passes}: {:?} against {:?}",
            mixed.first_token_passes,
            today.first_token_passes
        );
    }
}

/// **Every chunk of a mixed call is its seat's own next pinned chunk, in the seat's own order**:
/// mixing never cuts a prompt off its grid.
#[test]
fn every_chunk_of_a_mixed_call_is_on_its_prompts_grid() {
    let mixed = run(Setup {
        call_rows: 256,
        slice: Duration::from_secs(3600),
        ..Setup::new(2, &[50, 3, 20], ON)
    });
    let today = run(Setup {
        call_rows: 256,
        slice: Duration::from_secs(3600),
        ..Setup::new(2, &[50, 3, 20], None)
    });
    let mut next = vec![0usize; mixed.chunks.len()];
    // the mixed calls and the ordinary ones together, in the order they ran, are each seat's
    // chunks in order: a seat's chunk appears in exactly one call
    let mut seen = vec![Vec::new(); mixed.chunks.len()];
    for (chunks, _) in &mixed.mixed_calls {
        for (seat, first, tokens, decides) in chunks {
            seen[*seat as usize].push((*first, *tokens, *decides));
        }
    }
    for call in &mixed.prefill_calls {
        for (seat, first, tokens, decides) in call {
            seen[*seat as usize].push((*first, *tokens, *decides));
        }
    }
    for (seat, chunks) in seen.iter_mut().enumerate() {
        chunks.sort_unstable();
        let mut alone = today.chunks[seat].clone();
        alone.sort_unstable();
        assert_eq!(*chunks, alone, "seat {seat} was cut off its grid");
        next[seat] = chunks.len();
    }
    assert!(next.iter().sum::<usize>() > 0);
    assert_eq!(mixed.chunks, today.chunks);
    assert_eq!(mixed.answers, today.answers);
}

/// **A long prompt is not starved by shorter ones or by decode rows**: the guard's order holds on
/// mixed calls, so the long prompt's chunk heads a call at least once in every
/// `PREFILL_STARVATION_SLICES + 1` calls that carry prompts.
///
/// **Mutation.** Order a mixed call by prompt tokens left alone (drop the starved rank from
/// `prefill_order`): the shorter prompts head every call until written and this fails. Skip the
/// starvation count of a mixed round that ends after its first call, or take it twice: the long
/// prompt is passed over four rounds, or two, and this fails.
#[test]
fn a_long_prompt_is_not_starved_on_mixed_calls() {
    // one chunk a call beside the decode rows, a zero slice: one call a round
    let mixed = run(Setup::new(
        1,
        &[70, 20, 20, 20, 20],
        Some(MixedRounds::whole(200)),
    ));
    let heads: Vec<u32> = mixed
        .mixed_calls
        .iter()
        .filter_map(|(chunks, _)| chunks.first().map(|(seat, ..)| *seat))
        .collect();
    let long = 1u32;
    let last_long = heads
        .iter()
        .rposition(|seat| *seat == long)
        .expect("the long prompt headed a mixed call");
    let mut run_of = 0;
    let mut longest = 0;
    for seat in &heads[..last_long] {
        run_of = if *seat == long { 0 } else { run_of + 1 };
        longest = longest.max(run_of);
    }
    // exactly the guard's count: one count a round, neither none nor two (review M2)
    assert_eq!(
        longest, PREFILL_STARVATION_SLICES,
        "the long prompt was passed over {longest} calls in a row: {heads:?}"
    );
    assert!(
        heads[..last_long].iter().any(|seat| *seat != long),
        "no shorter prompt went ahead, so the guard was never tested: {heads:?}"
    );
}

/// **Every prompt a mixed call wrote takes its first token before the next call runs**
/// (TF-P02-116): a seat whose prompt the call finished commits in the round that claims the riding
/// rows, and the next boundary's call waits for it.
#[test]
fn a_prompt_a_mixed_call_wrote_takes_its_first_token_before_the_next_call() {
    let seats = 5;
    let scripts: Vec<Vec<u32>> = (0..seats)
        .map(|seat| {
            let mut script: Vec<u32> = (0..20).map(|step| ((seat + step) % 2) as u32).collect();
            script.push(SCRIPT_END_OF_SEQUENCE);
            script
        })
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .forming_rounds()
        .packing_prefill()
        .mixing_decode_rows()
        .strictly();
    let mut world = ConcurrentWorld::wide(steps, true, seats as u32).expect("a world");
    world.serving.set_prefill_slice(Duration::ZERO);
    // one chunk a call beside the decode rows, so the prompts take several mixed calls
    world.serving.set_rules(&crate::concurrent::BackendRules {
        prefill_call_rows: 256,
        mixed: Some(MixedRounds::whole(200)),
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    world.seat(&prompt_of(1)).expect("a decoder");
    for _ in 0..4 {
        world.advance().expect("the decoder's turn");
    }
    for _ in 1..seats {
        world.seat(&prompt_of(20)).expect("a prompt");
    }
    for _ in 0..10_000 {
        let waiting: Vec<u32> = world
            .serving
            .seat_progress()
            .iter()
            .filter(|seat| !seat.prefilling && seat.generated_tokens == 0)
            .map(|seat| seat.slot.get())
            .collect();
        let calls = world.steps.borrow().mixed_calls.len();
        let turn = world.advance().expect("a turn");
        assert!(
            world.steps.borrow().mixed_calls.len() == calls || waiting.is_empty(),
            "a mixed call ran while seats {waiting:?} still had no first token"
        );
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert!(world.steps.borrow().mixed_calls.len() >= 2);
    assert_eq!(world.serving.take_answers().len(), seats);
}

/// **A prompt seat whose own prefill is refused in a mixed call leaves the riding seats to claim
/// their rows before any boundary** (review M3): the failed turn returns at once, and the next turn
/// is still inside the round the riding rows form — no second mixed call, no swap, no prefill runs
/// while a riding row is held.
///
/// **Mutation.** Drop `self.mixed_riding.is_empty()` from `boundary` in `advance_once`: the turn
/// after the failure is a boundary, the next mixed call meets the held rows and this fails.
#[test]
fn a_failed_prompt_in_a_mixed_call_leaves_the_riding_seats_to_claim_first() {
    let seats = 4;
    let scripts: Vec<Vec<u32>> = (0..seats)
        .map(|seat| {
            let mut script: Vec<u32> = (0..20).map(|step| ((seat + step) % 2) as u32).collect();
            script.push(SCRIPT_END_OF_SEQUENCE);
            script
        })
        .collect();
    let steps = ScriptedSteps::new(Vec::new())
        .holding(scripts)
        .forming_rounds()
        .packing_prefill()
        .mixing_decode_rows()
        .failing_prefill_of(2)
        .strictly();
    let mut world = ConcurrentWorld::wide(steps, true, seats as u32).expect("a world");
    world.serving.set_prefill_slice(Duration::ZERO);
    world.serving.set_rules(&crate::concurrent::BackendRules {
        mixed: ON,
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    world.seat(&prompt_of(1)).expect("decoder 0");
    world.seat(&prompt_of(1)).expect("decoder 1");
    for _ in 0..8 {
        world.advance().expect("a decoder's turn");
    }
    world
        .seat(&prompt_of(20))
        .expect("the failing prompt, seat 2");
    world.seat(&prompt_of(70)).expect("a long prompt, seat 3");
    let mut failed = 0;
    for _ in 0..10_000 {
        let turn = world.advance().expect("a turn");
        if matches!(turn, Turn::Failed { .. }) {
            failed += 1;
            assert!(
                !world.serving.at_round_boundary(),
                "the turn after a failed mixed call is a boundary while riding rows are held"
            );
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    assert_eq!(failed, 1, "only the failing prompt fails");
    let steps = world.steps.borrow();
    assert!(!steps.mixed_calls.is_empty());
    assert_eq!(
        steps.mixed_over_held, 0,
        "a mixed call met riding rows still held"
    );
    assert!(steps.mixed_held.is_empty());
    drop(steps);
    assert_eq!(world.serving.take_answers().len(), seats - 1);
}

/// **A pool too small for every seat to grow swaps a seat out only once every riding row is
/// claimed** (ADR-0055, review M3): with mixing on, the swaps at the mixed boundaries park nothing
/// while a riding row is held, and every answer is the one the same run gives with mixing off.
///
/// What this holds against: a park the strict store is asked for while a riding row is held, a
/// riding row written past its seat's promise, and an answer that differs. The two guards on the
/// promise side — the `keep_promises` `mixed_turn` runs before its call and `boundary && !rode`
/// after it — are not told apart by this fixture: the promise margin already covers the next
/// position, so removing either one alone leaves this green (checked by hand). The boundary rule
/// itself is held by [`a_failed_prompt_in_a_mixed_call_leaves_the_riding_seats_to_claim_first`].
#[test]
fn a_swap_waits_for_every_riding_row_to_be_claimed() {
    let answers = |mixed: Option<MixedRounds>| {
        let shape = |steps: ScriptedSteps| {
            steps
                .forming_rounds()
                .packing_prefill()
                .mixing_decode_rows()
        };
        let first = super::first_promise(shape);
        // the two requests' promises and the prompt's, with the requests' growth left short
        let budget = 2 * first + 78;
        let mut world = super::swapping_world(3, |steps| shape(steps).budgeted(budget), true);
        world.runtime = world.runtime.speculating(false);
        world.serving.set_prefill_slice(Duration::ZERO);
        world.serving.set_rules(&crate::concurrent::BackendRules {
            mixed,
            ..crate::concurrent::BackendRules::UNBATCHED
        });
        world.seat(&super::generation()).expect("the first request");
        world
            .seat(&super::generation())
            .expect("the second request");
        for _ in 0..6 {
            world.advance().expect("a turn");
        }
        world.seat(&prompt_of(10)).expect("a longer prompt");
        let mut answers = super::run_all(&mut world, 4_000);
        assert!(world.serving.take_failures().is_empty(), "a request failed");
        answers.sort_by_key(|answer| answer.request().get());
        let preempted = world.serving.preemption_counts().preempted;
        let steps = world.steps.borrow();
        assert_eq!(
            steps.parked_mid_mixed, 0,
            "a seat was parked with a riding row held"
        );
        assert_eq!(steps.mixed_over_held, 0);
        assert_eq!(
            steps.mixed_past_promise, 0,
            "a riding row was written before its seat's promise was kept"
        );
        (
            answers
                .iter()
                .map(|answer| answer.text().to_owned())
                .collect::<Vec<_>>(),
            preempted,
            steps.mixed_calls.len(),
        )
    };
    let (today, _, _) = answers(None);
    let (mixed, preempted, calls) = answers(ON);
    assert!(calls > 0, "no row rode");
    assert!(
        preempted >= 1,
        "nothing was swapped, so the rule was not tested"
    );
    assert_eq!(mixed, today, "mixing under swaps changed an answer");
}

/// What one run of [`speculating_riders`] shows.
#[derive(Debug)]
struct SpeculatingRun {
    /// Every answer's committed tokens, in request order.
    answers: Vec<Vec<u32>>,
    /// The driver's mixed round counts.
    counts: crate::concurrent::MixedRoundCounts,
    /// The mixed calls that carried a riding step.
    ridden: usize,
    /// The verify passes that carried a draft while the prompt was being written, and after it was written.
    drafted_beside: usize,
    drafted_after: usize,
}

/// Two decoders whose prompts repeat a phrase their scripts keep repeating (prompt lookup drafts it), then a prompt of
/// 70 words, over a verifying executor whose seats rewind or not and which prepares mixed calls or refuses them all
/// (`declined_refused`); speculation and the driver's mixing as asked.
fn speculating_riders(
    speculating: bool,
    mixed: Option<MixedRounds>,
    rewinds: bool,
    prepares: bool,
) -> SpeculatingRun {
    let phrase = |seat: usize| -> Vec<u32> { (0..3).map(|i| ((i + seat) % 5) as u32).collect() };
    let scripts: Vec<Vec<u32>> = (0..3)
        .map(|seat| {
            let phrase = phrase(seat);
            // past the request's ceiling of 32 tokens, so a draft never asks past the script
            let mut script: Vec<u32> = (0..48).map(|at| phrase[at % 3]).collect();
            script.push(SCRIPT_END_OF_SEQUENCE);
            script
        })
        .collect();
    let mut steps = ScriptedSteps::new(Vec::new()).holding(scripts);
    if !rewinds {
        steps = steps.not_rewinding();
    }
    steps = steps.verifying().forming_rounds().packing_prefill();
    if prepares {
        steps = steps.mixing_decode_rows();
    }
    let steps = steps.on_virtual_time().strictly();
    let mut world = ConcurrentWorld::wide(steps, true, 3).expect("a world");
    world.runtime = world.runtime.speculating(speculating);
    world.serving.set_prefill_slice(Duration::ZERO);
    world.serving.set_rules(&crate::concurrent::BackendRules {
        mixed,
        ..crate::concurrent::BackendRules::UNBATCHED
    });
    for seat in 0..2 {
        let spelled: String = phrase(seat)
            .iter()
            .map(|token| char::from(b'B' + *token as u8))
            .collect();
        world
            .seat(&ServingRequest::generation(
                credential(),
                MODEL,
                vec![PromptTurn::of("user", &format!("{spelled}\n{spelled}"))],
            ))
            .expect("a decoder");
    }
    for _ in 0..8 {
        world.advance().expect("a decoder's turn");
    }
    world.seat(&prompt_of(70)).expect("a prompt");
    let (mut drafted_beside, mut drafted_after, mut written) = (0, 0, false);
    for _ in 0..10_000 {
        let prefilling = world
            .serving
            .seat_progress()
            .iter()
            .any(|seat| seat.prefilling);
        written |= !prefilling;
        let passes = world.steps.borrow().verify_passes.len();
        let turn = world.advance().expect("a turn");
        let drafted = world.steps.borrow().verify_passes[passes..]
            .iter()
            .filter(|pass| pass.iter().any(|(_, _, tokens)| tokens.len() > 1))
            .count();
        if prefilling {
            drafted_beside += drafted;
        } else if written {
            drafted_after += drafted;
        }
        if turn == Turn::Idle || world.serving.in_flight() == 0 {
            break;
        }
    }
    let mut answers = world.serving.take_answers();
    let failures = world.serving.take_failures();
    assert!(
        failures.is_empty(),
        "a request failed (speculating {speculating}, rewinds {rewinds}, mixed {mixed:?}, prepares {prepares}): {failures:?}"
    );
    assert_eq!(answers.len(), 3, "every request finishes");
    answers.sort_by_key(|answer| answer.request().get());
    let ridden = world
        .steps
        .borrow()
        .mixed_calls
        .iter()
        .filter(|(_, steps)| !steps.is_empty())
        .count();
    SpeculatingRun {
        answers: answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect(),
        counts: world.serving.mixed_round_counts(),
        ridden,
        drafted_beside,
        drafted_after,
    }
}

/// **Where the planner composes a mixed call of the undrafted steps, no seat drafts and the decode rows ride the
/// prompt's call** (the ADR-0062 amendment of 2026-12-05): two decoders whose prompt lookup drafts beside a prompt of
/// 70 words, on seats that rewind and on seats that cannot, are never declined for a draft, ride mixed calls, draft
/// nothing while the prompt is written and draft again once it is, and answer exactly the tokens speculation off and
/// mixing off answer. A driver that does not mix, one whose pass is too narrow for any chunk of the prompt beside the
/// riders (every round declined), and one whose executor refuses every mixed call keep their drafts beside the prompt.
///
/// **Mutation.** Leave the drafts on (drop the `riders_plain` test in `draft_of`, or never tell the runtime the round
/// rides): the mixed calls are declined for drafts. Keep the word on a declined round or a refused call: that driver
/// drafts nothing beside the prompt. Keep it past the boundary: nothing drafts after the prompt.
#[test]
fn riders_step_plain_where_their_round_rides_a_prompts_call() {
    let plain = speculating_riders(false, None, false, true).answers;
    for rewinds in [false, true] {
        let mixed = speculating_riders(true, ON, rewinds, true);
        assert_eq!(
            mixed.counts.declined_drafts, 0,
            "a mixed call was declined for a draft (rewinds {rewinds}): {:?}",
            mixed.counts
        );
        assert!(mixed.ridden > 0, "no decode row rode (rewinds {rewinds})");
        assert_eq!(
            mixed.drafted_beside, 0,
            "a seat drafted while the prompt was written (rewinds {rewinds})"
        );
        assert!(
            mixed.drafted_after > 0,
            "nothing drafted once the prompt was written (rewinds {rewinds})"
        );
        assert_eq!(mixed.answers, plain, "an answer moved (rewinds {rewinds})");
    }
    let unmixed = speculating_riders(true, None, false, true);
    assert_eq!(unmixed.answers, plain, "an answer moved");
    assert_eq!(unmixed.ridden, 0);
    // past the one verify round gathered before the prompt was seated
    assert!(
        unmixed.drafted_beside > 1,
        "a driver that does not mix drafted beside the prompt in {} pass(es)",
        unmixed.drafted_beside
    );
    // a pass of 32 rows holds no chunk of the prompt (128 a chunk, its tail 36) beside the two riders
    let narrow = speculating_riders(true, Some(MixedRounds::whole(32)), false, true);
    assert_eq!(narrow.answers, plain, "an answer moved");
    assert_eq!(narrow.counts.rounds, 0, "{:?}", narrow.counts);
    assert!(narrow.counts.declined > 0, "{:?}", narrow.counts);
    assert!(
        narrow.drafted_beside > 1,
        "a driver whose rounds never ride drafted beside the prompt in {} pass(es)",
        narrow.drafted_beside
    );
    // an executor that prepares no mixed call: every round's call is refused and the round keeps its drafts
    let refused = speculating_riders(true, ON, false, false);
    assert_eq!(refused.answers, plain, "an answer moved");
    assert_eq!(refused.ridden, 0, "{:?}", refused.counts);
    assert!(refused.counts.declined_refused > 0, "{:?}", refused.counts);
    assert!(
        refused.drafted_beside > 1,
        "a driver whose calls are refused drafted beside the prompt in {} pass(es)",
        refused.drafted_beside
    );
}

/// **A decode round gathered while a prompt waits states the call after it; a round with no prompt waiting states a
/// decode round** (ADR-0062 amendments of 2026-12-06): the word that keeps a chained step from running each seat's next
/// step ahead where it would be held (a mixed call would find it held and decline at every boundary, one RTX 3090,
/// Qwen3.5 0.8B: 74 of 74 mixed calls declined) or cut back (a prompt's chunk on a plan that orders a lone decode row,
/// the Apple GPU's E4B: a whole 8-row step a pause for nothing). Two decoders beside a prompt of 70 words, on an
/// executor that prepares no mixed call, so every round beside the prompt is a decode round of its own:
/// - on a mixing driver each states `Rides`;
/// - on a driver that does not mix, and on one whose pass the planner finds too narrow for a chunk beside the riders
///   (every round declined), each states `Prompt`: the prompt's call comes first and the riders do not ride it;
/// - every round before the prompt is seated and after it is written states `Decode`.
///
/// The answers are those of a driver that does not mix.
///
/// **Mutation.** State the ride wherever rounds mix (drop `prefill_choice` from `mixes_beside_a_prompt`): the rounds
/// before and after the prompt state it. Never state it: the rounds beside the prompt do not. Drop the planner's call
/// from `next_call`: the narrow driver states `Rides`. Answer `Decode` where the driver does not mix: the driver that
/// does not mix states no `Prompt`.
#[test]
fn a_round_beside_a_prompt_states_the_call_after_it() {
    use tenta_schedule::planner::NextCall;
    let run = |mixed: Option<MixedRounds>| {
        let scripts: Vec<Vec<u32>> = (0..3)
            .map(|seat| {
                let mut script: Vec<u32> = (0..40).map(|step| ((seat + step) % 2) as u32).collect();
                script.push(SCRIPT_END_OF_SEQUENCE);
                script
            })
            .collect();
        let steps = ScriptedSteps::new(Vec::new())
            .holding(scripts)
            .forming_rounds()
            .packing_prefill()
            .on_virtual_time()
            .strictly();
        let mut world = ConcurrentWorld::wide(steps, true, 3).expect("a world");
        world.serving.set_prefill_slice(Duration::ZERO);
        world.serving.set_rules(&crate::concurrent::BackendRules {
            mixed,
            ..crate::concurrent::BackendRules::UNBATCHED
        });
        for seat in 0..2 {
            world
                .seat(&prompt_of(1))
                .unwrap_or_else(|refusal| panic!("decoder {seat}: {refusal:?}"));
        }
        // (whether a prompt was being written, what the round stated), for every round offered
        let mut rounds = Vec::new();
        let mut note = |world: &ConcurrentWorld, offers: usize, prefilling: bool| {
            let steps = world.steps.borrow();
            for stated in &steps.next_calls_stated[offers..] {
                rounds.push((prefilling, *stated));
            }
        };
        for _ in 0..8 {
            let offers = world.steps.borrow().offered.len();
            world.advance().expect("a decoder's turn");
            note(&world, offers, false);
        }
        world.seat(&prompt_of(70)).expect("a prompt");
        for _ in 0..10_000 {
            let prefilling = world
                .serving
                .seat_progress()
                .iter()
                .any(|seat| seat.prefilling);
            let offers = world.steps.borrow().offered.len();
            let turn = world.advance().expect("a turn");
            // a round gathered in a turn that wrote the prompt's last chunk is gathered once it is written
            let still = world
                .serving
                .seat_progress()
                .iter()
                .any(|seat| seat.prefilling);
            note(&world, offers, prefilling && still);
            if turn == Turn::Idle || world.serving.in_flight() == 0 {
                break;
            }
        }
        let mut answers = world.serving.take_answers();
        assert!(world.serving.take_failures().is_empty(), "a request failed");
        answers.sort_by_key(|answer| answer.request().get());
        let answers: Vec<Vec<u32>> = answers
            .iter()
            .map(|answer| answer.committed_tokens().to_vec())
            .collect();
        (rounds, answers, world.serving.mixed_round_counts())
    };
    let (mixing, mixed_answers, counts) = run(ON);
    assert!(counts.declined_refused > 0, "{counts:?}");
    let beside: Vec<NextCall> = mixing
        .iter()
        .filter(|(prefilling, _)| *prefilling)
        .map(|(_, stated)| *stated)
        .collect();
    assert!(
        beside.len() >= 3,
        "too few rounds beside the prompt to test the rule: {mixing:?}"
    );
    assert!(
        beside.iter().all(|stated| *stated == NextCall::Rides),
        "a round beside the prompt on a mixing driver did not state the ride: {mixing:?}"
    );
    assert!(
        mixing
            .iter()
            .filter(|(prefilling, _)| !*prefilling)
            .all(|(_, stated)| *stated == NextCall::Decode),
        "a round with no prompt waiting stated a prompt's call: {mixing:?}"
    );
    let (today, today_answers, _) = run(None);
    assert!(
        today.iter().any(|(prefilling, _)| *prefilling),
        "no round beside the prompt on a driver that does not mix: {today:?}"
    );
    assert!(
        today.iter().all(|(prefilling, stated)| *stated
            == if *prefilling {
                NextCall::Prompt
            } else {
                NextCall::Decode
            }),
        "a driver that does not mix stated other than a prompt's call beside the prompt and a decode round elsewhere: \
         {today:?}"
    );
    assert_eq!(mixed_answers, today_answers, "an answer moved");
    // a pass of 32 rows holds no chunk of the prompt (128 a chunk, its tail 36) beside the two riders
    let (narrow, narrow_answers, narrow_counts) = run(Some(MixedRounds::whole(32)));
    assert!(narrow_counts.declined_narrow > 0, "{narrow_counts:?}");
    assert!(
        narrow.iter().any(|(prefilling, _)| *prefilling)
            && narrow.iter().all(|(prefilling, stated)| *stated
                == if *prefilling {
                    NextCall::Prompt
                } else {
                    NextCall::Decode
                }),
        "a driver whose rounds never ride stated the ride: {narrow:?}"
    );
    assert_eq!(narrow_answers, today_answers, "an answer moved");
}
