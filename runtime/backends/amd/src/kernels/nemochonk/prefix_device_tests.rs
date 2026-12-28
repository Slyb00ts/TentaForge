// =============================================================================
// File: prefix_device_tests.rs
// Description: Prefix handles over a loaded NemoChonk target: a prompt that goes on from one has the bits of the uncut prompt, alone and beside others, wherever the handle ends.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib kernels::nemochonk::prefix_device_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::block_device_tests::{SMALL_FILE, UNIT_FILE};
use super::decode_device_tests::{coded, own};
use super::device_tests::{digest, loaded_under};
use super::prompt::SeatPrompt;
use super::prompt_device_tests::{Part, goes_on, goes_on_keeping};
use super::seats::{BLOCK_POSITIONS, KEPT_RECORDS, KEPT_STANDING, SHADOWS};
use super::step::MOST_STEP_SEATS;
use super::target::NemochonkTarget;
use crate::memory::{MemoryBuffer, MemoryKind};
use std::time::{Duration, Instant};

/// A handle: its blocks of the cache, a page for each card's record, and where it ends.
pub(super) struct Kept {
    blocks: Vec<u32>,
    pages: Vec<MemoryBuffer>,
    positions: usize,
}

impl Kept {
    /// Keeps all a seat holds.
    pub(super) fn of(target: &mut NemochonkTarget, seat: usize) -> Self {
        let positions = target.position(seat);
        Self::at(target, seat, positions)
    }

    /// Keeps the first `positions` of a seat, which stands there or has kept its state.
    fn at(target: &mut NemochonkTarget, seat: usize, positions: usize) -> Self {
        let pages = Self::pages(target);
        Self::into(target, seat, positions, pages)
    }

    /// A page a card, in host memory.
    fn pages(target: &NemochonkTarget) -> Vec<MemoryBuffer> {
        let bytes = target.record_bytes();
        let cards = target.grid.cards.iter().zip(bytes);
        let page = cards.map(|(card, bytes)| {
            let context = card.runner.context();
            MemoryBuffer::allocate(context, bytes as u64, MemoryKind::HostData).unwrap()
        });
        page.collect()
    }

    fn into(
        target: &mut NemochonkTarget,
        seat: usize,
        positions: usize,
        pages: Vec<MemoryBuffer>,
    ) -> Self {
        let blocks = target.share_prefix(seat, positions).unwrap();
        let places = pages.iter().map(MemoryBuffer::va).collect::<Vec<_>>();
        target.save_record(seat, positions, &places).unwrap();
        assert_eq!(blocks.len() * BLOCK_POSITIONS, positions);
        Self {
            blocks,
            pages,
            positions,
        }
    }

    /// Begins an empty seat with it.
    pub(super) fn begins(&self, target: &mut NemochonkTarget, seat: usize) {
        target.reset(seat).unwrap();
        target.adopt_prefix(seat, &self.blocks).unwrap();
        let places = self.pages.iter().map(MemoryBuffer::va).collect::<Vec<_>>();
        target.load_record(seat, self.positions, &places).unwrap();
        assert_eq!(target.position(seat), self.positions);
    }
}

fn all_empty(target: &mut NemochonkTarget) {
    for seat in 0..target.shape().0 {
        target.reset(seat).unwrap();
    }
}

/// Where the handles end and how many tokens follow each: one, up to a tile, a tile, one more, both sides of the piece beside
/// decoders, a block from the middle of one, and several.
const CALLS: [&[Part]; 2] = [
    &[
        (32, 1),
        (64, 7),
        (1024, 28),
        (1024, 32),
        (1024, 33),
        (480, 256),
        (480, 257),
        (2048, 27),
        (2016, 2084),
    ],
    &[(992, 4900), (4096, 1000), (1120, 31), (32, 4096)],
];

/// Every seat goes on from its own handle, alone and in one call with the others, in one go and with a stop behind each layer
/// (as many together as may stop), and answers, holds and steps on as after the uncut prompt. The seats that gave the handles have gone on to other tokens.
fn a_handle_is_the_prefix(file: &str) {
    let mut target = coded(file, 9 + MOST_STEP_SEATS, 6000);
    for call in CALLS {
        let parts = call.iter().copied().enumerate().collect::<Vec<_>>();
        let whole = parts.iter().map(|&(seat, (first, rows))| {
            target.reset(seat).unwrap();
            goes_on(&mut target, &[(seat, (0, first + rows))], None)
                .0
                .remove(0)
        });
        let whole = whole.collect::<Vec<_>>();
        all_empty(&mut target);
        let free = target.blocks()[1];
        let kept = parts.iter().map(|&(seat, (first, rows))| {
            target.reset(seat).unwrap();
            let ids = own(seat, first + rows);
            target.prompt_block(seat, &ids[..first], false).unwrap();
            let kept = Kept::of(&mut target, seat);
            let other = own(seat + 1, 77);
            target.prompt_block(seat, &other, false).unwrap();
            target.decode(&[(seat, 5)]).unwrap();
            kept
        });
        let kept = kept.collect::<Vec<_>>();
        for (at, whole) in parts.iter().zip(&whole) {
            kept[at.0].begins(&mut target, at.0);
            let (left, _) = goes_on(&mut target, &[*at], None);
            assert_eq!(&left[0], whole, "{at:?} alone");
        }
        for left in [None, Some(Duration::ZERO), Some(Duration::from_millis(20))] {
            for (seat, kept) in kept.iter().enumerate() {
                kept.begins(&mut target, seat);
            }
            let together = left.map_or(parts.len(), |_| SHADOWS);
            for (parts, whole) in parts.chunks(together).zip(whole.chunks(together)) {
                let (beside, stops) = goes_on(&mut target, parts, left);
                eprintln!("handles: {parts:?} in {left:?}: {stops} stops");
                for (at, (beside, whole)) in parts.iter().zip(beside.iter().zip(whole)) {
                    assert_eq!(beside, whole, "{at:?} beside the others in {left:?}");
                }
            }
        }
        all_empty(&mut target);
        let held = kept.iter().map(|kept| kept.blocks.len()).sum::<usize>();
        assert_eq!(target.blocks()[1], free - held, "what the handles hold");
        for kept in &kept {
            assert_eq!(target.held_alone(&kept.blocks, 0)[0], kept.blocks.len());
            assert_eq!(target.drop_prefix(&kept.blocks).unwrap(), kept.blocks.len());
        }
        assert_eq!(target.blocks()[1], free, "behind the last handle");
    }
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_seat_goes_on_from_a_handle_as_if_it_had_read_the_prefix() {
    a_handle_is_the_prefix(UNIT_FILE);
}

#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"]
fn a_seat_over_two_bit_types_goes_on_from_a_handle_as_if_it_had_read_the_prefix() {
    a_handle_is_the_prefix(SMALL_FILE);
}

const _: () = assert!(KEPT_RECORDS == 8 && SHADOWS == 4);

/// The calls of [`a_state_inside_a_pass_is_the_one_a_cut_leaves`]: a prompt's first tokens, those of the call, and where its
/// state is kept: right behind the first row and the last, on both sides of a part of the walk and of a block, off every
/// such line, beside others with fewer and with more parts, and as many as there are records. No more than [`SHADOWS`] of
/// a call that may stop have begun before it.
const INSIDE: [&[(Part, usize)]; 6] = [
    &[((0, 1052), 1024)],
    &[((0, 8192), 8160)],
    &[((1000, 3000), 3968)],
    &[
        ((31, 1), 32),
        ((0, 32), 32),
        ((0, 39), 32),
        ((480, 700), 512),
    ],
    &[((0, 600), 512), ((7, 1100), 544), ((0, 300), 256)],
    &[
        ((33, 200), 224),
        ((0, 233), 224),
        ((33, 200), 224),
        ((0, 233), 224),
        ((33, 200), 224),
        ((0, 233), 224),
        ((33, 200), 224),
        ((0, 233), 224),
    ],
];

/// A state kept inside a pass is the one a seat has that stops there: the pass answers and leaves what it does without it,
/// wherever it may stop, and a seat that goes on from the handle has the bits of the uncut prompt. More seats than there
/// are records for keep none beyond them, and are not disturbed.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_state_inside_a_pass_is_the_one_a_cut_leaves() {
    let mut target = coded(UNIT_FILE, KEPT_RECORDS + 1 + MOST_STEP_SEATS, 9000);
    for call in INSIDE {
        let parts = call
            .iter()
            .map(|&(part, _)| part)
            .enumerate()
            .collect::<Vec<_>>();
        let kept = call.iter().map(|&(_, kept)| Some(kept)).collect::<Vec<_>>();
        let begin = |target: &mut NemochonkTarget| {
            for &(seat, (first, rows)) in &parts {
                target.reset(seat).unwrap();
                if first > 0 {
                    let ids = own(seat, first + rows);
                    target.prompt_block(seat, &ids[..first], false).unwrap();
                }
            }
        };
        begin(&mut target);
        let (plain, _) = goes_on(&mut target, &parts, None);
        // what a seat that stops there leaves
        let cut = parts
            .iter()
            .zip(call)
            .map(|(&(seat, (first, rows)), &(_, kept))| {
                target.reset(seat).unwrap();
                let ids = own(seat, first + rows);
                target.prompt_block(seat, &ids[..kept], false).unwrap();
                target.state_digests(seat).unwrap()
            });
        let cut = cut.collect::<Vec<_>>();
        for left in [None, Some(Duration::ZERO), Some(Duration::from_millis(20))] {
            begin(&mut target);
            let (beside, stops) = goes_on_keeping(&mut target, &parts, &kept, left);
            eprintln!("kept inside: {call:?} in {left:?}: {stops} stops");
            assert!(beside == plain, "{call:?} in {left:?} with its states kept");
            let handles = parts.iter().zip(call).map(|(&(seat, _), &(_, kept))| {
                assert!(target.seats.is_kept(seat, kept), "{call:?}, seat {seat}");
                let handle = Kept::at(&mut target, seat, kept);
                assert!(!target.seats.is_kept(seat, kept), "a state is taken once");
                handle
            });
            let handles = handles.collect::<Vec<_>>();
            for ((&(seat, (first, rows)), handle), cut) in parts.iter().zip(&handles).zip(&cut) {
                handle.begins(&mut target, seat);
                assert!(
                    target.state_digests(seat).unwrap() == *cut,
                    "{call:?}, seat {seat}"
                );
                let whole = first + rows;
                if handle.positions == whole {
                    continue;
                }
                let part = (seat, (handle.positions, whole - handle.positions));
                let (on, _) = goes_on(&mut target, &[part], None);
                assert_eq!(
                    on[0], plain[seat],
                    "{call:?}, seat {seat} goes on in {left:?}"
                );
            }
            for (&(seat, _), handle) in parts.iter().zip(&handles) {
                target.reset(seat).unwrap();
                target.drop_prefix(&handle.blocks).unwrap();
            }
        }
    }
    // one seat more than there are records
    let parts = (0..=KEPT_RECORDS).map(|seat| (seat, (0, 70)));
    let parts = parts.collect::<Vec<_>>();
    let (plain, _) = goes_on(&mut target, &parts, None);
    all_empty(&mut target);
    let kept = vec![Some(64); parts.len()];
    let (beside, _) = goes_on_keeping(&mut target, &parts, &kept, None);
    assert!(beside == plain);
    let held = parts
        .iter()
        .filter(|(seat, _)| target.admit_shared(*seat, 64).is_ok());
    assert_eq!(held.count(), KEPT_RECORDS);
}

/// A server that has warmed its pool has all its memory in blocks. A prompt keeps its state there all the same, for blocks that
/// lie idle go for the record. Where a seat, or the cached prefixes of a crowd, have the whole pool, it keeps the state in a record
/// that always stands ([`super::seats::KEPT_STANDING`]).
///
/// **Mutation.** Give those records back like the others: the prompt in the full pool keeps nothing.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_state_is_kept_in_a_pool_that_was_warmed() {
    const BUDGET: u64 = 256 << 20;
    const WINDOW: usize = 1 << 17;
    let (mut target, _) = loaded_under(UNIT_FILE, usize::MAX, true, (2, WINDOW), Some(BUDGET));
    let whole = target.blocks()[0] * BLOCK_POSITIONS;
    assert!(whole < WINDOW, "a budget for all blocks there are");
    let ids = own(0, 1052);
    let answered = |target: &mut NemochonkTarget, kept: Option<usize>| {
        target.reset(0).unwrap();
        let run = SeatPrompt {
            seat: 0,
            tokens: &ids,
            last: true,
            left: None,
            before: None,
            kept,
        };
        let clock = Instant::now();
        let rows = target.prompt(&[run], None).unwrap().unwrap();
        let took = clock.elapsed().as_secs_f64() * 1e3;
        eprintln!("diagnostic: a prompt that keeps {kept:?} took {took:.2} ms");
        digest(rows[0].as_ref().unwrap())
    };
    assert!(target.acquire(0).unwrap());
    for _ in 0..2 {
        assert!(target.promise(0, whole, 0).unwrap().is_none());
        assert!(target.promise(0, 0, 0).unwrap().is_none());
        let plain = answered(&mut target, None);
        for _ in 0..2 {
            assert_eq!(answered(&mut target, Some(1024)), plain);
            assert!(target.seats.is_kept(0, 1024));
        }
        let clock = Instant::now();
        let pages = Kept::pages(&target);
        let allocated = clock.elapsed();
        let handle = Kept::into(&mut target, 0, 1024, pages);
        let taken = clock.elapsed() - allocated;
        target.land().unwrap();
        let landed = clock.elapsed() - allocated;
        eprintln!(
            "diagnostic: a handle's pages took {allocated:.2?}, the handle {taken:.2?}, its state landed after {landed:.2?}"
        );
        assert_eq!(answered(&mut target, Some(1024)), plain);
        assert!(target.seats.is_kept(0, 1024));
        target.reset(0).unwrap();
        target.drop_prefix(&handle.blocks).unwrap();
        // the whole pool is one seat's again, no block lies idle, and a prompt keeps its state all the same
        assert!(target.promise(0, whole, 0).unwrap().is_none());
        assert_eq!(answered(&mut target, Some(1024)), plain);
        assert!(target.seats.is_kept(0, 1024));
    }
}

/// **The prompts that end in one call each leave their state where the pool has nothing to give**, as many as a call beside decoders
/// may have. A fifth keeps none, and all of them answer and hold what they do without.
///
/// **Mutation.** One standing record less: the fourth keeps nothing.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_prompts_of_a_call_keep_their_states_in_a_full_pool() {
    const ENDS: usize = KEPT_STANDING + 1;
    const BUDGET: u64 = 640 << 20;
    const WINDOW: usize = 1 << 18;
    let seats = ENDS + MOST_STEP_SEATS;
    let (mut target, _) = loaded_under(UNIT_FILE, usize::MAX, true, (seats, WINDOW), Some(BUDGET));
    let parts = (0..ENDS).map(|seat| (seat, (0, 70))).collect::<Vec<_>>();
    for &(seat, _) in &parts {
        assert!(target.acquire(seat).unwrap());
        let room = target.promise(seat, 3 * BLOCK_POSITIONS, 0).unwrap();
        assert!(room.is_none());
    }
    // one more seat has all the rest
    assert!(target.acquire(ENDS).unwrap());
    let rest = target.blocks()[1] * BLOCK_POSITIONS;
    assert!(rest < WINDOW, "a budget for all {rest} positions there are");
    assert!(target.promise(ENDS, rest, 0).unwrap().is_none());
    assert_eq!(target.blocks()[1], 0, "the pool has a block to give");
    let answers = |target: &mut NemochonkTarget, kept: Option<usize>| {
        let ids = parts.iter().map(|&(seat, (_, rows))| own(seat, rows));
        let ids = ids.collect::<Vec<_>>();
        for &(seat, _) in &parts {
            target.reset(seat).unwrap();
        }
        let runs = parts.iter().zip(&ids).map(|(&(seat, _), ids)| SeatPrompt {
            seat,
            tokens: ids,
            last: true,
            left: None,
            before: None,
            kept,
        });
        let rows = target.prompt(&runs.collect::<Vec<_>>(), None).unwrap();
        let rows = rows.unwrap().into_iter().zip(&parts);
        rows.map(|(row, &(seat, _))| (digest(&row.unwrap()), target.state_digests(seat).unwrap()))
            .collect::<Vec<_>>()
    };
    let plain = answers(&mut target, None);
    assert!(answers(&mut target, Some(64)) == plain);
    let kept = { parts.iter() }.filter(|(seat, _)| target.seats.is_kept(*seat, 64));
    assert_eq!(kept.count(), KEPT_STANDING);
    assert_eq!(target.blocks()[1], 0);
}

/// **A promise beside requests that wait leaves them their records**: the most it is granted beside `waiting` of them leaves so many
/// seats a record each with no block given back, also where part of its room is lent to the wide blocks; one block more is short
/// with nothing taken, and with nobody waiting the whole room is there as before.
///
/// **Mutations caught.** Idle records counted as room beside those who wait: the last of them finds none. What is lent not taken
/// back before the promise: the same, in the turns that lent it.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_promise_leaves_the_records_of_those_who_wait() {
    const SEATS: usize = 8;
    const WINDOW: usize = 1 << 18;
    // Less than one seat's window needs, and more than all records and the wide blocks do.
    const BUDGET: u64 = 832 << 20;
    let (mut target, _) = loaded_under(UNIT_FILE, usize::MAX, true, (SEATS, WINDOW), Some(BUDGET));
    let positions = |blocks: usize| blocks * BLOCK_POSITIONS;
    let mut lent = 0;
    for lends in [false, true] {
        let mut before = usize::MAX;
        for waiting in 0..SEATS {
            for seat in 0..SEATS {
                assert!(target.acquire(seat).unwrap());
            }
            for seat in 1..SEATS {
                target.retire(seat).unwrap();
            }
            if lends && target.widens().unwrap() {
                lent += 1;
            }
            let wide = target.wide();
            let whole = target.blocks()[1];
            assert!(
                positions(whole) < WINDOW,
                "a budget for all {whole} blocks a seat may have"
            );
            let short = target.seats.missing_beside(0, positions(whole), waiting);
            let most = short.map_or(whole, |short| short.free);
            assert_eq!(short.is_none(), waiting == 0);
            assert!(
                most > 0 && most < before,
                "{most} beside {waiting}, {before} beside one less"
            );
            before = most;
            if waiting > 0 {
                let missing = target.promise(0, positions(whole), waiting).unwrap();
                assert_eq!(missing.map(|short| short.free), Some(most));
                assert_eq!(target.blocks()[1], whole, "a question took something");
                assert_eq!(target.wide(), wide, "a question took what is lent back");
            }
            let granted = target.promise(0, positions(most), waiting).unwrap();
            assert!(granted.is_none());
            for seat in 1..=waiting {
                assert!(
                    target.acquire(seat).unwrap(),
                    "seat {seat} of {waiting} that waited"
                );
            }
            assert_eq!(target.held_blocks(0), most);
            for seat in 1..=waiting {
                target.retire(seat).unwrap();
            }
            // with nobody waiting the seat has the records' memory too
            assert!(target.promise(0, positions(whole), 0).unwrap().is_none());
            assert!(target.promise(0, 0, 0).unwrap().is_none());
        }
    }
    assert!(lent > 0, "nothing was lent to the wide blocks");
}

/// The time a state inside the last pass costs a prompt, and the time a pass of its own for the rows behind it does. A
/// diagnostic, not a benchmark: no server is involved.
#[test]
#[ignore = "a rate: opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn the_time_a_kept_state_takes() {
    let mut target = coded(UNIT_FILE, 1, 32_768);
    for (rows, turns) in [(1052, 24), (8000, 24), (29_217, 9)] {
        let kept = (rows - 16) / BLOCK_POSITIONS * BLOCK_POSITIONS;
        let ids = own(0, rows);
        let run = |target: &mut NemochonkTarget, cuts: &[usize], kept: Option<usize>| {
            target.reset(0).unwrap();
            let clock = std::time::Instant::now();
            let mut first = 0;
            for &end in cuts.iter().chain([&rows]) {
                let run = SeatPrompt {
                    seat: 0,
                    tokens: &ids[first..end],
                    last: end == rows,
                    left: None,
                    before: None,
                    kept,
                };
                target.prompt(&[run], None).unwrap().unwrap();
                first = end;
            }
            clock.elapsed().as_secs_f64() * 1e3
        };
        let mut times = [const { Vec::new() }; 3];
        for turn in 0..turns {
            let taken = [
                run(&mut target, &[], None),
                run(&mut target, &[], Some(kept)),
                run(&mut target, &[kept], None),
            ];
            if turn >= 4 {
                times
                    .iter_mut()
                    .zip(taken)
                    .for_each(|(all, own)| all.push(own));
            }
        }
        let [plain, inside, cut] = times.map(|mut all| {
            all.sort_by(f64::total_cmp);
            all[all.len() / 2]
        });
        eprintln!(
            "diagnostic kept state: rows={rows} plain_ms={plain:.2} inside_ms={inside:.2} cut_ms={cut:.2}"
        );
    }
}

/// Several seats go on from one handle to different texts in one call and step on together, each with the bits it gets cold.
/// The blocks they begin with are the same ones. What a handle cannot be made of or begin is refused with nothing changed.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn seats_share_the_blocks_of_one_handle() {
    const SHARED: usize = 1024;
    let mut target = coded(UNIT_FILE, 6, 3000);
    let tails = [40, 900, 1, 1500];
    let prompts = tails.iter().enumerate().map(|(at, &rows)| {
        let mut ids = own(9, SHARED);
        ids.extend(own(at + 1, rows));
        ids
    });
    let prompts = prompts.collect::<Vec<_>>();
    let steps = |target: &mut NemochonkTarget| {
        let rows = (0..3).map(|step| {
            let rows = (0..tails.len()).map(|seat| (seat, 70 + step + seat as u32));
            let rows = target.decode(&rows.collect::<Vec<_>>()).unwrap();
            let rows = rows.iter().map(|row| digest(row.as_ref().unwrap()));
            rows.collect::<Vec<_>>()
        });
        rows.collect::<Vec<_>>()
    };
    let cold = prompts.iter().enumerate().map(|(seat, ids)| {
        let row = target.prompt_block(seat, ids, true).unwrap();
        digest(&row.unwrap())
    });
    let cold = cold.collect::<Vec<_>>();
    let cold = (cold, steps(&mut target));

    for seat in 0..tails.len() {
        target.reset(seat).unwrap();
    }
    let giver = 5;
    target
        .prompt_block(giver, &prompts[0][..SHARED], false)
        .unwrap();
    let kept = Kept::of(&mut target, giver);
    let free = target.blocks()[1];
    for seat in 0..tails.len() {
        kept.begins(&mut target, seat);
    }
    assert_eq!(
        target.blocks()[1],
        free,
        "a seat that begins takes no block"
    );
    assert_eq!(target.held_alone(&kept.blocks, 0), [0, 0]);
    let runs = prompts.iter().enumerate().map(|(seat, ids)| SeatPrompt {
        seat,
        tokens: &ids[SHARED..],
        last: true,
        left: None,
        before: None,
        kept: None,
    });
    let warm = target.prompt(&runs.collect::<Vec<_>>(), None).unwrap();
    let warm = warm.unwrap();
    let warm = warm.iter().map(|row| digest(row.as_ref().unwrap()));
    let warm = warm.collect::<Vec<_>>();
    assert_eq!((warm, steps(&mut target)), cold);

    // Refusals. A seat that stands inside a block, elsewhere than it is asked for, or nowhere gives no handle, nor does one
    // whose call stopped. A seat that holds positions begins with none.
    let standing = target.position(0);
    assert!(!standing.is_multiple_of(BLOCK_POSITIONS));
    assert!(target.share_prefix(0, standing).is_err());
    assert!(
        target
            .share_prefix(giver, SHARED - BLOCK_POSITIONS)
            .is_err()
    );
    assert!(target.share_prefix(4, 0).is_err());
    assert!(target.adopt_prefix(0, &kept.blocks).is_err());
    let run = SeatPrompt {
        seat: giver,
        tokens: &prompts[1][SHARED..],
        last: false,
        left: None,
        before: None,
        kept: None,
    };
    assert!(
        target
            .prompt(&[run], Some(Duration::ZERO))
            .unwrap()
            .is_none()
    );
    assert!(target.share_prefix(giver, SHARED).is_err());
    target.lapse(giver);
    let again = Kept::of(&mut target, giver);
    assert_eq!(again.blocks, kept.blocks);
    // A handle outlives all its seats, and the last holder gives the blocks back.
    all_empty(&mut target);
    assert_eq!(target.drop_prefix(&again.blocks).unwrap(), 0);
    assert_eq!(
        target.drop_prefix(&kept.blocks).unwrap(),
        SHARED / BLOCK_POSITIONS
    );
}

/// The positions of the seats that leave their cards, a prompt and the steps behind it each: a few, both sides of a block,
/// a part of the walk, and many blocks.
const LEAVING: [(usize, usize); 5] = [(1, 0), (31, 1), (32, 1), (1_052, 7), (8_160, 3)];

/// A seat that leaves its cards wherever it stands and comes back to another seat, in blocks that others had, keeps every bit
/// it had, and its next steps have those of a seat that stayed.
#[test]
#[ignore = "opens /dev/kfd on both RDNA4 cards and needs NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"]
fn a_seat_that_waited_in_host_memory_goes_on_as_if_it_had_stayed() {
    let mut target = coded(UNIT_FILE, 4 + MOST_STEP_SEATS, 9_000);
    let next = |target: &mut NemochonkTarget, seat: usize| {
        let rows = (0..4).map(|step| target.decode(&[(seat, 100 + step)]).unwrap().remove(0));
        let rows = rows.collect::<Vec<_>>();
        (rows, target.state_digests(seat).unwrap())
    };
    for (rows, steps) in LEAVING {
        all_empty(&mut target);
        // two seats whose blocks lie between each other
        let [stays, leaves, other, back] = [0, 1, 2, 3];
        let ids = own(7, rows);
        for part in ids.chunks(700) {
            for seat in [stays, leaves] {
                target.prompt_block(seat, part, false).unwrap();
            }
        }
        for step in 0..steps {
            let token = 40 + step as u32;
            target.decode(&[(stays, token), (leaves, token)]).unwrap();
        }
        let positions = target.position(leaves);
        assert_eq!(positions, rows + steps);
        let held = target.state_digests(leaves).unwrap();
        assert_eq!(held, target.state_digests(stays).unwrap());
        assert!(!target.may_leave(leaves, positions + 1) && target.may_leave(leaves, positions));
        let bytes = target.seat_bytes(positions);
        let cards = target.grid.cards.iter().zip(&bytes);
        let begun = Instant::now();
        let pages = cards.map(|(card, &bytes)| {
            let context = card.runner.context();
            MemoryBuffer::allocate(context, bytes as u64, MemoryKind::HostData).unwrap()
        });
        let pages = pages.collect::<Vec<_>>();
        let given = begun.elapsed();
        let places = pages.iter().map(MemoryBuffer::va).collect::<Vec<_>>();
        let begun = Instant::now();
        target.save_seat(leaves, positions, &places).unwrap();
        let left = begun.elapsed();
        assert_eq!(
            target.state_digests(leaves).unwrap(),
            held,
            "the seat that is read"
        );
        target.retire(leaves).unwrap();
        target
            .prompt_block(other, &own(9, rows + 40), false)
            .unwrap();
        let begun = Instant::now();
        let blocks = target.load_seat(back, (positions, false), &places).unwrap();
        let came = begun.elapsed();
        assert_eq!(blocks.len(), positions.div_ceil(BLOCK_POSITIONS));
        eprintln!(
            "a seat of {positions}: {bytes:?} bytes a card, pages in {given:?}, left in {left:?}, came back in {came:?}"
        );
        assert_eq!(target.position(back), positions);
        assert_eq!(
            target.state_digests(back).unwrap(),
            held,
            "{positions} back"
        );
        assert!(target.load_seat(back, (positions, false), &places).is_err());
        assert!(
            next(&mut target, back) == next(&mut target, stays),
            "behind {positions}"
        );
    }
}
