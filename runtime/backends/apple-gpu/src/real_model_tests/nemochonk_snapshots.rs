// =============================================================================
// File: nemochonk_snapshots.rs
// Description: The turns of a chat on NemoChonk Nano, on Metal through the plugin tables: a prompt whose pass keeps the state inside
//              it, the seat that goes on from its end, seats that attach what it published, alone and in one call, and what no
//              handle is given for, each against the uncut prompt.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib real_model_tests::nemochonk_nano_iq2_xxs_goes_on -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the two flags of this model's snapshot store promise.** `FLAG_IN_PASS_SNAPSHOTS` (ABI 34): a prompt that keeps the state
//! at the shared `kept_snapshot` of its end answers the bits of one that keeps none, and the state is that of the positions
//! before it. `FLAG_STANDING_CUT_EXACT` (ABI 63): a prompt that begins where a seat stands, at any position, answers the uncut
//! prompt's bits and leaves its records. The rows behind a beginning have every count at which a prompt pass takes another tile:
//! 64 rows a tile, the last 32 of them in tiles of 16, more in a part of a whole one.

use super::nemochonk_group31::{
    CHUNK, DecodeRows, Release, Report, SEATS, WINDOW, extended, model, open_on_units, pick, ran,
    records, stopped, with_nano,
};
use super::*;
use std::ops::Range;
use tenta_schedule::nemochonk::{SNAPSHOT_GRID, kept_snapshot};

/// The end of a chat's first prompt and that of its second, which begins with all of the first. The first ones end 16 to 47
/// positions behind what is kept of them, at a call's end, across an extent's, and past the index's limit.
const TURNS: [(usize, usize); 16] = [
    (48, 49),
    (57, 90),
    (79, 160),
    (81, 145),
    (100, 108),
    (133, 230),
    (200, 216),
    (271, 303),
    (300, 333),
    (529, 700),
    (560, 572),
    (2063, 2064),
    (2064, 2200),
    (2100, 2111),
    (4111, 4200),
    (4150, 4213),
];
/// The chats at once.
const TOGETHER: usize = 4;
/// Decode steps behind each second prompt.
const STEPS: usize = 3;
const SCOPE: u32 = PrefixShareRepr::SCOPE_CONTEXT;
const OWNER: (u64, u64) = (31, 7);

/// The position kept inside a prompt that ends at `end`.
pub(super) fn kept(end: usize) -> usize {
    kept_snapshot(end as u64).expect("a prompt long enough") as usize
}

/// The first `count` tokens of one long text.
fn beginning(count: usize) -> Vec<u32> {
    let mut tokens = extended(WINDOW as usize / 2);
    tokens.truncate(count);
    tokens
}

/// A part of a prompt on a seat.
type Part<'a> = (u32, &'a [u32], Range<usize>);

/// `tokens[positions]` of every part, a chunk of each a call: the row of every part that ends its prompt.
fn parts(stepping: &mut Stepping, asked: &[Part<'_>]) -> Vec<Vec<u8>> {
    let mut rows = vec![Vec::new(); asked.len()];
    let longest = asked.iter().map(|own| own.2.len()).max().unwrap_or(0);
    for behind in (0..longest).step_by(CHUNK) {
        let (mut calls, mut ends, mut deciding) = (Vec::new(), Vec::new(), Vec::new());
        for (at, (slot, tokens, positions)) in asked.iter().enumerate() {
            let first = positions.start + behind;
            let end = positions.end.min(first + CHUNK);
            if first >= end {
                continue;
            }
            let decides = end == tokens.len();
            deciding.extend(decides.then_some(at));
            calls.push((*slot, decides, first as u64, tokens[first..end].to_vec()));
            ends.push(Some(tokens.len() as u64));
        }
        let answered = ran(
            "parts of prompts",
            stepping.prefill_rows_ending(&calls, &ends),
        );
        for (at, row) in deciding.into_iter().zip(answered) {
            rows[at] = row;
        }
    }
    rows
}

pub(super) fn part(
    stepping: &mut Stepping,
    slot: u32,
    tokens: &[u32],
    positions: Range<usize>,
) -> Vec<u8> {
    parts(stepping, &[(slot, tokens, positions)]).remove(0)
}

/// The same in one call that stops at every block's end, and how often it did.
fn by_blocks(stepping: &mut Stepping, slot: u32, tokens: &[u32]) -> (Vec<u8>, usize) {
    let inputs = [tenta_device::plugin::repr::PrefillChunkInput {
        slot,
        decides: true,
        decode_row: false,
        first_position: 0,
        tokens,
        prompt_end: tokens.len() as u64,
    }];
    let seat = stepping.seat(slot);
    let mut row = vec![0_f32; stepping.row_bytes / 4];
    let mut stops = 0;
    loop {
        let mut lent = [row.as_mut_slice()];
        let answer =
            stepping
                .adapter
                .prefill_rows_cut(stepping.executable, &seat, &inputs, &mut lent, 1);
        if !stopped(&answer) {
            ran("a prompt by its blocks", answer);
            let bytes = row.iter().flat_map(|own| own.to_le_bytes()).collect();
            return (bytes, stops);
        }
        stops += 1;
    }
}

/// The same as one run of its chunks (ABI group 48).
fn run(stepping: &mut Stepping, slot: u32, tokens: &[u32]) -> Vec<u8> {
    let chunks = tokens.chunks(CHUNK).enumerate();
    let chunks = chunks.map(|(at, own)| ((at * CHUNK) as u64, own.to_vec()));
    let chunks = chunks.collect::<Vec<_>>();
    let (written, row) = ran("a run", stepping.prefill_chunk_run(slot, &chunks));
    assert_eq!(written, chunks.len() as u64, "every chunk of a run");
    row
}

pub(super) fn store(stepping: &mut Stepping, bytes: u64) {
    let seat = stepping.seat(0);
    let set = stepping.adapter.set_snapshot_budget(&seat, bytes);
    ran("a snapshot budget", set);
}

pub(super) fn publish(stepping: &mut Stepping, slot: u32, handle: u64, positions: usize) -> u32 {
    let share = stepping.share(slot, handle, positions as u64, SCOPE, OWNER);
    ran("a publication", stepping.adapter.publish_prefix(&share))
}

pub(super) fn attach(stepping: &mut Stepping, slot: u32, handle: u64, positions: usize) {
    let share = stepping.share(slot, handle, positions as u64, SCOPE, OWNER);
    let attached = ran("an attach", stepping.adapter.attach_prefix(&share));
    assert_eq!(attached, positions as u64, "handle {handle} on seat {slot}");
}

pub(super) fn forget(stepping: &mut Stepping, handle: u64) {
    let share = stepping.share(0, handle, 0, SCOPE, OWNER);
    assert_eq!(ran("a drop", stepping.adapter.drop_prefix(&share)), 1);
}

fn release(stepping: &mut Stepping, slot: u32) {
    let seat = stepping.seat(slot);
    ran("a release", stepping.adapter.release_seat(&seat));
}

/// The pages set aside for prompts to come.
fn aside(stepping: &mut Stepping) -> usize {
    with_nano(stepping, |engine| engine.pages_aside())
}

/// Whether `slot` is promised `positions`.
fn promised(stepping: &mut Stepping, slot: u32, positions: usize) -> bool {
    let seat = stepping.seat(slot);
    let promise = stepping.adapter.reserve_seat(&seat, positions as u64);
    ran("a promise", promise).granted > 0
}

/// The extents and the kept pages somebody holds.
fn holding(stepping: &mut Stepping) -> [usize; 2] {
    with_nano(stepping, |engine| engine.extents_and_pages())
}

/// **What an uncut prompt answers** of a store that keeps nothing: its row, its records, the greedy tokens behind it, the rows of
/// their steps, and the records behind those.
struct Uncut {
    tokens: Vec<u32>,
    row: Vec<u8>,
    read: [u8; 32],
    steps: Vec<(u32, Vec<u8>)>,
    told: [u8; 32],
}

impl Uncut {
    fn of(stepping: &mut Stepping, tokens: Vec<u32>, steps_of: usize) -> Self {
        let row = part(stepping, 0, &tokens, 0..tokens.len());
        let read = records(stepping, 0);
        let mut steps = Vec::new();
        let mut token = pick(&row);
        for at in 0..steps_of {
            let step = [(0, token, (tokens.len() + at) as u64)];
            let row = ran("a step", stepping.rows_of(&step)).remove(0);
            steps.push((token, row));
            token = pick(&steps[at].1);
        }
        let told = records(stepping, 0);
        release(stepping, 0);
        Self {
            tokens,
            row,
            read,
            steps,
            told,
        }
    }

    fn name(&self, what: &str) -> String {
        format!("{what}, {} tokens", self.tokens.len())
    }

    /// Holds `slot`, whose prompt just answered `row`.
    fn holds(
        &self,
        stepping: &mut Stepping,
        report: &mut Report,
        slot: u32,
        row: &[u8],
        what: &str,
    ) {
        report.same_row(row, &self.row, || self.name(what));
        let own = records(stepping, slot);
        report.holds(own == self.read, || {
            format!("{} leaves other records", self.name(what))
        });
    }
}

/// A chat: its first prompt, and its second.
struct Chat {
    first: Uncut,
    second: Uncut,
}

impl Chat {
    fn kept(&self) -> usize {
        kept(self.first.tokens.len())
    }
}

/// Steps every one of `seats` as its uncut prompt was, all in one call, and holds the rows and what they leave.
fn step_all(stepping: &mut Stepping, report: &mut Report, seats: &[(u32, &Uncut)], what: &str) {
    for at in 0..STEPS {
        let steps = seats.iter().map(|(slot, own)| {
            let position = own.tokens.len() + at;
            (*slot, own.steps[at].0, position as u64)
        });
        let steps = steps.collect::<Vec<_>>();
        let rows = ran("steps behind a prompt", stepping.rows_of(&steps));
        for ((_, own), row) in seats.iter().zip(rows) {
            report.same_row(&row, &own.steps[at].1, || {
                own.name(&format!("{what}, step {at}"))
            });
        }
    }
    for (slot, own) in seats {
        let told = records(stepping, *slot);
        report.holds(told == own.told, || {
            own.name(&format!("{what}: other records behind the steps"))
        });
    }
}

/// **The second prompt of a chat answers as if it were its first.** Every uncut prompt runs with the store off, whole passes of the
/// recurrence and all. Then the first prompts of several chats are read in shared calls that keep a state inside each, which moves
/// no row; one is read alone, and one by its blocks. Each publishes what was kept, and goes on from its own end, writing in the
/// extent it shares. Two others attach the handle and read the rest in one call with everybody else's, behind another prompt's
/// rows, so that no tile begins where it does alone; and one attaches it after all of them have written on, alone. Each is held to
/// the uncut second prompt in its row, its records and the steps behind it. In the end nothing is held that nobody names.
///
/// **Mutation:** keep the state behind the whole pass (`SeatRows::until_kept` answering all rows): the readers' records differ. Let
/// a reader go on in the extent it attached (`SeatExtents::grow` without the copy): the seats behind it hold its codes.
pub(super) fn goes_on_from_a_cut(release_of: &Release) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = open_on_units(&model(release_of), DecodeRows::Codes, WINDOW);
    let mut report = Report::default();
    store(&mut stepping, 1);
    let seat = stepping.seat(0);
    let answer = ran(
        "the snapshot store",
        stepping.adapter.get_snapshot_store(&seat),
    );
    assert_eq!(answer.grid_positions, SNAPSHOT_GRID);
    assert_eq!(
        answer.flags,
        tenta_device::plugin::repr::SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT
            | tenta_device::plugin::repr::SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS
    );
    let beside = extended(77);
    for (group, turns) in TURNS.chunks(TOGETHER).enumerate() {
        store(&mut stepping, 0);
        let chats = turns.iter().map(|&(first, second)| Chat {
            first: Uncut::of(&mut stepping, beginning(first), 0),
            second: Uncut::of(&mut stepping, beginning(second), STEPS),
        });
        let chats = chats.collect::<Vec<_>>();
        store(&mut stepping, 1);
        let handle = |at: usize| (group * TOGETHER + at) as u64 + 1;
        let writer = |at: usize| 1 + at as u32;

        // the first prompts, together, and each alone or by its blocks
        let asked = chats.iter().enumerate().map(|(at, own)| {
            let tokens = &own.first.tokens[..];
            (writer(at), tokens, 0..tokens.len())
        });
        let rows = parts(&mut stepping, &asked.collect::<Vec<_>>());
        for (at, (own, row)) in chats.iter().zip(rows).enumerate() {
            let what = "a first prompt among others";
            own.first
                .holds(&mut stepping, &mut report, writer(at), &row, what);
            let given = publish(&mut stepping, writer(at), handle(at), own.kept());
            report.holds(given == 1, || own.first.name("no handle"));
            let given = publish(&mut stepping, writer(at), 98, own.kept());
            report.holds(given == 0, || own.first.name("a state handed over twice"));

            let end = own.first.tokens.len();
            let row = part(&mut stepping, 30, &own.first.tokens, 0..end);
            own.first
                .holds(&mut stepping, &mut report, 30, &row, "a first prompt alone");
            release(&mut stepping, 30);
            // the host sends a lone prompt's chunks as one run, whose passes go on behind what is kept
            let (row, what) = if end <= CHUNK {
                let (row, stops) = by_blocks(&mut stepping, 31, &own.first.tokens);
                report.holds(stops > 0, || own.first.name("no stop"));
                (row, format!("a first prompt stopped {stops} times"))
            } else {
                let row = run(&mut stepping, 31, &own.first.tokens);
                (row, "a first prompt in one run of its chunks".to_owned())
            };
            own.first.holds(&mut stepping, &mut report, 31, &row, &what);
            let given = publish(&mut stepping, 31, 97, own.kept());
            report.holds(given == 1, || {
                own.first.name(&format!("no handle of {what}"))
            });
            release(&mut stepping, 31);
            attach(&mut stepping, 31, 97, own.kept());
            forget(&mut stepping, 97);
            let rest = own.kept()..own.second.tokens.len();
            let row = part(&mut stepping, 31, &own.second.tokens, rest);
            let what = format!("a reader behind {what}");
            own.second
                .holds(&mut stepping, &mut report, 31, &row, &what);
            release(&mut stepping, 31);
        }

        // the second prompts of the seats that read the first ones
        let asked = chats.iter().enumerate().map(|(at, own)| {
            let tokens = &own.second.tokens[..];
            (writer(at), tokens, own.first.tokens.len()..tokens.len())
        });
        let rows = parts(&mut stepping, &asked.collect::<Vec<_>>());
        for (at, (own, row)) in chats.iter().zip(rows).enumerate() {
            let what = "a seat that goes on";
            own.second
                .holds(&mut stepping, &mut report, writer(at), &row, what);
        }
        let seats = chats.iter().enumerate();
        let seats = seats.map(|(at, own)| (writer(at), &own.second));
        let seats = seats.collect::<Vec<_>>();
        step_all(&mut stepping, &mut report, &seats, "a seat that goes on");

        // two readers of each, in one call behind another prompt
        let readers = [10, 20].map(|first| {
            let seats = chats.iter().enumerate();
            seats.map(move |(at, own)| (first + at as u32, own, handle(at)))
        });
        let readers = readers.into_iter().flatten().collect::<Vec<_>>();
        let mut asked = vec![(0, &beside[..], 0..beside.len())];
        for &(slot, own, handle) in &readers {
            attach(&mut stepping, slot, handle, own.kept());
            let tokens = &own.second.tokens[..];
            asked.push((slot, tokens, own.kept()..tokens.len()));
        }
        let rows = parts(&mut stepping, &asked);
        for ((slot, own, _), row) in readers.iter().zip(&rows[1..]) {
            let what = "a reader among others";
            own.second
                .holds(&mut stepping, &mut report, *slot, row, what);
        }
        let seats = readers.iter().map(|own| (own.0, &own.1.second));
        let seats = seats.collect::<Vec<_>>();
        step_all(&mut stepping, &mut report, &seats, "a reader among others");

        // the publishers go, and the handles still hold what they were given for
        for slot in (0..=TOGETHER as u32).chain(readers.iter().map(|own| own.0)) {
            release(&mut stepping, slot);
        }
        for (at, own) in chats.iter().enumerate() {
            attach(&mut stepping, 30, handle(at), own.kept());
            let rest = own.kept()..own.second.tokens.len();
            let row = part(&mut stepping, 30, &own.second.tokens, rest);
            own.second
                .holds(&mut stepping, &mut report, 30, &row, "a reader alone");
            let seat = stepping.seat(30);
            ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
        }
        let held = holding(&mut stepping);
        let named = chats.iter().map(|own| own.kept().div_ceil(2048));
        let named = [named.sum::<usize>(), 0];
        report.holds(held == named, || {
            format!("{held:?} extents and pages are held for handles of {named:?}")
        });
        (0..chats.len()).for_each(|at| forget(&mut stepping, handle(at)));
        let held = holding(&mut stepping);
        report.holds(held == [0, 0], || {
            format!("{held:?} extents and pages are held for nobody")
        });
        eprintln!("nano turns {turns:?}");
    }
    no_handle(&mut stepping, &mut report);
    beside_prefixes(&mut stepping, &mut report);
    drop(stepping);
    executor::reset();
    report.end("prompts that go on from a cut");
}

/// **What no handle is given for, and what that leaves**: positions off the grid, others than the kept ones of a seat that stands
/// past them, a prompt with a row that has no number, a seat whose verify waits or whose kept rows do, and a pool with no room
/// for the page, which takes one that nobody asked for back first. Each answers a miss, and the seat goes on as it would have.
fn no_handle(stepping: &mut Stepping, report: &mut Report) {
    let own = Uncut::of(stepping, beginning(104), 0);
    let end = own.tokens.len();
    assert_eq!(kept(end), 64);
    let missed = |stepping: &mut Stepping, report: &mut Report, positions: usize, why: &str| {
        let before = holding(stepping);
        let given = publish(stepping, 1, 99, positions);
        let after = holding(stepping);
        report.holds(given == 0 && before == after, || {
            format!("{why}: answered {given}, {before:?} held before and {after:?} behind")
        });
    };
    part(stepping, 1, &own.tokens, 0..48);
    missed(stepping, report, 48, "positions off the grid");
    part(stepping, 1, &own.tokens, 48..80);
    missed(stepping, report, 32, "a seat that stands past them");
    release(stepping, 1);

    part(stepping, 1, &own.tokens, 0..61);
    let run = [(1, 61, own.tokens[61..64].to_vec())];
    ran("a verify", stepping.verify(&run));
    missed(stepping, report, 64, "a verify nobody has committed");
    ran("a commit", stepping.commit(&[(1, 3)]));
    missed(stepping, report, 64, "rows that wait apart from the state");
    release(stepping, 1);

    part(stepping, 1, &own.tokens, 0..32);
    with_nano(stepping, |engine| engine.spoil(1));
    part(stepping, 1, &own.tokens, 32..80);
    missed(stepping, report, 64, "a prompt with no number");
    release(stepping, 1);

    part(stepping, 1, &own.tokens, 0..64);
    let mut seats = 2..SEATS;
    // whole windows, and then an extent each until none is left
    for positions in [WINDOW, 2048] {
        for slot in seats.by_ref() {
            let seat = stepping.seat(slot);
            let promise = stepping.adapter.reserve_seat(&seat, positions);
            if ran("a promise", promise).granted == 0 {
                break;
            }
        }
    }
    let pages = holding(stepping)[1] + aside(stepping);
    report.holds(pages == 0, || {
        "a page nobody asked for held a promise back".to_owned()
    });
    missed(stepping, report, 64, "a pool with no room");
    let row = part(stepping, 1, &own.tokens, 64..end);
    own.holds(stepping, report, 1, &row, "a seat no handle was given for");
    report.holds(seats.next().is_some(), || {
        "the pool was not filled".to_owned()
    });
    (1..SEATS).for_each(|slot| release(stepping, slot));
    let held = holding(stepping);
    report.holds(held == [0, 0], || {
        format!("{held:?} extents and pages are held for nobody")
    });
}

/// **A pool that cached prefixes fill still keeps the state of a prompt's pass.** A server's pool looks like that after an hour:
/// inside the pass there is no room for a page. Idle handles hold a part of the pool and promises the rest. The next prompt's
/// promise is refused until a handle goes back, though the pages set aside would do; then the pass keeps its state in one of them,
/// and the publication gets it. Where the host has no handle to give it asks again, and the pages go to the promise.
///
/// Its drafting record comes the same way: the seat's first verify would find no room for one.
///
/// **Mutation:** let [`NanoEngine::asks_for_a_prefix`](crate::nano::NanoEngine) answer false: the promise takes the pages, and the
/// publication misses. Let the promise take no drafting record: the seat has none.
fn beside_prefixes(stepping: &mut Stepping, report: &mut Report) {
    const HANDLES: u64 = 12;
    let own = Uncut::of(stepping, beginning(300), 0);
    let end = own.tokens.len();
    for handle in 1..=HANDLES {
        part(stepping, 2, &own.tokens, 0..end);
        let given = publish(stepping, 2, handle, kept(end));
        report.holds(given == 1, || {
            format!("no handle {handle} of an empty pool")
        });
        release(stepping, 2);
    }
    let mut filling = 3..SEATS;
    for positions in [WINDOW as usize, 2048] {
        for slot in filling.by_ref() {
            if !promised(stepping, slot, positions) {
                break;
            }
        }
    }
    let before = aside(stepping);
    report.holds(before > 0, || {
        "promises took the pages while handles were idle".to_owned()
    });
    let mut dropped = 0;
    while dropped < HANDLES && !promised(stepping, 1, 2048) {
        dropped += 1;
        forget(stepping, dropped);
    }
    report.holds((1..HANDLES).contains(&dropped), || {
        format!("a promise beside idle handles came after {dropped} of them went")
    });
    let drafts = with_nano(stepping, |engine| engine.holds_drafting(1));
    report.holds(drafts, || {
        "a request of a full pool begins without its drafting record".to_owned()
    });
    let row = part(stepping, 1, &own.tokens, 0..end);
    own.holds(stepping, report, 1, &row, "a prompt in a full pool");
    let given = publish(stepping, 1, 99, kept(end));
    report.holds(given == 1, || {
        "a full pool kept no state inside the pass".to_owned()
    });

    // a host that has nothing to give: its second question is answered with the pages
    let slot = filling.next().expect("a seat nobody was promised");
    let asked = [(); 2].map(|()| promised(stepping, slot, 2048));
    report.holds(asked == [false, true], || {
        format!("a promise asked twice beside handles that stay was answered {asked:?}")
    });
    (1..SEATS).for_each(|slot| release(stepping, slot));
    (dropped + 1..=HANDLES)
        .chain([99])
        .for_each(|handle| forget(stepping, handle));
    let held = holding(stepping);
    report.holds(held == [0, 0], || {
        format!("{held:?} extents and pages are held for nobody")
    });
}
