// =============================================================================
// File: chain.rs
// Description: Divided BF16 sums of Nano behind one another in the same rooms of four cards: what waits for what, bits, and the words of bad rows.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia columns::chain -- --ignored --test-threads 1
// =============================================================================

//! A pass of a tensor group runs one matrix after another in the same rooms, two lanes of rows beside each other. These tests queue such passes the
//! decision's way: a card makes its quarter for every row, and the owner of a row adds `((q0 + q1) + q2) + q3` and takes the scale off once.
//!
//! **A queue is a list of acts that say which bytes they read and write.** The launches and copies bind those very bytes, so the list cannot say
//! something else than the cards do. [`races`] asks of every two acts that meet in a byte whether the streams and events put them in order.
//! A list without a race leaves what its acts would leave one at a time. This needs no card, and a wait that is missing is named there.
//!
//! **On the cards every matrix, lane and row has other values**, so bytes of another matrix give other sums. What is right comes from
//! each matrix alone, by operands that the host lifted and sums that it added. A wait is left out by holding back the stream that it waits for: then
//! the act behind it is early each time, and not by chance.
//!
//! **Where nothing comes back** ([`Kind::Heads`]: the heads read rows and send no quarters) waits are needed that no exchange gives: for the rows that
//! a card still reads, for the copies that still leave their owner and, where a whole pass only reads, for the words that it tells.

use super::exchange::{Gate, Said};
use super::tiles::Make;
use super::whole::{ANSWERS, FILL, Item, LIMIT, LINE, SHARE, Seat, by_definition, part};
use super::*;
use crate::driver::{Event, Stream, StreamKind};
use std::collections::BTreeMap;
use std::time::Duration;

const LANES: usize = 2;
const HIDDEN: usize = 3072;
/// Room behind everything that a card writes.
const BEHIND: usize = 4096;

/// The steps of every pass of a queue.
type Passes = &'static [&'static [Kind]];

/// What a step multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `wo_gate`, and `wo` over the answers of the heads.
    Mixer,
    /// `wo_gate` alone: every card reads the rows of all owners, and nothing comes back to them.
    Heads,
    /// `w1` and `w2` of so many hidden units.
    Feed(usize),
}

impl Kind {
    const fn up(self) -> usize {
        match self {
            Self::Feed(up) => up,
            _ => ANSWERS,
        }
    }

    fn is_feed(self) -> bool {
        matches!(self, Self::Feed(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Room {
    /// What a step is given: the hidden rows that the card owns, and the answers of its heads for all rows.
    State(usize),
    Answers(usize),
    Zeros,
    /// Rooms that serve one step after another.
    Rounded,
    Words,
    Up,
    Narrow,
    Made,
    Came,
    CameWords,
    Sums,
    /// What the test looks at: a card's rows of `wo_gate` and its sums by the step, and the words of its rows by the pass, those of each card.
    Gates(usize),
    Kept(usize),
    Told(usize),
}

/// A card, a lane and a room there.
type Place = (usize, usize, Room);

#[derive(Clone, Debug)]
struct Use {
    place: Place,
    bytes: Range<usize>,
    writes: bool,
}

const fn reads(place: Place, bytes: Range<usize>) -> Use {
    Use {
        place,
        bytes,
        writes: false,
    }
}

const fn writes(place: Place, bytes: Range<usize>) -> Use {
    Use {
        place,
        bytes,
        writes: true,
    }
}

impl Use {
    /// Whether the two touch a byte that one of them writes.
    fn meets(&self, other: &Self) -> bool {
        self.place == other.place
            && (self.writes || other.writes)
            && self.bytes.start < other.bytes.end
            && other.bytes.start < self.bytes.end
    }
}

/// A stream: that of a card's launches, or that of the copies of a lane from one card to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Line {
    Work(usize),
    Hand([usize; 3]),
}

/// What is recorded: a card has made what it hands out of a lane, it has read rows for which it sends nothing back, or a copy from one card to another came.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Sign {
    Made([usize; 2]),
    Read([usize; 2]),
    Came([usize; 3]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Why {
    /// What is read has to be there.
    Data,
    /// What was there has to be read before it goes.
    Reuse,
    /// A card hands to one card and gets from one at a time. No order of bytes may rest on it.
    Turn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Deed {
    Record(Sign),
    Wait(Sign, Why),
    Copy,
    /// Round rows of so many columns. Reads them, writes BF16 and raises words.
    Round(usize),
    /// The card's rows of the first matrix of a step, and its quarter of the second.
    First(usize),
    Quarter(usize),
    /// Reads the four quarters in the order of the sum.
    Sum(usize),
}

#[derive(Clone, Debug)]
struct Act {
    line: Line,
    deed: Deed,
    uses: Vec<Use>,
}

/// The rows of a lane that each card owns.
fn owned(tokens: usize) -> [Range<usize>; QUARTERS] {
    std::array::from_fn(|card| tokens * card / QUARTERS..tokens * (card + 1) / QUARTERS)
}

fn times(rows: &Range<usize>, by: usize) -> Range<usize> {
    rows.start * by..rows.end * by
}

/// Behind what the card made last.
fn marked(lane: usize) -> impl Fn(usize) -> Option<(Sign, Why)> {
    move |from| Some((Sign::Made([lane, from]), Why::Data))
}

struct Planner<'a> {
    kinds: &'a [Kind],
    tokens: [usize; LANES],
    acts: Vec<Act>,
    /// Copies of which the card that they left has heard nothing.
    leaving: BTreeSet<[usize; 3]>,
    /// Cards that read a lane's rows and sent nothing back.
    unread: BTreeSet<[usize; 2]>,
}

/// Queue some passes of steps over two lanes of so many rows.
///
/// A pass without a step is refused: it rounds nothing, so it has no words to tell, and no act of it could say that they are there.
fn plan(passes: &[&[Kind]], tokens: [usize; LANES]) -> Vec<Act> {
    assert!(
        passes.iter().all(|own| !own.is_empty()),
        "a pass without a step has no words to tell"
    );
    let kinds = passes.concat();
    let mut planner = Planner {
        kinds: &kinds,
        tokens,
        acts: Vec::new(),
        leaving: BTreeSet::new(),
        unread: BTreeSet::new(),
    };
    let mut step = 0;
    for (pass, own) in passes.iter().enumerate() {
        planner.opens();
        for _ in *own {
            planner.step(step);
            step += 1;
        }
        planner.tells(pass, own);
    }
    planner.acts
}

impl Planner<'_> {
    fn push(&mut self, line: Line, deed: Deed, uses: Vec<Use>) {
        self.acts.push(Act { line, deed, uses });
    }

    fn work(&mut self, card: usize, deed: Deed, uses: Vec<Use>) {
        self.push(Line::Work(card), deed, uses);
    }

    /// The lanes that have rows.
    fn lanes(&self) -> impl Iterator<Item = usize> + use<> {
        let tokens = self.tokens;
        (0..LANES).filter(move |&lane| tokens[lane] > 0)
    }

    /// The cards that own rows of a lane, but for one.
    fn owners(&self, lane: usize, but: usize) -> Vec<usize> {
        let owned = owned(self.tokens[lane]);
        let some = |card: &usize| *card != but && !owned[*card].is_empty();
        (0..QUARTERS).filter(some).collect()
    }

    /// Wait for copies that left a card, where nothing came back that says that they ended.
    fn let_leave(&mut self, card: usize, lane: usize) {
        for to in 0..QUARTERS {
            if self.leaving.remove(&[lane, card, to]) {
                let came = Sign::Came([lane, card, to]);
                self.work(card, Deed::Wait(came, Why::Reuse), Vec::new());
            }
        }
    }

    /// Hand bytes from card to card in turns. `bytes` names them for an edge, or nothing where it has none. `behind`: what the copies of a card
    /// wait for. An exchange without that reads only what was there before one that had it.
    fn hand(
        &mut self,
        lane: usize,
        behind: impl Fn(usize) -> Option<(Sign, Why)>,
        bytes: impl Fn(usize, usize) -> Option<[Use; 2]>,
    ) {
        let edge = |from: usize, to: usize| {
            let uses = (from != to).then(|| bytes(from, to)).flatten();
            uses.filter(|uses| !uses[0].bytes.is_empty())
        };
        for now in 1..QUARTERS {
            for from in 0..QUARTERS {
                let to = (from + now) % QUARTERS;
                let Some(uses) = edge(from, to) else {
                    continue;
                };
                let line = Line::Hand([lane, from, to]);
                let mut wait = |sign, why| self.push(line, Deed::Wait(sign, why), Vec::new());
                if let Some((sign, why)) = behind(from) {
                    wait(sign, why);
                }
                let before = now - 1;
                let turns = [
                    (from, (from + before) % QUARTERS),
                    ((to + QUARTERS - before) % QUARTERS, to),
                ];
                for (from, to) in turns.into_iter().filter(|_| now > 1) {
                    if edge(from, to).is_some() {
                        wait(Sign::Came([lane, from, to]), Why::Turn);
                    }
                }
                if uses[1].place.2 == Room::Rounded && self.unread.contains(&[lane, to]) {
                    let read = Sign::Read([lane, to]);
                    self.push(line, Deed::Wait(read, Why::Reuse), Vec::new());
                }
                self.push(line, Deed::Copy, uses.into());
                self.push(line, Deed::Record(Sign::Came([lane, from, to])), Vec::new());
                self.leaving.insert([lane, from, to]);
            }
        }
    }

    fn takes(&mut self, card: usize, lane: usize, from: &[usize]) {
        for &from in from {
            let came = Sign::Came([lane, from, card]);
            self.work(card, Deed::Wait(came, Why::Data), Vec::new());
        }
    }

    fn opens(&mut self) {
        for lane in self.lanes() {
            for card in 0..QUARTERS {
                self.let_leave(card, lane);
                let all = 0..4 * self.tokens[lane];
                let uses = [
                    reads((card, lane, Room::Zeros), all.clone()),
                    writes((card, lane, Room::Words), all),
                ];
                self.work(card, Deed::Copy, uses.into());
            }
        }
    }

    fn step(&mut self, step: usize) {
        self.lanes().for_each(|lane| self.rounds(step, lane));
        self.unread.clear();
        self.lanes().for_each(|lane| self.makes(step, lane));
        if self.kinds[step] != Kind::Heads {
            self.lanes().for_each(|lane| self.adds(step, lane));
            // every card waited for all that owned rows, and each of these for it
            self.leaving.clear();
        }
    }

    /// The owners round their rows and hand them to every card.
    fn rounds(&mut self, step: usize, lane: usize) {
        let owned = owned(self.tokens[lane]);
        for card in self.owners(lane, QUARTERS) {
            self.let_leave(card, lane);
            let own = &owned[card];
            let uses = [
                reads((card, lane, Room::State(step)), 0..own.len() * LINE),
                writes((card, lane, Room::Rounded), times(own, 2 * HIDDEN)),
                writes((card, lane, Room::Words), times(own, 4)),
            ];
            self.work(card, Deed::Round(HIDDEN), uses.into());
            self.work(card, Deed::Record(Sign::Made([lane, card])), Vec::new());
        }
        self.hand(lane, marked(lane), |from, to| {
            let own = times(&owned[from], 2 * HIDDEN);
            let source = reads((from, lane, Room::Rounded), own.clone());
            Some([source, writes((to, lane, Room::Rounded), own)])
        });
    }

    /// Every card makes its rows of the first matrix and its quarter of the second for all rows, and hands each owner its own.
    fn makes(&mut self, step: usize, lane: usize) {
        let (tokens, kind) = (self.tokens[lane], self.kinds[step]);
        let share = kind.up() / QUARTERS;
        let owned = owned(tokens);
        for card in 0..QUARTERS {
            self.takes(card, lane, &self.owners(lane, card));
            let at = |room| (card, lane, room);
            let up = 0..tokens * share * if kind.is_feed() { 2 } else { 4 };
            let uses = [
                reads(at(Room::Rounded), 0..2 * tokens * HIDDEN),
                writes(at(Room::Up), up.clone()),
            ];
            self.work(card, Deed::First(step), uses.into());
            if !kind.is_feed() {
                let uses = [
                    reads(at(Room::Up), up.clone()),
                    writes(at(Room::Gates(step)), up.clone()),
                ];
                self.work(card, Deed::Copy, uses.into());
            }
            if kind == Kind::Heads {
                self.work(card, Deed::Record(Sign::Read([lane, card])), Vec::new());
                self.unread.insert([lane, card]);
                continue;
            }
            let rows = if kind.is_feed() {
                reads(at(Room::Up), up)
            } else {
                let narrow = 0..2 * tokens * SHARE;
                let uses = [
                    reads(at(Room::Answers(step)), 0..4 * tokens * SHARE),
                    writes(at(Room::Narrow), narrow.clone()),
                    writes(at(Room::Words), 0..4 * tokens),
                ];
                self.work(card, Deed::Round(SHARE), uses.into());
                reads(at(Room::Narrow), narrow)
            };
            let uses = vec![rows, writes(at(Room::Made), 0..tokens * LINE)];
            self.work(card, Deed::Quarter(step), uses);
            self.work(card, Deed::Record(Sign::Made([lane, card])), Vec::new());
        }
        if kind != Kind::Heads {
            self.hand(lane, marked(lane), |from, to| {
                let bytes = owned[to].len() * LINE;
                let source = reads((from, lane, Room::Made), times(&owned[to], LINE));
                let target = (to, lane, Room::Came);
                Some([source, writes(target, from * bytes..(from + 1) * bytes)])
            });
        }
    }

    fn adds(&mut self, step: usize, lane: usize) {
        let owned = owned(self.tokens[lane]);
        for card in self.owners(lane, QUARTERS) {
            let others: Vec<_> = (0..QUARTERS).filter(|&from| from != card).collect();
            self.takes(card, lane, &others);
            let bytes = owned[card].len() * LINE;
            let at = |room| (card, lane, room);
            let mut uses: Vec<_> = (0..QUARTERS)
                .map(|quarter| {
                    if quarter == card {
                        reads(at(Room::Made), times(&owned[card], LINE))
                    } else {
                        reads(at(Room::Came), quarter * bytes..(quarter + 1) * bytes)
                    }
                })
                .collect();
            uses.push(writes(at(Room::Sums), 0..bytes));
            self.work(card, Deed::Sum(step), uses);
            let uses = [
                reads(at(Room::Sums), 0..bytes),
                writes(at(Room::Kept(step)), 0..bytes),
            ];
            self.work(card, Deed::Copy, uses.into());
        }
    }

    /// The owners get the words of every card, which by then have the bits of all steps of the pass.
    ///
    /// Where quarters came back in the pass, these copies wait for nothing: the same stream brought the quarters, behind everything that raises a
    /// word and behind the owner's reading of the words of the pass before. A pass that only reads has no such exchange. Then a card that owns no
    /// rows has sent nothing on that stream, and its words may not be cleared yet. One that owns some sent them behind its own words, but after one
    /// step nothing says that the owner has read the old ones. Both wait until the card has read the rows of all owners.
    fn tells(&mut self, pass: usize, steps: &[Kind]) {
        let quiet = steps.iter().all(|kind| *kind == Kind::Heads);
        for lane in self.lanes() {
            let owned = owned(self.tokens[lane]);
            let behind = |from: usize| {
                let why = if owned[from].is_empty() {
                    Some(Why::Data)
                } else {
                    (pass > 0 && steps.len() == 1).then_some(Why::Reuse)
                };
                why.filter(|_| quiet)
                    .map(|why| (Sign::Read([lane, from]), why))
            };
            self.hand(lane, behind, |from, to| {
                let bytes = 4 * owned[to].len();
                let source = reads((from, lane, Room::Words), times(&owned[to], 4));
                let target = (to, lane, Room::CameWords);
                Some([source, writes(target, from * bytes..(from + 1) * bytes)])
            });
            for from in (0..QUARTERS).filter(|&from| behind(from).is_some()) {
                // every owner takes a word that came behind this card's reading, and only rows went to a card that owns none
                self.unread.remove(&[lane, from]);
                if owned[from].is_empty() {
                    self.leaving
                        .retain(|&[own, _, to]| (own, to) != (lane, from));
                }
            }
            for card in self.owners(lane, QUARTERS) {
                let bytes = 4 * owned[card].len();
                for from in 0..QUARTERS {
                    let place = from * bytes..(from + 1) * bytes;
                    let source = if from == card {
                        reads((card, lane, Room::Words), times(&owned[card], 4))
                    } else {
                        self.takes(card, lane, &[from]);
                        reads((card, lane, Room::CameWords), place.clone())
                    };
                    let target = writes((card, lane, Room::Told(pass)), place);
                    self.work(card, Deed::Copy, vec![source, target]);
                }
            }
        }
    }
}

/// What the streams and events of a queue put in order: for each act its stream, and how many acts of every stream are known to have ended by it.
///
/// An act is behind the one before it on its stream, and a wait is behind the last record of its event in the queue, as the driver has it. The
/// driver lets a wait for an event that nobody recorded pass at once. Such a wait orders nothing, so a queue that has one is refused.
struct Order(Vec<(usize, Vec<u32>)>);

impl Order {
    fn of(acts: &[Act]) -> Result<Self, String> {
        let mut lines = BTreeMap::new();
        for act in acts {
            let next = lines.len();
            lines.entry(act.line).or_insert(next);
        }
        let mut last = vec![vec![0_u32; lines.len()]; lines.len()];
        let mut recorded: BTreeMap<Sign, Vec<u32>> = BTreeMap::new();
        let mut known = Vec::new();
        for act in acts {
            let line = lines[&act.line];
            let now = &mut last[line];
            if let Deed::Wait(sign, _) = act.deed {
                let Some(before) = recorded.get(&sign) else {
                    return Err(format!(
                        "{:?} waits for {sign:?} before its record",
                        act.line
                    ));
                };
                for (own, other) in now.iter_mut().zip(before) {
                    *own = (*own).max(*other);
                }
            }
            now[line] += 1;
            if let Deed::Record(sign) = act.deed {
                recorded.insert(sign, now.clone());
            }
            known.push((line, now.clone()));
        }
        Ok(Self(known))
    }

    /// Whether an act ended before a later one of the queue begins.
    fn has(&self, early: usize, late: usize) -> bool {
        let (line, clock) = &self.0[early];
        self.0[late].1[*line] >= clock[*line]
    }
}

/// Every two acts that meet in a byte which one of them writes, and that nothing puts in order. Each pair in the order of the queue.
fn races(acts: &[Act]) -> Result<Vec<[usize; 2]>, String> {
    let order = Order::of(acts)?;
    let mut seen: BTreeMap<Place, Vec<usize>> = BTreeMap::new();
    let mut found = Vec::new();
    for (at, act) in acts.iter().enumerate() {
        for own in &act.uses {
            let before = seen.entry(own.place).or_default();
            for &early in before.iter().filter(|&&early| early < at) {
                if !order.has(early, at)
                    && acts[early].uses.iter().any(|other| own.meets(other))
                    && found.last() != Some(&[early, at])
                {
                    found.push([early, at]);
                }
            }
            if before.last() != Some(&at) {
                before.push(at);
            }
        }
    }
    Ok(found)
}

const NONE: Result<Vec<[usize; 2]>, String> = Ok(Vec::new());

fn without(acts: &[Act], leaves: impl Fn(usize, Deed) -> bool) -> Vec<Act> {
    let all = acts.iter().enumerate();
    all.filter(|(at, act)| !leaves(*at, act.deed))
        .map(|(_, act)| act.clone())
        .collect()
}

const fn is_turn(deed: Deed) -> bool {
    matches!(deed, Deed::Wait(_, Why::Turn))
}

/// Passes with every kind of step behind every kind. The last one only reads, behind one whose quarters came back.
const PASSES: [&[Kind]; 3] = [
    &[
        Kind::Mixer,
        Kind::Feed(4096),
        Kind::Heads,
        Kind::Heads,
        Kind::Mixer,
        Kind::Mixer,
        Kind::Heads,
        Kind::Feed(12_288),
        Kind::Feed(4096),
        Kind::Mixer,
        Kind::Heads,
    ],
    &[Kind::Heads, Kind::Mixer],
    &[Kind::Heads],
];

#[test]
fn the_passes_have_every_kind_behind_every_kind() {
    let kind = |own: &Kind| match own {
        Kind::Mixer => 0,
        Kind::Heads => 1,
        Kind::Feed(_) => 2,
    };
    let pairs = PASSES.iter().flat_map(|own| own.windows(2));
    let pairs: BTreeSet<_> = pairs.map(|pair| [kind(&pair[0]), kind(&pair[1])]).collect();
    assert_eq!(pairs.len(), 9, "{pairs:?}");
}

/// Asks of a queue that it has no race, and that it gets one without any of its waits. Gives what goes wrong then: the reason of the wait, the
/// room, and which of the two uses writes.
fn what_waits_keep(acts: &[Act]) -> BTreeSet<(Why, Room, [bool; 2])> {
    assert_eq!(races(acts), NONE);
    let mut lost = BTreeSet::new();
    for (at, act) in acts.iter().enumerate() {
        let Deed::Wait(_, why) = act.deed else {
            continue;
        };
        let less = without(acts, |own, _| own == at);
        let races = races(&less).unwrap();
        assert!(!races.is_empty(), "{act:?} orders nothing");
        for [early, late] in races {
            for a in &less[early].uses {
                let met = less[late].uses.iter().filter(|b| b.meets(a));
                lost.extend(met.map(|b| (why, a.place.2, [a.writes, b.writes])));
            }
        }
    }
    lost
}

/// Streams and events put every two uses of a byte in order, for lanes of any number of rows, also where cards own none, and the turns of the
/// copies are not needed for that. No other wait can be left out. What goes wrong without one is of every kind in the rooms that are used again.
#[test]
fn every_wait_orders_bytes_and_every_use_is_in_order() {
    let of = |tokens: [usize; LANES]| {
        let all = plan(&PASSES, tokens);
        assert_eq!(races(&all), NONE, "{tokens:?}");
        let acts = without(&all, |_, deed| is_turn(deed));
        assert!(acts.len() < all.len() || tokens == [1, 0]);
        what_waits_keep(&acts)
    };
    let lanes = [[1, 0], [0, 3], [2, 5], [4, 4], [41, 9], [2049, 2048]];
    let lost: BTreeSet<_> = std::thread::scope(|threads| {
        let all = lanes.map(|tokens| threads.spawn(move || of(tokens)));
        all.into_iter()
            .flat_map(|own| own.join().unwrap())
            .collect()
    });
    const READ: [bool; 2] = [true, false];
    const OVER: [bool; 2] = [false, true];
    for (why, room, kinds) in [
        (Why::Data, Room::Rounded, READ),
        (Why::Data, Room::Rounded, OVER),
        (Why::Data, Room::Made, READ),
        (Why::Data, Room::Made, OVER),
        (Why::Data, Room::Came, READ),
        (Why::Data, Room::Came, OVER),
        (Why::Data, Room::Words, READ),
        (Why::Data, Room::CameWords, READ),
        (Why::Reuse, Room::Rounded, OVER),
        (Why::Reuse, Room::Words, OVER),
        (Why::Reuse, Room::CameWords, OVER),
    ] {
        assert!(lost.contains(&(why, room, kinds)), "{why:?} {room:?}");
    }
}

/// Rows of two lanes. In all but one of them some card owns none.
const FEW: [[usize; LANES]; 4] = [[1, 0], [0, 3], [4, 4], [3, 5]];

/// Passes of which the last only reads. No quarters come back in it, so no exchange says that its words are there and that the old ones were
/// read. With each of [`FEW`]: how many pairs of acts have no order in `Words`, `CameWords` and `Rounded` if its copies of words wait for nothing.
/// The rows are among them because a pass behind it builds on these waits and has fewer of its own.
const QUIET: [(Passes, [[usize; 3]; 4]); 7] = [
    (&[&[Kind::Heads]], [[3, 0, 0], [3, 0, 0], [0; 3], [3, 0, 0]]),
    (
        &[&[Kind::Heads], &[Kind::Heads]],
        [[9, 3, 6], [9, 9, 6], [0, 24, 0], [9, 21, 6]],
    ),
    (
        &[&[Kind::Mixer], &[Kind::Heads]],
        [[3, 3, 0], [3, 9, 0], [0, 24, 0], [3, 21, 0]],
    ),
    (
        &[&[Kind::Feed(4096)], &[Kind::Heads]],
        [[3, 3, 0], [3, 9, 0], [0, 24, 0], [3, 21, 0]],
    ),
    (
        &[&[Kind::Mixer], &[Kind::Heads], &[Kind::Heads]],
        [[9, 9, 6], [9, 21, 12], [0, 48, 24], [9, 45, 24]],
    ),
    (
        &[&[Kind::Heads, Kind::Heads]],
        [[3, 0, 0], [3, 0, 0], [0; 3], [3, 0, 0]],
    ),
    (
        &[&[Kind::Mixer], &[Kind::Heads, Kind::Heads]],
        [[3, 3, 0], [3, 3, 0], [0; 3], [3, 3, 0]],
    ),
];

/// A pass that only reads needs waits of its own in front of its words, and no more of them than it has. Without them a card's words leave before
/// they are cleared, or come over those of the pass before that their owner has not read.
#[test]
fn a_pass_that_only_reads_tells_its_words_in_order() {
    for (passes, unordered) in QUIET {
        for (tokens, want) in FEW.into_iter().zip(unordered) {
            let all = plan(passes, tokens);
            assert_eq!(races(&all), NONE, "{passes:?} {tokens:?}");
            let acts = without(&all, |_, deed| is_turn(deed));
            what_waits_keep(&acts);
            let told = |at: usize, deed: Deed| {
                matches!(deed, Deed::Wait(Sign::Read(_), _))
                    && acts[at + 1].uses[1].place.2 == Room::CameWords
            };
            let less = without(&acts, told);
            let mut found = [0; 3];
            for [early, late] in races(&less).unwrap() {
                let [early, late] = [early, late].map(|at| &less[at].uses);
                let met = early.iter().filter(|a| late.iter().any(|b| b.meets(a)));
                let rooms: BTreeSet<_> = met.map(|own| own.place.2).collect();
                for room in rooms {
                    match room {
                        Room::Words => found[0] += 1,
                        Room::CameWords => found[1] += 1,
                        Room::Rounded => found[2] += 1,
                        _ => panic!("{passes:?} {tokens:?}: {room:?}"),
                    }
                }
            }
            assert_eq!(found, want, "{passes:?} {tokens:?}");
        }
    }
}

/// Every one or two passes of one or two steps, and every three of one step.
#[test]
fn short_passes_of_every_kind_are_in_order() {
    const KINDS: [Kind; 3] = [Kind::Mixer, Kind::Heads, Kind::Feed(4096)];
    let one: Vec<_> = KINDS.map(|kind| vec![kind]).into();
    let two = KINDS.map(|a| KINDS.map(|b| vec![a, b]));
    let some: Vec<_> = one
        .iter()
        .cloned()
        .chain(two.into_iter().flatten())
        .collect();
    let mut queues: Vec<Vec<&[Kind]>> = some.iter().map(|a| vec![&a[..]]).collect();
    for a in &some {
        queues.extend(some.iter().map(|b| vec![&a[..], &b[..]]));
    }
    for a in &one {
        for b in &one {
            queues.extend(one.iter().map(|c| vec![&a[..], &b[..], &c[..]]));
        }
    }
    assert_eq!(queues.len(), 12 + 144 + 27);
    for passes in &queues {
        for tokens in FEW {
            let all = plan(passes, tokens);
            assert_eq!(races(&all), NONE, "{passes:?} {tokens:?}");
            let acts = without(&all, |_, deed| is_turn(deed));
            assert_eq!(races(&acts), NONE, "{passes:?} {tokens:?}");
        }
    }
}

#[test]
#[should_panic(expected = "a pass without a step has no words to tell")]
fn a_pass_without_a_step_is_refused() {
    plan(&[&[Kind::Mixer], &[]], [1, 0]);
}

/// An order that rests on an event without a record is none.
#[test]
fn a_wait_before_its_record_is_refused() {
    let acts = plan(&[&[Kind::Mixer]], [1, 0]);
    let signs: BTreeSet<_> = acts.iter().filter_map(|act| waits_for(act.deed)).collect();
    assert!(!signs.is_empty());
    for sign in signs {
        let less = without(&acts, |_, deed| deed == Deed::Record(sign));
        let why = races(&less).unwrap_err();
        assert!(
            why.contains(&format!("{sign:?} before its record")),
            "{why}"
        );
    }
}

const fn waits_for(deed: Deed) -> Option<Sign> {
    if let Deed::Wait(sign, _) = deed {
        Some(sign)
    } else {
        None
    }
}

/// An owner reads each quarter of its rows once and in order, and every card makes its own quarter. Every row goes to every card.
#[test]
fn every_row_and_quarter_crosses_once() {
    for tokens in [[1, 0], [3, 41], [2049, 130]] {
        let acts = plan(&PASSES, tokens);
        let steps = PASSES.concat();
        let count = |deed: fn(Deed) -> Option<usize>, step: usize| {
            acts.iter()
                .filter(|act| deed(act.deed) == Some(step))
                .count()
        };
        let lanes = tokens.iter().filter(|&&tokens| tokens > 0).count();
        for (step, kind) in steps.iter().enumerate() {
            let quarters = count(
                |deed| {
                    if let Deed::Quarter(n) = deed {
                        Some(n)
                    } else {
                        None
                    }
                },
                step,
            );
            let sums = *kind != Kind::Heads;
            assert_eq!(quarters, usize::from(sums) * lanes * QUARTERS);
        }
        let crossed = |room: Room| -> usize {
            let copies = acts.iter().filter(|act| matches!(act.line, Line::Hand(_)));
            let into = copies.flat_map(|act| &act.uses);
            into.filter(|own| own.writes && own.place.2 == room)
                .map(|own| own.bytes.len())
                .sum()
        };
        let rows: usize = tokens.iter().sum();
        let sums = steps.iter().filter(|kind| **kind != Kind::Heads).count();
        assert_eq!(crossed(Room::Rounded), steps.len() * rows * 3 * 2 * HIDDEN);
        assert_eq!(crossed(Room::Made), 0);
        assert_eq!(crossed(Room::Came), sums * rows * 3 * LINE);
        assert_eq!(crossed(Room::CameWords), PASSES.len() * rows * 3 * 4);
        for act in &acts {
            if let (Line::Work(card), Deed::Sum(_)) = (act.line, act.deed) {
                let lane = act.uses[0].place.1;
                let own = &owned(tokens[lane])[card];
                for (quarter, used) in act.uses[..QUARTERS].iter().enumerate() {
                    let (room, at) = if quarter == card {
                        (Room::Made, own.start)
                    } else {
                        (Room::Came, quarter * own.len())
                    };
                    assert_eq!(used.place, (card, lane, room));
                    assert_eq!(used.bytes, at * LINE..(at + own.len()) * LINE);
                }
            }
        }
    }
}

/// The rows of a step and a lane, and what each matrix makes of them alone.
struct Text {
    state: Vec<f32>,
    answers: Vec<f32>,
    gates: Vec<f32>,
    sums: Vec<f32>,
}

/// The matrices of some steps on four cards in `turns` orders, and the rows of both lanes. No two steps have the same weights, and no two
/// rows the same values.
struct Work {
    seats: Vec<Seat>,
    items: Vec<Item>,
    kinds: Vec<Kind>,
    /// By the step and the lane.
    texts: Vec<[Text; LANES]>,
}

impl Work {
    fn new(kinds: Vec<Kind>, turns: usize, most: [usize; LANES]) -> Self {
        let seats = Seat::four();
        let bench = &seats[0].bench;
        let mut drawn: BTreeMap<usize, [Vec<u16>; 2]> = BTreeMap::new();
        let (mut items, mut texts) = (Vec::new(), Vec::new());
        for (step, kind) in kinds.iter().enumerate() {
            let up = kind.up();
            let pair = drawn.entry(up).or_insert_with(|| {
                [[up, HIDDEN], [HIDDEN, up]].map(|shape| {
                    let [weights, _] = made(shape, 0);
                    weights
                })
            });
            // whole columns further for every step: another matrix of the same values
            pair.iter_mut().for_each(|own| own.rotate_left(1009));
            let [first, second] = pair.each_ref().map(Vec::as_slice);
            let of =
                |lane: usize| Text::new(bench, (step, *kind, lane), most[lane], [first, second]);
            texts.push([of(0), of(1)]);
            items.push(Item::new(
                &seats,
                turns,
                format!("step {step}"),
                up,
                [first, second],
            ));
        }
        let work = Self {
            seats,
            items,
            kinds,
            texts,
        };
        work.tells_apart();
        work
    }

    /// Nobody could see bytes of another step where a row had the same sums in both.
    fn tells_apart(&self) {
        let rows = |of: fn(&Text) -> (&[f32], usize)| {
            for lane in 0..LANES {
                let all: Vec<_> = self.texts.iter().map(|own| of(&own[lane])).collect();
                let all: Vec<_> = all.into_iter().filter(|own| !own.0.is_empty()).collect();
                for (at, (a, width)) in all.iter().enumerate() {
                    for (b, _) in &all[..at] {
                        let mut pairs = a.chunks(*width).zip(b.chunks(*width));
                        assert!(pairs.all(|(a, b)| !same(a, b)), "two steps with equal rows");
                    }
                }
            }
        };
        rows(|text| (&text.gates, ANSWERS));
        rows(|text| (&text.sums, HIDDEN));
    }
}

impl Text {
    fn new(
        bench: &Bench,
        (step, kind, lane): (usize, Kind, usize),
        tokens: usize,
        [first, second]: [&[u16]; 2],
    ) -> Self {
        let mut seed = ((1 + step * LANES + lane) as u32).wrapping_mul(0x9e37_79b1);
        let mut rows = |columns: usize, kinds: &[usize]| -> Vec<f32> {
            (0..tokens)
                .flat_map(|token| row_of(kinds[token % kinds.len()], columns, &mut seed))
                .collect()
        };
        let state = rows(HIDDEN, &[0, 6]);
        let answers = if kind == Kind::Mixer {
            rows(ANSWERS, &[0, 6, 2, 4, 1])
        } else {
            Vec::new()
        };
        let mut text = Self {
            state,
            answers,
            gates: Vec::new(),
            sums: Vec::new(),
        };
        if tokens == 0 {
            return text;
        }
        let up = kind.up();
        let none = vec![0; tokens];
        let (rounded, words_of) = bench.rounded(&text.state, HIDDEN, &none);
        assert_eq!(words_of, none);
        let (file, tight) = (bench.given(&halves(first)), bench.given(&halves(&rounded)));
        let form = if kind.is_feed() { 3 } else { 1 };
        let raw = bench.product(
            form,
            matrix([up, HIDDEN].map(|n| n as u32)),
            (&file, 0),
            &tight,
            tokens,
        );
        let given = if kind.is_feed() {
            let pairs = raw.as_chunks::<2>().0.iter();
            pairs.map(|pair| u16::from_le_bytes(*pair)).collect()
        } else {
            text.gates = floats(&raw);
            if kind == Kind::Heads {
                return text;
            }
            let (rounded, words_of) = bench.rounded(&text.answers, ANSWERS, &none);
            assert_eq!(words_of, none);
            rounded
        };
        text.sums = by_definition(bench, [second, &given], up);
        assert!(text.sums.iter().all(|sum| sum.is_finite()));
        text
    }
}

/// A value outside the domain: in the hidden row that its owner rounds, or in the answers that the heads of a card give.
#[derive(Clone, Copy, Debug)]
struct Bad {
    step: usize,
    lane: usize,
    row: usize,
    heads: Option<usize>,
    value: f32,
}

/// Four cards in an order, with the rooms, streams and events of a queue.
struct Hall<'a> {
    work: &'a Work,
    turn: usize,
    tokens: [usize; LANES],
    /// The first step of every pass, and one behind the last.
    passes: Vec<usize>,
    rooms: BTreeMap<Place, (DeviceBuffer, usize)>,
    hands: BTreeMap<Line, Stream>,
    signs: BTreeMap<Sign, Event>,
    ends: BTreeMap<Line, Event>,
}

impl<'a> Hall<'a> {
    /// What the acts of a whole plan need. A queue may leave some of them out.
    fn new(
        work: &'a Work,
        turn: usize,
        passes: &[&[Kind]],
        (tokens, acts): ([usize; LANES], &[Act]),
    ) -> Self {
        assert_eq!(passes.concat(), work.kinds);
        let mut ends = vec![0];
        ends.extend(passes.iter().scan(0, |end, own| {
            *end += own.len();
            Some(*end)
        }));
        let mut hall = Self {
            work,
            turn,
            tokens,
            passes: ends,
            rooms: BTreeMap::new(),
            hands: BTreeMap::new(),
            signs: BTreeMap::new(),
            ends: BTreeMap::new(),
        };
        let mut sizes: BTreeMap<Place, usize> = BTreeMap::new();
        for act in acts {
            for own in &act.uses {
                let size = sizes.entry(own.place).or_default();
                *size = own.bytes.end.max(*size);
            }
            let card = Arc::clone(&hall.seat_of(act.line).bench.card);
            if let Deed::Record(sign) = act.deed {
                let event = || card.create_event().unwrap();
                hall.signs.entry(sign).or_insert_with(event);
            }
            if !hall.ends.contains_key(&act.line) {
                if matches!(act.line, Line::Hand(_)) {
                    let stream = card.create_stream(StreamKind::blocking());
                    hall.hands.insert(act.line, stream.unwrap());
                }
                hall.ends.insert(act.line, card.create_event().unwrap());
            }
        }
        for (place, size) in sizes {
            let room = hall.seat(place.0).alloc(size + BEHIND);
            hall.rooms.insert(place, (room, size));
        }
        hall
    }

    fn seat(&self, card: usize) -> &'a Seat {
        &self.work.seats[(card + self.turn) % QUARTERS]
    }

    /// A card hands out on streams of its own, as the wide pass of a group does.
    fn seat_of(&self, line: Line) -> &'a Seat {
        match line {
            Line::Work(card) | Line::Hand([_, card, _]) => self.seat(card),
        }
    }

    fn stream(&self, line: Line) -> &Stream {
        match line {
            Line::Work(card) => &self.seat(card).work,
            Line::Hand(_) => &self.hands[&line],
        }
    }

    /// Nothing of an earlier queue stays anywhere. Then the rows of every step, with some bad values among them.
    fn give(&self, bad: &[Bad]) {
        for (room, _) in self.rooms.values() {
            room.fill(FILL).unwrap();
        }
        for (&(card, lane, room), (buffer, size)) in &self.rooms {
            let (step, heads) = match room {
                Room::State(step) => (step, None),
                Room::Answers(step) => (step, Some(card)),
                Room::Zeros => {
                    buffer
                        .view(0, *size)
                        .unwrap()
                        .write(&vec![0; *size])
                        .unwrap();
                    continue;
                }
                _ => continue,
            };
            let text = &self.work.texts[step][lane];
            let (mut rows, first, columns) = match heads {
                Some(card) => {
                    let all = &text.answers[..self.tokens[lane] * ANSWERS];
                    let own = card * SHARE..(card + 1) * SHARE;
                    (taken(all, ANSWERS, own), 0, SHARE)
                }
                None => {
                    let own = owned(self.tokens[lane])[card].clone();
                    (text.state[times(&own, HIDDEN)].to_vec(), own.start, HIDDEN)
                }
            };
            for own in bad {
                let here = (own.step, own.lane, own.heads) == (step, lane, heads);
                let row = own.row.checked_sub(first).filter(|_| here);
                if let Some(row) = row.filter(|row| (row + 1) * columns <= rows.len()) {
                    rows[row * columns + (own.row * 7 + step) % columns] = own.value;
                }
            }
            let bytes = bytes_of(&rows);
            assert_eq!(bytes.len(), *size);
            buffer.view(0, *size).unwrap().write(&bytes).unwrap();
        }
    }

    fn launch(&self, act: &Act) {
        let views: Vec<_> = act
            .uses
            .iter()
            .map(|own| part(&self.rooms[&own.place].0, own.bytes.start, own.bytes.len()))
            .collect();
        let (seat, stream) = (self.seat_of(act.line), self.stream(act.line));
        let length = |at: usize| act.uses[at].bytes.len();
        let mut views = views.into_iter();
        let mut next = || views.next().unwrap();
        match act.deed {
            Deed::Copy => {
                let (source, target) = (next(), next());
                let bytes = source.len();
                target.copy_from_async(&source, bytes, stream).unwrap();
            }
            Deed::Round(columns) => {
                let own = [next(), next(), next()];
                seat.round(own, length(0) / (4 * columns), columns)
                    .run(stream);
            }
            Deed::First(step) | Deed::Quarter(step) => {
                let Line::Work(card) = act.line else {
                    panic!("a product on a stream of copies")
                };
                let (kind, pair) = (
                    self.work.kinds[step],
                    &self.work.items[step].held[self.turn][card],
                );
                let share = kind.up() / QUARTERS;
                let (make, shape, own, columns) = match act.deed {
                    Deed::First(_) if kind.is_feed() => {
                        (Make::Activated, [share, HIDDEN], &pair.up, HIDDEN)
                    }
                    Deed::First(_) => (Make::Sums, [share, HIDDEN], &pair.up, HIDDEN),
                    _ => (Make::Quarter, [HIDDEN, kind.up()], &pair.down, share),
                };
                let (rows, out) = (next(), next());
                let lines = Lines {
                    at: 0,
                    stride: columns,
                };
                let tokens = length(0) / (2 * columns);
                seat.product((make, shape), (&own.0, own.1), (&rows, lines), tokens, out)
                    .run(stream);
            }
            Deed::Sum(_) => {
                let quarters = std::array::from_fn(|_| next());
                seat.sum(quarters, next()).run(stream);
            }
            Deed::Record(_) | Deed::Wait(..) => unreachable!(),
        }
    }

    fn queue(&self, act: &Act) {
        let stream = self.stream(act.line);
        match act.deed {
            Deed::Record(sign) => self.signs[&sign].record(Some(stream)).unwrap(),
            Deed::Wait(sign, _) => stream.wait_peer_event(&self.signs[&sign]).unwrap(),
            _ => self.launch(act),
        }
    }

    /// Queue some acts and wait for their end. `early` names two of them: the first is held back until the second has ended. Only then may a queue
    /// have acts without an order.
    ///
    /// While the first is held, only what the second needs is queued behind it. The rest follows in its order when the second has ended. With the
    /// whole queue behind the gate a copy that waited for nothing did not run on these cards, beside five other streams that stood still.
    fn run(&self, acts: &[Act], early: Option<[usize; 2]>) -> Said<()> {
        let races = races(acts)?;
        if early.map_or(!races.is_empty(), |pair| !races.contains(&pair)) {
            return Err(format!("{early:?} is not what has no order: {races:?}"));
        }
        if let Some([held, late]) = early {
            let order = Order::of(acts)?;
            let (first, rest): (Vec<_>, Vec<_>) = (0..acts.len())
                .partition(|&at| at <= held || at == late || (at < late && order.has(at, late)));
            for &at in rest.iter().filter(|&&at| at < late) {
                let moved = waits_for(acts[at].deed).is_some_and(|sign| {
                    let mut ahead = first.iter().filter(|&&own| own > at);
                    ahead.any(|&own| acts[own].deed == Deed::Record(sign))
                });
                if moved {
                    return Err(format!("{:?} would wait for a later record", acts[at]));
                }
            }
            let card = &self.seat_of(acts[held].line).bench.card;
            let mut gate = None;
            for at in first {
                if at == held {
                    let stream = self.stream(acts[at].line);
                    gate = Some(Gate::close(card, stream, LIMIT)?);
                }
                self.queue(&acts[at]);
            }
            let mut gate = gate.ok_or("nothing is held")?;
            let stream = self.stream(acts[late].line);
            let event = self.seat_of(acts[late].line).bench.card.create_event();
            let event = event.unwrap();
            event.record(Some(stream)).unwrap();
            let ended = event.wait_within(LIMIT / 4).unwrap();
            let held = !gate.passed.wait_within(Duration::ZERO).unwrap();
            let late = gate.open();
            if !ended || !held || late {
                return Err(format!(
                    "not early: ended {ended}, held {held}, late {late}"
                ));
            }
            rest.iter().for_each(|&at| self.queue(&acts[at]));
        } else {
            acts.iter().for_each(|act| self.queue(act));
        }
        for (line, end) in &self.ends {
            end.record(Some(self.stream(*line))).unwrap();
        }
        for (line, end) in &self.ends {
            if !end.wait_within(LIMIT).unwrap() {
                return Err(format!("no end of {line:?}"));
            }
        }
        Ok(())
    }

    fn read(&self, place: Place) -> Vec<u8> {
        let (room, size) = &self.rooms[&place];
        let mut raw = vec![0; *size];
        room.view(0, *size).unwrap().read(&mut raw).unwrap();
        raw
    }

    /// Everything that differs from each matrix alone and from the words that the bad rows raise, and every byte behind a room. The sums of a bad row
    /// in its own step have no meaning and are left out.
    fn faults(&self, bad: &[Bad]) -> Vec<String> {
        let mut all = Vec::new();
        for (&place, (room, size)) in &self.rooms {
            let mut behind = vec![0; BEHIND];
            room.view(*size, BEHIND).unwrap().read(&mut behind).unwrap();
            if behind.iter().any(|byte| *byte != FILL) {
                all.push(format!("bytes behind {place:?}"));
            }
            let (card, lane, room) = place;
            let own = owned(self.tokens[lane])[card].clone();
            let compare = |step: usize,
                           rows: Range<usize>,
                           width: usize,
                           want: &dyn Fn(usize) -> Vec<f32>| {
                let found = floats(&self.read(place));
                assert_eq!(found.len(), rows.len() * width);
                let other = rows.zip(found.chunks(width)).filter(|(row, found)| {
                    let left = bad
                        .iter()
                        .any(|own| (own.step, own.lane, own.row) == (step, lane, *row));
                    !left && !same(found, &want(*row))
                });
                let other = other.count();
                (other > 0).then(|| format!("{other} rows of {place:?}"))
            };
            match room {
                Room::Gates(step) => {
                    let gates = &self.work.texts[step][lane].gates;
                    let want = |row: usize| gates[row * ANSWERS + card * SHARE..][..SHARE].to_vec();
                    all.extend(compare(step, 0..self.tokens[lane], SHARE, &want));
                }
                Room::Kept(step) => {
                    let sums = &self.work.texts[step][lane].sums;
                    let want = |row: usize| sums[row * HIDDEN..][..HIDDEN].to_vec();
                    all.extend(compare(step, own, HIDDEN, &want));
                }
                Room::Told(pass) => {
                    let steps = self.passes[pass]..self.passes[pass + 1];
                    let found = words(&self.read(place));
                    let want = (0..QUARTERS).flat_map(|from| {
                        let steps = steps.clone();
                        own.clone().map(move |row| {
                            let raised = bad.iter().any(|own| {
                                let by = own.heads.unwrap_or(card);
                                (own.lane, own.row, by) == (lane, row, from)
                                    && steps.contains(&own.step)
                            });
                            u32::from(raised)
                        })
                    });
                    if found != want.collect::<Vec<_>>() {
                        all.push(format!("words of {place:?}"));
                    }
                }
                _ => {}
            }
        }
        all
    }
}

/// Three passes in one queue: every row of every step has the sums of its matrix alone, in both lanes, with the copies in turns and all at once.
/// Lanes have no rows, fewer than cards, and rows on both sides of a block. Each card has every place in the group.
#[test]
#[ignore = "opens cards 0 to 3"]
fn a_chain_has_the_bits_of_each_matrix_alone() {
    let work = Work::new(PASSES.concat(), QUARTERS, [2049, 130]);
    for (tokens, turns) in [
        ([1, 0], QUARTERS),
        ([3, 130], QUARTERS),
        ([129, 2], QUARTERS),
        ([2049, 127], 1),
    ] {
        let all = plan(&PASSES, tokens);
        let hasty = without(&all, |_, deed| is_turn(deed));
        for turn in 0..turns {
            let hall = Hall::new(&work, turn, &PASSES, (tokens, &all));
            for acts in [&all, &hasty] {
                hall.give(&[]);
                hall.run(acts, None).unwrap();
                assert_eq!(hall.faults(&[]), Vec::<String>::new(), "{tokens:?} {turn}");
            }
        }
        println!(
            "{tokens:?}: {} acts, {turns} orders of the cards",
            all.len()
        );
    }
}

/// Bad values in every `every`th row, most of them in several steps, whose places take turns: the hidden row, then the answers of each card's heads.
fn bad_rows(kinds: &[Kind], tokens: [usize; LANES], every: usize) -> Vec<Bad> {
    const VALUES: [f32; 5] = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        18_446_744_073_709_551_616.,
        -3.0e38,
    ];
    let mut all = Vec::new();
    for (lane, tokens) in tokens.into_iter().enumerate() {
        for row in (0..tokens).step_by(every) {
            for (step, kind) in kinds.iter().enumerate() {
                // not every row has one in every step
                let way = (row / every + 3 * step) % (QUARTERS + 2);
                let heads = way.checked_sub(1).filter(|_| *kind == Kind::Mixer);
                if way <= QUARTERS && (way == 0 || heads.is_some()) {
                    all.push(Bad {
                        step,
                        lane,
                        row,
                        heads,
                        value: VALUES[(row + step) % VALUES.len()],
                    });
                }
            }
        }
    }
    all
}

/// Every wait is left out once, and the stream that it waits for is held back in front of the first act that needs its order. The act behind the
/// wait then ends early on real cards, and the sums or the words differ each time. With all waits the same queue has no fault. How many waits there
/// are of each kind is written down, so that none can leave the queue unseen.
#[test]
#[ignore = "opens cards 0 to 3"]
fn every_missing_wait_is_seen_on_the_cards() {
    // edges between two cards: 24 in the first case, 21 in the second and 12 in the third
    type Counts = &'static [((Why, &'static str), usize)];
    let cases: [(Passes, [usize; LANES], Counts); 3] = [
        (
            &[
                &[Kind::Mixer, Kind::Heads, Kind::Feed(4096), Kind::Mixer],
                &[Kind::Mixer],
            ],
            [41, 9],
            &[
                ((Why::Data, "came"), 264),
                ((Why::Data, "made"), 216),
                ((Why::Reuse, "came"), 48),
                ((Why::Reuse, "read"), 24),
            ],
        ),
        // the second pass only reads, and a card owns no rows of the second lane
        (
            &[&[Kind::Mixer], &[Kind::Heads]],
            [5, 3],
            &[
                ((Why::Data, "came"), 105),
                ((Why::Data, "made"), 63),
                ((Why::Data, "read"), 3),
                ((Why::Reuse, "came"), 21),
                ((Why::Reuse, "read"), 18),
            ],
        ),
        // nothing was there before
        (
            &[&[Kind::Heads]],
            [1, 3],
            &[
                ((Why::Data, "came"), 24),
                ((Why::Data, "made"), 12),
                ((Why::Data, "read"), 6),
            ],
        ),
    ];
    for (passes, tokens, counts) in cases {
        let seen = missing_waits(passes, tokens);
        println!("{passes:?} {tokens:?}: waits left out, each of them seen: {seen:?}");
        assert_eq!(seen, counts.iter().copied().collect());
    }
}

/// How many waits of each kind a queue has, each of them left out once and missed.
fn missing_waits(
    passes: &[&[Kind]],
    tokens: [usize; LANES],
) -> BTreeMap<(Why, &'static str), usize> {
    let work = Work::new(passes.concat(), 1, tokens);
    let acts = without(&plan(passes, tokens), |_, deed| is_turn(deed));
    let hall = Hall::new(&work, 0, passes, (tokens, &acts));
    // every card raises the word of every row in the first pass alone: a word that is lost there is seen, and one that the next pass still has
    let mixers = (0..passes[0].len()).filter(|&step| work.kinds[step] == Kind::Mixer);
    let rows = (0..LANES).flat_map(|lane| (0..tokens[lane]).map(move |row| (lane, row)));
    let all = mixers.flat_map(|step| rows.clone().map(move |(lane, row)| (step, lane, row)));
    let bad: Vec<_> = all
        .flat_map(|(step, lane, row)| {
            (0..QUARTERS).map(move |card| Bad {
                step,
                lane,
                row,
                heads: Some(card),
                value: f32::NAN,
            })
        })
        .collect();
    let mut seen = BTreeMap::new();
    for (at, act) in acts.iter().enumerate() {
        let Deed::Wait(sign, why) = act.deed else {
            continue;
        };
        let less = without(&acts, |own, _| own == at);
        let early = races(&less).unwrap()[0];
        // bad rows hide their sums, so the words are looked at in a run of their own
        let mut faults = Vec::new();
        for bad in [&[][..], &bad] {
            hall.give(bad);
            let run = hall.run(&less, Some(early));
            let pair = early.map(|at| &less[at]);
            run.unwrap_or_else(|why| panic!("{act:?}, {pair:?}: {why}"));
            faults.extend(hall.faults(bad));
        }
        assert!(!faults.is_empty(), "{act:?} is not missed, {early:?}");
        assert!(
            faults.iter().all(|fault| !fault.contains("behind")),
            "{faults:?}"
        );
        let kind = match sign {
            Sign::Made(_) => "made",
            Sign::Read(_) => "read",
            Sign::Came(_) => "came",
        };
        *seen.entry((why, kind)).or_insert(0) += 1;
    }
    for bad in [&[][..], &bad] {
        hall.give(bad);
        hall.run(&acts, None).unwrap();
        assert_eq!(hall.faults(bad), Vec::<String>::new());
    }
    seen
}

/// A value outside the domain raises the word of its row on the card that rounds it: the owner for a hidden row, any card for the answers of its
/// heads. The owner has it at the end of the pass, whatever follows, with the card that it came from. Every other row keeps its sums in every step, and
/// so does this one in the others. The pass behind it in the same queue begins with no words, and without that it keeps the old ones.
#[test]
#[ignore = "opens cards 0 to 3"]
fn a_bad_value_is_told_to_its_owner_at_the_end_of_its_pass() {
    let tokens = [257, 41];
    let work = Work::new(PASSES.concat(), 2, tokens);
    let acts = plan(&PASSES, tokens);
    let first = PASSES[0].len();
    let mixed = bad_rows(&work.kinds, tokens, 3);
    let of = |some: &dyn Fn(&Bad) -> bool| -> Vec<Bad> {
        mixed.iter().copied().filter(|own| some(own)).collect()
    };
    let (ahead, lone) = (of(&|own| own.step < first), of(&|own| own.lane == 0));
    for turn in 0..2 {
        let hall = Hall::new(&work, turn, &PASSES, (tokens, &acts));
        for bad in [&mixed, &ahead, &lone] {
            let by: BTreeSet<_> = bad.iter().map(|own| own.heads).collect();
            assert_eq!(by.len(), QUARTERS + 1);
            hall.give(bad);
            hall.run(&acts, None).unwrap();
            assert_eq!(hall.faults(bad), Vec::<String>::new());
        }
        println!(
            "order {turn}: {} bad values, {} in the first pass alone",
            mixed.len(),
            ahead.len()
        );
        // the second pass without its zeros
        let opens = |own: usize, act: &Act| {
            let told = |pass: usize| {
                let mut uses = acts[..own].iter().flat_map(|act| &act.uses);
                uses.any(|own| own.place.2 == Room::Told(pass))
            };
            told(0)
                && !told(1)
                && act
                    .uses
                    .first()
                    .is_some_and(|own| own.place.2 == Room::Zeros)
        };
        let stale = acts.iter().enumerate().filter(|(at, act)| !opens(*at, act));
        let stale: Vec<_> = stale.map(|(_, act)| act.clone()).collect();
        assert_eq!(acts.len() - stale.len(), LANES * QUARTERS);
        hall.give(&ahead);
        hall.run(&stale, None).unwrap();
        let faults = hall.faults(&ahead);
        assert_eq!(faults.len(), LANES * QUARTERS, "{faults:?}");
        assert!(
            faults
                .iter()
                .all(|fault| fault.contains("words") && fault.contains("Told(1)"))
        );
    }
}

/// The owner adds its quarters in the order of the columns. In one step, lane and card another order gives other sums there and nowhere else, but for
/// the first two, whose addition has no order.
#[test]
#[ignore = "opens cards 0 to 3"]
fn another_order_of_an_owners_quarters_is_seen_where_it_is() {
    const SHORT: [&[Kind]; 1] = [&[Kind::Mixer, Kind::Feed(4096), Kind::Feed(12_288)]];
    let tokens = [129, 41];
    let work = Work::new(SHORT.concat(), 1, tokens);
    let acts = plan(&SHORT, tokens);
    let hall = Hall::new(&work, 0, &SHORT, (tokens, &acts));
    for at in 0..acts.len() {
        let Deed::Sum(step) = acts[at].deed else {
            continue;
        };
        for (order, unseen) in [
            ([1, 0, 2, 3], true),
            ([0, 2, 1, 3], false),
            ([0, 1, 3, 2], false),
            ([3, 2, 1, 0], false),
        ] {
            let mut other = acts.clone();
            let own = &mut other[at].uses;
            let quarters = order.map(|quarter| own[quarter].clone());
            own[..QUARTERS].clone_from_slice(&quarters);
            hall.give(&[]);
            hall.run(&other, None).unwrap();
            let faults = hall.faults(&[]);
            assert_eq!(faults.is_empty(), unseen, "step {step}, {order:?}");
            let (card, lane, _) = acts[at].uses[0].place;
            let here = format!("{:?}", (card, lane, Room::Kept(step)));
            assert!(
                faults.iter().all(|fault| fault.contains(&here)),
                "{faults:?}"
            );
        }
    }
}
