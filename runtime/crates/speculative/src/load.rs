// =============================================================================
// File: load.rs
// Description: Whether a load of several requests drafts at all: what its rounds served with drafts against the plain
//              rounds that run one behind another, each side looked at again within a hundredth of the time.
// Example: loads.ran(&round); let drafts = loads.drafts(live, starts, gap);
// =============================================================================

//! A round that checks drafts serves more tokens and takes longer. Whether that pays depends on the load, on the texts and on
//! how a backend's passes fill, so it is **measured and not calculated**: the tokens and the seconds of whole rounds, on both
//! sides.
//!
//! **The plain side is the plain rounds of a load where nobody may draft.** Only those are queued one behind another on the
//! device. A plain round beside a request that may draft waits for the host: 17.7 against 15.5 ms at 16 requests of NemoChonk
//! Nano on two R9700s (2026-12-27). Drafts that beat the first and not the second lose, so a load drafts whole or not at all.
//!
//! **A look at the other side costs what it loses**, and the next one waits until that is a hundredth of the time since. So a
//! server that is always busy finds out that its drafts pay, and one whose texts changed finds out that they no longer do.

use std::collections::BTreeMap;

/// The rounds behind a change of side that say nothing of the side: the first opens the chain, or finds its drafter cold.
const WARMS_UP: u32 = 2;

/// The rounds a look at drafts is judged by, and those that price a plain one.
const LOOK_DRAFTS: u32 = 8;
const LOOK_PLAIN: u32 = 4;

/// The rounds of a look after which it ends though too few of them counted.
const LOOK_MOST: u32 = 32;

/// The rounds of a new load before its first look at the other side.
const FIRST_LOOK: f64 = 16.0;

/// The part of the time that looks may cost.
const LOOKS_COST: f64 = 0.01;

/// What the weight of a round falls to with the next one.
const DECAY: f64 = 0.95;

/// The weight that what was measured before a look keeps in it.
const KEPT_BY_A_LOOK: f64 = 0.25;

/// How much more a look must have served for the load to draft from then on.
const MARGIN: f64 = 0.01;

/// What a round that checks a draft for every request may take of a plain one.
const CHECK_OF_PLAIN: f64 = 1.75;

/// **One finished round of several requests**: the dispatch it began with, its requests, the tokens it served and its seconds,
/// the time between it and the next among them. A plain one may hold two steps, where the chain ended. The seconds of a prompt
/// that rode it are left out: a position costs the same beside either side, and beside a prompt no request drafts, so a load
/// that drafts leaves and opens the chain with every prompt, and that is a cost of its drafts. None is told of a round that
/// the host held up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrowdRound {
    pub dispatch: u64,
    pub seats: usize,
    pub tokens: u64,
    pub seconds: f64,
    pub verify: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Mean {
    weight: f64,
    sum: f64,
}

impl Mean {
    fn add(&mut self, value: f64) {
        self.weight = self.weight * DECAY + 1.0;
        self.sum = self.sum * DECAY + value;
    }

    /// What was measured before a look says less than the look.
    fn age(&mut self) {
        self.weight *= KEPT_BY_A_LOOK;
        self.sum *= KEPT_BY_A_LOOK;
    }

    fn get(&self) -> Option<f64> {
        (self.weight > 0.0).then(|| self.sum / self.weight)
    }
}

/// **What the rounds of one side were worth**: their seconds, and those plain rounds would have taken for as many tokens.
#[derive(Clone, Copy, Debug, Default)]
struct Weighed {
    took: Mean,
    worth: Mean,
}

impl Weighed {
    /// Tokens a second over those of plain rounds.
    fn gain(&self) -> Option<f64> {
        Some(self.worth.get()? / self.took.get()?).filter(|gain| gain.is_finite())
    }
}

/// What is known of the loads of one size.
#[derive(Clone, Copy, Debug, Default)]
struct Load {
    drafts: bool,
    /// Whether anything has judged it; before that it stands where it began.
    judged: bool,
    drafted: Weighed,
    /// The side where nobody drafts. A request may copy from its own text there, so it may be worth more than plain rounds.
    held: Weighed,
    /// The rounds and seconds since the last look, and what that one lost.
    rounds: f64,
    since: f64,
    lost: f64,
    look: Option<Look>,
}

/// A look at the other side: its rounds, those that counted, and what they took over what they were worth.
#[derive(Clone, Copy, Debug, Default)]
struct Look {
    rounds: u32,
    counted: u32,
    lost: f64,
}

impl Load {
    const fn side(&self) -> bool {
        self.drafts != self.look.is_some()
    }

    /// What drafts are worth over none, once enough of their rounds were weighed.
    fn gain(&self) -> Option<f64> {
        let weighed = self.drafted.took.weight >= f64::from(LOOK_DRAFTS) * 0.8;
        let drafted = self.drafted.gain().filter(|_| weighed)?;
        Some(drafted / self.held.gain().unwrap_or(1.0))
    }

    fn end_look(&mut self) {
        self.lost = self.look.take().map_or(0.0, |look| look.lost.max(0.0));
        self.rounds = 0.0;
        self.since = 0.0;
    }
}

/// The side a load stands on for the round to come, and whether that round is its first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadSide {
    pub drafts: bool,
    pub first: bool,
}

/// **The loads of a server and the side each stands on** (the module's text), by the number of requests in steps of half a
/// doubling: 2, 3, 4, 5 to 6, 7 to 8, 9 to 12, 13 to 16 and so on.
#[derive(Clone, Debug, Default)]
pub struct DraftedLoads {
    loads: BTreeMap<u32, Load>,
    /// Seconds of a plain round behind another, by its requests.
    plain: BTreeMap<usize, Mean>,
    /// The load and the side that run now, the first dispatch of theirs and their rounds so far.
    now: Option<(u32, bool, u64)>,
    ran: u32,
    seen: u64,
}

impl DraftedLoads {
    /// **Whether a load of `live` requests drafts in the round that `dispatch` opens.** `starts` is the side a load begins on
    /// that nothing was measured near. A look at drafts waits where a check of one for every request may take longer than
    /// `gap` seconds, what a running answer may stand still for.
    pub fn drafts(&mut self, live: usize, dispatch: u64, starts: bool, gap: f64) -> LoadSide {
        let size = size_of(live);
        let begins = self.begins(size, starts);
        let plain = self.plain_seconds(live);
        let load = self.loads.entry(size).or_insert_with(|| Load {
            drafts: begins,
            ..Load::default()
        });
        if load.look.is_none() {
            // (a load that drafts has a price to measure, and one that does not needs one before it looks)
            let due = !load.judged || load.since * LOOKS_COST >= load.lost;
            let may = load.drafts || plain.is_some_and(|plain| plain * CHECK_OF_PLAIN <= gap);
            if due && may && load.rounds >= FIRST_LOOK {
                load.look = Some(Look::default());
                if load.drafts {
                    load.held.took.age();
                    load.held.worth.age();
                    self.plain.values_mut().for_each(Mean::age);
                } else {
                    load.drafted.took.age();
                    load.drafted.worth.age();
                }
            }
        }
        let side = load.side();
        let first = self
            .now
            .is_none_or(|(was, on, _)| (was, on) != (size, side));
        if first {
            self.now = Some((size, side, dispatch));
            self.ran = 0;
        }
        LoadSide {
            drafts: side,
            first,
        }
    }

    /// **Nobody weighs the rounds from here to the next [`Self::drafts`]**: another rule decides them.
    pub const fn rest(&mut self) {
        self.now = None;
    }

    /// The side a load of `size` begins on: that of a judged load nearby where it says so, for drafts pay no less beside fewer.
    fn begins(&self, size: u32, starts: bool) -> bool {
        let judged = |load: &&Load| load.judged;
        let above = self.loads.range(size + 1..).map(|(_, load)| load);
        let below = self.loads.range(..size).map(|(_, load)| load);
        if above.filter(judged).any(|load| load.drafts) {
            true
        } else if below.filter(judged).any(|load| !load.drafts) {
            false
        } else {
            starts
        }
    }

    /// Seconds of a plain round over `seats` requests: measured there, or on the line through the two counts nearest.
    fn plain_seconds(&self, seats: usize) -> Option<f64> {
        if let Some(own) = self.plain.get(&seats).and_then(Mean::get) {
            return Some(own);
        }
        let mut near: Vec<(usize, f64)> = self
            .plain
            .iter()
            .filter_map(|(&count, mean)| Some((count, mean.get()?)))
            .filter(|(count, _)| count.abs_diff(seats) <= (seats / 2).max(1))
            .collect();
        near.sort_by_key(|(count, _)| (count.abs_diff(seats), *count));
        match near.as_slice() {
            [] => None,
            [(_, seconds)] => Some(*seconds),
            [(a, at_a), (b, at_b), ..] => {
                let each = ((at_b - at_a) / (*b as f64 - *a as f64)).max(0.0);
                Some((at_a + each * (seats as f64 - *a as f64)).max(at_a.min(*at_b) * 0.5))
            }
        }
    }

    /// **A round ended.** One is read once, and none that began before the side that runs now.
    pub fn ran(&mut self, round: &CrowdRound) {
        let Some((size, side, first)) = self.now else {
            return;
        };
        if round.dispatch == self.seen
            || round.dispatch < first
            || round.seats < 2
            || !(round.seconds > 0.0 && round.seconds.is_finite())
        {
            return;
        }
        self.seen = round.dispatch;
        self.ran = self.ran.saturating_add(1);
        let warm = self.ran > WARMS_UP;
        let before = self.plain_seconds(round.seats);
        if !side && warm && !round.verify {
            // (a step's seconds: a round where the chain ended holds two)
            let steps = (round.tokens as f64 / round.seats as f64).max(1.0);
            self.plain
                .entry(round.seats)
                .or_default()
                .add(round.seconds / steps);
        }
        let plain = self.plain_seconds(round.seats);
        let Some(load) = self.loads.get_mut(&size) else {
            return;
        };
        if !side
            && warm
            && let (Some(before), Some(plain)) = (before, plain)
        {
            // (the drafts were weighed against the price as it was)
            load.drafted.worth.sum *= plain / before;
        }
        // what plain rounds take for the tokens of this one
        let mut lost = 0.0;
        if let Some(plain) = plain {
            let worth = plain * round.tokens as f64 / round.seats as f64;
            let other = if side { load.held } else { load.drafted };
            lost = round.seconds * other.gain().unwrap_or(1.0) - worth;
            if warm {
                let own = if side {
                    &mut load.drafted
                } else {
                    &mut load.held
                };
                own.took.add(round.seconds);
                own.worth.add(worth);
            }
        }
        let gain = load.gain();
        if let Some(look) = load.look.as_mut() {
            look.rounds += 1;
            look.lost += lost;
            // (a plain round of a look at drafts stood beside a prompt and says nothing of them)
            look.counted += u32::from(warm && (round.verify || !side));
            let enough = if side { LOOK_DRAFTS } else { LOOK_PLAIN };
            if look.counted < enough && look.rounds < LOOK_MOST {
                return;
            }
            load.end_look();
        } else {
            load.rounds += 1.0;
            load.since += round.seconds;
            if !load.drafts {
                return;
            }
        }
        // (a load that drafts needs no look to be told that it is worth less than one that does not)
        if let Some(gain) = gain {
            load.judged = true;
            let drafted = load.drafts;
            load.drafts = gain >= if drafted { 1.0 } else { 1.0 + MARGIN };
            if drafted && !load.drafts {
                load.end_look();
            }
        }
    }
}

/// The step of half a doubling that `live` requests lie in.
fn size_of(live: usize) -> u32 {
    let below = live.max(2) - 1;
    let whole = below.ilog2();
    2 * whole + u32::from(below >= (1 << whole) + (1 << whole) / 2)
}

#[cfg(test)]
mod tests {
    use super::{CrowdRound, DraftedLoads};

    /// Two R9700s, NemoChonk Nano, 2026-12-27: milliseconds of a plain round on the chain, of one off it, and of a round that
    /// checks one draft a request.
    const CARD: [(usize, [f64; 3]); 4] = [
        (4, [9.2, 11.4, 10.7]),
        (8, [11.5, 13.7, 17.0]),
        (16, [15.5, 17.7, 26.0]),
        (32, [23.0, 25.2, 42.0]),
    ];

    struct World {
        loads: DraftedLoads,
        dispatch: u64,
        /// Tokens and seconds so far, and the rounds that drafted.
        served: (f64, f64),
        drafted: usize,
        longest: f64,
    }

    impl World {
        fn new() -> Self {
            Self {
                loads: DraftedLoads::default(),
                dispatch: 0,
                served: (0.0, 0.0),
                drafted: 0,
                longest: 0.0,
            }
        }

        /// `rounds` rounds of `seats` requests whose drafts are kept with the chance `hits`.
        fn run(&mut self, seats: usize, hits: f64, rounds: usize, starts: bool, slow: f64) {
            let (_, ms) = CARD
                .into_iter()
                .find(|(count, _)| *count == seats)
                .expect("a load");
            for _ in 0..rounds {
                self.dispatch += 1;
                let side = self.loads.drafts(seats, self.dispatch, starts, 0.125);
                let verify = side.drafts;
                let took = ms[if verify { 2 } else { usize::from(side.drafts) }] * slow / 1e3;
                let noise = [0.9, 1.1, 1.0, 1.05, 0.95][self.dispatch as usize % 5];
                let kept = if verify {
                    seats as f64 * hits * noise
                } else {
                    0.0
                };
                let tokens = seats as f64 + kept.round();
                self.served.0 += tokens;
                self.served.1 += took;
                self.longest = self.longest.max(took);
                self.drafted += usize::from(side.drafts);
                self.loads.ran(&CrowdRound {
                    dispatch: self.dispatch,
                    seats,
                    tokens: tokens as u64,
                    seconds: took,
                    verify,
                });
            }
        }

        /// Tokens a second over those of the better side.
        fn of_the_best(&self, seats: usize, hits: f64) -> f64 {
            let (_, ms) = CARD
                .into_iter()
                .find(|(count, _)| *count == seats)
                .expect("a load");
            let plain = seats as f64 / ms[0];
            let drafts = seats as f64 * (1.0 + hits) / ms[2];
            self.served.0 / self.served.1 / (plain.max(drafts) * 1e3)
        }
    }

    /// **A server that is busy from its first request on drafts where that pays and not elsewhere**, whatever side its row says,
    /// within a fiftieth of the better one from the first round on.
    ///
    /// **Mutations.** Begin no look; judge a look against the plain round off the chain.
    #[test]
    fn a_busy_load_finds_its_side() {
        for (seats, hits) in [
            (4, 0.1),
            (4, 0.7),
            (8, 0.3),
            (8, 0.7),
            (16, 0.6),
            (16, 0.8),
            (32, 0.7),
        ] {
            for starts in [false, true] {
                let mut world = World::new();
                world.run(seats, hits, 4_000, starts, 1.0);
                let best = world.of_the_best(seats, hits);
                assert!(best > 0.98, "{seats} seats, {hits}, {starts}: {best}");
            }
        }
    }

    /// Drafts that beat a plain round off the chain and not one on it: 16 requests whose drafts are kept six times in ten serve
    /// 985 tokens a second, 1,032 without them and 904 off the chain.
    #[test]
    fn a_load_is_not_weighed_against_plain_rounds_off_the_chain() {
        let mut world = World::new();
        world.run(16, 0.6, 2_000, true, 1.0);
        let best = world.of_the_best(16, 0.6);
        assert!(best > 0.985, "{best}");
        // (looks alone: one costs little here, so they come often)
        assert!(world.drafted < 400, "{}", world.drafted);
    }

    /// **The texts change, and the side with them**, both ways.
    #[test]
    fn a_load_whose_texts_change_changes_its_side() {
        let mut world = World::new();
        world.run(8, 0.2, 1_500, false, 1.0);
        let before = world.drafted;
        assert!(before < 100, "{before}");
        world.run(8, 0.9, 3_000, false, 1.0);
        assert!(world.drafted - before > 1_500, "{}", world.drafted - before);
        let drafting = world.drafted;
        world.run(8, 0.2, 3_000, false, 1.0);
        assert!(
            world.drafted - drafting < 300,
            "{}",
            world.drafted - drafting
        );
    }

    /// **Rounds that all became dearer are no reason to draft**: the plain price is measured again with every look.
    #[test]
    fn a_slower_card_moves_no_side() {
        let mut world = World::new();
        world.run(8, 0.8, 1_000, true, 1.0);
        assert!(
            world
                .loads
                .drafts(8, world.dispatch + 1, true, 0.125)
                .drafts
        );
        world.run(8, 0.8, 2_000, true, 1.3);
        let drafted = world.drafted;
        world.run(8, 0.8, 1_000, true, 1.3);
        assert!(world.drafted - drafted > 900, "{}", world.drafted - drafted);
    }

    /// **No look where a check of one draft a request may hold the answers up longer than the gap allows.**
    #[test]
    fn a_look_waits_for_no_round_longer_than_the_gap() {
        let mut world = World::new();
        world.run(32, 0.9, 2_000, false, 4.0);
        assert_eq!(world.drafted, 0);
        assert!(world.longest < 0.125, "{}", world.longest);
    }

    /// A load nobody measured begins where the measured one beside it stands.
    #[test]
    fn a_new_load_begins_beside_a_measured_one() {
        let mut world = World::new();
        world.run(16, 0.9, 1_000, false, 1.0);
        assert!(world.loads.drafts(8, 1_001, false, 0.125).drafts);
        let mut world = World::new();
        world.run(4, 0.1, 1_000, true, 1.0);
        assert!(!world.loads.drafts(8, 1_001, true, 0.125).drafts);
    }
}
