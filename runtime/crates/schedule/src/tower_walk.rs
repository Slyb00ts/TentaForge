// =============================================================================
// File: tower_walk.rs
// Description: A vision tower's pass over one window in segments that end at a block's end: the window kept between two of
//              them, and how many blocks a segment's budget holds (group 32, ADR-0013 amendment of 2026-12-23 on a tower
//              pass cut at a block's end). One copy for every backend and every tower.
// Example: let stood = walk.stands((seat, grid), &patches); let segment = walk.segment(stood, count, Some(budget));
// =============================================================================

//! **A pass is `blocks + 2` parts**: the patches' way in, the blocks, and the rows' way out. A segment is the parts whose
//! time fits its budget less a little ([`SPARE`]), at least one block (or the way out), and a window with no budget
//! runs whole.
//!
//! **A part is priced as a block** by the last segment that ran one: `t0` over `n0` patches gives at most
//! `t0 * r * max(r, 1)` for `n = r * n0`, which bounds a cost of `a n + b n^2`. The two ways in and out are timed with the
//! blocks beside them, so they raise the price and never lower it. **A tower whose parts are not whole blocks says what its
//! ends weigh** ([`TowerWalk::with_ends`]): a first block taken for a whole one foretells the ones behind it too short, and
//! the segment that follows holds every decoding client past the gap.
//!
//! **A slower segment counts at once and a faster one by a quarter** ([`TowerWalk::timed`]). A device behind a pause runs its
//! first blocks faster than the ones that follow, and a segment that ends late holds every decoding client.

use std::time::{Duration, Instant};

/// The part of a budget a segment is cut to: a device's block takes some hundredths longer or shorter from one segment to
/// the next. Twice as much kept spare makes a window's segments twice as many more.
const SPARE: f64 = 31.0 / 32.0;

/// A window's seat and its grid of patches (across, down).
type WalkedWindow = (u32, [usize; 2]);

/// The window a tower stopped in.
#[derive(Clone, Debug)]
struct Held {
    window: WalkedWindow,
    patches: Vec<f32>,
    /// The part it goes on from.
    next: usize,
}

/// **What a tower keeps between the segments of its passes.** One window at a time.
#[derive(Clone, Debug)]
pub struct TowerWalk {
    /// The parts of a pass: its blocks and two.
    parts: usize,
    /// What the way in with the first block, and the way out, are timed as, in blocks.
    ends: [f64; 2],
    /// What a block took over how many patches.
    price: Option<(Duration, usize)>,
    held: Option<Held>,
}

/// A segment under way.
#[derive(Clone, Copy, Debug)]
pub struct TowerSegment {
    /// The parts it runs.
    pub from: usize,
    pub to: usize,
    began: Instant,
}

impl TowerSegment {
    /// Whether it ends its window.
    #[must_use]
    pub const fn ends(&self, walk: &TowerWalk) -> bool {
        self.to == walk.parts
    }
}

impl TowerWalk {
    /// The walk of a tower of `blocks` blocks.
    #[must_use]
    pub const fn of(blocks: usize) -> Self {
        Self {
            parts: blocks + 2,
            ends: [1.0, 0.0],
            price: None,
            held: None,
        }
    }

    /// The walk of a tower whose way in with its first block takes `first` blocks' time, and its way out `last`.
    #[must_use]
    pub const fn with_ends(mut self, [first, last]: [f64; 2]) -> Self {
        self.ends = [first, last];
        self
    }

    /// **The next segment of a window of `patches` patches**: from the part its last one stopped at (`stood`, what
    /// [`Self::stands`] answered for it), and otherwise from the first, whatever the tower held given up. With no `budget` it
    /// is the rest of the window.
    pub fn segment(
        &mut self,
        stood: Option<usize>,
        patches: usize,
        budget: Option<Duration>,
    ) -> TowerSegment {
        if stood.is_none() {
            self.held = None;
        }
        let from = stood.unwrap_or(0);
        let within = match budget {
            None => self.parts,
            Some(budget) => self.within(budget, patches),
        };
        // a segment runs one block at the least: the way in alone leaves nothing timed
        let least = from.max(1) + 1;
        TowerSegment {
            from,
            to: (from.saturating_add(within)).max(least).min(self.parts),
            began: Instant::now(),
        }
    }

    /// The parts of a window of `patches` that `budget` holds, none where no block was timed.
    fn within(&self, budget: Duration, patches: usize) -> usize {
        let Some((took, over)) = self.price else {
            return 0;
        };
        let ratio = patches as f64 / over.max(1) as f64;
        let each = took.as_secs_f64() * ratio * ratio.max(1.0);
        // a quotient past the parts, or of nothing, is every part
        (budget.as_secs_f64() * SPARE / each).min(self.parts as f64) as usize
    }

    /// **The part this very window goes on from**, seat, grid and values, or `None` where the tower holds another or none.
    /// It reads every value once, so a segment asks it once. A window that stands was admitted when it began.
    #[must_use]
    pub fn stands(&self, window: WalkedWindow, patches: &[f32]) -> Option<usize> {
        // bit by bit and a thousand at a time, so that the comparison is of whole registers
        let same = |(own, other): (&[f32], &[f32])| {
            let pairs = own.iter().zip(other);
            pairs.fold(0, |bits, (own, other)| {
                bits | (own.to_bits() ^ other.to_bits())
            }) == 0
        };
        let held = self.held.as_ref()?;
        (held.window == window
            && held.patches.len() == patches.len()
            && held
                .patches
                .chunks(1024)
                .zip(patches.chunks(1024))
                .all(same))
        .then_some(held.next)
    }

    /// **The segment ran, and the device is done with it**: its blocks are the next ones' price, and the window is held
    /// where it goes on. Answers whether the window is over.
    pub fn ran(&mut self, segment: TowerSegment, window: WalkedWindow, patches: &[f32]) -> bool {
        let [across, down] = window.1;
        let blocks = segment
            .to
            .min(self.parts - 1)
            .saturating_sub(segment.from.max(1));
        if blocks > 0 {
            let weight = self.weight(&segment, blocks);
            self.timed(segment.began.elapsed().div_f64(weight), across * down);
        }
        if segment.ends(self) {
            self.held = None;
            return true;
        }
        match &mut self.held {
            Some(held) => held.next = segment.to,
            None => {
                self.held = Some(Held {
                    window,
                    patches: patches.to_vec(),
                    next: segment.to,
                });
            }
        }
        false
    }

    /// What `segment`, with `blocks` blocks in it, is timed as, in blocks.
    fn weight(&self, segment: &TowerSegment, blocks: usize) -> f64 {
        let [first, last] = self.ends;
        let begins = if segment.from == 0 { first - 1.0 } else { 0.0 };
        let ends = if segment.ends(self) { last } else { 0.0 };
        blocks as f64 + begins + ends
    }

    /// **A block of `patches` patches took `spent`.** What it is faster than the last price foretells at the least,
    /// `t0 * r * min(r, 1)`, counts by a quarter.
    fn timed(&mut self, spent: Duration, patches: usize) {
        let least = self.price.map_or(Duration::ZERO, |(took, over)| {
            let ratio = patches as f64 / over.max(1) as f64;
            took.mul_f64(ratio * ratio.min(1.0))
        });
        self.price = Some((spent + least.saturating_sub(spent) * 3 / 4, patches));
    }

    /// The window held for `seat` is given up: its rows are not wanted.
    pub fn give_up(&mut self, seat: u32) {
        if self.held.as_ref().is_some_and(|held| held.window.0 == seat) {
            self.held = None;
        }
    }

    /// Whatever window is held is given up: a failure left nothing to go on from.
    pub fn forget(&mut self) {
        self.held = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: WalkedWindow = (3, [4, 2]);
    const PATCHES: [f32; 8] = [0.5; 8];

    fn priced(milliseconds: u64, patches: usize) -> TowerWalk {
        TowerWalk {
            price: Some((Duration::from_millis(milliseconds), patches)),
            ..TowerWalk::of(30)
        }
    }

    /// The parts of every segment of a window run to its end, each with `budget`.
    fn segments(walk: &mut TowerWalk, budget: Option<Duration>) -> Vec<(usize, usize)> {
        let mut own = Vec::new();
        loop {
            let segment = walk.segment(walk.stands(WINDOW, &PATCHES), 8, budget);
            let price = walk.price;
            own.push((segment.from, segment.to));
            let over = walk.ran(segment, WINDOW, &PATCHES);
            // the clock of a test is not the device's
            walk.price = price.or(Some((Duration::from_millis(10), 8)));
            if over {
                return own;
            }
        }
    }

    #[test]
    fn a_window_without_a_budget_runs_whole() {
        assert_eq!(segments(&mut TowerWalk::of(30), None), [(0, 32)]);
        assert_eq!(segments(&mut priced(1000, 8), None), [(0, 32)]);
    }

    /// The segments follow each other from the first part to the last, the first of an untimed tower one block, the rest
    /// what the budget holds.
    #[test]
    fn segments_follow_each_other_within_the_budget() {
        let budget = Some(Duration::from_millis(95));
        let own = segments(&mut TowerWalk::of(30), budget);
        assert_eq!(own, [(0, 2), (2, 11), (11, 20), (20, 29), (29, 32)]);
        // no budget is too small for a block, and the way out may be a segment of its own
        let own = segments(&mut priced(10, 8), Some(Duration::from_millis(1)));
        assert_eq!((own.len(), own[0], own[30]), (31, (0, 2), (31, 32)));
    }

    /// A larger window's block is priced by its patches, and by their square where it is the larger one.
    #[test]
    fn a_block_is_priced_by_its_patches() {
        let within = |patches| priced(10, 1000).within(Duration::from_millis(83), patches);
        assert_eq!([500, 1000, 2000, 4000].map(within), [16, 8, 2, 0]);
        // eight blocks would fill the budget to its end
        let full = priced(10, 1000).within(Duration::from_millis(80), 1000);
        assert_eq!(full, 7);
        assert_eq!(priced(0, 1000).within(Duration::from_millis(1), 1000), 32);
    }

    /// **No segment is longer than its budget, also behind a first block that is a part of one.** A large window follows a
    /// small one, its blocks of 36 ms growing by a twentieth over the window, its way in with the first block worth 0.4 of one
    /// and its way out 0.8.
    ///
    /// **Mutation.** Time the first block as a whole one (`with_ends([1.0, 0.0])`): the second segment takes 290 ms.
    #[test]
    fn a_light_first_block_foretells_a_whole_one() {
        let ends = [0.4, 0.8];
        let budget = 220.0;
        let block = |part: usize| 36.0 * (1.0 + 0.05 * part as f64 / 32.0);
        let took = |part: usize| match part {
            0 => 0.0,
            1 => ends[0] * block(1),
            31 => ends[1] * block(31),
            part => block(part),
        };
        let mut walk = priced(0, 768).with_ends(ends);
        walk.price = Some((Duration::from_micros(4500), 768));
        let (mut at, mut longest, mut count) = (0, 0.0_f64, 0);
        while at < 32 {
            let stood = (at > 0).then_some(at);
            let segment = walk.segment(stood, 5208, Some(Duration::from_millis(220)));
            let spent: f64 = (segment.from..segment.to).map(took).sum();
            let blocks = segment.to.min(31) - segment.from.max(1);
            if blocks > 0 {
                let weight = walk.weight(&segment, blocks);
                walk.timed(Duration::from_secs_f64(spent / weight / 1e3), 5208);
            }
            (at, longest, count) = (segment.to, longest.max(spent), count + 1);
        }
        assert!(longest <= budget && longest > budget * 0.8, "{longest} ms");
        assert_eq!(count, 7);
    }

    /// **Mutation.** Take a segment's own time whatever stood before: the first line answers 20 ms.
    #[test]
    fn a_faster_segment_counts_by_a_quarter() {
        let after = |spent, patches| {
            let mut walk = priced(40, 1000);
            walk.timed(Duration::from_millis(spent), patches);
            walk.price.map(|(took, _)| took.as_micros())
        };
        assert_eq!(after(20, 1000), Some(35_000));
        assert_eq!(after(60, 1000), Some(60_000));
        // of another size: against the least that the last price allows, 80 ms over twice the patches and 10 over half
        assert_eq!(after(90, 2000), Some(90_000));
        assert_eq!(after(60, 2000), Some(75_000));
        assert_eq!(after(12, 500), Some(12_000));
        assert_eq!(after(6, 500), Some(9_000));
    }

    /// **Mutation.** Compare the grids alone in [`TowerWalk::stands`]: the changed value goes on from the walked blocks.
    #[test]
    fn another_window_begins_at_its_first_part() {
        let budget = Some(Duration::from_millis(52));
        let walked = || {
            let mut walk = priced(10, 8);
            let segment = walk.segment(None, 8, budget);
            assert!(!walk.ran(segment, WINDOW, &PATCHES));
            walk
        };
        assert_eq!(walked().stands(WINDOW, &PATCHES), Some(5));
        let mut other = PATCHES;
        other[7] = -0.5;
        for (window, patches) in [
            ((4, WINDOW.1), PATCHES),
            ((3, [2, 4]), PATCHES),
            (WINDOW, other),
        ] {
            let mut walk = walked();
            let stood = walk.stands(window, &patches);
            assert_eq!(walk.segment(stood, 8, budget).from, 0);
            assert_eq!(walk.stands(WINDOW, &PATCHES), None);
        }
        // its own seat gives it up, another does not
        let mut walk = walked();
        walk.give_up(4);
        assert_eq!(walk.stands(WINDOW, &PATCHES), Some(5));
        walk.give_up(3);
        assert_eq!(walk.stands(WINDOW, &PATCHES), None);
    }

    /// The way in or out alone prices no block.
    #[test]
    fn only_blocks_are_timed() {
        let mut walk = priced(10, 8);
        walk.held = Some(Held {
            window: WINDOW,
            patches: PATCHES.to_vec(),
            next: 31,
        });
        let stood = walk.stands(WINDOW, &PATCHES);
        let segment = walk.segment(stood, 8, Some(Duration::from_millis(50)));
        assert_eq!((segment.from, segment.to), (31, 32));
        assert!(walk.ran(segment, WINDOW, &PATCHES));
        assert_eq!(walk.price, Some((Duration::from_millis(10), 8)));
    }
}
