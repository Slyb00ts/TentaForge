// =============================================================================
// File: nemochonk/clock.rs
// Description: When a prompt pass of NemoChonk Nano stops: before the block that would end past its time, judged by what
//              each block last took in a pass of its size.
// Example: let mut clock = Clock::begins(until, WalkRows { count, selects }, &mut times, Instant::now());
// =============================================================================

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use tenta_core_types::ModelShape;
use tenta_execution_artifact::nemochonk_branches;

const BLOCKS: usize = ModelShape::nemochonk_nano().layers;
/// The feed-forward branches of a block.
const BRANCHES: usize = 3;
/// The parts of a pass that have times of their own: the blocks, and behind them the feed-forward of each.
const PARTS: usize = 2 * BLOCKS;
/// The sizes of a pass that have times of their own: from a power of two of rows to the next one, the last from 2,048 on.
const SIZES: usize = 12;
/// The sizes, and behind them the same for a block that attends in a pass that selects.
const SLOTS: usize = 2 * SIZES;

/// **The rows of a prompt pass, by what tells its time.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkRows {
    pub count: usize,
    /// Whether one of them selects its keys: a row at the index's limit or behind it. A block that attends runs other
    /// kernels for such rows than for those that score every position before them. Kept under one time, each prompt of more
    /// than 2,048 tokens ran 7 to 9 ms past its budget on one GB10, up to five times, behind short ones (TF-P02-142).
    pub selects: bool,
}

/// The kind of a block, by its mixer and its branch. At 2,048 rows on an M5 Max one without routed experts takes 11 ms, one
/// with them 25, and one that attends 40. Blocks of a kind are close, and not equal where a file stores them differently.
fn kind(part: usize) -> usize {
    nemochonk_branches(part % BLOCKS).map_or(0, |(sparse, branch)| {
        let branch = (branch as usize).min(BRANCHES - 1);
        match part < BLOCKS {
            true => BRANCHES * usize::from(sparse) + branch,
            false => 2 * BRANCHES + branch,
        }
    })
}

/// **The feed-forward of `block` as a part of its own**, for a device that stops between it and the block's mixer. The
/// block's own number is then the mixer alone. A device that runs whole blocks never names it.
#[must_use]
pub const fn feed_forward(block: usize) -> usize {
    BLOCKS + block
}

fn size(rows: usize) -> usize {
    (rows.max(1).ilog2() as usize).min(SIZES - 1)
}

/// Whether the rows of `part` attend. Of a device that stops inside a block, the mixer does and the feed-forward does not.
fn attends(part: usize) -> bool {
    part < BLOCKS && nemochonk_branches(part).is_some_and(|(sparse, _)| sparse)
}

/// Where the times of `part` lie for a pass of `size`.
fn slot(part: usize, size: usize, selects: bool) -> usize {
    size + SIZES * usize::from(selects && attends(part))
}

/// The rows of a pass, and what a block of it took.
type Timed = (usize, Duration);

/// **What each block took in the last prompt passes of each size**, with the rows of the latest. A pass of a few rows
/// runs other kernels than one of many, so the time of one does not foretell the other's.
#[derive(Clone, Copy, Debug)]
pub struct BlockTimes {
    took: [[Option<Timed>; SLOTS]; PARTS],
    /// The slot in which each block was told last.
    latest: [usize; PARTS],
    /// What a pass costs the device beside its rows, in rows.
    fixed: usize,
}

impl BlockTimes {
    /// No times yet, of a device whose pass costs what `fixed` rows do beside its own.
    #[must_use]
    pub const fn over(fixed: usize) -> Self {
        Self {
            took: [[None; SLOTS]; PARTS],
            latest: [0; PARTS],
            fixed,
        }
    }

    /// A slower time counts at once and a faster one by a quarter. A card at its power limit runs one block faster behind a
    /// pause than it runs each of several in a row, and a pass that ends late holds every client that decodes.
    fn told(&mut self, block: usize, rows: WalkRows, took: Duration) {
        let slot = slot(block, size(rows.count), rows.selects);
        let before = self.last(block, slot);
        let before = before.map_or(Duration::ZERO, |last| self.scaled(last, rows.count));
        let own = self.took.get_mut(block).and_then(|own| own.get_mut(slot));
        if let Some(own) = own {
            *own = Some((rows.count, took + before.saturating_sub(took) * 3 / 4));
        }
        if let Some(latest) = self.latest.get_mut(block) {
            *latest = slot;
        }
    }

    /// The time of a pass, for one of `rows` of the same size.
    fn scaled(&self, (timed, took): Timed, rows: usize) -> Duration {
        took.mul_f64((self.fixed + rows) as f64 / (self.fixed + timed).max(1) as f64)
    }

    fn last(&self, block: usize, slot: usize) -> Option<Timed> {
        *self.took.get(block)?.get(slot)?
    }

    /// The longest that a block of `alike` is found to take from its last time in a pass of that size.
    fn longest(
        &self,
        alike: impl Fn(usize) -> bool,
        (size, selects): (usize, bool),
        found: impl Fn(Timed) -> Duration,
    ) -> Option<Duration> {
        let blocks = (0..PARTS).filter(|&block| alike(block));
        blocks
            .filter_map(|block| self.last(block, slot(block, size, selects)).map(&found))
            .max()
    }

    /// What the longest block of `alike` takes in a pass of `rows`, from the last times in passes of that size. Without one
    /// it is no more than in the next larger size, or than in the next smaller one for as many times the rows.
    fn of(&self, alike: impl Fn(usize) -> bool + Copy, rows: WalkRows) -> Option<Duration> {
        let WalkRows { count, selects } = rows;
        let own = size(count);
        self.longest(alike, (own, selects), |last| self.scaled(last, count))
            .or_else(|| {
                let larger = |size| self.longest(alike, (size, selects), |own| own.1);
                (own + 1..SIZES).find_map(larger)
            })
            .or_else(|| {
                let more = |(timed, took): Timed| took.mul_f64(count as f64 / timed.max(1) as f64);
                let smaller = |size| self.longest(alike, (size, selects), more);
                (0..own).rev().find_map(smaller)
            })
    }

    /// What `block` just took in a pass of a larger size, for one of `rows`; zero where its last pass was no larger.
    ///
    /// The last call of a long prompt has fewer rows than those before it. The times of its size then come from another
    /// prompt, and a block that attends takes longer the more positions its seat holds: 1,624 rows at position 28,672 ran up
    /// to 20 ms past their time on one GB10 (TF-P02-142).
    fn behind_a_larger(&self, block: usize, rows: WalkRows) -> Duration {
        let own = slot(block, size(rows.count), rows.selects);
        let latest = self.latest.get(block).copied();
        latest
            .filter(|&latest| latest > own && latest / SIZES == own / SIZES)
            .and_then(|latest| self.last(block, latest))
            .map_or(Duration::ZERO, |last| self.scaled(last, rows.count))
    }

    /// What `block` takes in a pass of `rows`: from its own time in one of that size, else from the longest of its kind, and
    /// no less than [`Self::behind_a_larger`] says.
    fn told_of(&self, block: usize, rows: WalkRows) -> Option<Duration> {
        let own = slot(block, size(rows.count), rows.selects);
        let own = self.last(block, own).is_some();
        let alike = |other: usize| {
            if own {
                other == block
            } else {
                kind(other) == kind(block)
            }
        };
        self.of(alike, rows)
            .map(|took| took.max(self.behind_a_larger(block, rows)))
    }

    /// The same, and of a kind that no pass has told the longest of the others', in a pass that selects and in one that does
    /// not.
    fn expected(&self, block: usize, rows: WalkRows) -> Option<Duration> {
        self.told_of(block, rows).or_else(|| {
            let either =
                [false, true].map(|selects| self.of(|_| true, WalkRows { selects, ..rows }));
            either.into_iter().flatten().max()
        })
    }

    /// Whether `block` of a pass of `rows` ends within `left`. Before any block was timed nothing is known to.
    #[must_use]
    pub fn ends_within(&self, block: usize, rows: WalkRows, left: Duration) -> bool {
        self.expected(block, rows).is_some_and(|took| took <= left)
    }
}

/// **The time of a prompt pass that may stop at a block's end.** The device runs one block while the next is encoded, so a
/// block is let in behind at most one that still runs, and the machine's own pace is read behind every block. A block runs
/// under a mark that its device can wait for: a command buffer, an event.
pub struct Clock<'t> {
    until: Instant,
    rows: WalkRows,
    times: &'t mut BlockTimes,
    /// When the last block that ended did, or the pass began.
    ended: Instant,
    /// The blocks that run, oldest first, each with its mark.
    running: VecDeque<(usize, usize)>,
}

impl<'t> Clock<'t> {
    /// A pass of `rows` that begins `now` on a device that stands still.
    pub fn begins(until: Instant, rows: WalkRows, times: &'t mut BlockTimes, now: Instant) -> Self {
        Self {
            until,
            rows,
            times,
            ended: now,
            running: VecDeque::new(),
        }
    }

    /// The mark of the oldest block that runs.
    #[must_use]
    pub fn oldest(&self) -> Option<usize> {
        self.running.front().map(|own| own.1)
    }

    /// The mark that has to end before `block` is judged: all but the last, and the last as well where the kind of `block`
    /// or of one that runs has not told its time.
    #[must_use]
    pub fn awaited(&self, block: usize) -> Option<usize> {
        let mut blocks = self.running.iter().map(|own| own.0).chain([block]);
        let told = blocks.all(|own| self.times.told_of(own, self.rows).is_some());
        let over = self.running.len() > usize::from(told);
        over.then(|| self.oldest()).flatten()
    }

    /// The oldest block has ended, and `took` so long by the device's own clock. Without one it has the time since the block
    /// before it ended, or since the pass began, with what the device did in between.
    pub fn ends(&mut self, now: Instant, took: Option<Duration>) {
        if let Some((block, _)) = self.running.pop_front() {
            let took = took.unwrap_or_else(|| now.saturating_duration_since(self.ended));
            self.times.told(block, self.rows, took);
            self.ended = now;
        }
    }

    /// Whether `block` ends in time behind those that run. The first of a stretch always runs.
    #[must_use]
    pub fn holds(&self, block: usize, first: bool) -> bool {
        let blocks = self.running.iter().map(|own| own.0).chain([block]);
        let took = blocks.map(|own| self.times.expected(own, self.rows));
        let took = took.sum::<Option<Duration>>();
        first || took.is_some_and(|took| self.ended + took <= self.until)
    }

    /// The pass's last block is judged next, and behind it the pass takes `closing` more.
    pub fn closes_in(&mut self, closing: Duration) {
        self.until -= closing;
    }

    /// `block` runs under `mark`.
    pub fn runs(&mut self, block: usize, mark: usize) {
        self.running.push_back((block, mark));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows that score every position before them.
    fn few(count: usize) -> WalkRows {
        WalkRows {
            count,
            selects: false,
        }
    }

    /// Walks the blocks of a pass of 2,048 rows from the first, each taking the milliseconds `took` says, within `budget`.
    /// Answers how many ran and when the last ended.
    fn walked(times: &mut BlockTimes, budget: u64, took: impl Fn(usize) -> u64) -> (usize, u64) {
        let began = Instant::now();
        let at = |ms: u64| began + Duration::from_millis(ms);
        let mut clock = Clock::begins(at(budget), few(2_048), times, began);
        let end = |block: usize| (0..=block).map(&took).sum::<u64>();
        let mut ran = BLOCKS;
        for block in 0..BLOCKS {
            while let Some(mark) = clock.awaited(block) {
                clock.ends(at(end(mark)), None);
            }
            if !clock.holds(block, block == 0) {
                ran = block;
                break;
            }
            clock.runs(block, block);
        }
        while let Some(mark) = clock.oldest() {
            clock.ends(at(end(mark)), None);
        }
        (ran, end(ran - 1))
    }

    /// The milliseconds of a block by its kind.
    fn own(block: usize) -> u64 {
        [11, 25, 25, 40, 40, 40][kind(block)]
    }

    /// **A pass stops before the block that would end past its time**, each block judged by its own last time. With
    /// none told yet the pass waits for its first block, and a kind nobody has told runs alone, judged by the longest that
    /// is known. Where the machine turns slower on the way the pass stops earlier, late by no more than two blocks lost.
    ///
    /// **Mutation:** judge a block without the one that still runs, or let a kind that was never timed in behind one: a
    /// pass ends late.
    #[test]
    fn a_pass_stops_before_the_block_that_ends_past_its_time() {
        let mut times = BlockTimes::over(0);
        let end = |blocks: usize| (0..blocks).map(own).sum::<u64>();
        assert_eq!(walked(&mut times, 1, own), (1, own(0)), "one block always");
        let (ran, whole) = walked(&mut times, 100_000, own);
        assert_eq!((ran, whole), (BLOCKS, end(BLOCKS)));
        for budget in (own(0)..whole).step_by(7) {
            let held = (1..=BLOCKS).rev().find(|&blocks| end(blocks) <= budget);
            let held = held.unwrap();
            assert_eq!(
                walked(&mut times, budget, own),
                (held, end(held)),
                "{budget} ms"
            );
        }
        // from the third block on everything takes twice as long
        let slower = |block: usize| own(block) * if block < 2 { 1 } else { 2 };
        let (ran, ended) = walked(&mut times, 217, slower);
        assert!(ended <= 217 + 40 + 40, "{ran} blocks end at {ended}");
    }

    /// **Times that grow from pass to pass make one late by what two blocks grew, and never by more**: a block that attends
    /// scores every position its seat holds. The next pass knows.
    #[test]
    fn a_pass_whose_blocks_grow_is_late_by_two_blocks_growth() {
        let mut times = BlockTimes::over(0);
        let grown = |pass: u64| {
            move |block: usize| own(block) + if kind(block) < BRANCHES { 0 } else { 8 * pass }
        };
        walked(&mut times, 100_000, grown(0));
        for pass in 1..8 {
            let (_, late) = walked(&mut times, 300, grown(pass));
            assert!(late <= 300 + 16, "pass {pass} ends at {late}");
            walked(&mut times, 100_000, grown(pass));
        }
        // in a size that was last timed long ago the growth of seven passes comes at once, two blocks' again
        let mut old = BlockTimes::over(0);
        walked(&mut old, 100_000, grown(0));
        let (_, late) = walked(&mut old, 300, grown(7));
        assert!(late <= 300 + 2 * 56, "{late}");
    }

    /// **Blocks of a kind that a file stores differently keep their own times**, and one that has none yet takes the longest
    /// of its kind.
    #[test]
    fn blocks_of_a_kind_keep_their_own_times() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(0);
        let alike: Vec<_> = (0..BLOCKS).filter(|&own| kind(own) == kind(0)).collect();
        times.told(alike[0], few(1_024), ms(10));
        times.told(alike[1], few(1_024), ms(14));
        let expected = |at: usize| times.expected(alike[at], few(1_024));
        assert_eq!(
            [0, 1, 2].map(expected),
            [10, 14, 14].map(|own| Some(ms(own)))
        );
    }

    /// **A device that stops inside a block has its mixer and its feed-forward timed apart**, each by its own kind.
    ///
    /// **Mutation:** number a feed-forward as its block: a mixer is judged by the time of the experts.
    #[test]
    fn a_feed_forward_has_a_time_of_its_own() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(0);
        // blocks 4 and 5 recur and route, block 0 has a dense feed-forward
        times.told(4, few(2_048), ms(8));
        times.told(feed_forward(4), few(2_048), ms(14));
        let own = [4, 5, feed_forward(4), feed_forward(5)];
        assert_eq!(
            own.map(|part| times.expected(part, few(2_048))),
            [8, 8, 14, 14].map(|own| Some(ms(own)))
        );
        assert_eq!(times.told_of(feed_forward(0), few(2_048)), None);
    }

    /// **A faster time shortens the forecast by a quarter of what it gained, a slower one lengthens it at once.** Three
    /// RTX 3090s at their power limit run between 1,095 and 1,950 MHz, so a block's last time can be off by 1.8.
    ///
    /// **Mutation:** keep the last time as it is: the forecast behind a fast pass is 12 ms.
    #[test]
    fn a_faster_time_counts_by_a_quarter() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(256);
        let mut told = |rows, took| {
            times.told(3, few(rows), ms(took));
            times.expected(3, few(2_048))
        };
        assert_eq!(told(2_048, 20), Some(ms(20)));
        assert_eq!(told(2_048, 12), Some(ms(18)));
        assert_eq!(told(2_048, 25), Some(ms(25)));
    }

    /// **What a device does before the first block of a stretch is not that block's time**, where the device tells it: a pass
    /// that goes on takes its streams up again.
    ///
    /// **Mutation:** take the host's time for every block: each stretch begins with a block that is judged too long, and
    /// ends early.
    #[test]
    fn a_stretchs_beginning_is_not_its_first_blocks_time() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(0);
        let now = Instant::now();
        let mut clock = Clock::begins(now + ms(100), few(1_024), &mut times, now);
        clock.runs(4, 0);
        clock.ends(now + ms(30), Some(ms(10)));
        // the pass itself is as late as the host sees it
        assert!(clock.holds(4, false));
        for block in 0..7 {
            clock.runs(4, block);
        }
        assert!(!clock.holds(4, false));
        assert_eq!(times.expected(4, few(1_024)), Some(ms(10)));
    }

    /// **A kind that was never timed never runs behind another block or before one**, so that it is timed, and only where
    /// the longest known would end.
    #[test]
    fn a_kind_nobody_has_told_runs_alone() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(0);
        let other = (0..BLOCKS).find(|&block| kind(block) != kind(0)).unwrap();
        times.told(0, few(1_024), ms(10));
        let now = Instant::now();
        let mut clock = Clock::begins(now + ms(1_000), few(1_024), &mut times, now);
        clock.runs(0, 7);
        assert_eq!(clock.awaited(0), None);
        assert_eq!(clock.awaited(other), Some(7));
        clock.ends(now + ms(10), None);
        assert!(clock.holds(other, false));
        clock.runs(other, 8);
        assert_eq!(clock.awaited(0), Some(8));
        let clock = Clock::begins(now + ms(9), few(1_024), &mut times, now);
        assert!(!clock.holds(other, false));
        assert!(clock.holds(other, true));
    }

    /// **The last call of a long prompt is judged by the calls before it**, although it has fewer rows and short prompts told
    /// the times of its size. Its own time takes over as soon as it is told, for each block by itself.
    ///
    /// **Mutation:** judge by the size alone: 1,624 rows are foretold at 14.7 ms where the block takes 32.
    #[test]
    fn a_long_prompts_last_call_is_judged_by_the_one_before() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(256);
        for block in [3, 4] {
            times.told(block, few(1_024), ms(10));
            times.told(block, few(2_048), ms(40));
        }
        let foretold = |times: &BlockTimes, block| {
            let took = times.expected(block, few(1_624)).unwrap_or_default();
            (took.as_secs_f64() * 1e4).round() / 10.0
        };
        assert_eq!([3, 4].map(|block| foretold(&times, block)), [32.6, 32.6]);
        times.told(3, few(1_624), ms(30));
        assert_eq!([3, 4].map(|block| foretold(&times, block)), [30.0, 32.6]);
        // a larger pass is never judged by a smaller one
        assert_eq!(times.expected(3, few(2_048)), Some(ms(40)));
    }

    /// **A block that attends is judged by passes that select their keys, or by passes that do not, as its own does**, however
    /// many of the others ran last. A block that recurs does the same work in both and has one time.
    ///
    /// **Mutation:** keep one time for both: behind a short prompt the pass that selects is foretold at 20 ms, not at 28.
    #[test]
    fn a_pass_that_selects_has_times_of_its_own() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(256);
        let selecting = |count| WalkRows {
            selects: true,
            ..few(count)
        };
        let recurs = (0..BLOCKS).find(|&own| !attends(own)).unwrap();
        let attend: Vec<_> = (0..BLOCKS).filter(|&own| attends(own)).collect();
        let alike = |own: &&usize| kind(**own) == kind(attend[0]);
        let two: Vec<_> = attend.iter().filter(alike).take(2).copied().collect();
        times.told(recurs, few(2_048), ms(8));
        two.iter()
            .for_each(|&own| times.told(own, few(2_048), ms(20)));
        // nobody has told it: alone behind the others, and no shorter than the longest that is known
        assert_eq!(times.told_of(two[0], selecting(2_048)), None);
        assert_eq!(times.expected(two[0], selecting(2_048)), Some(ms(20)));
        times.told(two[0], selecting(2_048), ms(28));
        two.iter()
            .for_each(|&own| times.told(own, few(2_048), ms(20)));
        let expected =
            |own: usize| [few(2_048), selecting(2_048)].map(|rows| times.expected(own, rows));
        assert_eq!(expected(two[0]), [20, 28].map(|own| Some(ms(own))));
        assert_eq!(expected(two[1]), [20, 28].map(|own| Some(ms(own))));
        assert_eq!(expected(recurs), [8, 8].map(|own| Some(ms(own))));
    }

    /// **The last block of a pass is let in only where what follows it ends in time too.**
    ///
    /// **Mutation:** leave the pass's end as it is: the block is let in and the pass is 5 ms late.
    #[test]
    fn a_pass_leaves_time_for_what_follows_its_last_block() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(0);
        times.told(4, few(1_024), ms(10));
        let now = Instant::now();
        let mut clock = Clock::begins(now + ms(15), few(1_024), &mut times, now);
        assert!(clock.holds(4, false));
        clock.closes_in(ms(5));
        assert!(clock.holds(4, false));
        clock.closes_in(ms(1));
        assert!(!clock.holds(4, false));
    }

    /// **The tail of a prompt says nothing about a pass of many rows, and they say nothing about it** but the least it takes
    /// ([`BlockTimes::behind_a_larger`]). Between sizes a time is a bound and no forecast.
    ///
    /// **Mutation:** scale one time by the rows over every size: a pass of 2,048 rows behind a tail of five is judged at a
    /// fraction or at a multiple of its time.
    #[test]
    fn a_pass_is_judged_by_those_of_its_size() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(256);
        assert_eq!(times.expected(3, few(512)), None);
        assert!(!times.ends_within(3, few(512), ms(1_000)));
        (0..BLOCKS).for_each(|block| times.told(block, few(2_048), ms(16)));
        // no time of its size: a larger pass's as it is
        assert_eq!(times.expected(3, few(5)), Some(ms(16)));
        (0..BLOCKS).for_each(|block| times.told(block, few(5), Duration::from_micros(500)));
        assert_eq!(times.expected(3, few(2_048)), Some(ms(16)));
        assert_eq!(times.expected(3, few(5)), Some(Duration::from_micros(500)));
        assert!(
            times.ends_within(3, few(2_048), ms(16)) && !times.ends_within(3, few(2_048), ms(15))
        );
        // a tail alone bounds a longer pass by as many times its rows
        let mut tail = BlockTimes::over(256);
        (0..BLOCKS).for_each(|block| tail.told(block, few(4), ms(1)));
        assert_eq!(tail.expected(3, few(1_024)), Some(ms(256)));
        // inside a size a pass costs 256 rows of its own
        times.told(3, few(1_024), ms(20));
        assert_eq!(times.expected(3, few(1_536)), Some(ms(28)));
    }
}
