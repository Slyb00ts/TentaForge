// =============================================================================
// File: nemochonk/clock.rs
// Description: When a prompt pass of NemoChonk Nano stops: before the block that would end past its time, judged by what
//              each block last took in a pass of its size.
// Example: let mut clock = Clock::begins(Some(until), WalkRows::of(runs), &mut times, Instant::now());
// =============================================================================

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use tenta_core_types::{GdpSchedule, ModelShape};
use tenta_execution_artifact::nemochonk_branches;

const BLOCKS: usize = ModelShape::nemochonk_nano().layers;
/// The feed-forward branches of a block.
const BRANCHES: usize = 3;
/// The parts of a pass that have times of their own: the blocks, and behind them the feed-forward of each.
const PARTS: usize = 2 * BLOCKS;
/// The sizes of a pass that have times of their own: from a power of two of rows to the next one, the last from 8,192 on.
const SIZES: usize = 14;
/// The positions before a row that selects its keys, at the least.
const SELECTS_BEHIND: usize = 2_048;
/// The depths of a pass that selects which have times of their own: from a power of two of positions to the next one, the
/// first from [`SELECTS_BEHIND`] and the last from 262,144 on.
const DEPTHS: usize = 8;
/// The blocks that attend, a bit each.
const ATTENDING: u64 = GdpSchedule::NanoPreview.words()[0];
/// The times of the parts, and behind them those of the blocks that attend in a pass that selects, by its depth.
const LINES: usize = PARTS + ATTENDING.count_ones() as usize * DEPTHS;

/// **The rows of a prompt pass, by what tells its time.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalkRows {
    pub count: usize,
    /// The positions up to the end of its run that a row has, in the mean of all rows, where one of them selects its keys: a
    /// row at the index's limit or behind it. A block that attends runs other kernels for such rows than for those that score
    /// every position before them. Kept under one time, each prompt of more than 2,048 tokens ran 7 to 9 ms past its budget
    /// on one GB10, up to five times, behind short ones (TF-P02-142).
    ///
    /// The index looks at everything before a row, so the block takes longer the deeper the row stands. On four RTX 3090s
    /// 8,192 rows behind 115,000 tokens and more took 50 to 65 ms in such a block, and one that recurs 11 to 14. Behind calls
    /// of short prompts that nobody foresaw, and passes ran up to 48 ms past their budgets (TF-P02-142).
    pub depth: Option<usize>,
}

impl WalkRows {
    /// The rows of a pass over `runs`, each its first position and its rows.
    #[must_use]
    pub fn of(runs: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let (mut count, mut before, mut selects) = (0, 0, false);
        for (first, rows) in runs {
            let end = first + rows;
            count += rows;
            before += rows * end;
            selects |= end > SELECTS_BEHIND;
        }
        let depth = (before / count.max(1)).max(SELECTS_BEHIND);
        Self {
            count,
            depth: selects.then_some(depth),
        }
    }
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

/// The slot of a depth among [`DEPTHS`].
fn deep(depth: usize) -> usize {
    ((depth / SELECTS_BEHIND).max(1).ilog2() as usize).min(DEPTHS - 1)
}

/// Whether the rows of `part` attend. Of a device that stops inside a block, the mixer does and the feed-forward does not.
fn attends(part: usize) -> bool {
    part < BLOCKS && ATTENDING >> part & 1 == 1
}

/// Where the times of `part` lie for a pass that selects at one of [`DEPTHS`], or for one that does not. The depth is
/// nothing to a part that does not attend.
fn line(part: usize, deep: Option<usize>) -> usize {
    match deep.filter(|_| attends(part)) {
        Some(deep) => {
            let before = (ATTENDING & ((1 << part) - 1)).count_ones() as usize;
            PARTS + before * DEPTHS + deep
        }
        None => part,
    }
}

/// The rows of a pass, and what a block of it took.
type Timed = (WalkRows, Duration);

/// No block takes longer. A time or a forecast past it is held to it, so nothing that is told can overflow.
const LONGEST: Duration = Duration::from_secs(60);

fn times(took: Duration, ratio: f64) -> Duration {
    if took.as_secs_f64() * ratio < LONGEST.as_secs_f64() {
        took.mul_f64(ratio)
    } else {
        LONGEST
    }
}

/// How many times as deep as `last` a pass of `rows` is; one for a block that does not attend.
fn depths(last: WalkRows, rows: WalkRows) -> f64 {
    let ratio = |(last, own): (usize, usize)| own as f64 / last.max(1) as f64;
    last.depth.zip(rows.depth).map_or(1., ratio)
}

/// How much longer than in a pass as deep as `last` a block that attends takes in one of `rows`, at the most: as many times
/// as it is deeper. In a pass that is less deep it is taken for no shorter. For a forecast alone: a time that is kept goes both
/// ways ([`BlockTimes::told`]).
fn deeper(last: WalkRows, rows: WalkRows) -> f64 {
    depths(last, rows).max(1.)
}

/// **What each block took in the last prompt passes of each size**, with the rows of the latest, and a block that attends in
/// those of each depth. A pass of a few rows runs other kernels than one of many, so the time of one does not foretell the
/// other's.
#[derive(Clone, Copy, Debug)]
pub struct BlockTimes {
    took: [[Option<Timed>; SIZES]; LINES],
    /// What each block was told last.
    latest: [Option<Timed>; PARTS],
    /// What a pass costs the device beside its rows, in rows.
    fixed: usize,
}

impl BlockTimes {
    /// No times yet, of a device whose pass costs what `fixed` rows do beside its own.
    #[must_use]
    pub const fn over(fixed: usize) -> Self {
        Self {
            took: [[None; SIZES]; LINES],
            latest: [None; PARTS],
            fixed,
        }
    }

    /// A slower time counts at once and a faster one by a quarter. A card at its power limit runs one block faster behind a
    /// pause than it runs each of several in a row, and a pass that ends late holds every client that decodes.
    ///
    /// The time that is kept is one a row and a position: it is brought to the rows of this pass by the plain ratio, longer or
    /// shorter, so it never passes the greatest such time that was told. Brought back as a forecast is, no shorter for a pass
    /// less deep, two depths of one slot in turn made it grow without an end.
    fn told(&mut self, block: usize, rows: WalkRows, took: Duration) {
        let rows = WalkRows {
            depth: rows.depth.filter(|_| attends(block)),
            ..rows
        };
        let (line, size) = (line(block, rows.depth.map(deep)), size(rows.count));
        let before = self.last(line, size);
        let before = before.map_or(Duration::ZERO, |last| {
            times(last.1, self.sizes(last.0, rows) * depths(last.0, rows))
        });
        let took = took.min(LONGEST);
        let told = Some((rows, took + before.saturating_sub(took) * 3 / 4));
        if let Some(own) = self.took.get_mut(line).and_then(|own| own.get_mut(size)) {
            *own = told;
        }
        if let Some(latest) = self.latest.get_mut(block) {
            *latest = told;
        }
    }

    /// How many times as much as one of `last` a pass of `rows` costs the device by its rows.
    fn sizes(&self, last: WalkRows, rows: WalkRows) -> f64 {
        (self.fixed + rows.count) as f64 / (self.fixed + last.count).max(1) as f64
    }

    /// What a time foretells for a pass of `rows` of the same size.
    fn scaled(&self, (timed, took): Timed, rows: WalkRows) -> Duration {
        times(took, self.sizes(timed, rows) * deeper(timed, rows))
    }

    fn last(&self, line: usize, size: usize) -> Option<Timed> {
        *self.took.get(line)?.get(size)?
    }

    /// The longest that a block of `alike` is found to take from its last time in a pass of that size and depth.
    fn longest(
        &self,
        alike: impl Fn(usize) -> bool,
        (size, deep): (usize, Option<usize>),
        found: impl Fn(Timed) -> Duration,
    ) -> Option<Duration> {
        let blocks = (0..PARTS).filter(|&block| alike(block));
        blocks
            .filter_map(|block| self.last(line(block, deep), size).map(&found))
            .max()
    }

    /// What the longest block of `alike` takes in a pass of `rows`, from the last times in passes of that depth. Without one
    /// it is no more than in the next greater depth, or than in the next smaller one for as many times the positions.
    fn of(&self, alike: impl Fn(usize) -> bool + Copy, rows: WalkRows) -> Option<Duration> {
        let Some(own) = rows.depth.map(deep) else {
            return self.at(alike, rows, None);
        };
        let mut depths = (own..DEPTHS).chain((0..own).rev());
        depths.find_map(|deep| self.at(alike, rows, Some(deep)))
    }

    /// The same from passes at `deep`, those of that size first. Without one it is no more than in the next larger size, or
    /// than in the next smaller one for as many times the rows.
    fn at(
        &self,
        alike: impl Fn(usize) -> bool + Copy,
        rows: WalkRows,
        deep: Option<usize>,
    ) -> Option<Duration> {
        let own = size(rows.count);
        self.longest(alike, (own, deep), |last| self.scaled(last, rows))
            .or_else(|| {
                let whole = |(timed, took): Timed| times(took, deeper(timed, rows));
                let larger = |size| self.longest(alike, (size, deep), whole);
                (own + 1..SIZES).find_map(larger)
            })
            .or_else(|| {
                let more = |(timed, took): Timed| {
                    let ratio = rows.count as f64 / timed.count.max(1) as f64;
                    times(took, ratio * deeper(timed, rows))
                };
                let smaller = |size| self.longest(alike, (size, deep), more);
                (0..own).rev().find_map(smaller)
            })
    }

    /// What `block` just took in a pass of a larger size, for one of `rows`; zero where its last pass was no larger.
    ///
    /// The last call of a long prompt has fewer rows than those before it. The times of its size then come from another
    /// prompt, and a block that attends takes longer the more positions its seat holds: 1,624 rows at position 28,672 ran up
    /// to 20 ms past their time on one GB10 (TF-P02-142). A pass of another depth ([`DEPTHS`]) says nothing here: that prompt's
    /// own depth has its times, and short prompts' brought to it would be many times too long.
    fn behind_a_larger(&self, block: usize, rows: WalkRows) -> Duration {
        let latest = self.latest.get(block).copied().flatten();
        let own = rows.depth.filter(|_| attends(block)).map(deep);
        let larger =
            |(last, _): &Timed| size(last.count) > size(rows.count) && last.depth.map(deep) == own;
        latest
            .filter(larger)
            .map_or(Duration::ZERO, |last| self.scaled(last, rows))
    }

    /// What `block` takes in a pass of `rows`: from its own time in one of that size, else from the longest of its kind, and
    /// no less than [`Self::behind_a_larger`] says.
    fn told_of(&self, block: usize, rows: WalkRows) -> Option<Duration> {
        let own = line(block, rows.depth.map(deep));
        let own = self.last(own, size(rows.count)).is_some();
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
    /// not. `None` before any block was timed.
    #[must_use]
    pub fn expected(&self, block: usize, rows: WalkRows) -> Option<Duration> {
        self.told_of(block, rows).or_else(|| {
            let either = [None, Some(rows.depth.unwrap_or(SELECTS_BEHIND))];
            let either = either.map(|depth| self.of(|_| true, WalkRows { depth, ..rows }));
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
    /// When the pass has to end. Without it every block runs, and the clock only keeps the times.
    until: Option<Instant>,
    rows: WalkRows,
    times: &'t mut BlockTimes,
    /// When the last block that ended did, or the pass began.
    ended: Instant,
    /// The blocks that run, oldest first, each with its mark.
    running: VecDeque<(usize, usize)>,
}

impl<'t> Clock<'t> {
    /// A pass of `rows` that begins `now` on a device that stands still, and stops where it would last past `until`.
    pub fn begins(
        until: Option<Instant>,
        rows: WalkRows,
        times: &'t mut BlockTimes,
        now: Instant,
    ) -> Self {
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

    /// Whether `block` ends in time behind those that run. The first of a stretch always runs, and every one of a pass that has
    /// no end to keep, whatever is foretold.
    #[must_use]
    pub fn holds(&self, block: usize, first: bool) -> bool {
        let Some(until) = self.until.filter(|_| !first) else {
            return true;
        };
        let blocks = self.running.iter().map(|own| own.0).chain([block]);
        let took = blocks.map(|own| self.times.expected(own, self.rows));
        let took = took.sum::<Option<Duration>>();
        took.is_some_and(|took| self.ended + took <= until)
    }

    /// The pass's last block is judged next, and behind it the pass takes `closing` more.
    pub fn closes_in(&mut self, closing: Duration) {
        let ended = self.ended;
        let earlier = |until: Instant| until.checked_sub(closing).unwrap_or(ended);
        self.until = self.until.map(earlier);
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
        WalkRows { count, depth: None }
    }

    /// Walks the blocks of a pass of 2,048 rows from the first, each taking the milliseconds `took` says, within `budget`.
    /// Answers how many ran and when the last ended.
    fn walked(times: &mut BlockTimes, budget: u64, took: impl Fn(usize) -> u64) -> (usize, u64) {
        let began = Instant::now();
        let at = |ms: u64| began + Duration::from_millis(ms);
        let mut clock = Clock::begins(Some(at(budget)), few(2_048), times, began);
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
        let mut clock = Clock::begins(Some(now + ms(100)), few(1_024), &mut times, now);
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
        let mut clock = Clock::begins(Some(now + ms(1_000)), few(1_024), &mut times, now);
        clock.runs(0, 7);
        assert_eq!(clock.awaited(0), None);
        assert_eq!(clock.awaited(other), Some(7));
        clock.ends(now + ms(10), None);
        assert!(clock.holds(other, false));
        clock.runs(other, 8);
        assert_eq!(clock.awaited(0), Some(8));
        let clock = Clock::begins(Some(now + ms(9)), few(1_024), &mut times, now);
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
            depth: Some(4_096),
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

    /// **Rows deeper in a prompt than any before them are foretold no shorter than they take**, and those of shorter prompts
    /// behind them keep their own time. A block that recurs has one time at every depth.
    ///
    /// **Mutation:** leave the depth out of the ratio, and 14 ms are foretold where the block takes 55; keep one time for all
    /// depths, and the shorter prompt behind the deep one is judged at 55.
    #[test]
    fn a_deeper_pass_is_never_judged_by_a_shallower_one_alone() {
        let ms = Duration::from_millis;
        let mut times = BlockTimes::over(256);
        let at = |depth| WalkRows {
            count: 8_192,
            depth: Some(depth),
        };
        let recurs = (0..BLOCKS).find(|&own| !attends(own)).unwrap();
        let attend = (0..BLOCKS).find(|&own| attends(own)).unwrap();
        times.told(recurs, at(4_096), ms(12));
        times.told(attend, at(4_096), ms(14));
        let foretold = |times: &BlockTimes, depth| {
            [recurs, attend].map(|own| times.expected(own, at(depth)).unwrap().as_millis())
        };
        assert_eq!(foretold(&times, 4_096), [12, 14]);
        // inside a slot, in the next one, and far behind both: as many times as it is deeper
        assert_eq!(foretold(&times, 6_144), [12, 21]);
        assert_eq!(foretold(&times, 16_384), [12, 56]);
        assert_eq!(foretold(&times, 131_072), [12, 448]);
        times.told(attend, at(131_072), ms(55));
        assert_eq!(foretold(&times, 131_072), [12, 55]);
        assert_eq!(foretold(&times, 139_264), [12, 58]);
        assert_eq!(foretold(&times, 4_096), [12, 14]);
        // between two depths that are known the deeper one's time is enough
        assert_eq!(foretold(&times, 65_536), [12, 55]);
        // a last call of few rows is judged by the one before it, although the prompt has come into the next depth
        let last = WalkRows {
            count: 1_792,
            depth: Some(262_144),
        };
        let took = times.expected(attend, last).unwrap().as_secs_f64() * 1e3;
        assert!((55.0..=110.0).contains(&took), "{took}");
    }

    /// **A prompt that is read on behind short ones never runs past a budget that its longest block has room in**, from its
    /// first deep call on, and uses most of it.
    ///
    /// **Mutation:** as above.
    #[test]
    fn a_long_prompt_behind_short_ones_keeps_its_budgets() {
        let took = |block: usize, depth: usize| match attends(block) {
            true => 10_000 + depth as u64 / 4,
            false => 12_000,
        };
        let budget = Duration::from_millis(80);
        let mut times = BlockTimes::over(256);
        for call in 0..60 {
            // every other call has short prompts alone
            let depth = [4_096, 8_192 + call * 3_400][call % 2];
            let rows = WalkRows {
                count: 8_192,
                depth: Some(depth),
            };
            let (mut from, mut stretches) = (0, 0);
            while from < BLOCKS {
                let began = Instant::now();
                let mut clock = Clock::begins(Some(began + budget), rows, &mut times, began);
                let (first, mut end) = (from, 0);
                let mut ends = [0; BLOCKS + 1];
                while from < BLOCKS {
                    while let Some(mark) = clock.awaited(from) {
                        let own = Duration::from_micros(ends[mark]);
                        clock.ends(began + own, None);
                    }
                    if !clock.holds(from, from == first) {
                        break;
                    }
                    end += took(from, depth);
                    from += 1;
                    ends[from] = end;
                    clock.runs(from - 1, from);
                }
                while let Some(mark) = clock.oldest() {
                    clock.ends(began + Duration::from_micros(ends[mark]), None);
                }
                assert!(
                    Duration::from_micros(end) <= budget,
                    "call {call} at {depth}, blocks {first} to {from}: {end} us"
                );
                stretches += 1;
            }
            let whole = (0..BLOCKS).map(|own| took(own, depth)).sum::<u64>();
            let least = whole.div_ceil(80_000);
            assert!(
                call < 2 || stretches <= least * 2,
                "call {call}: {stretches} stretches, {least} at the least"
            );
        }
    }

    /// **The depth of a pass is that of its rows in the mean**, and one without a row past the limit has none.
    #[test]
    fn a_pass_has_the_depth_of_its_rows() {
        let of = |runs: &[(usize, usize)]| WalkRows::of(runs.iter().copied());
        assert_eq!(of(&[(0, 1_024), (1_024, 1_024)]), few(2_048));
        let deep = |count, depth| WalkRows {
            count,
            depth: Some(depth),
        };
        assert_eq!(of(&[(200_000, 8_192)]), deep(8_192, 208_192));
        assert_eq!(of(&[(100_000, 1_000), (0, 3_000)]), deep(4_000, 27_500));
        // one short run that selects
        assert_eq!(of(&[(2_048, 8), (0, 2_040)]), deep(2_048, SELECTS_BEHIND));
        assert_eq!(of(&[]), few(0));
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
        let mut clock = Clock::begins(Some(now + ms(15)), few(1_024), &mut times, now);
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

    /// A block that attends.
    fn attending() -> usize {
        (0..BLOCKS).find(|&own| attends(own)).unwrap()
    }

    /// **Two depths in turn do not make a time grow**: blocks that take 10 ms at 4,100 and at 8,100 positions, which share a slot,
    /// are foretold at less than twice that however long it goes on.
    ///
    /// **Mutation:** keep a time as it is foretold, no shorter for a pass less deep: it grows by a ninth with every two passes, to
    /// 200 times as much after a hundred (the coordinator's review of 2026-12-28).
    #[test]
    fn two_depths_in_turn_do_not_make_a_time_grow() {
        let ms = Duration::from_millis;
        let (block, mut times) = (attending(), BlockTimes::over(256));
        for pass in 0..400 {
            for depth in [4_100, 8_100] {
                let rows = WalkRows {
                    count: 8_192,
                    depth: Some(depth),
                };
                let foretold = times.expected(block, rows);
                assert!(foretold < Some(ms(20)), "pass {pass}: {foretold:?}");
            }
            let rows = WalkRows {
                count: 8_192,
                depth: Some([4_100, 8_100][pass % 2]),
            };
            times.told(block, rows, ms(10));
        }
    }

    /// **No forecast from a pass's own size and depth is longer than the block takes, times what the rows and the positions of
    /// that slot may differ by**, whatever passes came before: twice for a block that takes the same at every depth and for one
    /// that takes as many times as long as the pass is deep, and twice by rows times twice by depth for one that has a part of
    /// each. Every other pass has rows of several depths, a long prompt's chunk beside short prompts.
    ///
    /// **Mutation:** as above; or let the last larger pass count whatever its depth: a deep prompt's tail behind short prompts is
    /// foretold at ten times what it takes.
    #[test]
    fn a_forecast_stays_within_its_slot() {
        let block = attending();
        let mut state = 1_u64;
        let mut any = |from: usize, to: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            from + (state >> 33) as usize % (to - from)
        };
        // what a row costs, and what it costs a position before it: the mean depth of a pass times its rows is the sum over
        // its rows, so the time of a mixed pass follows its mix
        for (each, deep_part, bound) in [(1., 0., 2.05), (0., 1e-5, 2.05), (1., 2.5e-5, 4.1)] {
            let took = |rows: WalkRows| {
                let depth = rows.depth.unwrap_or_default() as f64;
                Duration::from_secs_f64(
                    4e-6 * (256 + rows.count) as f64 * (each + deep_part * depth),
                )
            };
            let (mut times, mut told) = (BlockTimes::over(256), 0);
            for pass in 0..20_000 {
                // depths by their power of two, so that every slot is met as often
                let deep_run = SELECTS_BEHIND << any(0, DEPTHS);
                let most_rows = 1 << any(1, SIZES + 1);
                let mut runs = vec![(any(deep_run, 2 * deep_run), any(1, most_rows))];
                for _ in 0..any(0, 4) * (pass % 2) {
                    runs.push((any(0, 6_000), any(1, 1_024)));
                }
                let rows = WalkRows::of(runs);
                let known = line(block, rows.depth.map(deep));
                if times.last(known, size(rows.count)).is_some() {
                    let (foretold, takes) = (times.expected(block, rows).unwrap(), took(rows));
                    assert!(
                        foretold <= takes.mul_f64(bound),
                        "{each} and {deep_part}: {rows:?} takes {takes:?}, foretold {foretold:?}"
                    );
                    told += 1;
                }
                times.told(block, rows, took(rows));
            }
            assert!(told > 19_000, "{told}");
        }
    }

    /// **A depth nobody has told is foretold from its neighbour's time**, never shorter than the block takes, and longer by no
    /// more than the two depths differ: the three blocks of the test above, from every slot to every other one.
    ///
    /// **Mutation:** bring a neighbour's time by the plain ratio also to a pass less deep: a block that takes the same at every
    /// depth is foretold too short.
    #[test]
    fn an_empty_slot_is_foretold_by_its_neighbour() {
        let block = attending();
        for (each, deep_part) in [(1., 0.), (0., 1e-5), (1., 2.5e-5)] {
            let took =
                |depth: usize| Duration::from_secs_f64(0.02 * (each + deep_part * depth as f64));
            let rows = |depth| WalkRows {
                count: 4_096,
                depth: Some(depth),
            };
            for from in (0..DEPTHS).map(|slot| 3_000_usize << slot) {
                let mut times = BlockTimes::over(256);
                times.told(block, rows(from), took(from));
                for to in (0..DEPTHS).map(|slot| 2_500_usize << slot) {
                    if deep(from) == deep(to) {
                        continue;
                    }
                    let foretold = times.expected(block, rows(to)).unwrap().as_secs_f64();
                    let (takes, apart) = (took(to).as_secs_f64(), to as f64 / from as f64);
                    assert!(
                        foretold >= takes * 0.999
                            && foretold <= takes * apart.max(1. / apart) * 1.001,
                        "{each} and {deep_part}, from {from} to {to}: {takes} s, foretold {foretold}"
                    );
                }
            }
        }
    }

    /// **One time far off is forgotten**: behind a block that once took 2 s and always 10 ms else, 25 passes later it is foretold
    /// at no more than 12.
    #[test]
    fn a_time_far_off_is_forgotten() {
        let ms = Duration::from_millis;
        let (block, mut times) = (attending(), BlockTimes::over(256));
        let rows = |depth| WalkRows {
            count: 8_192,
            depth: Some(depth),
        };
        times.told(block, rows(6_000), ms(10));
        times.told(block, rows(6_000), ms(2_000));
        assert_eq!(times.expected(block, rows(6_000)), Some(ms(2_000)));
        (0..25).for_each(|_| times.told(block, rows(6_000), ms(10)));
        assert!(times.expected(block, rows(6_000)) <= Some(ms(12)));
    }

    /// **No time that a device tells can stop the server**: it is held to [`LONGEST`], and so is every forecast from it.
    ///
    /// **Mutation:** multiply a time as it is: `Duration::mul_f64` overflows and panics.
    #[test]
    fn a_time_past_all_measure_is_held() {
        let (block, mut times) = (attending(), BlockTimes::over(0));
        let rows = |count, depth| WalkRows {
            count,
            depth: Some(depth),
        };
        times.told(block, rows(1, 2_048), Duration::MAX);
        for ask in [
            rows(1, 2_048),
            rows(8_192, usize::MAX),
            rows(usize::MAX, 1 << 20),
        ] {
            assert_eq!(times.expected(block, ask), Some(LONGEST));
        }
        let now = Instant::now();
        let mut clock = Clock::begins(Some(now), rows(8_192, 1 << 20), &mut times, now);
        clock.runs(block, 1);
        clock.runs(block, 2);
        clock.closes_in(Duration::MAX);
        assert!(!clock.holds(block, false));
    }

    /// **A pass that has no end to keep runs to its last block**, however long the blocks are foretold to take and whatever follows
    /// them, and tells its times all the same.
    ///
    /// **Mutation:** give a pass without a budget an hour: it stops, and a caller that never asked for a stop takes the prompt for
    /// written (the coordinator's review of 2026-12-28).
    #[test]
    fn a_pass_without_a_budget_runs_every_block() {
        let mut times = BlockTimes::over(256);
        let rows = WalkRows {
            count: 8_192,
            depth: Some(200_000),
        };
        for block in 0..BLOCKS {
            for told in [few(8_192), rows] {
                times.told(block, told, Duration::MAX);
            }
            assert_eq!(times.expected(block, rows), Some(LONGEST));
        }
        let (now, own) = (Instant::now(), Duration::from_millis(10));
        let mut clock = Clock::begins(None, rows, &mut times, now);
        for block in 0..BLOCKS {
            while clock.awaited(block).is_some() {
                clock.ends(now + Duration::from_secs(4_000), Some(own));
            }
            if block + 1 == BLOCKS {
                clock.closes_in(Duration::MAX);
            }
            assert!(clock.holds(block, block == 0), "block {block}");
            clock.runs(block, block);
        }
        while clock.oldest().is_some() {
            clock.ends(now, Some(own));
        }
        assert!((0..BLOCKS).all(|block| times.expected(block, rows) < Some(LONGEST)));
    }
}
