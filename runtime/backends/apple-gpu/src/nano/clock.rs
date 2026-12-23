// =============================================================================
// File: nano/clock.rs
// Description: When a prompt pass of NemoChonk Nano stops: before the block that would end past its time, judged by what
//              each block last took.
// Example: let mut clock = Clock::begins(until, rows, &mut times, Instant::now());
// =============================================================================

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::nano_price::BLOCKS;

/// **What each block of a prompt pass last took**, with the rows of that pass. The blocks differ and keep their
/// differences: at 2,048 rows on an M5 Max a block without routed experts takes 11 ms, one with them 25, and one that
/// attends 40.
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockTimes([Option<(Duration, usize)>; BLOCKS]);

impl Default for BlockTimes {
    fn default() -> Self {
        Self([None; BLOCKS])
    }
}

impl BlockTimes {
    /// What `block` will take over `rows` rows: its share of what it last took, else the longest of the others'.
    fn expected(&self, block: usize, rows: usize) -> Option<Duration> {
        let share = |(took, of): (Duration, usize)| took.mul_f64(rows as f64 / of as f64);
        self.0[block]
            .map(share)
            .or_else(|| self.0.iter().flatten().copied().map(share).max())
    }
}

/// **The time of a prompt pass that may stop at a block's end.** The device runs one block while the next is encoded, so a
/// block is let in behind at most one that still runs, and the machine's own pace is read behind every block.
pub(super) struct Clock<'t> {
    until: Instant,
    rows: usize,
    times: &'t mut BlockTimes,
    /// When the last block that ended did, or the pass began.
    ended: Instant,
    /// The blocks that run, oldest first, each with its command buffer.
    running: VecDeque<(usize, usize)>,
}

impl<'t> Clock<'t> {
    pub(super) fn begins(
        until: Instant,
        rows: usize,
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

    /// The command buffer of the oldest block that runs.
    pub(super) fn oldest(&self) -> Option<usize> {
        self.running.front().map(|own| own.1)
    }

    /// The command buffer that has to end before the next block is judged: all but the last, and the last as well where no
    /// block has told its time.
    pub(super) fn awaited(&self) -> Option<usize> {
        let told = self.times.0.iter().any(Option::is_some);
        let over = self.running.len() > usize::from(told);
        over.then(|| self.oldest()).flatten()
    }

    /// The oldest block has ended.
    pub(super) fn ends(&mut self, now: Instant) {
        if let Some((block, _)) = self.running.pop_front() {
            let took = now.saturating_duration_since(self.ended);
            self.times.0[block] = Some((took, self.rows));
            self.ended = now;
        }
    }

    /// Whether `block` ends in time behind those that run. The first of a stretch always runs.
    pub(super) fn holds(&self, block: usize, first: bool) -> bool {
        let blocks = self.running.iter().map(|own| own.0).chain([block]);
        let took = blocks.map(|own| self.times.expected(own, self.rows));
        let took = took.sum::<Option<Duration>>();
        first || took.is_some_and(|took| self.ended + took <= self.until)
    }

    /// `block` runs in command buffer `buffer`.
    pub(super) fn runs(&mut self, block: usize, buffer: usize) {
        self.running.push_back((block, buffer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Walks the blocks from the first, each taking the milliseconds `took` says, within `budget`. Answers how many ran and
    /// when the last ended.
    fn walked(times: &mut BlockTimes, budget: u64, took: impl Fn(usize) -> u64) -> (usize, u64) {
        let began = Instant::now();
        let at = |ms: u64| began + Duration::from_millis(ms);
        let mut clock = Clock::begins(at(budget), 2_048, times, began);
        let end = |block: usize| (0..=block).map(&took).sum::<u64>();
        let mut ran = BLOCKS;
        for block in 0..BLOCKS {
            while let Some(buffer) = clock.awaited() {
                clock.ends(at(end(buffer)));
            }
            if !clock.holds(block, block == 0) {
                ran = block;
                break;
            }
            clock.runs(block, block);
        }
        while let Some(buffer) = clock.oldest() {
            clock.ends(at(end(buffer)));
        }
        (ran, end(ran - 1))
    }

    /// **A pass stops before the block that would end past its time**, each block judged by its own last time. With none told
    /// yet the pass waits for its first block, and judges those it does not know by the longest it does. Where the machine
    /// turns slower on the way the pass stops earlier, late by no more than two blocks lost.
    ///
    /// **Mutation:** judge a block without the one that still runs, or every block by the one before it: a pass ends late, or
    /// stops where another block had room.
    #[test]
    fn a_pass_stops_before_the_block_that_ends_past_its_time() {
        let mut times = BlockTimes::default();
        let own = |block: usize| [25, 11, 40, 25][block % 4];
        assert_eq!(walked(&mut times, 1, own), (1, 25), "one block always");
        assert_eq!(walked(&mut times, 65, own), (2, 36));
        // the third block is not known yet and is judged at 25: a millisecond late, once
        assert_eq!(walked(&mut times, 75, own), (3, 76));
        assert_eq!(walked(&mut times, 10_000, own), (BLOCKS, 1_010));
        for (budget, held) in [
            (76, (3, 76)),
            (100, (3, 76)),
            (101, (4, 101)),
            (217, (8, 202)),
        ] {
            assert_eq!(walked(&mut times, budget, own), held, "{budget} ms");
        }
        // from the third block on everything takes twice as long
        let slower = |block: usize| own(block) * if block < 2 { 1 } else { 2 };
        let (ran, ended) = walked(&mut times, 217, slower);
        assert!(
            ran < 8 && ended <= 217 + 40 + 25,
            "{ran} blocks end at {ended}"
        );
    }

    /// A pass of fewer rows is expected to take its share of what the longer one took.
    #[test]
    fn a_shorter_pass_is_expected_to_take_its_share() {
        let twenty = Duration::from_millis(20);
        let mut times = BlockTimes::default();
        assert_eq!(times.expected(3, 512), None);
        times.0[3] = Some((twenty, 2_048));
        assert_eq!(times.expected(3, 512), Some(twenty / 4));
        assert_eq!(times.expected(4, 1_024), Some(twenty / 2));
    }
}
