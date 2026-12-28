// =============================================================================
// File: pool_turns.rs
// Description: Whose place an answer takes that waits in host memory, and when (ADR-0055, amendment of 2026-12-28 on a pool
//              that is short).
// Example: let going = turn_givers(&writers, lacking_blocks, period);
// =============================================================================

//! **Answers take turns where the pool cannot hold them all** (ADR-0055, amendment of 2026-12-28). One that went out to host
//! memory comes back in the place of the one written longest since it came in, after a time that the copies out and back are a
//! small part of. Who goes and when is here; the driver keeps the times and moves the seats.

use std::collections::VecDeque;
use std::time::Duration;

/// How many of the last answers foretell the next ones, and how many must have ended before they do.
const ANSWERS_KEPT: usize = 32;
const ANSWERS_ENOUGH: usize = 8;

/// **What the last answers took**: their tokens, and the time of a token while they were being written.
#[derive(Clone, Debug, Default)]
pub struct EndedAnswers {
    ended: VecDeque<(usize, Duration)>,
}

impl EndedAnswers {
    /// An answer of `tokens` ended, written in `took` without the time it was out.
    pub fn note(&mut self, tokens: usize, took: Duration) {
        let Some(each) = u32::try_from(tokens).ok().and_then(|n| took.checked_div(n)) else {
            return;
        };
        if self.ended.len() == ANSWERS_KEPT {
            self.ended.pop_front();
        }
        self.ended.push_back((tokens, each));
    }

    /// **The tokens an answer will still write** that has written `written` of at most `most`: up to the length that four of five
    /// of the last answers kept to. One already near that length is taken to go on for a quarter of what it has. Before enough
    /// have ended it is taken to write all it may.
    #[must_use]
    pub fn left(&self, written: usize, most: usize) -> usize {
        let long = self.at(|ended| ended.0, 4, 5).unwrap_or(most);
        let end = long.max(written.saturating_add(written / 4)).min(most);
        end.saturating_sub(written)
    }

    /// The time of a token in the middle one of the last answers, `None` before enough have ended.
    #[must_use]
    pub fn token(&self) -> Option<Duration> {
        self.at(|ended| ended.1, 1, 2)
    }

    /// The value that `part` of `of` of the last answers do not pass.
    fn at<V: Ord + Copy>(
        &self,
        value: impl Fn(&(usize, Duration)) -> V,
        part: usize,
        of: usize,
    ) -> Option<V> {
        let mut all: Vec<V> = self.ended.iter().map(value).collect();
        all.sort_unstable();
        let enough = all.len() >= ANSWERS_ENOUGH;
        all.get(all.len() * part / of).copied().filter(|_| enough)
    }
}

/// **How long an answer stays out before it takes another's place**, and how many times what a turn's copies took, out and back,
/// go by before the next turn of anybody: with several answers out the copies of all of them together stay under a twenty-fifth
/// of the time, and where they are dear the turns come less often.
pub const TURN: Duration = Duration::from_secs(2);
pub const TURN_SHARE: u32 = 25;

/// Which way a seat was copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnCopy {
    Out,
    Back,
}

/// How many of the last copies price the next one, and how many times a copy out a copy back is taken to cost before one was
/// timed (four RTX 3090s: 4 ms out, 14 back).
const COPIES_KEPT: usize = 5;
const BACK_BESIDE_OUT: u32 = 4;

/// **What the last copies of seats took on this device**, each with the positions it held.
#[derive(Clone, Debug, Default)]
pub struct CopyPrices {
    out: VecDeque<(usize, Duration)>,
    back: VecDeque<(usize, Duration)>,
}

impl CopyPrices {
    /// A copy of a seat of `positions` positions took `took`; a seat that holds none is not copied.
    pub fn note(&mut self, way: TurnCopy, positions: usize, took: Duration) {
        if positions == 0 {
            return;
        }
        let kept = match way {
            TurnCopy::Out => &mut self.out,
            TurnCopy::Back => &mut self.back,
        };
        if kept.len() == COPIES_KEPT {
            kept.pop_front();
        }
        kept.push_back((positions, took));
    }

    /// **What the next copy of `positions` positions takes**: the middle one of the last, each in proportion. `None` before a
    /// copy out was timed.
    #[must_use]
    pub fn of(&self, way: TurnCopy, positions: usize) -> Option<Duration> {
        let middle = |kept: &VecDeque<(usize, Duration)>| {
            let mut all: Vec<Duration> = kept
                .iter()
                .map(|(held, took)| took.mul_f64(positions as f64 / *held as f64))
                .collect();
            all.sort_unstable();
            all.get(all.len() / 2).copied()
        };
        let out = middle(&self.out);
        match way {
            TurnCopy::Out => out,
            TurnCopy::Back => {
                middle(&self.back).or_else(|| out.map(|out| out.saturating_mul(BACK_BESIDE_OUT)))
            }
        }
    }
}

/// An answer that is being written, as one that waits outside sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Writer {
    /// For how long it has been written without a stop.
    pub written_for: Duration,
    /// The positions it holds, and the blocks that nobody has once it is out.
    pub positions: usize,
    pub blocks: usize,
    /// The time until it is expected to end.
    pub ends_in: Duration,
}

/// **Whose places an answer takes that has been out for `period`**, by their index: the one written longest without a stop that
/// gives the `blocks` it lacks alone, and where no single one does, those written longest, as many as give them together. Nobody
/// goes who came in less than a `period` ago, nor who ends within half of one: where all end together, one that waits would else
/// stand for its own period and theirs, 4.5 s of 2 (32 cached prompts on four RTX 3090s, 2026-12-28). Empty where they give
/// too little: then nobody stops for nothing.
#[must_use]
pub fn turn_givers(writers: &[Writer], blocks: usize, period: Duration) -> Vec<usize> {
    let mut order: Vec<(usize, &Writer)> = writers
        .iter()
        .enumerate()
        .filter(|(_, writer)| {
            writer.blocks > 0 && writer.written_for >= period && writer.ends_in > period / 2
        })
        .collect();
    order.sort_by_key(|(_, writer)| std::cmp::Reverse(writer.written_for));
    if let Some((index, _)) = order.iter().find(|(_, writer)| writer.blocks >= blocks) {
        return vec![*index];
    }
    let mut given = 0;
    let mut going = Vec::new();
    for (index, writer) in order {
        going.push(index);
        given += writer.blocks;
        if given >= blocks {
            return going;
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::{CopyPrices, EndedAnswers, TURN, TurnCopy, Writer, turn_givers};
    use std::time::Duration;

    /// **An answer is taken to be as long as four of five of the last ones**, never past its own limit, and as long as that limit
    /// before eight have ended.
    #[test]
    fn the_last_answers_foretell_the_next() {
        let mut ended = EndedAnswers::default();
        for tokens in [100, 200, 300, 400, 500, 600, 700] {
            ended.note(tokens, Duration::from_millis(20 * tokens as u64));
        }
        assert_eq!((ended.left(0, 2_048), ended.token()), (2_048, None));
        ended.note(800, Duration::from_millis(16_000));
        assert_eq!(ended.left(0, 2_048), 700);
        assert_eq!(ended.left(300, 2_048), 400);
        assert_eq!(ended.left(0, 256), 256);
        assert_eq!(ended.left(800, 2_048), 200, "past the usual length");
        assert_eq!(ended.left(2_000, 2_048), 48);
        assert_eq!(ended.token(), Some(Duration::from_millis(20)));
        ended.note(0, Duration::ZERO);
        for _ in 0..40 {
            ended.note(64, Duration::from_millis(640));
        }
        assert_eq!(ended.left(0, 2_048), 64, "the old ones are forgotten");
    }

    /// **A turn takes the places of those written longest**, only as many as are needed, and nobody stops where that would not do
    /// or who is done within half the period anyway.
    ///
    /// **Mutation caught.** The end of an answer not asked: one that is done in a second goes out. One spared for the whole
    /// period: nobody goes where all are done in a second and a half.
    #[test]
    fn a_turn_takes_the_places_written_longest() {
        let secs = Duration::from_secs;
        let writer = |written_for, blocks, ends_in| Writer {
            written_for: secs(written_for),
            positions: 16 * blocks,
            blocks,
            ends_in: secs(ends_in),
        };
        let writers = [
            writer(6, 600, 60),
            writer(40, 600, 60),
            writer(1, 600, 60),
            writer(20, 600, 60),
        ];
        assert_eq!(turn_givers(&writers, 600, TURN), [1]);
        assert_eq!(turn_givers(&writers, 601, TURN), [1, 3]);
        assert_eq!(turn_givers(&writers, 1_800, TURN), [1, 3, 0]);
        assert!(turn_givers(&writers, 1_801, TURN).is_empty());
        let uneven = [writer(40, 300, 60), writer(20, 600, 60)];
        assert_eq!(turn_givers(&uneven, 600, TURN), [1], "one copy, not two");
        assert_eq!(turn_givers(&uneven, 601, TURN), [0, 1]);
        let near = [writer(40, 600, 1), writer(20, 600, 60)];
        assert_eq!(turn_givers(&near, 600, TURN), [1]);
        assert!(turn_givers(&near, 601, TURN).is_empty());
        let together = [writer(20, 600, 60), writer(40, 600, 60)].map(|own| Writer {
            ends_in: Duration::from_millis(1_500),
            ..own
        });
        assert_eq!(turn_givers(&together, 600, TURN), [1]);
    }

    /// **A copy is priced by the last ones of this device**, a longer seat in proportion, one slow copy among them unheeded; a
    /// copy back that was never timed is taken to cost four copies out, and nothing is priced before one went out.
    #[test]
    fn a_copy_is_priced_by_the_last_ones() {
        let ms = Duration::from_millis;
        let mut prices = CopyPrices::default();
        assert_eq!(prices.of(TurnCopy::Out, 1_000), None);
        prices.note(TurnCopy::Out, 0, ms(1));
        assert_eq!(prices.of(TurnCopy::Back, 1_000), None);
        prices.note(TurnCopy::Out, 10_000, ms(4));
        assert_eq!(prices.of(TurnCopy::Out, 20_000), Some(ms(8)));
        assert_eq!(prices.of(TurnCopy::Back, 10_000), Some(ms(16)));
        for took in [14, 700, 14] {
            prices.note(TurnCopy::Back, 10_000, ms(took));
        }
        assert_eq!(prices.of(TurnCopy::Back, 10_000), Some(ms(14)));
        (0..5).for_each(|_| prices.note(TurnCopy::Back, 10_000, ms(30)));
        assert_eq!(prices.of(TurnCopy::Back, 5_000), Some(ms(15)));
    }
}
