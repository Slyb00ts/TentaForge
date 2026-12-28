// =============================================================================
// File: turns.rs
// Description: The time each answer was written and stood outside, and whose place one that waits outside takes
//              (ADR-0055, amendment of 2026-12-28 on a pool that is short).
// Example: let turn = self.turns.next(&writers, waiting);
// =============================================================================

//! **An answer that went out to host memory comes back after a while whoever is seated.** It went out because the pool was short,
//! and where nobody ends it would stand until somebody does: 52 s, with 32 clients at 8K on four RTX 3090s. After
//! [`TURN`] it takes the place of the answer that has been written longest without a stop.

use std::time::{Duration, Instant};

use tenta_schedule::pool_turns::{
    CopyPrices, EndedAnswers, TURN, TURN_SHARE, TurnCopy, Writer, turn_givers,
};

/// The tokens from which an answer's own speed foretells its end.
const OWN_SPEED_FROM: usize = 32;

/// The time an answer has been written, without the time it was out.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TurnWriting {
    /// Since when it is written without a stop, `None` while it is out or its prompt is not written.
    since: Option<Instant>,
    before: Duration,
    /// When it last took a place from outside, or asked for one.
    turned: Option<Instant>,
}

impl TurnWriting {
    /// It is seated and its next token can be written.
    pub(crate) fn goes_on(&mut self, now: Instant) {
        self.since.get_or_insert(now);
    }

    /// It goes out.
    pub(crate) fn stops(&mut self, now: Instant) {
        self.before += self.without_a_stop(now);
        self.since = None;
    }

    pub(crate) fn without_a_stop(&self, now: Instant) -> Duration {
        self.since
            .map_or(Duration::ZERO, |since| now.saturating_duration_since(since))
    }

    pub(crate) fn whole(&self, now: Instant) -> Duration {
        self.before + self.without_a_stop(now)
    }

    /// Whether it may ask for a place: it did not within the last `period`, so a turn that found no room after all does not send
    /// one answer after the other out.
    pub(crate) fn may_turn(&self, now: Instant, period: Duration) -> bool {
        self.turned
            .is_none_or(|last| now.saturating_duration_since(last) >= period)
    }

    /// It asks for a place.
    pub(crate) fn turns(&mut self, now: Instant) {
        self.turned = Some(now);
    }
}

/// An answer that stands outside, and the blocks that the pool lacks for it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Outside {
    pub(crate) out_for: Duration,
    pub(crate) positions: usize,
    pub(crate) lacks: usize,
}

/// A turn that is due: who goes out for it, by their index among the writers, and what the copies will take.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Turn {
    pub(crate) going: Vec<usize>,
    pub(crate) copies: Duration,
}

/// **What the driver knows of its answers' lengths and of the price of a turn.**
#[derive(Clone, Debug)]
pub(crate) struct Turns {
    /// How long an answer stays out at the least before it takes a place ([`TURN`]).
    pub(crate) turn: Duration,
    /// How many times what a turn's copies took go by before the next ([`TURN_SHARE`]), and when that is.
    pub(crate) share: u32,
    not_before: Option<Instant>,
    pub(crate) ended: EndedAnswers,
    pub(crate) copies: CopyPrices,
}

impl Default for Turns {
    fn default() -> Self {
        Self {
            turn: TURN,
            share: TURN_SHARE,
            not_before: None,
            ended: EndedAnswers::default(),
            copies: CopyPrices::default(),
        }
    }
}

impl Turns {
    /// **How long an answer still takes** that has `written` of at most `most` tokens and needed `whole` for them: by its own speed
    /// once it wrote [`OWN_SPEED_FROM`], before by that of the last ones that ended. Those may have been written beside fewer: 32
    /// answers behind a stretch of eight at a time took 29 ms a token where the last had taken 10, and all of them read as near
    /// their end six seconds before it (four RTX 3090s, 2026-12-28).
    pub(crate) fn ends_in(&self, (written, most): (usize, usize), whole: Duration) -> Duration {
        let own = || whole / u32::try_from(written.max(1)).unwrap_or(u32::MAX);
        let ended = self.ended.token().filter(|_| written < OWN_SPEED_FROM);
        let each = ended.unwrap_or_else(own);
        let left = u32::try_from(self.ended.left(written, most)).unwrap_or(u32::MAX);
        each.saturating_mul(left)
    }

    /// **The turn of `waiting`, where it is due**: it has been out for a turn's time, and the copies of the last turn are a small part
    /// of the time since. `None` as well before this server has timed a copy out, and where those that may go give too little.
    pub(crate) fn next(&self, writers: &[Writer], waiting: Outside, now: Instant) -> Option<Turn> {
        if !self.is_due(waiting.out_for, now) {
            return None;
        }
        let back = self.copies.of(TurnCopy::Back, waiting.positions)?;
        let going = turn_givers(writers, waiting.lacks, self.turn);
        if going.is_empty() {
            return None;
        }
        let outs = going.iter().filter_map(|index| writers.get(*index));
        let mut copies = back;
        for own in outs {
            // (a copy out that has no price yet makes no turn)
            copies += self.copies.of(TurnCopy::Out, own.positions)?;
        }
        Some(Turn { going, copies })
    }

    /// Whether one that has been out for `out_for` may take a place `now`.
    pub(crate) fn is_due(&self, out_for: Duration, now: Instant) -> bool {
        out_for >= self.turn && self.not_before.is_none_or(|at| now >= at)
    }

    /// A turn's copies took `took` and ended `now`: when the next turn may be, of this model and of every other on the device.
    pub(crate) fn taken(&mut self, took: Duration, now: Instant) -> Option<Instant> {
        self.not_before = now.checked_add(took.saturating_mul(self.share));
        self.not_before
    }
}

/// The tokens that `one` and `other` begin with alike.
pub(crate) fn alike(one: &[u32], other: &[u32]) -> usize {
    one.iter().zip(other).take_while(|(a, b)| a == b).count()
}

#[cfg(test)]
mod tests {
    use super::{Outside, TURN, Turn, TurnWriting, Turns, Writer};
    use std::time::{Duration, Instant};
    use tenta_schedule::pool_turns::TurnCopy;

    const SECOND: Duration = Duration::from_secs(1);
    const MS: Duration = Duration::from_millis(1);

    fn writer(written_for: u32) -> Writer {
        Writer {
            written_for: SECOND * written_for,
            positions: 1_000,
            blocks: 63,
            ends_in: SECOND * 60,
        }
    }

    fn outside(out_for: Duration, lacks: usize) -> Outside {
        Outside {
            out_for,
            positions: 1_000,
            lacks,
        }
    }

    /// **The time outside is no time of writing**, and coming back begins the stretch anew.
    #[test]
    fn an_answer_is_timed_without_the_time_it_stood_outside() {
        let now = Instant::now();
        let mut own = TurnWriting::default();
        own.goes_on(now);
        own.goes_on(now + SECOND);
        own.stops(now + SECOND * 4);
        assert_eq!(own.whole(now + SECOND * 60), SECOND * 4);
        own.goes_on(now + SECOND * 60);
        let then = now + SECOND * 62;
        assert_eq!(
            (own.without_a_stop(then), own.whole(then)),
            (SECOND * 2, SECOND * 6)
        );
    }

    /// **Nobody gives a place before the turn is due**, two seconds out; one that lacks two answers' blocks is priced with two
    /// copies out, and before a copy was timed nobody goes.
    #[test]
    fn a_turn_is_due_after_its_time() {
        let now = Instant::now();
        let writers = [writer(9), writer(20), writer(1)];
        let mut turns = Turns::default();
        assert_eq!(turns.next(&writers, outside(SECOND * 60, 40), now), None);
        turns.copies.note(TurnCopy::Back, 1_000, MS * 14);
        let blind = turns.next(&writers, outside(SECOND * 60, 40), now);
        assert_eq!(blind, None, "nobody knows what the copy out takes");
        turns.copies.note(TurnCopy::Out, 1_000, MS * 4);
        let turn = |going, copies| Some(Turn { going, copies });
        let next = |waiting| turns.next(&writers, waiting, now);
        assert_eq!(next(outside(MS * 1_999, 40)), None);
        assert_eq!(next(outside(TURN, 40)), turn(vec![1], MS * 18));
        assert_eq!(next(outside(TURN, 100)), turn(vec![1, 0], MS * 22));
        assert_eq!(next(outside(TURN, 200)), None);
    }

    /// **The next turn of anybody waits for 25 times what the last one's copies took**: after 18 ms nearly half a second, after
    /// 400 ms ten seconds, however long an answer is out.
    ///
    /// **Mutation caught:** `not_before` never set: with four answers out four turns are taken every two seconds, and where a copy
    /// takes 60 ms a fifteenth of the time is copies.
    #[test]
    fn turns_come_less_often_where_copies_are_dear() {
        let now = Instant::now();
        let mut turns = Turns::default();
        turns.taken(MS * 18, now);
        assert!(!turns.is_due(SECOND * 60, now + MS * 449));
        assert!(turns.is_due(SECOND * 60, now + MS * 450));
        turns.taken(MS * 400, now);
        assert!(!turns.is_due(SECOND * 60, now + SECOND * 9));
        assert!(turns.is_due(SECOND * 60, now + SECOND * 10));
    }

    /// **An answer that asked waits a period before it asks again.**
    #[test]
    fn a_turn_that_found_no_room_is_not_asked_for_every_round() {
        let now = Instant::now();
        let mut own = TurnWriting::default();
        assert!(own.may_turn(now, TURN));
        own.turns(now);
        assert!(!own.may_turn(now + SECOND, TURN));
        assert!(own.may_turn(now + TURN, TURN));
    }

    /// **An answer's end is foretold by its own speed**, and by that of the last ones while it has written little.
    ///
    /// **Mutation caught:** the speed of those that ended beside fewer: the second case reads a second where it takes three.
    #[test]
    fn the_end_is_foretold_by_the_speed_of_the_last_ones() {
        let mut turns = Turns::default();
        assert_eq!(turns.ends_in((100, 300), SECOND * 2), SECOND * 4);
        (0..8).for_each(|_| turns.ended.note(200, SECOND * 2));
        assert_eq!(turns.ends_in((100, 300), SECOND * 3), SECOND * 3);
        assert_eq!(turns.ends_in((31, 300), SECOND * 3), MS * 1_690);
        assert_eq!(turns.ends_in((0, 300), Duration::ZERO), SECOND * 2);
    }
}
