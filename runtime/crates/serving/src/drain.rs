//! **How long a request waits for the pool's blocks** (TF-P02-102, ADR-0055 amendment).
//!
//! A request the pool cannot yet promise its blocks waits at the head of its model's queue. This
//! module decides, from what the seated requests have really done, whether that wait goes on or
//! ends in a refusal. A fixed two minutes was shorter than one rotation of a full pool (a 640-token
//! answer at 102 live requests takes about 122 s), so requests merely queued behind progressing
//! work were refused. The rule here is the expected time until the first seated request gives its
//! blocks back:
//!
//! * the **remaining budget** of the seated request closest to its end, in tokens;
//! * the **per-request rate**, from the tokens the model committed since its busy period began,
//!   divided by the requests decoding.
//!
//! A wait is never shorter than [`DRAIN_STALL_LIMIT`] (the old fixed bound; an estimate taken while
//! the first prompts are written is too pessimistic to end one). Past it the wait goes on while
//! `waited + expected release <= DRAIN_HARD_LIMIT`. **While a seated prompt is still being written**
//! (a prompt position written within the last stall limit: [`DrainWatch::prompts_written`], fed by
//! the serve loop every pass a request waits) the wait goes on up to the hard limit whatever the
//! rate says: a long prompt takes longer than the stall limit before its first token (seven prompts
//! of 131K tokens one after another took 540 s on one R9700), and the requests that already decode
//! beside prompts being written commit far slower than they will once the prompts are in, so their
//! rate is no estimate of the drain (one such request made the bound expect 52,783 s). Requests
//! queued behind such prompts were refused as behind a pool with "no progress", or behind one too
//! slow. A pool that writes no prompt position is judged by its rate, and one that commits no token
//! either is not draining: its wait ends at the stall limit, as before. **The hard limit counts only the time the pool
//! has not moved** (a seat taken, a prompt position written, a request ended): a queue that keeps
//! serving keeps its requests waiting however long the queue is (eight requests of 129,812 tokens one after another on
//! one R9700, 2026-12-09: the seventh and eighth were refused at 900 s while the sixth decoded, though no request ever
//! waited on a pool that stood still). Nothing here is an operator
//! setting; a test shortens the two limits by handing [`DrainWatch::verdict_under`] its own
//! [`DrainLimits`].

use crate::concurrent::SeatProgress;
use std::time::{Duration, Instant};

/// How long a request waits where the pool shows no progress at all: no committed token to base a
/// rate on, or no request decoding. The old fixed bound, kept for the case it was written for.
pub const DRAIN_STALL_LIMIT: Duration = Duration::from_secs(120);

/// **The longest a request is held while the pool does not move**, so a connection is never held for ever behind a pool
/// that gives nothing back: measured over the part of the request's wait since the queue last moved (a seat taken, a
/// prompt position written, a request ended).
pub const DRAIN_HARD_LIMIT: Duration = Duration::from_secs(900);

/// **The two limits in force** (ADR-0067, the wait for a seat or a block): [`DRAIN_STALL_LIMIT`] and
/// [`DRAIN_HARD_LIMIT`] in production; a test shortens them, so the path that ends in a `429` (a pool
/// that gives nothing, a zero seat supply) can be exercised in milliseconds and not in two minutes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrainLimits {
    /// A wait is never shorter than this.
    pub stall: Duration,
    /// A wait is never longer than this.
    pub hard: Duration,
}

impl DrainLimits {
    /// The production limits.
    pub const PRODUCTION: Self = Self {
        stall: DRAIN_STALL_LIMIT,
        hard: DRAIN_HARD_LIMIT,
    };
}

/// **The limits this process waits under**: the production limits.
#[must_use]
pub const fn limits() -> DrainLimits {
    DrainLimits::PRODUCTION
}

/// The shortest window a rate is measured over; a shorter one is noise.
const MIN_RATE_WINDOW: Duration = Duration::from_secs(1);

/// What the wait for blocks does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrainVerdict {
    /// Keep the request queued: a block is expected to free within the bound.
    Wait,
    /// End the wait.
    Refuse {
        /// How long the request has waited.
        waited: Duration,
        /// When the first block is expected to free, if a rate could be measured.
        expected: Option<Duration>,
    },
}

/// **One model's measured progress**, kept for the length of its busy period (from the first seat
/// taken to the last given back).
#[derive(Clone, Copy, Debug, Default)]
pub struct DrainWatch {
    started: Option<Instant>,
    finished_tokens: u64,
    /// The most tokens ever counted; a seat that ends without an answer takes its tokens out of
    /// the live sum, and the count must not fall because of it.
    high_water: u64,
    /// `(when, tokens committed then)`: the end of the previous window and the start of this one.
    /// The rate is taken over `previous..now`, so it follows the load of the last minute or two
    /// rather than the whole busy period.
    previous: Option<(Instant, u64)>,
    anchor: Option<(Instant, u64)>,
    /// `(when the seated prompts' written positions last grew, their sum then)`
    /// ([`Self::prompts_written`]).
    prompts: Option<(Instant, u64)>,
    /// Whether a seat was prefilling when the seats were last seen ([`Self::observe`]).
    was_prefilling: bool,
    /// **When the queue last moved** ([`DRAIN_HARD_LIMIT`]'s clock): a seat taken, a prompt position written, a request
    /// ended. A token committed is no move of its own: a decode's rate is judged by its estimate.
    moved: Option<Instant>,
    /// A request ended since the seats were last seen ([`Self::finished`] has no clock: the next sight dates it).
    ended: bool,
    /// `(when the last prefilling seat was seen done, the tokens committed then)`: the decode's own window. The rate
    /// is taken from here once it holds one ([`Self::expected_release`]), so the time the prompts took is no part of
    /// it (one seat past the card at a time, 2026-12-09: a 154 s prompt and one token made the bound expect 39,451 s
    /// and refuse the three requests queued behind a seat about to decode at 11.8 tokens a second).
    decode_from: Option<(Instant, u64)>,
}

/// How often the rate's window moves on.
const WINDOW_STEP: Duration = Duration::from_secs(60);

impl DrainWatch {
    /// A watch that has seen nothing.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            started: None,
            finished_tokens: 0,
            high_water: 0,
            previous: None,
            anchor: None,
            prompts: None,
            was_prefilling: false,
            decode_from: None,
            moved: None,
            ended: false,
        }
    }

    /// The model holds nothing: the busy period is over and the next one measures afresh.
    pub fn idle(&mut self) {
        *self = Self::new();
    }

    /// A request was seated at `now`; the first one starts the busy period. **A seat taken is its prompt's first
    /// progress**, as a position written is ([`Self::prompts_written`]): the requests queued behind it wait while it
    /// starts (one seat past the card at a time, 2026-12-09: the first request's end left its model idle, the next one
    /// was seated, and the two behind it were refused at once as behind a pool with no progress).
    pub fn seated(&mut self, now: Instant) {
        self.started.get_or_insert(now);
        self.anchor.get_or_insert((now, 0));
        self.prompts = Some((now, self.prompts.map_or(0, |(_, written)| written)));
        self.moved = Some(now);
    }

    /// A request ended having committed `tokens`; they stay counted after its seat is gone.
    pub fn finished(&mut self, tokens: u64) {
        self.finished_tokens = self.finished_tokens.saturating_add(tokens);
        self.ended = true;
    }

    /// **Notes the prompt positions the seated requests have written by `now`**, summed
    /// (`ConcurrentServing::prompt_positions_written`): a sum that grew is a prompt being written,
    /// which is the pool's progress while nobody decodes. A sum that fell (a seat left) keeps the
    /// time of the last growth, so the next position written counts again; the first sum seen
    /// starts the clock.
    pub fn prompts_written(&mut self, now: Instant, written: u64) {
        self.prompts = match self.prompts {
            Some((at, then)) if written <= then => Some((at, written)),
            Some(_) => {
                self.moved = Some(now);
                Some((now, written))
            }
            None => Some((now, written)),
        };
    }

    /// **Whether a request that has waited `waited` for blocks keeps waiting**, given the seats
    /// now held.
    #[must_use]
    pub fn verdict(
        &mut self,
        now: Instant,
        waited: Duration,
        seats: &[SeatProgress],
    ) -> DrainVerdict {
        self.verdict_under(limits(), now, waited, seats)
    }

    /// [`Self::verdict`] under explicit limits.
    #[must_use]
    pub fn verdict_under(
        &mut self,
        limits: DrainLimits,
        now: Instant,
        waited: Duration,
        seats: &[SeatProgress],
    ) -> DrainVerdict {
        let (stall, hard) = (limits.stall, limits.hard);
        self.observe(now, seats);
        // **Never shorter than the old fixed bound.** An estimate taken while the first prompts
        // are still being written is far too pessimistic; it may only *extend* a wait past the
        // stall limit, never end one before it.
        if waited < stall {
            return DrainVerdict::Wait;
        }
        let expected = self.expected_release(now, seats);
        // **A prompt being written**: a seat still prefilling, and a prompt position written within
        // the last stall limit. Until the prompts are in, no rate exists or the one that does is
        // of requests decoding beside them, far below the drain's
        let writing = seats.iter().any(|seat| seat.prefilling && !seat.swapped)
            && self
                .prompts
                .is_some_and(|(at, _)| now.saturating_duration_since(at) < stall);
        // **The decode just began**: the last prompt is in, but the decode's own window is shorter than a rate's, so no
        // estimate stands yet; the wait goes on until one does
        let settling = self
            .decode_from
            .is_some_and(|(at, _)| now.saturating_duration_since(at) < MIN_RATE_WINDOW);
        // **The pool's quiet part of this wait**: since it last moved, never more than the wait itself
        let quiet = self
            .moved
            .map_or(waited, |at| now.saturating_duration_since(at))
            .min(waited);
        // (the rule as it was, over the quiet part of the wait: prompts being written, a decode settling, or a release
        // expected within the hard limit of the queue's last move)
        let keep = quiet < hard
            && (writing
                || settling
                || expected.is_some_and(|expected| quiet.saturating_add(expected) <= hard));
        if keep {
            DrainVerdict::Wait
        } else {
            DrainVerdict::Refuse { waited, expected }
        }
    }

    /// When the seated request nearest its end is expected to give its blocks back, if the pool's
    /// rate can be measured. Moves the rate's window on once a minute.
    ///
    /// The estimate assumes the first freed blocks go to the head request; blocks given back first
    /// go to swapped-out seats being restored, so it is optimistic while any are out, and an
    /// open-ended request (its budget the half-window ceiling) makes it pessimistic.
    pub fn expected_release(&mut self, now: Instant, seats: &[SeatProgress]) -> Option<Duration> {
        self.observe(now, seats);
        let decoding = seats
            .iter()
            .filter(|seat| !seat.swapped && !seat.prefilling)
            .count();
        let remaining = seats
            .iter()
            .filter(|seat| !seat.swapped && !seat.prefilling)
            .map(|seat| seat.max_tokens.saturating_sub(seat.generated_tokens))
            .min()?;
        let committed_now = self.committed(seats);
        if let Some((at, _)) = self.anchor
            && now
                .checked_duration_since(at)
                .is_some_and(|age| age >= WINDOW_STEP)
        {
            self.previous = self.anchor;
            self.anchor = Some((now, committed_now));
        }
        // (the decode's own window once it holds a rate: the prompts' time is no part of it)
        let decode = self.decode_from.filter(|&(at, then)| {
            committed_now > then
                && now
                    .checked_duration_since(at)
                    .is_some_and(|window| window >= MIN_RATE_WINDOW)
        });
        let (from, committed_then) = decode.or(self.previous).or(self.anchor)?;
        let window = now.checked_duration_since(from)?;
        let committed = committed_now.saturating_sub(committed_then);
        if window < MIN_RATE_WINDOW || committed == 0 || decoding == 0 {
            return None;
        }
        // Seconds for one request to commit one token: window * decoding / committed.
        let seconds = window.as_secs_f64() * decoding as f64 / committed as f64;
        let expected = seconds * remaining as f64;
        if expected.is_nan() || expected < 0.0 {
            return None;
        }
        Some(Duration::try_from_secs_f64(expected).unwrap_or(Duration::MAX))
    }

    /// The tokens the busy period has committed, the seats' live ones counted, never falling.
    fn committed(&mut self, seats: &[SeatProgress]) -> u64 {
        let live = seats
            .iter()
            .map(|seat| seat.generated_tokens)
            .fold(self.finished_tokens, u64::saturating_add);
        self.high_water = self.high_water.max(live);
        self.high_water
    }

    /// **Notes whether a seat is prefilling**: the first time none is after one was, the decode's own window starts
    /// ([`Self::decode_from`]); a seat prefilling again ends it.
    fn observe(&mut self, now: Instant, seats: &[SeatProgress]) {
        if self.ended {
            self.moved = Some(now);
            self.ended = false;
        }
        let prefilling = seats.iter().any(|seat| seat.prefilling && !seat.swapped);
        if prefilling {
            self.was_prefilling = true;
            self.decode_from = None;
        } else if self.was_prefilling {
            self.was_prefilling = false;
            let committed = self.committed(seats);
            self.decode_from = Some((now, committed));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::RequestId;
    use tenta_executor::slot::RequestSlotId;

    fn seat(n: u64, generated: u64, max: u64, swapped: bool) -> SeatProgress {
        SeatProgress {
            request: RequestId::new(n).expect("a request"),
            slot: RequestSlotId::new(n as u32),
            prompt_tokens: 100,
            generated_tokens: generated,
            max_tokens: max,
            prefilling: false,
            swapped,
        }
    }

    fn secs(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    /// The failing burst: 102 seats, 640-token answers at 191 ms a token. 118 s in, each seat has
    /// committed about 617 tokens; the head request has waited 118 s and is about to cross the old
    /// two-minute line. The pool is draining, so it keeps waiting.
    #[test]
    fn a_request_behind_progressing_work_is_not_refused_at_two_minutes() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let seats: Vec<_> = (1..=102).map(|n| seat(n, 620, 640, false)).collect();
        let now = base + secs(121);
        // 121 s for 620 tokens: 0.195 s a token, 20 left: about 4 s to the first release.
        let expected = watch.expected_release(now, &seats).expect("a rate");
        assert!(expected > secs(3) && expected < secs(5), "{expected:?}");
        assert_eq!(watch.verdict(now, secs(121), &seats), DrainVerdict::Wait);
        // Still waiting long past the old bound while the pool keeps committing and the release
        // is near.
        let later: Vec<_> = (1..=102).map(|n| seat(n, 625, 640, false)).collect();
        assert_eq!(
            watch.verdict(now + secs(30), secs(721), &later),
            DrainVerdict::Wait
        );
    }

    /// The request that later becomes head carries the age of its time behind the others; its own
    /// age alone must not end the wait.
    #[test]
    fn a_long_queued_age_alone_does_not_refuse() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let seats = vec![seat(1, 600, 640, false), seat(2, 10, 640, false)];
        let now = base + secs(300);
        assert_eq!(watch.verdict(now, secs(299), &seats), DrainVerdict::Wait);
    }

    /// A pool that never drains is answered: nothing committed, so no rate, so the stall limit.
    #[test]
    fn a_pool_that_commits_nothing_is_refused_at_the_stall_limit() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let seats = vec![seat(1, 0, 640, false)];
        assert_eq!(
            watch.verdict(base + secs(119), secs(119), &seats),
            DrainVerdict::Wait
        );
        assert_eq!(
            watch.verdict(base + secs(121), secs(121), &seats),
            DrainVerdict::Refuse {
                waited: secs(121),
                expected: None
            }
        );
    }

    /// Only swapped-out requests are held: nobody decodes, nothing frees.
    #[test]
    fn only_swapped_out_seats_do_not_count_as_draining() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let seats = vec![seat(1, 300, 640, true)];
        assert_eq!(
            watch.verdict(base + secs(200), secs(200), &seats),
            DrainVerdict::Refuse {
                waited: secs(200),
                expected: None
            }
        );
    }

    /// Progressing but so slowly that the first release is past the hard limit: refused, and the
    /// verdict carries the estimate for the message.
    #[test]
    fn a_release_expected_past_the_hard_limit_is_refused() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        // 10 tokens in 130 s from one decoding seat with 4,000 left: 52,000 s.
        let seats = vec![seat(1, 10, 4010, false)];
        let verdict = watch.verdict(base + secs(130), secs(130), &seats);
        match verdict {
            DrainVerdict::Refuse {
                waited,
                expected: Some(expected),
            } => {
                assert_eq!(waited, secs(130));
                assert!(expected > DRAIN_HARD_LIMIT);
            }
            other => panic!("expected a refusal with an estimate, got {other:?}"),
        }
    }

    /// A pessimistic estimate (prompts still being written) does not end a wait before the stall
    /// limit.
    #[test]
    fn a_pessimistic_early_estimate_does_not_end_a_wait() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let seats = vec![seat(1, 1, 4000, false)];
        let now = base + secs(2);
        let expected = watch.expected_release(now, &seats).expect("a rate");
        assert!(expected > DRAIN_HARD_LIMIT);
        assert_eq!(watch.verdict(now, secs(2), &seats), DrainVerdict::Wait);
    }

    /// **A queue that keeps serving keeps its requests waiting past the hard limit** (eight requests of 129,812 tokens on
    /// one R9700, 2026-12-09: each prompt took about 154 s and its answer 11 s, one at a time, and the seventh and eighth
    /// were refused at 900 s while the sixth decoded). A request queued behind such a queue waits 1,300 s and is still
    /// waiting; once nothing moves for the hard limit it is refused.
    ///
    /// **Mutation caught:** the hard limit over the request's whole wait (refused at 900 s), or a move that does not
    /// reset its clock (a prompt position written, a seat taken, a request ended).
    #[test]
    fn a_queue_that_keeps_serving_keeps_its_requests_waiting() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        let mut at = base;
        let mut written = 0;
        // seven requests one after another: a seat, its prompt written over 154 s, its answer over 11 s, its end
        for request in 1..=7_u64 {
            watch.seated(at);
            let prompt = |generated| {
                let mut seat = seat(request, generated, 256, false);
                seat.prefilling = generated == 0;
                vec![seat]
            };
            for step in 1..=14 {
                at += secs(11);
                written += 9_272;
                watch.prompts_written(at, written);
                let waited = at.saturating_duration_since(base);
                assert_eq!(
                    watch.verdict(at, waited, &prompt(0)),
                    DrainVerdict::Wait,
                    "request {request}'s prompt, step {step}, the queued request at {waited:?}"
                );
            }
            for generated in [64, 128, 192, 256] {
                at += secs(3);
                let waited = at.saturating_duration_since(base);
                assert_eq!(
                    watch.verdict(at, waited, &prompt(generated)),
                    DrainVerdict::Wait,
                    "request {request}'s answer at {generated}, the queued request at {waited:?}"
                );
            }
            watch.finished(256);
        }
        let waited = at.saturating_duration_since(base);
        assert!(waited > DRAIN_HARD_LIMIT + secs(250), "{waited:?}");
        // the pool stops moving: a seat that never writes or commits
        let stuck = vec![seat(8, 0, 256, false)];
        assert_eq!(
            watch.verdict(at + secs(60), waited + secs(60), &stuck),
            DrainVerdict::Wait
        );
        assert!(matches!(
            watch.verdict(at + DRAIN_HARD_LIMIT, waited + DRAIN_HARD_LIMIT, &stuck),
            DrainVerdict::Refuse { .. }
        ));
    }

    /// The hard limit holds however near the release is, where the pool has not moved for it.
    #[test]
    fn the_hard_limit_bounds_a_draining_pool() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let seats = vec![seat(1, 600, 640, false)];
        let now = base + secs(1000);
        assert!(matches!(
            watch.verdict(now, DRAIN_HARD_LIMIT, &seats),
            DrainVerdict::Refuse { .. }
        ));
    }

    /// Tokens of requests that already ended still count toward the rate.
    #[test]
    fn finished_requests_count_toward_the_rate() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let seats = vec![seat(1, 0, 640, false)];
        assert_eq!(watch.expected_release(base + secs(50), &seats), None);
        watch.finished(500);
        // 500 tokens in 50 s over one decoding seat: 0.1 s a token, 640 left: 64 s.
        let expected = watch
            .expected_release(base + secs(50), &seats)
            .expect("a rate");
        assert!(expected > secs(60) && expected < secs(68), "{expected:?}");
    }

    /// **A pool that gives nothing (a zero seat supply: nobody decoding, nothing committed) keeps a
    /// request waiting under the stall limit and refuses it past it**, and the refusal is a `429`
    /// with `Retry-After` (the Mac's check of the path past 129 holders, in milliseconds).
    #[test]
    fn a_pool_that_gives_nothing_refuses_after_the_limit_with_a_429() {
        use crate::error::ServingRefusal;
        let short = DrainLimits {
            stall: Duration::from_millis(50),
            hard: Duration::from_millis(200),
        };
        let mut watch = DrainWatch::new();
        let now = Instant::now();
        assert_eq!(
            watch.verdict_under(short, now, Duration::from_millis(49), &[]),
            DrainVerdict::Wait
        );
        let verdict = watch.verdict_under(short, now, Duration::from_millis(51), &[]);
        assert_eq!(
            verdict,
            DrainVerdict::Refuse {
                waited: Duration::from_millis(51),
                expected: None
            }
        );
        let seats = ServingRefusal::SeatPoolExhausted {
            pool: crate::ports::ExhaustedSeatPool::SeatIds,
        };
        assert_eq!(seats.http_status(), 429);
        assert_eq!(seats.retry_after_seconds(), Some(1));
    }

    /// A busy period ends when the model is idle; the next measures afresh.
    #[test]
    fn idle_forgets_the_busy_period() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        watch.finished(10_000);
        watch.idle();
        let seats = vec![seat(1, 0, 640, false)];
        assert_eq!(watch.expected_release(base + secs(50), &seats), None);
    }

    /// The refusal that ends the wait is a `429` with a `Retry-After`, and its sentence tells a
    /// slow pool from a stuck one.
    #[test]
    fn the_drain_bound_refusal_is_a_429_that_names_the_cause() {
        use crate::error::ServingRefusal;
        let slow = ServingRefusal::KvPoolDrainBound {
            waited_secs: 100,
            expected_secs: Some(40_000),
        };
        let stuck = ServingRefusal::KvPoolDrainBound {
            waited_secs: 121,
            expected_secs: None,
        };
        for refusal in [&slow, &stuck] {
            assert_eq!(refusal.http_status(), 429);
            assert_eq!(refusal.retry_after_seconds(), Some(1));
            assert!(refusal.pool_message().is_some());
        }
        assert!(slow.to_string().contains("expected in 40000 s"));
        assert!(stuck.to_string().contains("shows no progress"));
    }

    /// A seat that ends without an answer takes its tokens out of the live sum; the count must not
    /// fall (it would read as "no progress").
    #[test]
    fn a_seat_that_leaves_without_an_answer_does_not_lower_the_count() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let both = vec![seat(1, 300, 640, false), seat(2, 300, 640, false)];
        let first = watch
            .expected_release(base + secs(30), &both)
            .expect("a rate");
        let one = vec![seat(2, 300, 640, false)];
        let after = watch.expected_release(base + secs(31), &one);
        assert!(after.is_some(), "the count fell with the departed seat");
        assert!(first > Duration::ZERO);
    }

    /// **A request queued behind prompts still being written keeps waiting past the stall limit**
    /// (AMD, 2026-11-23: two requests answered `429` at 120 s while seven seated requests of 131K
    /// tokens were prefilling, none past its first token): no token is committed and nobody
    /// decodes, so no rate exists, but a prompt position was written within the last stall limit.
    /// The wait ends at the stall limit after the last position written, never while the prompts
    /// advance (the hard limit counts the pool's quiet time alone), at once where the only prefilling seat is swapped out, and as before
    /// where the watch was told of no prompt at all. **A request decoding beside the prompts does
    /// not end it either** (the same night: one request past its first token at two tokens a
    /// minute while eight prompts were written, "expected in 52783 s more"); once the prompts are
    /// in, that rate decides.
    ///
    /// **Mutation.** Leave the prompts out of the verdict, let a slow rate beside prompts being
    /// written end the wait, keep waiting with no prefilling seat, count a sum that fell as
    /// growth, or end a wait at the hard limit while the prompts advance: this fails.
    #[test]
    fn a_request_behind_prompts_being_written_waits_past_the_stall_limit() {
        let base = Instant::now();
        let mut prefilling = seat(1, 0, 640, false);
        prefilling.prefilling = true;
        let seats = vec![prefilling, prefilling];
        let refused = |verdict| matches!(verdict, DrainVerdict::Refuse { expected: None, .. });
        // told of nothing: the old answer at the stall limit
        let mut untold = DrainWatch::new();
        untold.seated(base);
        assert!(refused(untold.verdict(base + secs(121), secs(121), &seats)));
        // a position written every ten seconds: the wait goes on, past the hard limit
        let mut watch = DrainWatch::new();
        watch.seated(base);
        for tick in 0..=89 {
            watch.prompts_written(base + secs(tick * 10), 2048 * (tick + 1));
            if tick * 10 >= 120 {
                assert_eq!(
                    watch.verdict(base + secs(tick * 10), secs(tick * 10), &seats),
                    DrainVerdict::Wait,
                    "{tick}"
                );
            }
        }
        watch.prompts_written(base + secs(900), 2048 * 91);
        assert_eq!(
            watch.verdict(base + secs(900), secs(900), &seats),
            DrainVerdict::Wait
        );
        // the prompts stop: 119 s after the last position the wait holds, at 120 s it ends
        let mut stopped = DrainWatch::new();
        stopped.seated(base);
        stopped.prompts_written(base, 2048);
        stopped.prompts_written(base + secs(100), 4096);
        for at in [150, 219] {
            stopped.prompts_written(base + secs(at), 4096);
            assert_eq!(
                stopped.verdict(base + secs(at), secs(at), &seats),
                DrainVerdict::Wait
            );
        }
        // a seat that left lowers the sum; that is no position written
        stopped.prompts_written(base + secs(219), 2048);
        stopped.prompts_written(base + secs(220), 2048);
        assert!(refused(stopped.verdict(
            base + secs(220),
            secs(220),
            &seats
        )));
        // and the next position written counts again, from the lower sum
        stopped.prompts_written(base + secs(221), 2049);
        assert_eq!(
            stopped.verdict(base + secs(221), secs(221), &seats),
            DrainVerdict::Wait
        );
        // one request decodes beside the prompts at two tokens a minute: its rate ends nothing
        let mut slow = DrainWatch::new();
        slow.seated(base);
        let beside = |generated| vec![seat(9, generated, 400, false), prefilling, prefilling];
        for tick in 0..=13 {
            slow.prompts_written(base + secs(tick * 10), 2048 * (tick + 1));
            let _ = slow.expected_release(base + secs(tick * 10), &beside(tick / 3));
        }
        assert!(
            slow.expected_release(base + secs(131), &beside(4))
                .is_some_and(|expected| expected > secs(900)),
            "the rate alone would end the wait"
        );
        assert_eq!(
            slow.verdict(base + secs(131), secs(131), &beside(4)),
            DrainVerdict::Wait
        );
        // the prompts are in: the decode's own window decides, at the same slow rate
        let decoding = |generated| vec![seat(9, generated, 400, false), seat(1, 0, 640, false)];
        slow.prompts_written(base + secs(260), 2048 * 14);
        let _ = slow.expected_release(base + secs(260), &decoding(8));
        slow.prompts_written(base + secs(320), 2048 * 14);
        assert!(matches!(
            slow.verdict(base + secs(320), secs(320), &decoding(10)),
            DrainVerdict::Refuse {
                expected: Some(_),
                ..
            }
        ));
        // nobody prefilling (the seats decode and commit nothing, or the one prefilling is out)
        let mut out = prefilling;
        out.swapped = true;
        for seats in [vec![seat(1, 0, 640, false)], vec![out]] {
            let mut watch = DrainWatch::new();
            watch.seated(base);
            watch.prompts_written(base + secs(119), 2048);
            assert!(refused(watch.verdict(base + secs(121), secs(121), &seats)));
        }
    }

    /// **The rate is the decode's own once the last prompt is in** (one seat past the card at a time, 2026-12-09): one
    /// seat writes a 154 s prompt and commits its first token; the request queued behind it, past the stall limit,
    /// waits while the decode's window holds no rate yet, and then by that rate (11.8 tokens a second, 255 left: about
    /// 22 s), not by one over the prompt's time (one token in 154 s: about 39,000 s, past the hard limit).
    ///
    /// **Mutation caught:** the rate taken over the prompt's time, or no wait while the decode's window holds no rate.
    #[test]
    fn the_rate_is_the_decodes_own_once_the_prompt_is_in() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let mut writing = seat(1, 0, 256, false);
        writing.prefilling = true;
        for tick in 0..=15 {
            watch.prompts_written(base + secs(tick * 10), 8192 * (tick + 1));
            let _ = watch.expected_release(base + secs(tick * 10), &[writing]);
        }
        watch.prompts_written(base + secs(154), 8192 * 17);
        let _ = watch.expected_release(base + secs(154), &[writing]);
        // the prompt is in and its first token committed: no rate yet, the wait goes on
        let at = base + Duration::from_millis(154_300);
        assert_eq!(
            watch.verdict(at, secs(154), &[seat(1, 1, 256, false)]),
            DrainVerdict::Wait
        );
        // two seconds of decode at 11.8 tokens a second
        let later = at + secs(2);
        let expected = watch
            .expected_release(later, &[seat(1, 25, 256, false)])
            .expect("a rate");
        assert!(expected > secs(15) && expected < secs(30), "{expected:?}");
        assert_eq!(
            watch.verdict(later, secs(156), &[seat(1, 25, 256, false)]),
            DrainVerdict::Wait
        );
    }

    /// **A seat taken is its prompt's first progress** (one seat past the card at a time, 2026-12-09): the model's only
    /// seat ended (its watch idle), the queue's head was seated, and the requests behind it, past the stall limit, wait
    /// while it starts its prompt, and to the stall limit past the seating only.
    ///
    /// **Mutation caught:** a seating that starts no prompt clock (the requests behind it refused at once).
    #[test]
    fn a_seat_taken_is_its_prompts_first_progress() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.idle();
        watch.seated(base);
        let mut starting = seat(2, 0, 256, false);
        starting.prefilling = true;
        assert_eq!(
            watch.verdict(base, secs(182), &[starting]),
            DrainVerdict::Wait
        );
        assert!(matches!(
            watch.verdict(base + secs(120), secs(302), &[starting]),
            DrainVerdict::Refuse { expected: None, .. }
        ));
    }

    /// Prefilling seats have committed nothing and are not decoding.
    #[test]
    fn prefilling_seats_are_not_counted_as_decoding() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let mut prefilling = seat(2, 0, 640, false);
        prefilling.prefilling = true;
        let seats = vec![seat(1, 100, 640, false), prefilling];
        // 100 tokens in 10 s from the one decoding seat: 0.1 s a token, 540 left: 54 s.
        let expected = watch
            .expected_release(base + secs(10), &seats)
            .expect("a rate");
        assert!(expected > secs(52) && expected < secs(56), "{expected:?}");
    }

    /// The rate follows the last minute or two, not the whole busy period: a long quiet start does
    /// not make a later burst look slow.
    #[test]
    fn the_rate_follows_recent_load() {
        let base = Instant::now();
        let mut watch = DrainWatch::new();
        watch.seated(base);
        let quiet = vec![seat(1, 10, 640, false)];
        watch.expected_release(base + secs(600), &quiet);
        // two minutes later 100 seats have committed 100 tokens each since the window began
        let busy: Vec<_> = (1..=100).map(|n| seat(n, 110, 640, false)).collect();
        watch.expected_release(base + secs(660), &busy);
        let expected = watch
            .expected_release(base + secs(710), &busy)
            .expect("a rate");
        // window ~120 s, ~10_900 tokens over 100 seats: ~1.1 s a token, 530 left: ~580 s; the whole
        // busy period's average would give ~6,500 s.
        assert!(expected < secs(900), "{expected:?}");
    }
}
