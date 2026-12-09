//! **A lone request's draft judged by time** (2026-12-09): the round gate prices a round of several seats from measured
//! plain and verify rounds at their seat count, and a lone request decided its draft from the card's stated cost model
//! alone, which knows the request's length only through a fixed row. A 112K request on Gemma 4 31B (R9700) drafted at 2.01
//! tokens a round where one verify round cost 2.16 plain steps, and decoded 7 % slower than without its drafter.
//!
//! This gate reads what the request's own rounds measured, at its own length: a verify round's seconds over the tokens
//! it committed, against a plain step's seconds. A request alone drafts as before for [`LONE_FIRST_VERIFY_ROUNDS`] warm
//! verify rounds, then keeps drafting only while a committed token of a verify round costs less than a plain step: one
//! measured at its length (within [`LONE_PLAIN_REACH`]'s eighth), or any measured at a shorter length (a plain step costs
//! no less at a longer one), else [`LONE_PLAIN_ROUNDS`] plain steps taken to measure one. A request judged plain stays plain to its end: its
//! drafter lets its context go once the request has asked nothing for the shared idle passes, so a probe later in the
//! request would find no context. A later request is judged afresh; the drafter's side keeps the length where a lone
//! request stopped drafting (`tenta_pool_runtime::draft_contexts::LongVerdict`) and builds no context for a prompt past
//! it, but one in `tenta_pool_runtime::draft_contexts::LONG_PROBE_REQUESTS`, which is how long content that drafts
//! well wins it back.
//!
//! How the others decide: vLLM's dynamic speculative decoding reads a static table of concurrency ranges to draft
//! lengths; SGLang's `--speculative-adaptive` follows an average of accepted lengths per batch-size range (steps about
//! one past it, in tiers 1, 3 and 7); llama.cpp stops a draft where the drafter's top token falls under `--draft-p-min`.
//! None of them reads time or the request's length: a draft that is accepted as often at 112K as at 2K is kept by all
//! three, though its verify costs more there.

/// **A round a request ran alone, as the executor measured it** (`ModelStepExecutor::last_lone_round`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LoneRoundSample {
    /// The dispatch that opened the round: each is read once.
    pub(crate) dispatch: u64,
    /// Whether it verified a draft.
    pub(crate) verify: bool,
    /// Whether a verify round was warm (its draft made a pass ahead, as drafting rounds after the first are).
    pub(crate) warm: bool,
    /// Tokens its commits kept (a plain step's one).
    pub(crate) committed: u64,
    /// Its seconds, as recorded in the cost fits.
    pub(crate) seconds: f64,
}

/// Warm verify rounds measured before the first plain step is taken to judge them.
pub(crate) const LONE_FIRST_VERIFY_ROUNDS: u32 = 3;
/// Plain steps a measure of the plain price takes.
pub(crate) const LONE_PLAIN_ROUNDS: u32 = 2;
/// **A plain price holds while the request is within an eighth of the length it was measured at** (a plain step's
/// cost grows with the length its attention reads).
pub(crate) const LONE_PLAIN_REACH: u64 = 8;
/// **Warm verify rounds a loss is judged on, unless it is clear** ([`LONE_CLEAR_LOSS`]): a draft's acceptance comes in
/// runs, and a 2K request of Gemma 4 31B whose verify rounds cost 22 ms a token against a plain step of 34 ms read 37 ms
/// over four rounds of a decay of 0.75, and was held plain to its end (31.8 against 43.5 tokens a second).
pub(crate) const LONE_JUDGE_ROUNDS: u32 = 8;
/// **A loss this many times a plain step is judged at once** (from [`LONE_FIRST_VERIFY_ROUNDS`]).
pub(crate) const LONE_CLEAR_LOSS: f64 = 1.25;
/// The weight of the older samples against one new: nearly the mean of the run.
const LONE_DECAY: f64 = 0.98;

/// **The time gate of one request alone** (the module's doc). Reset whenever the live requests change, but for the last
/// sample read and the last plain price measured at its length: a plain step costs no less at a longer length, so a
/// verify that pays against it pays without a plain step taken to measure.
#[derive(Clone, Debug, Default)]
pub(crate) struct LoneGate {
    /// The last sample read (kept by a reset: a new run never reads the old run's last round).
    seen: Option<u64>,
    /// The last plain price measured and the length it was measured at (kept by a reset).
    floor: Option<(u64, f64)>,
    /// A plain step's seconds in the measure under way or last taken (decayed mean, its weight).
    plain: (f64, f64),
    /// The length the measure was asked at.
    plain_at: u64,
    /// A verify round's seconds a committed token (decayed mean, its weight).
    verify: (f64, f64),
    /// Warm verify rounds read in this run.
    verify_rounds: u32,
    /// Plain samples read since the last measure was asked, and those it still waits for.
    plain_fresh: u32,
    measuring: u32,
    /// Plain steps still to take for a measure.
    plain_wanted: u32,
    /// The length the last decision was made at, and what it was (a round is asked of more than once).
    decided: Option<(u64, bool)>,
    /// The request was judged: a committed token of its verify rounds costs more than a plain step.
    held_plain: bool,
}

impl LoneGate {
    /// A new lone run (a request joined or left): nothing of it measured.
    pub(crate) fn reset(&mut self) {
        *self = Self {
            seen: self.seen,
            floor: self.floor,
            ..Self::default()
        };
    }

    /// Whether the run was judged plain.
    #[cfg(test)]
    pub(crate) const fn held_plain(&self) -> bool {
        self.held_plain
    }

    /// What the gate read, for the trace: a verify round's seconds a token, a plain step's, the floor, held.
    pub(crate) fn trace(&self) -> (f64, f64, Option<(u64, f64)>, bool) {
        (self.verify.0, self.plain.0, self.floor, self.held_plain)
    }

    /// **Reads one measured round** (each dispatch once).
    pub(crate) fn note(&mut self, sample: LoneRoundSample) {
        if self.seen.is_some_and(|seen| seen >= sample.dispatch) {
            return;
        }
        self.seen = Some(sample.dispatch);
        if !(sample.seconds.is_finite() && sample.seconds > 0.0) {
            return;
        }
        let fold = |(mean, weight): (f64, f64), value: f64| {
            let weight = weight * LONE_DECAY;
            ((mean * weight + value) / (weight + 1.0), weight + 1.0)
        };
        if sample.verify {
            if sample.warm && sample.committed > 0 {
                self.verify = fold(self.verify, sample.seconds / sample.committed as f64);
                self.verify_rounds = self.verify_rounds.saturating_add(1);
            }
        } else if self.measuring > 0 {
            // (only the plain steps a measure asked for, at the length it was asked at)
            self.measuring -= 1;
            self.plain = fold(self.plain, sample.seconds);
            self.plain_fresh = self.plain_fresh.saturating_add(1);
            self.floor = Some((self.plain_at, self.plain.0));
        }
    }

    /// **Whether the round of a request `length` positions long steps plain** (asked once a round, by the request
    /// alone): a measure of the plain price under way, or a request judged plain.
    pub(crate) fn plain_now(&mut self, length: u64) -> bool {
        if let Some((at, plain)) = self.decided
            && at == length
        {
            return plain;
        }
        let plain = self.decide(length);
        self.decided = Some((length, plain));
        plain
    }

    fn decide(&mut self, length: u64) -> bool {
        if self.held_plain {
            return true;
        }
        if self.plain_wanted > 0 {
            self.plain_wanted -= 1;
            return true;
        }
        if self.verify.1 <= 0.0 || self.verify_rounds < LONE_FIRST_VERIFY_ROUNDS {
            return false;
        }
        let fresh =
            self.plain_fresh > 0 && length < self.plain_at + self.plain_at / LONE_PLAIN_REACH;
        if fresh {
            // **a committed token of a verify round costs more than a plain step**: the request steps plain to its end
            let judged = self.verify_rounds >= LONE_JUDGE_ROUNDS
                || self.verify.0 >= self.plain.0 * LONE_CLEAR_LOSS;
            if self.verify.0 >= self.plain.0 && judged {
                self.held_plain = true;
                return true;
            }
            return false;
        }
        // a verify that pays against a plain step measured at a shorter length pays here
        if let Some((at, seconds)) = self.floor
            && at <= length
            && self.verify.0 < seconds
        {
            return false;
        }
        self.plain_wanted = LONE_PLAIN_ROUNDS - 1;
        self.measuring = LONE_PLAIN_ROUNDS;
        self.plain_fresh = 0;
        self.plain = (0.0, 0.0);
        self.plain_at = length.max(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(dispatch: u64, verify: bool, committed: u64, seconds: f64) -> LoneRoundSample {
        LoneRoundSample {
            dispatch,
            verify,
            warm: true,
            committed,
            seconds,
        }
    }

    /// Runs the gate over `rounds` rounds of a request `start` positions long whose plain step costs `plain` seconds and
    /// whose verify round costs `verify` seconds for `tokens` committed; answers the rounds that stepped plain.
    fn run(
        gate: &mut LoneGate,
        start: u64,
        (plain, verify, tokens): (f64, f64, u64),
        rounds: u64,
    ) -> u64 {
        let mut plain_rounds = 0;
        let mut length = start;
        let mut dispatch = gate.seen.map_or(0, |seen| seen + 1);
        for _ in 0..rounds {
            let stepped_plain = gate.plain_now(length);
            // asked again at the same length: the same answer, nothing spent
            assert_eq!(gate.plain_now(length), stepped_plain);
            if stepped_plain {
                plain_rounds += 1;
                gate.note(sample(dispatch, false, 1, plain));
                length += 1;
            } else {
                gate.note(sample(dispatch, true, tokens, verify));
                length += tokens;
            }
            dispatch += 1;
        }
        plain_rounds
    }

    /// **A long request whose verify round costs more than its committed tokens steps plain to its end; one whose tokens
    /// pay keeps drafting, its plain price measured once and read as a floor by every longer request after it.**
    ///
    /// The figures are the 112K request's on Gemma 4 31B (R9700): a plain step of 40.8 ms, a verify round of 88 ms
    /// committing two tokens (44 ms a token).
    ///
    /// **Mutation caught:** tokens a round read as the judge (two tokens a round drafts), the verify's seconds not
    /// divided by its tokens, a loss judged on a short slump, a plain price never measured, a judged request drafting again, a decision spent twice at
    /// one length, a reset that reads the old run's last round, or a floor read at a shorter length than its own.
    #[test]
    fn a_lone_request_drafts_only_while_its_verify_rounds_pay_by_time() {
        let mut gate = LoneGate::default();
        let plain = run(&mut gate, 112_274, (0.0408, 0.088, 2), 256);
        assert!(gate.held_plain());
        // the verify rounds a loss within a quarter is judged on, then plain to the end
        assert_eq!(plain, 256 - u64::from(LONE_JUDGE_ROUNDS));
        // a clear loss is judged on the first rounds
        let mut clear = LoneGate::default();
        let plain = run(&mut clear, 112_274, (0.0408, 0.120, 2), 256);
        assert!(clear.held_plain());
        assert_eq!(plain, 256 - u64::from(LONE_FIRST_VERIFY_ROUNDS));
        // a short request whose two tokens a round cost 30 ms against a plain step of 22 ms: one measure, then drafts
        gate.reset();
        assert!(!gate.held_plain());
        let plain = run(&mut gate, 2_000, (0.022, 0.030, 2), 256);
        assert!(!gate.held_plain());
        assert_eq!(plain, u64::from(LONE_PLAIN_ROUNDS));
        // the next request at that length or longer drafts without a measure: a plain step costs no less there
        gate.reset();
        assert_eq!(run(&mut gate, 3_000, (0.022, 0.030, 2), 256), 0);
        // a shorter one measures its own
        gate.reset();
        assert_eq!(
            run(&mut gate, 1_000, (0.020, 0.030, 2), 256),
            u64::from(LONE_PLAIN_ROUNDS)
        );
        // a long one whose verify a token costs more than the floor measures, and loses
        gate.reset();
        run(&mut gate, 112_274, (0.0408, 0.088, 2), 16);
        assert!(gate.held_plain());
        // a short slump of a paying request (a quarter over a plain step, under its judged rounds) holds nothing
        let mut slump = LoneGate::default();
        run(&mut slump, 2_000, (0.034, 0.044, 1), 4);
        assert!(!slump.held_plain());
        // a cold verify round (the first after plain steps) is no sample: it never judges
        let mut gate = LoneGate::default();
        for dispatch in 0..10 {
            assert!(!gate.plain_now(dispatch));
            gate.note(LoneRoundSample {
                warm: false,
                ..sample(dispatch, true, 1, 1.0)
            });
        }
    }
}
