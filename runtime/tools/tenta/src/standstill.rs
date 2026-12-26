// =============================================================================
// File: standstill.rs
// Description: The watch over a serving loop that holds requests and does not come round: it says which plugin call the loop
//              is inside and since when, and ends the process where one and the same call has not come back for ten minutes.
// Example: let watch = Standstill::watching(models); watch.turn(seated, &[0]); // before each part of the loop's pass
// =============================================================================

//! **A stop without a word in the log is a fault of its own** (Qwen4-35B-A3B on one NVIDIA card, 2026-12-25: a launch waited
//! in the driver for ever, 32 clients waited behind it and the log was silent). The loop cannot say it: it is the one that
//! stopped. So a thread beside it looks once a second at the loop's beat and says a standstill once, and its end once.
//! What a loop that still comes round waits on is said by the driver (`ConcurrentServing::note_standstill`).
//!
//! **A loop inside one and the same call for [`CALL_BOUND`] ends the process** with [`STUCK_CALL_STATUS`]
//! (`decisions/ADR-0034-amendment-2026-12-25-a-stuck-call-ends-the-server.md`): nothing in the process can end the call, and
//! a supervisor can start the server again. [`ends_a_stuck_call`] names the models it holds for. Loading and start-up
//! have no loop yet, so they are outside.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};
use tenta_serving::plugin::in_call::{OpenCall, open_calls};
use tenta_serving::{STANDSTILL, StartPlacement};

/// How often the watcher looks.
const LOOKS_EVERY: Duration = Duration::from_secs(1);

/// The most one look adds to a wait. A machine that slept or a process that was stopped shows as one long pause between
/// two looks, on every system and whatever its clock counts, and that pause is not the call's.
const LOOK_COUNTS_AT_MOST: Duration = Duration::from_secs(2);

/// **How long one call may stay out while requests are seated.** The slowest pass measured whose weights lie in memory took
/// 3.3 s (256 rows of a prompt on Gemma 4 31B), and a call carries 64 of them at most: three and a half minutes.
const CALL_BOUND: Duration = Duration::from_mins(10);

/// **The exit status of a server that a call never came back to** (`EX_TEMPFAIL` of `sysexits.h`: try again), written in
/// the usage. A refusal of the command line or of the start is 1.
const STUCK_CALL_STATUS: i32 = 75;

/// A model of the server, as the watch names it.
pub(crate) struct Watched {
    pub(crate) model: String,
    pub(crate) ends_a_stuck_call: bool,
}

/// **Whether a call of this model that has not come back for [`CALL_BOUND`] is stuck for certain.** Not on the CPU, where a
/// prompt call of a large model can take that long and be right, and not where the weights stream from a disk: one call
/// may read the whole file eight times, 400 GB at 1 GB/s nearly an hour. A start whose ledger says nothing is taken for
/// one that streams.
pub(crate) fn ends_a_stuck_call(
    backend: crate::backend::Backend,
    placement: Option<&StartPlacement>,
) -> bool {
    backend != crate::backend::Backend::Cpu
        && placement.is_some_and(|placement| placement.weights_on_disk == 0)
}

/// The loop's beat: how often it went on, the requests it held then and the models whose turn it runs.
#[derive(Default)]
struct Beat {
    turns: AtomicU64,
    seated: AtomicUsize,
    turning: Mutex<Vec<usize>>,
}

/// **The loop's side of the watch**; the watcher ends with it.
pub(crate) struct Standstill(Arc<Beat>);

impl Standstill {
    /// Starts the watcher. A thread that cannot be started leaves the server without a watch, which it says.
    pub(crate) fn watching(models: Vec<Watched>) -> Self {
        let beat = Arc::new(Beat::default());
        let watched = Arc::downgrade(&beat);
        let started = std::thread::Builder::new()
            .name("standstill".to_owned())
            .spawn(move || {
                let mut look = Look::new(Instant::now());
                loop {
                    std::thread::sleep(LOOKS_EVERY);
                    let Some(beat) = watched.upgrade() else {
                        return;
                    };
                    let turning = beat
                        .turning
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .clone();
                    let (names, ends) = in_turn(&models, &turning);
                    let calls = open_calls();
                    let seen = look.at(
                        beat.turns.load(Ordering::Relaxed),
                        beat.seated.load(Ordering::Relaxed),
                        calls.first().map(|call| call.number),
                        ends,
                        Instant::now(),
                    );
                    if let Some(line) = seen.line(&names, &calls) {
                        eprintln!("{line}");
                    }
                    if let Seen::Ends { .. } = seen {
                        tenta_serving::server_log::flush();
                        tenta_serving::plugin::end_process_at_once(STUCK_CALL_STATUS);
                    }
                }
            });
        if let Err(error) = started {
            eprintln!("tenta serve standstill watch not started: {error}");
        }
        Self(beat)
    }

    /// The loop goes on, holding `seated` requests, with the turn of the models `turning` (none: a part of its pass that
    /// is no model's turn).
    pub(crate) fn turn(&self, seated: usize, turning: &[usize]) {
        let mut models = self
            .0
            .turning
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        models.clear();
        models.extend_from_slice(turning);
        drop(models);
        self.0.seated.store(seated, Ordering::Relaxed);
        self.0.turns.fetch_add(1, Ordering::Relaxed);
    }
}

/// The models a call may belong to, by name, and whether a call of every one of them may end the process: those whose turn
/// runs, and outside a turn all the server holds.
fn in_turn(models: &[Watched], turning: &[usize]) -> (String, bool) {
    let these: Vec<&Watched> = if turning.is_empty() {
        models.iter().collect()
    } else {
        turning.iter().filter_map(|at| models.get(*at)).collect()
    };
    let names: Vec<&str> = these.iter().map(|model| model.model.as_str()).collect();
    (
        names.join(","),
        !these.is_empty() && these.iter().all(|model| model.ends_a_stuck_call),
    )
}

/// The calls the process is inside, the longest first, or that it is inside none.
fn inside(calls: &[OpenCall]) -> String {
    if calls.is_empty() {
        return "inside=no-plugin-call".to_owned();
    }
    let calls: Vec<String> = calls
        .iter()
        .map(|call| {
            format!(
                "{}:{}ms@{}",
                call.function.name(),
                call.for_so_long.as_millis(),
                call.thread
            )
        })
        .collect();
    format!("inside={}", calls.join(","))
}

/// What one look saw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Nothing,
    /// The loop holds requests and has not gone on for this long: said once.
    Stands {
        waited: Duration,
        seated: usize,
    },
    /// The loop has been inside one and the same call for this long: the process ends.
    Ends {
        in_call: Duration,
        seated: usize,
    },
    /// A loop that was said to stand went on again, after this long.
    Over {
        waited: Duration,
    },
}

impl Seen {
    fn line(self, models: &str, calls: &[OpenCall]) -> Option<String> {
        match self {
            Self::Nothing => None,
            Self::Stands { waited, seated } => Some(format!(
                "tenta serve standstill waited_ms={} seated={seated} model={models} {}",
                waited.as_millis(),
                inside(calls)
            )),
            Self::Ends { in_call, seated } => Some(format!(
                "tenta serve standstill=ends in_call_ms={} seated={seated} model={models} {} exit_status={STUCK_CALL_STATUS} \
                 reason=\"one and the same call has not come back for {} s and nothing in this process can end it, so the \
                 process ends\"",
                in_call.as_millis(),
                inside(calls),
                CALL_BOUND.as_secs()
            )),
            Self::Over { waited } => Some(format!(
                "tenta serve standstill=over waited_ms={}",
                waited.as_millis()
            )),
        }
    }
}

/// The watcher's memory between two looks.
struct Look {
    last: Instant,
    turns: u64,
    /// How long the loop has not gone on.
    waited: Duration,
    /// The longest call at the last look, and how long it has been that one.
    call: Option<u64>,
    in_call: Duration,
    said: bool,
}

impl Look {
    fn new(now: Instant) -> Self {
        Self {
            last: now,
            turns: 0,
            waited: Duration::ZERO,
            call: None,
            in_call: Duration::ZERO,
            said: false,
        }
    }

    /// One look: the loop's beat, the number of the longest call the process is inside, and whether a stuck call `ends` it.
    fn at(
        &mut self,
        turns: u64,
        seated: usize,
        call: Option<u64>,
        ends: bool,
        now: Instant,
    ) -> Seen {
        let passed = now
            .saturating_duration_since(self.last)
            .min(LOOK_COUNTS_AT_MOST);
        self.last = now;
        self.waited += passed;
        self.in_call += passed;
        let went_on = turns != self.turns;
        if went_on || call.is_none() || call != self.call {
            (self.call, self.in_call) = (call, Duration::ZERO);
        }
        if went_on {
            self.turns = turns;
            let waited = std::mem::take(&mut self.waited);
            return if std::mem::take(&mut self.said) {
                Seen::Over { waited }
            } else {
                Seen::Nothing
            };
        }
        if seated == 0 {
            return Seen::Nothing;
        }
        if ends && self.in_call >= CALL_BOUND {
            return Seen::Ends {
                in_call: self.in_call,
                seated,
            };
        }
        if self.said || self.waited < STANDSTILL {
            return Seen::Nothing;
        }
        self.said = true;
        Seen::Stands {
            waited: self.waited,
            seated,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CALL_BOUND, Look, STANDSTILL, Seen, Watched, ends_a_stuck_call, in_turn};
    use crate::backend::Backend;
    use std::time::{Duration, Instant};
    use tenta_serving::StartPlacement;
    use tenta_serving::plugin::GroupFunction;
    use tenta_serving::plugin::in_call::OpenCall;

    /// A watch under an injected clock: a look a second, each answer that is not [`Seen::Nothing`] kept with its second.
    struct Clock {
        look: Look,
        now: Instant,
        second: u64,
        seen: Vec<(u64, Seen)>,
    }

    impl Clock {
        fn new() -> Self {
            let now = Instant::now();
            Self {
                look: Look::new(now),
                now,
                second: 0,
                seen: Vec::new(),
            }
        }

        fn look(&mut self, after: Duration, turns: u64, seated: usize, call: u64, ends: bool) {
            self.now += after;
            match self.look.at(turns, seated, Some(call), ends, self.now) {
                Seen::Nothing => {}
                seen => self.seen.push((self.second, seen)),
            }
        }

        /// `seconds` looks, a second apart, at a loop that stands in turn `turns` inside call `call`.
        fn stands(&mut self, seconds: u64, turns: u64, seated: usize, call: u64, ends: bool) {
            for _ in 0..seconds {
                self.second += 1;
                self.look(Duration::from_secs(1), turns, seated, call, ends);
            }
        }
    }

    fn stands(waited: Duration) -> Seen {
        Seen::Stands { waited, seated: 32 }
    }

    /// A loop that stands with requests seated is said once and its end once; one that waits for a client, or goes on, is
    /// never said.
    #[test]
    fn a_standstill_is_said_once_and_its_end_once() {
        let bound = STANDSTILL.as_secs();
        let mut clock = Clock::new();
        clock.stands(1, 1, 32, 7, true);
        clock.stands(bound - 1, 1, 32, 7, true);
        assert_eq!(clock.seen, [], "a second short");
        clock.stands(50, 1, 32, 7, true);
        assert_eq!(clock.seen, [(1 + bound, stands(STANDSTILL))], "said once");
        clock.stands(1, 2, 32, 8, true);
        let over = Seen::Over {
            waited: Duration::from_secs(bound + 50),
        };
        assert_eq!(clock.seen[1..], [(bound + 51, over)], "it went on");
        clock.stands(1, 3, 0, 8, true);
        clock.stands(5_000, 3, 0, 8, true);
        assert_eq!(clock.seen.len(), 2, "it waits for a client");
    }

    /// One and the same call out for the bound ends the process, and not a second before.
    #[test]
    fn one_call_that_stays_out_for_the_bound_ends_the_process() {
        let mut clock = Clock::new();
        clock.stands(1, 1, 32, 7, true);
        clock.stands(CALL_BOUND.as_secs() - 1, 1, 32, 7, true);
        assert_eq!(clock.seen.len(), 1, "reported and not ended");
        clock.stands(1, 1, 32, 7, true);
        let ends = Seen::Ends {
            in_call: CALL_BOUND,
            seated: 32,
        };
        assert_eq!(clock.seen[1..], [(1 + CALL_BOUND.as_secs(), ends)]);
    }

    /// A call that came back in between is another call, whether the loop went on or made the next one in the same turn; a
    /// model that is not held to the bound is reported and never ended, and so is a loop that is inside no call.
    #[test]
    fn a_call_that_came_back_or_may_be_that_long_ends_nothing() {
        let most = CALL_BOUND.as_secs() - 1;
        let mut same_turn = Clock::new();
        for call in 0..5 {
            same_turn.stands(most, 1, 32, call, true);
        }
        assert_eq!(same_turn.seen.len(), 1, "{:?}", same_turn.seen);
        let mut went_on = Clock::new();
        for turn in 1..5 {
            went_on.stands(most, turn, 32, turn, true);
        }
        assert!(
            went_on
                .seen
                .iter()
                .all(|(_, seen)| !matches!(seen, Seen::Ends { .. }))
        );
        let mut streams = Clock::new();
        streams.stands(20 * CALL_BOUND.as_secs(), 1, 32, 7, false);
        assert_eq!(streams.seen.len(), 1, "reported once");
        let mut look = Look::new(Instant::now());
        for second in 1..=2 * CALL_BOUND.as_secs() {
            let now = look.last + Duration::from_secs(1);
            let seen = look.at(1, 32, None, true, now);
            assert!(!matches!(seen, Seen::Ends { .. }), "second {second}");
        }
    }

    /// A machine that slept for a night, or a process that was stopped, adds no more than one late look.
    #[test]
    fn a_sleep_of_the_machine_is_not_counted() {
        let mut clock = Clock::new();
        clock.stands(5, 1, 32, 7, true);
        clock.look(Duration::from_hours(9), 1, 32, 7, true);
        assert_eq!(clock.seen, [], "four seconds and one late look");
        clock.stands(4, 1, 32, 7, true);
        assert_eq!(clock.seen, [(9, stands(STANDSTILL))]);
    }

    /// The CPU, a model whose weights stream from a disk and one whose ledger says nothing are never ended; a server that
    /// holds one of them is ended only in the turn of another.
    #[test]
    fn only_a_model_whose_weights_lie_in_a_cards_reach_is_held_to_the_bound() {
        let resident = StartPlacement::default();
        let streams = StartPlacement {
            weights_on_disk: 1,
            ..resident
        };
        assert!(ends_a_stuck_call(Backend::Amd, Some(&resident)));
        assert!(!ends_a_stuck_call(Backend::Amd, Some(&streams)));
        assert!(!ends_a_stuck_call(Backend::Amd, None));
        assert!(!ends_a_stuck_call(Backend::Cpu, Some(&resident)));
        let watched = |model: &str, ends_a_stuck_call| Watched {
            model: model.to_owned(),
            ends_a_stuck_call,
        };
        let models = [
            watched("a#0", true),
            watched("a#1", true),
            watched("b", false),
        ];
        assert_eq!(in_turn(&models, &[0, 1]), ("a#0,a#1".to_owned(), true));
        assert_eq!(in_turn(&models, &[2]), ("b".to_owned(), false));
        assert_eq!(in_turn(&models, &[]), ("a#0,a#1,b".to_owned(), false));
        assert!(!in_turn(&[], &[]).1);
    }

    #[test]
    fn the_lines_name_the_call_the_model_and_the_time() {
        let call = |function, ms, thread: &str| OpenCall {
            number: 0,
            thread: thread.to_owned(),
            function,
            for_so_long: Duration::from_millis(ms),
        };
        let calls = [
            call(GroupFunction::OpenDevice, 600_034, "main"),
            call(GroupFunction::Alloc, 3, "replica"),
        ];
        assert_eq!(Seen::Nothing.line("m", &calls), None);
        assert_eq!(
            stands(STANDSTILL).line("m", &[]).as_deref(),
            Some("tenta serve standstill waited_ms=10000 seated=32 model=m inside=no-plugin-call")
        );
        let ends = Seen::Ends {
            in_call: CALL_BOUND,
            seated: 9,
        };
        assert_eq!(
            ends.line("m", &calls).as_deref(),
            Some(
                "tenta serve standstill=ends in_call_ms=600000 seated=9 model=m \
                 inside=open_device:600034ms@main,alloc:3ms@replica exit_status=75 reason=\"one and the same call has not \
                 come back for 600 s and nothing in this process can end it, so the process ends\""
            )
        );
    }
}
