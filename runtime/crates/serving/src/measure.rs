// =============================================================================
// File: measure.rs
// Description: The measurement point ADR-0004 fixes: TTFT and ITL against the emission the commit
//              released, indexed by OutputSequence, plus the host overhead, which is ITL minus
//              device occupancy only where the two indices coincide and a refusal everywhere else.
// Example: let timeline = EmissionTimeline::opened(Instant::now());
// =============================================================================

//! `ADR-0004` point 3 does not choose the measurement point; it derives it. `ARCH-STEP-COMMIT` says
//! emission to the client happens only after the commit of the step that produced the fragment, so
//! the instant a number can be taken against is the instant the core hands the transport a
//! fragment, and nothing earlier.
//!
//! Three consequences are written into the types here rather than into a report someone has to
//! remember to read.
//!
//! **ITL is indexed by `OutputSequence`, not by `StepId`.** [`EmissionTimeline::emitted`] takes the
//! sequence, and there is no method that takes a step. A committed step after which the streaming
//! detokenizer released nothing — an incomplete UTF-8 sequence, a byte-fallback pair, a suffix
//! being held because it might begin a stop string — therefore produces **no sample at all**,
//! because nothing calls `emitted` for it. Counting by step would give a byte-level tokenizer runs
//! of near-zero intervals and a median that describes the encoding rather than the engine.
//!
//! **A commit that emitted several fragments is several samples and one commit.** Speculation
//! commits more than one accepted token at a time, so the count of accepted tokens per commit is
//! carried beside the intervals: without it, `p95` and `p99` mix two distributions.
//!
//! **The clock is the host's wall clock at the serving entry.** Not device occupancy. The
//! difference between the two is exactly the host overhead `ARCH-BENCHMARKING` makes a budgeted,
//! benchmarked quantity, and [`HostOverheadLedger`] is where it is accumulated part by part.

use crate::entry::ServingAnswer;
use crate::error::{ServingRefusal, ServingResult};
use std::time::{Duration, Instant};
use tenta_core_types::{ContentHash, PhysicalDeviceId, SchemaId};
use tenta_request_runtime::OutputSequence;
use tenta_security::CanonicalWriter;
use tenta_telemetry::{
    DeclaredWarmup, DurationNanos, EnvironmentRecord, GateResult, HostOverheadPart,
    HostStepOverhead, MeanStatistics, MeasuredPathToken, Measurement, MeasurementConditions,
    MeasurementProtocol, MetricKind, MetricUnit, Recorded, Reduction, TrialSet,
};

/// The identifier of the point TTFT and ITL are measured against from `TF-P02-024` onward.
///
/// `ADR-0004` point 3 fixes both the name and the meaning. A report that carries a number without
/// this identifier beside it is a report whose numbers cannot be compared with anything.
pub const SERVING_EMISSION_POINT: &str = "serving-emission-after-commit-v1";

/// The identifier of the point the P01 gate matrix was taken against.
///
/// Named here, in code, because the two are compared in one subtraction — the host overhead — and
/// a subtraction whose two sides came from different instruments has to say so. It is *not* a
/// second measurement point this crate takes numbers at: nothing in this crate measures device
/// occupancy, and [`DecodeStepMeasurement::device_occupancy`] is a value a backend reports.
pub const DEVICE_OCCUPANCY_POINT: &str = "device-occupancy-submit-to-completion-v1";

/// One fragment handed to the transport, at the instant it was handed over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Emission {
    sequence: OutputSequence,
    /// Since the entry was called. Wall clock of the host, as `ADR-0004` point 3 requires.
    since_entry: Duration,
}

impl Emission {
    #[must_use]
    pub const fn sequence(self) -> OutputSequence {
        self.sequence
    }

    #[must_use]
    pub const fn since_entry(self) -> Duration {
        self.since_entry
    }
}

/// Every emission of one request, in the order the transport received them.
///
/// Opened when the transport hands the request to the entry — **before** step 1, so authentication,
/// validation, the template and the tokenizer are all inside TTFT, which is where a client
/// experiences them.
///
/// **What these stamps mean depends on when the fragments actually leave, and until 2026-08-25 they
/// did not leave when they were produced.** The stamps themselves were never wrong: the wrapper
/// takes the instant the dispatcher offers a fragment, and it always did. But the serving entry ran
/// the whole decode loop and dispatched the outbox once afterwards, so all of a request's fragments
/// were offered inside one call, microseconds apart, after the last token had been committed. Every
/// interval this type could report was therefore an interval inside that flush. The repair was to
/// move the emission to where chapter 38.1 puts it — step 21, inside the loop — and not to change
/// anything here about how an instant is taken.
#[derive(Clone, Debug)]
pub struct EmissionTimeline {
    opened_at: Instant,
    emissions: Vec<Emission>,
    /// How many accepted tokens each commit produced, in commit order. Speculation makes this
    /// larger than one, and `ADR-0004` point 3 requires it beside any percentile of ITL.
    accepted_per_commit: Vec<usize>,
}

impl EmissionTimeline {
    /// Opens the timeline at the instant the transport handed the request over.
    #[must_use]
    pub fn opened(at: Instant) -> Self {
        Self {
            opened_at: at,
            emissions: Vec::new(),
            accepted_per_commit: Vec::new(),
        }
    }

    /// Records that the core handed the transport the fragment carrying `sequence`.
    ///
    /// Called from the transport wrapper, at the instant the dispatcher offers the fragment —
    /// which is after the commit that produced it, because the dispatcher's only source is the
    /// committed outbox.
    ///
    /// **The first handover of a sequence is the one that counts, and a repeat is ignored.** Output
    /// is at-least-once: one logical content per `OutputSequence`, deduplicated by the receiver on
    /// `(RequestId, OutputSequence)`. A transport that could not account for a delivery is offered
    /// it again, and a retry attempt re-offers everything the client has not acknowledged — so
    /// without this a single request could carry two stamps for one token, and the interval between
    /// them would be an interval between two attempts at the same fragment rather than between two
    /// tokens. `ADR-0005` point 2 indexes the interval by `OutputSequence`, and a sequence has one
    /// release.
    pub fn emitted(&mut self, sequence: OutputSequence, at: Instant) {
        if self
            .emissions
            .iter()
            .any(|emission| emission.sequence() == sequence)
        {
            return;
        }
        self.emissions.push(Emission {
            sequence,
            since_entry: at.saturating_duration_since(self.opened_at),
        });
    }

    /// Records that one commit accepted `tokens` tokens. Zero is legal and is recorded: a commit
    /// that accepted nothing is part of the distribution.
    pub fn committed(&mut self, tokens: usize) {
        self.accepted_per_commit.push(tokens);
    }

    /// **When this request last emitted**: its opening plus its last fragment's time, its opening before any.
    #[must_use]
    pub fn last_emitted_at(&self) -> Instant {
        self.opened_at
            + self
                .emissions
                .last()
                .map_or(Duration::ZERO, |emission| emission.since_entry)
    }

    #[must_use]
    pub fn emissions(&self) -> &[Emission] {
        &self.emissions
    }

    #[must_use]
    pub fn accepted_per_commit(&self) -> &[usize] {
        &self.accepted_per_commit
    }

    /// Time to first token: entry to the first fragment the transport received.
    ///
    /// A request that emitted nothing has no TTFT, and the refusal says so rather than answering
    /// with the request's total duration — which is a different quantity that happens to have the
    /// same units.
    pub fn time_to_first_token(&self) -> ServingResult<Duration> {
        self.emissions
            .first()
            .map(|emission| emission.since_entry())
            .ok_or(ServingRefusal::NoEmissionRecorded {
                subject: "time to first token",
            })
    }

    /// Every inter-token interval, between consecutive emissions, in order.
    ///
    /// One emission gives no interval and that is not an error: a request that produced a single
    /// fragment has a TTFT and no ITL, and answering with an empty list says exactly that.
    #[must_use]
    pub fn inter_token_intervals(&self) -> Vec<Duration> {
        self.emissions
            .windows(2)
            .filter_map(|pair| match (pair.first(), pair.get(1)) {
                (Some(earlier), Some(later)) => {
                    Some(later.since_entry().saturating_sub(earlier.since_entry()))
                }
                _ => None,
            })
            .collect()
    }

    /// The sequences the intervals are indexed by: each interval ends at this sequence.
    ///
    /// Returned beside the intervals rather than derived from a step counter, so a reader can see
    /// that a committed step which released nothing contributed no sample.
    #[must_use]
    pub fn interval_sequences(&self) -> Vec<OutputSequence> {
        self.emissions
            .iter()
            .skip(1)
            .map(|emission| emission.sequence())
            .collect()
    }
}

/// The host path of one decode step, timed part by part as it runs.
///
/// The five parts are `tenta-telemetry`'s [`HostOverheadPart`], not a second list: chapter 37 names
/// scheduler tick, sampling, constraints, detokenization and emission, and `TF-P02-005` already put
/// that list in one place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostOverheadLedger {
    scheduler_tick: Option<Duration>,
    sampling: Option<Duration>,
    constraints: Option<Duration>,
    detokenization: Option<Duration>,
    emission: Option<Duration>,
}

impl HostOverheadLedger {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            scheduler_tick: None,
            sampling: None,
            constraints: None,
            detokenization: None,
            emission: None,
        }
    }

    /// Adds to one part. Adds rather than sets: a part measured twice in one step — two dispatch
    /// attempts, two constraint applications — costs the sum of both, not the later one.
    pub fn add(&mut self, part: HostOverheadPart, spent: Duration) {
        // `HostOverheadPart` is `#[non_exhaustive]` in `tenta-telemetry`, so the compiler demands a
        // catch-all here. It is not a wildcard over a closed enum: a part this build does not know
        // is a part this crate cannot time, and dropping it is the only honest answer — recording it
        // against one of the five would attribute time to the wrong place.
        let slot = match part {
            HostOverheadPart::SchedulerTick => &mut self.scheduler_tick,
            HostOverheadPart::Sampling => &mut self.sampling,
            HostOverheadPart::Constraints => &mut self.constraints,
            HostOverheadPart::Detokenization => &mut self.detokenization,
            HostOverheadPart::Emission => &mut self.emission,
            _ => return,
        };
        *slot = Some(slot.unwrap_or_default().saturating_add(spent));
    }

    /// The telemetry record of this step's host path.
    ///
    /// A part nobody timed is `Unavailable(NotCollected)` rather than zero. Zero nanoseconds is a
    /// measurement; "we did not time it" is not, and `HostStepOverhead::total` refuses to add them
    /// together — which is the behaviour this crate wants when a part is missing.
    #[must_use]
    pub fn recorded(&self) -> HostStepOverhead {
        HostStepOverhead::new(
            Self::record(self.scheduler_tick),
            Self::record(self.sampling),
            Self::record(self.constraints),
            Self::record(self.detokenization),
            Self::record(self.emission),
        )
    }

    fn record(part: Option<Duration>) -> Recorded<DurationNanos> {
        match part {
            Some(spent) => Recorded::Measured(DurationNanos::new(
                u64::try_from(spent.as_nanos()).unwrap_or(u64::MAX),
            )),
            None => Recorded::Unavailable(tenta_telemetry::UnavailableReason::NotCollected),
        }
    }

    /// Every part that was timed, as a pair, for a report that lists them separately.
    #[must_use]
    pub fn parts(&self) -> Vec<(HostOverheadPart, Duration)> {
        HostOverheadPart::ALL
            .iter()
            .filter_map(|part| {
                // Same reason as in `add`: the enum is `#[non_exhaustive]`, and a part this build
                // does not know has no timing here to report.
                let spent = match part {
                    HostOverheadPart::SchedulerTick => self.scheduler_tick,
                    HostOverheadPart::Sampling => self.sampling,
                    HostOverheadPart::Constraints => self.constraints,
                    HostOverheadPart::Detokenization => self.detokenization,
                    HostOverheadPart::Emission => self.emission,
                    _ => None,
                };
                spent.map(|spent| (*part, spent))
            })
            .collect()
    }

    /// The sum of the parts that were timed.
    #[must_use]
    pub fn measured_total(&self) -> Duration {
        self.parts()
            .into_iter()
            .fold(Duration::ZERO, |total, (_, spent)| {
                total.saturating_add(spent)
            })
    }
}

/// One decode step, seen from both instruments.
///
/// `ADR-0004` point 9 defines host overhead as `ITL − device occupancy in that step`, where the
/// occupancy is the same doorbell-to-completion sum the P01 instrument reported. Both sides are
/// carried, and the subtraction is a method rather than something a report does by hand, so the
/// two can never be taken from different steps.
///
/// **The two sides are not indexed the same way, and since 2026-08-25 this type says so.** The
/// interval is indexed by `OutputSequence` — [`EmissionTimeline`] has no method that takes a step —
/// and the occupancy is indexed by `StepId`. One commit that accepted several speculative tokens
/// releases several fragments, so it contributes several intervals and exactly one occupancy: all
/// but one of those intervals measure the detokenizer and the emission, and are microseconds
/// against a step of milliseconds. The subtraction is therefore between two different series, and
/// it used to saturate — a four-token commit fabricated three measured zeroes, each of which reads
/// in a report as "the host cost nothing measurable here". That is why [`Self::of`] takes how many
/// tokens the commit behind this fragment accepted: it is the fact that decides whether the
/// quantity exists at all.
///
/// **Refusal, and deliberately not a new definition.** Redefining host overhead — per commit rather
/// than per emission, or as the ledger's measured total, which this type already carries under
/// [`Self::parts`] — is a decision about what the gate reports and is not made here. What is made
/// here is that the number is refused wherever the inherited definition is undefined, so no report
/// can carry a zero nobody measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeStepMeasurement {
    sequence: OutputSequence,
    inter_token_latency: Duration,
    device_occupancy: Option<Duration>,
    /// How many tokens the commit that released this fragment accepted. One on an ordinary decode
    /// step; more under speculation; it is the count [`EmissionTimeline::committed`] records.
    accepted_by_the_commit: usize,
    overhead: HostOverheadLedger,
}

impl DecodeStepMeasurement {
    #[must_use]
    pub const fn of(
        sequence: OutputSequence,
        inter_token_latency: Duration,
        device_occupancy: Option<Duration>,
        accepted_by_the_commit: usize,
        overhead: HostOverheadLedger,
    ) -> Self {
        Self {
            sequence,
            inter_token_latency,
            device_occupancy,
            accepted_by_the_commit,
            overhead,
        }
    }

    #[must_use]
    pub const fn sequence(&self) -> OutputSequence {
        self.sequence
    }

    /// How many tokens the commit behind this fragment accepted.
    #[must_use]
    pub const fn accepted_by_the_commit(&self) -> usize {
        self.accepted_by_the_commit
    }

    #[must_use]
    pub const fn inter_token_latency(&self) -> Duration {
        self.inter_token_latency
    }

    /// What the backend reported for its own doorbell-to-completion interval, if it reports one.
    ///
    /// `None` is the honest answer for a backend with no such instrument, and it makes
    /// [`Self::host_overhead`] refuse rather than report the whole interval as overhead.
    #[must_use]
    pub const fn device_occupancy(&self) -> Option<Duration> {
        self.device_occupancy
    }

    #[must_use]
    pub const fn parts(&self) -> &HostOverheadLedger {
        &self.overhead
    }

    /// `ITL − device occupancy`, on the one shape where both sides are indexed alike, and a
    /// refusal on all three shapes where they are not.
    ///
    /// The three refusals, each naming a different absent thing:
    ///
    /// 1. **The backend reported no occupancy.** There is no subtrahend, and reporting the whole
    ///    interval as overhead would attribute the device's time to the host.
    /// 2. **The commit accepted other than one token.** Then this interval and one step's
    ///    occupancy are indexed differently and their difference is not this quantity — see the
    ///    type's own documentation for why this is not an arithmetic detail.
    /// 3. **The occupancy exceeds the interval.** The two instruments disagree about what one step
    ///    is; the raw pair stays available through [`Self::inter_token_latency`] and
    ///    [`Self::device_occupancy`] for whoever wants to see the disagreement, and it is not
    ///    flattened into a zero on the way out.
    ///
    /// The subtraction is `checked_sub` and not `saturating_sub`, which is the whole of the third
    /// case: `Duration` cannot be negative, so saturating turns every negative sample into a
    /// measured zero, and a measured zero is a claim.
    pub fn host_overhead(&self) -> ServingResult<Duration> {
        let occupancy = self
            .device_occupancy
            .ok_or(ServingRefusal::NoEmissionRecorded {
                subject: "device occupancy for this step",
            })?;
        if self.accepted_by_the_commit != 1 {
            return Err(ServingRefusal::HostOverheadIndexIsNotBijective {
                sequence: self.sequence.get(),
                accepted: self.accepted_by_the_commit,
            });
        }
        self.inter_token_latency.checked_sub(occupancy).ok_or(
            ServingRefusal::InstrumentsDisagreeAboutTheStep {
                sequence: self.sequence.get(),
                interval_nanos: self.inter_token_latency.as_nanos(),
                occupancy_nanos: occupancy.as_nanos(),
            },
        )
    }
}

// ---- the production-path cell ------------------------------------------------------------------

/// The identifier of the point the two phase throughputs are measured against.
///
/// A second identifier and not a second clock: it is the same host wall clock at the same entry,
/// read around two spans instead of at an emission. `ADR-0003` defines a trial as one full pass —
/// the prompt's prefill at the context length, then the continuation of 256 tokens — and requires
/// both phases to be measured and reported separately, so each phase has a span and a token count
/// and the rate is the one divided by the other.
///
/// It is **not** [`SERVING_EMISSION_POINT`], and saying so is the point of having the name. A rate
/// built from the emission timeline would today be a rate of the outbox dispatcher: this entry runs
/// the whole decode loop in one `run_to_stop` call and dispatches afterwards, which is recorded in
/// this card's evidence and routed to `TF-P02-019`. `ADR-0005` §2 fixes the point of TTFT and ITL
/// and says nothing about the gate's primary metric; naming this point in code is what lets a
/// report state which instrument a `tg256` cell came off, and ratifying it belongs to that
/// decision, not to this file.
pub const SERVING_PHASE_WALL_CLOCK_POINT: &str = "serving-phase-wall-clock-v1";

/// What kind of number a quantity is.
///
/// Two kinds and no third. It exists so that [`ServingCell`] can refuse a metric that names the
/// other kind: before it, a wall-clock duration in microseconds was admitted under
/// `decode-tokens-per-second` and reduced into a cell that carried the throughput's name and the
/// duration's number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServingQuantityKind {
    /// A span of the host's wall clock at the serving entry.
    Duration,
    /// Committed tokens of one phase divided by that phase's span.
    Throughput,
}

impl ServingQuantityKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Duration => "duration",
            Self::Throughput => "throughput",
        }
    }
}

/// A quantity of the serving entry's own path, read off an answer the entry produced.
///
/// A closed list on purpose. `ADR-0004` point 7 says the production path label "comes only from a
/// token that only the `tenta-serving` entry can issue", and after the critic panel of 2026-08-22
/// that is taken literally: the token does not leave this crate at all, and the only public way to
/// obtain a cell carrying it is to name one of these quantities and hand over the answers the entry
/// returned. A harness that skipped the entry has no [`ServingAnswer`] to hand over.
///
/// **The list stays closed and gained two members on 2026-08-25.** The frozen gate rule of
/// `TF-P02-GATE` aggregates the geometric mean over `tg256`, a throughput, and `ADR-0005` §1
/// requires every gate number to enter through this entry — while every member of this list was a
/// duration. No P02 gate cell could exist. The two additions are the two phases `ADR-0003` defines
/// a trial as, each read from a token count and a span the entry already takes.
///
/// **A third member on 2026-09-14, for a question the list was not built for.**
/// [`Self::TokenizationTokensPerSecond`] is a rate of a step neither phase covers, and it entered
/// here rather than beside `tenta run`'s arithmetic because the metric it answers to —
/// `tokenization-throughput` — was declared in `tenta-telemetry` with no producer and no reader
/// anywhere in the tree. Naming it here is what gives that declaration a cover; the alternative was
/// a printed quotient in a tool, which the inventory would go on not knowing about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServingQuantity {
    /// Entry to answer, timed by the entry: [`ServingAnswer::entry_wall`].
    EntryWallClock,
    /// Entry to the first fragment the transport received.
    TimeToFirstToken,
    /// One part of the host overhead ledger of this request.
    HostPart(HostOverheadPart),
    /// **The gate's primary metric.** Tokens the flow committed after the prompt, over the wall
    /// clock of the continuation phase: [`ServingAnswer::generated_tokens`] over
    /// [`ServingAnswer::generation_wall`].
    ///
    /// The tokens are the committed ones — the prefix `RequestFlow::generated` answers with, not
    /// what step 19 selected — so the same discipline that keeps a selected-but-uncommitted token
    /// out of [`ServingAnswer::committed_tokens`] keeps it out of the numerator here.
    DecodeTokensPerSecond,
    /// The prompt phase's throughput: the prompt's tokens over the wall clock of the prefill.
    ///
    /// Reported separately and never aggregated with the one above: `ADR-0003` makes `pp` an
    /// auxiliary metric, and its 2026-08-24 amendment makes it an observation rather than a gate
    /// number because the board has not reached its plateau by the time it is taken.
    PromptTokensPerSecond,
    /// The tokenizer's throughput: the prompt's tokens over the wall clock of the encode.
    ///
    /// `TF-P02-029`'s point 110, and the weighing `ARCH-BENCHMARKING` asks for at
    /// `ARCHITECTURE.md:3707`: the tokenization throughput beside the prefill throughput, stated in
    /// words. The identifier the rate is admitted under is the inventory's spelling of
    /// [`MetricKind::TokenizationThroughput`], not chapter 37's — the chapter does not contain that
    /// string. Before this
    /// member there was no span to divide by: [`ServingAnswer::tokenize_wall`] did not exist, and
    /// the encode sat inside [`ServingAnswer::entry_wall`] with the template render and the
    /// admission around it, so the only rate nameable here would have been the entry's.
    ///
    /// **It is the pair, not the rate, that is the point.** A tokenization rate on its own says
    /// nothing about whether the host's tokenizer is a bottleneck; what says that is this number
    /// beside [`Self::PromptTokensPerSecond`], which is why `tenta run` prints the two and their
    /// ratio on one line. The metric it is admitted under is `tokenization-throughput`, which no
    /// producer had before it.
    ///
    /// It is **not** aggregated with either phase rate: the frozen gate rule of `TF-P02-GATE`
    /// computes its mean over `tg256`, and this is an observation about the host, not a cell of that
    /// domain. [`Self::admits`] enforces that by name.
    TokenizationTokensPerSecond,
}

impl ServingQuantity {
    /// The name a report writes beside the number.
    ///
    /// The two rates carry their unit in their name, which is what stops a report from reading one
    /// of them as a duration; the durations carry theirs in the doc of the field they are read
    /// from, and the units they are rendered in are still microseconds.
    #[must_use]
    pub fn as_str(self) -> String {
        match self {
            Self::EntryWallClock => "entry-wall-clock".to_owned(),
            Self::TimeToFirstToken => "time-to-first-token".to_owned(),
            // `HostOverheadPart` is `#[non_exhaustive]`, so the name is asked of the part itself
            // rather than restated here; a part added to `tenta-telemetry` names itself.
            Self::HostPart(part) => format!("host-part-{}", part.as_str()),
            Self::DecodeTokensPerSecond => "decode-tokens-per-second".to_owned(),
            Self::PromptTokensPerSecond => "prompt-tokens-per-second".to_owned(),
            Self::TokenizationTokensPerSecond => "tokenization-tokens-per-second".to_owned(),
        }
    }

    /// Whether this is a span or a rate.
    #[must_use]
    pub const fn kind(self) -> ServingQuantityKind {
        match self {
            Self::EntryWallClock | Self::TimeToFirstToken | Self::HostPart(_) => {
                ServingQuantityKind::Duration
            }
            Self::DecodeTokensPerSecond
            | Self::PromptTokensPerSecond
            | Self::TokenizationTokensPerSecond => ServingQuantityKind::Throughput,
        }
    }

    /// The identifier of the instrument this quantity is read off.
    ///
    /// The three durations keep the identifier the answer stamps on itself
    /// ([`ServingAnswer::measurement_point`]); whether an entry-to-answer span belongs at an
    /// emission point is a separate question and is not reopened here. The two rates are read
    /// around a phase and say so.
    #[must_use]
    pub const fn measurement_point(self) -> &'static str {
        match self.kind() {
            ServingQuantityKind::Duration => SERVING_EMISSION_POINT,
            ServingQuantityKind::Throughput => SERVING_PHASE_WALL_CLOCK_POINT,
        }
    }

    /// Whether a cell of this quantity may be labelled with `metric`.
    ///
    /// A duration may carry any metric of the inventory counted in time, because a host-path span
    /// is reported under several of them and this crate is not the one that chooses which. A rate
    /// may carry **only its own** entry of the inventory: the gate's aggregation domain keys on the
    /// metric name, so a prompt rate labelled `decode-tokens-per-second` would enter a geometric
    /// mean the frozen rule computes over `tg256` alone.
    #[must_use]
    pub fn admits(self, metric: MetricKind) -> bool {
        match self {
            Self::EntryWallClock | Self::TimeToFirstToken | Self::HostPart(_) => {
                metric.unit() == MetricUnit::Nanoseconds
            }
            Self::DecodeTokensPerSecond => metric == MetricKind::DecodeTokensPerSecond,
            Self::PromptTokensPerSecond => metric == MetricKind::PromptTokensPerSecond,
            Self::TokenizationTokensPerSecond => metric == MetricKind::TokenizationThroughput,
        }
    }

    /// The quantity read off one answer, in the unit the metric inventory declares for `unit`.
    ///
    /// **The unit is a parameter and not a literal, since 2026-08-25.** These three durations used
    /// to be multiplied by `1.0e6` here — microseconds — while `tenta-telemetry` declares
    /// `time-to-first-token` and `host-overhead-per-decode-step` in nanoseconds. One metric name
    /// with two declarations of its unit, and nothing binding them: harmless while the cell printed
    /// its own unit beside its own number, wrong the moment a cell reaches `GateResult::admit`,
    /// which reads that inventory. The unit lives in `MetricUnit` and this side reads it through
    /// [`MetricUnit::of_duration`].
    ///
    /// A host part the ledger never timed is `None` rather than zero: "we did not time it" is not a
    /// measurement, and reducing it as zero would put a term into a decomposition that nobody took.
    /// A phase with no token or no span is the same kind of absence and is refused for the same
    /// reason — a rate over a span nobody measured is a division, not a measurement.
    fn read(self, answer: &ServingAnswer, unit: MetricUnit) -> ServingResult<f64> {
        let spent = match self {
            Self::EntryWallClock => answer.entry_wall(),
            Self::TimeToFirstToken => answer.timeline().time_to_first_token()?,
            Self::HostPart(wanted) => answer
                .host_overhead()
                .parts()
                .into_iter()
                .find(|(part, _)| *part == wanted)
                .map(|(_, spent)| spent)
                .ok_or(ServingRefusal::NoEmissionRecorded {
                    subject: "a host overhead part this request did not time",
                })?,
            Self::DecodeTokensPerSecond => {
                return rate(
                    answer.generated_tokens(),
                    answer.generation_wall(),
                    "the token continuation phase",
                );
            }
            // Over the tokens the prefill wrote: a request that attached a cached prefix prefilled
            // only the rest, and a cold one its whole prompt.
            Self::PromptTokensPerSecond => {
                return rate(
                    answer.prefilled_tokens(),
                    answer.prefill_wall(),
                    "the prompt prefill phase",
                );
            }
            Self::TokenizationTokensPerSecond => {
                return rate(
                    answer.prompt_tokens(),
                    answer.tokenize_wall(),
                    "the prompt tokenization step",
                );
            }
        };
        unit.of_duration(spent)
            .ok_or(ServingRefusal::QuantityIsNotThisMetric {
                quantity: self.as_str(),
                kind: self.kind().as_str(),
                metric: "a metric counted in time",
                unit: unit.as_str(),
            })
    }
}

/// Tokens per second of one phase, refusing a phase that produced no token or took no measurable
/// time.
///
/// Both refusals are the same statement: the phase was not measured. A zero numerator would be a
/// rate of zero, which `tenta-telemetry` already refuses as "the counter was not read"; a zero
/// denominator would be an infinity, which travels through a mean in silence.
fn rate(tokens: usize, spent: Duration, phase: &'static str) -> ServingResult<f64> {
    let seconds = spent.as_secs_f64();
    if tokens == 0 || seconds <= 0.0 {
        return Err(ServingRefusal::PhaseNotMeasured { phase });
    }
    // The count is bounded by the request's own token budget and is exact in an `f64`.
    Ok(f64::from(u32::try_from(tokens).unwrap_or(u32::MAX)) / seconds)
}

/// The schema one trial's answer digest is domain-separated by.
const SERVING_TRIAL_ANSWER_SCHEMA: &str = "serving-trial-answer";

/// The digest of what one trial answered.
///
/// `ADR-0003`: "every trial must answer the same — the same chosen token and the same sequence. A
/// cell in which two trials answer differently is not counted." What a serving trial answered is
/// the flow's **committed** prefix, which is what [`ServingAnswer::committed_tokens`] holds — not
/// what a sampler selected and no commit published.
///
/// A digest rather than the tokens themselves, for the reason `tenta-telemetry` gives: it is
/// fixed-width and domain-separated, so no measurement record can end up carrying generated text,
/// which is tenant data. The encoding is length-prefixed and typed, so two different sequences of
/// answers cannot produce one byte string — a duration trial may be several requests, and their
/// concatenation must not be able to collide with a different split of the same tokens.
fn trial_answer_digest(answers: &[&ServingAnswer]) -> ServingResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text(SERVING_TRIAL_ANSWER_SCHEMA);
    writer.list(answers.len());
    for answer in answers {
        let committed = answer.committed_tokens();
        writer.list(committed.len());
        for token in committed {
            writer.u32(*token);
        }
    }
    let domain = SchemaId::new(SERVING_TRIAL_ANSWER_SCHEMA, 1)
        .map_err(|error| ServingRefusal::Authorization(error.into()))?;
    Ok(writer.hash(domain)?)
}

/// What this cell knows about the device the answers came off.
///
/// Three states and no `Default`. `Unknown` is a cell with no trial yet; the other two are facts a
/// trial established. It is private because it is not a claim a caller makes: it is read off the
/// answers, and the only thing it decides is which token [`ServingCell::reduce`] mints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CellDevice {
    /// No trial has been recorded yet.
    Unknown,
    /// Every answer so far was produced with this piece of hardware under the entry.
    Attested(PhysicalDeviceId),
    /// The answers were produced with nothing under the entry.
    NoneUnderTheEntry,
}

impl CellDevice {
    fn as_str(self) -> String {
        match self {
            Self::Unknown => "unknown".to_owned(),
            Self::Attested(device) => device.to_string(),
            Self::NoneUnderTheEntry => "none".to_owned(),
        }
    }
}

/// One cell of a serving measurement, collected trial by trial and reduced on the path its answers
/// were actually taken down.
///
/// **This type is why `production_measured_path` is no longer public.** The critic panel of
/// 2026-08-22 built a `GateResult` carrying `production-serving` from a crate outside the
/// workspace, in one line, by calling `tenta_serving::production_measured_path()` — every
/// dependent of this crate could, including `runtime/tools/tenta`. The mint is now `pub(crate)`
/// and the token never crosses the crate boundary; what crosses is this cell, whose samples can
/// only have come from [`ServingAnswer`]s the entry returned.
///
/// **And entering the entry is not the whole of the production path, corrected 2026-08-25.** Until
/// that date this type minted the production token for every cell it reduced, so a run over the
/// fixture ports with `StubBackend` and no device obtained the label and explained itself in a
/// neighbouring note — `evidence/TF-P02-024/raw/host-overhead-2026-08-21-run-01.txt:9-10` is such a
/// run, and `ARCHITECTURE.md:3682` bans exactly it. The label now requires what it claims: every
/// answer of every trial has to attest the same piece of hardware
/// ([`ServingAnswer::executing_device`]), and a cell whose answers attest none reduces as a
/// diagnostic harness. The note in the evidence was honest; a label a tool reads is not repaired by
/// prose beside it.
///
/// The reduction itself is `tenta-telemetry`'s, under `MeasurementProtocol`: this type computes no
/// mean, no deviation and no interval of its own.
#[derive(Clone, Debug)]
pub struct ServingCell {
    quantity: ServingQuantity,
    metric: MetricKind,
    trials: Vec<f64>,
    /// The digest of what each counted trial answered, in the same order as `trials`.
    ///
    /// `ADR-0003`'s one non-statistical collection clause — every trial answers the same chosen
    /// token and the same sequence — cannot be checked from a mean, a deviation or an interval, so
    /// it is checked where the answers still exist. The digest is taken here, at `trial`, and the
    /// whole list goes to `TrialSet::counted_agreeing`. This is the shape `tenta-autotune` already
    /// uses: the workload hands back the answer beside the value, so the set can be built with the
    /// agreement recorded rather than as `AnswerAgreement::NotRecorded`, which `GateResult::admit`
    /// refuses.
    answers: Vec<ContentHash>,
    device: CellDevice,
}

impl ServingCell {
    /// Opens a cell for one quantity under one metric, refusing a metric that names the other kind
    /// of number.
    ///
    /// The refusal is the whole point of the pair being checked here rather than at the report: a
    /// cell carries the number the quantity read and the name the metric gives it, and before
    /// 2026-08-25 nothing compared the two — a wall clock in microseconds was admitted under
    /// `decode-tokens-per-second` and reduced without a word. See [`ServingQuantity::admits`] for
    /// why a rate is held to its own entry of the inventory and a duration is not.
    pub fn opened(quantity: ServingQuantity, metric: MetricKind) -> ServingResult<Self> {
        if !quantity.admits(metric) {
            return Err(ServingRefusal::QuantityIsNotThisMetric {
                quantity: quantity.as_str(),
                kind: quantity.kind().as_str(),
                metric: metric.as_str(),
                unit: metric.unit().as_str(),
            });
        }
        Ok(Self {
            quantity,
            metric,
            trials: Vec::new(),
            answers: Vec::new(),
            device: CellDevice::Unknown,
        })
    }

    #[must_use]
    pub const fn quantity(&self) -> ServingQuantity {
        self.quantity
    }

    #[must_use]
    pub const fn metric(&self) -> MetricKind {
        self.metric
    }

    /// Records one counted trial: the mean of the quantity over the answers of that trial.
    ///
    /// Refuses an empty trial rather than answering with a division by zero that would then be
    /// reduced into a cell.
    ///
    /// **A rate trial is one answer.** `ADR-0003` defines a trial as one full pass — the prefill at
    /// the context length, then the continuation — so a rate has one pass to be a rate of, and the
    /// arithmetic mean of several passes' rates is not the rate of those passes. A duration trial
    /// may still be several requests, which is the one lever this crate's harness has against a
    /// noisy host and which the harness declares.
    ///
    /// Every answer also has to attest the same device as the ones before it. A cell whose trials
    /// ran on two different pieces of hardware is not a cell — `ADR-0003` requires both sides of a
    /// comparison on the same physical card — and a cell that mixes an attested answer with an
    /// unattested one is the case this refusal exists for.
    pub fn trial(&mut self, answers: &[&ServingAnswer]) -> ServingResult<f64> {
        if answers.is_empty() {
            return Err(ServingRefusal::NoEmissionRecorded {
                subject: "a trial of zero requests",
            });
        }
        if self.quantity.kind() == ServingQuantityKind::Throughput && answers.len() > 1 {
            return Err(ServingRefusal::ThroughputTrialIsOnePass {
                quantity: self.quantity.as_str(),
                requests: answers.len(),
            });
        }
        let mut total = 0.0_f64;
        for answer in answers {
            self.attest(answer)?;
            total += self.quantity.read(answer, self.metric.unit())?;
        }
        // The count is bounded by the caller's own trial length and is exact in an `f64`.
        let mean = total / f64::from(u32::try_from(answers.len()).unwrap_or(u32::MAX));
        // Taken before the value is pushed, so a trial can never enter the cell without the digest
        // of what it answered: the two vectors are appended to in one place and `collected` refuses
        // any state in which they disagree in length.
        let answer = trial_answer_digest(answers)?;
        self.trials.push(mean);
        self.answers.push(answer);
        Ok(mean)
    }

    /// Folds one answer's device into what the cell already knows, or refuses.
    fn attest(&mut self, answer: &ServingAnswer) -> ServingResult<()> {
        let found = match answer.executing_device() {
            Some(device) => CellDevice::Attested(device),
            None => CellDevice::NoneUnderTheEntry,
        };
        match self.device {
            CellDevice::Unknown => {
                self.device = found;
                Ok(())
            }
            known if known == found => Ok(()),
            known => Err(ServingRefusal::DeviceUnderTheEntryChanged {
                expected: known.as_str(),
                found: found.as_str(),
            }),
        }
    }

    /// Every counted trial, in order, for a report that prints the raw beside the reduction.
    #[must_use]
    pub fn raw(&self) -> &[f64] {
        &self.trials
    }

    /// The counted trials of this cell, on the path its answers were actually taken down.
    ///
    /// **One construction, used by both doors.** `reduce` renders the cell for a report and
    /// [`Self::admit`] hands it to the gate, and a set built twice is two places that have to keep
    /// agreeing about the path, the metric and the answer agreement. The token is minted here,
    /// inside the crate that owns the entry, and never leaves: what leaves is a reduced cell or an
    /// admitted [`GateResult`], neither of which is accepted by `TrialSet::counted` — that
    /// parameter is a [`MeasuredPathToken`], so a `MeasuredPath` value read off a finished record
    /// is not a key to a new one.
    fn collected(&self) -> ServingResult<(TrialSet, Option<PhysicalDeviceId>)> {
        let (token, device) = match self.device {
            CellDevice::Attested(device) => (crate::production_measured_path(), Some(device)),
            // Including `Unknown`, which is a cell with no trial in it: `TrialSet::counted_agreeing`
            // refuses it on the next line, and minting a production token for it first would be a
            // claim made about no runs at all.
            CellDevice::Unknown | CellDevice::NoneUnderTheEntry => {
                (MeasuredPathToken::diagnostic(), None)
            }
        };
        let attempted = u32::try_from(self.trials.len()).unwrap_or(u32::MAX);
        let trials = TrialSet::counted_agreeing(
            token,
            self.metric,
            attempted,
            self.trials.clone(),
            &self.answers,
        )?;
        Ok((trials, device))
    }

    /// The cell as a gate result, admitted by `tenta-telemetry` under a measurement profile.
    ///
    /// **This is the door `TF-P02-024` could not open and routed onward.** A `tg256` could be
    /// *taken* through the entry and not *admitted*, for two reasons that are both closed here.
    /// [`Measurement::new`] takes a typed [`Reduction`], and handing one out of this crate would
    /// have handed out `TrialProvenance::path()` — the `MeasuredPath` value — so the reduction is
    /// built on this side of the boundary and only the finished [`GateResult`] crosses. And the
    /// reduction used `TrialSet::counted`, whose provenance is `AnswerAgreement::NotRecorded`,
    /// which `GateResult::admit` refuses on its own clause; [`Self::collected`] now builds every
    /// set with `counted_agreeing` out of the digests `trial` recorded.
    ///
    /// Nothing about the profile is decided here. Every clause — the production path, the
    /// arithmetic mean, nothing discarded after the fact, the agreement, the counted trials, the
    /// declared warm-up, the matrix context, the environment fields the profile requires and the
    /// bound on variation — is checked by `GateResult::admit`, and a cell that fails one comes back
    /// as that clause's refusal rather than as a gate cell.
    pub fn admit(
        &self,
        conditions: MeasurementConditions,
        warmup: DeclaredWarmup,
        environment: EnvironmentRecord,
        protocol: &MeasurementProtocol,
    ) -> ServingResult<GateResult> {
        let (trials, _device) = self.collected()?;
        let reduction = Reduction::mean_of(&trials)?;
        let measurement = Measurement::new(conditions, warmup, reduction, environment);
        Ok(GateResult::admit(measurement, protocol)?)
    }

    /// The reduced cell, on the measured path its answers were taken down.
    ///
    /// The production token is minted here, inside the crate that owns the entry, and only when
    /// every answer of every trial attested the same hardware. Neither the token nor the
    /// `MeasuredPath` value it carries appears in the answer: [`ServingReduction`] renders the path
    /// as a name. A `MeasuredPath` handed back would be a value a caller could pass straight to
    /// `TrialSet::counted` beside numbers of its own, which is the hole this whole change closes.
    pub fn reduce(&self) -> ServingResult<ServingReduction> {
        let (trials, device) = self.collected()?;
        let statistics = MeanStatistics::over(&trials)?;
        Ok(ServingReduction {
            path: statistics.provenance().path().as_str(),
            unit: self.metric.unit().as_str(),
            device,
            trials: statistics.trials(),
            mean: statistics.mean(),
            sample_deviation: statistics.sample_deviation(),
            half_width: statistics.interval().half_width(),
            t: statistics.interval().t(),
            degrees_of_freedom: statistics.interval().degrees_of_freedom(),
            coefficient_of_variation: statistics.coefficient_of_variation(),
            discarded_after_the_fact: statistics.provenance().discarded_after_the_fact(),
        })
    }
}

/// One reduced cell, with everything `ADR-0003` requires a cell to carry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServingReduction {
    path: &'static str,
    /// The unit the mean is counted in, read off the metric inventory rather than restated.
    unit: &'static str,
    device: Option<PhysicalDeviceId>,
    trials: u32,
    mean: f64,
    sample_deviation: f64,
    half_width: f64,
    t: f64,
    degrees_of_freedom: u32,
    coefficient_of_variation: f64,
    discarded_after_the_fact: u32,
}

impl ServingReduction {
    /// The measured path this cell was taken on, as a name.
    ///
    /// A `&'static str` and not a `MeasuredPath`: the name is what a report prints, and the value
    /// is what `TrialSet::counted` would accept beside somebody else's numbers.
    ///
    /// It is the path of **this** cell, since 2026-08-25, and not the name of the path this crate
    /// owns: a cell reduced with no device under the entry answers `diagnostic-harness`.
    #[must_use]
    pub const fn measured_path(&self) -> &'static str {
        self.path
    }

    /// What the mean is counted in.
    ///
    /// Read off `MetricKind::unit` and not written here, so a report prints the inventory's answer
    /// instead of its own. The pair of declarations this replaces is recorded on `TF-P02-038`.
    #[must_use]
    pub const fn unit(&self) -> &'static str {
        self.unit
    }

    /// The hardware every trial of this cell ran on, where the answers attested one.
    ///
    /// `None` is what a cell on the diagnostic path answers, and the two are the same fact read
    /// twice: the path is production **because** this is `Some`.
    #[must_use]
    pub const fn device(&self) -> Option<PhysicalDeviceId> {
        self.device
    }

    #[must_use]
    pub const fn trials(&self) -> u32 {
        self.trials
    }

    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    #[must_use]
    pub const fn sample_deviation(&self) -> f64 {
        self.sample_deviation
    }

    #[must_use]
    pub const fn half_width(&self) -> f64 {
        self.half_width
    }

    #[must_use]
    pub const fn t(&self) -> f64 {
        self.t
    }

    #[must_use]
    pub const fn degrees_of_freedom(&self) -> u32 {
        self.degrees_of_freedom
    }

    #[must_use]
    pub const fn coefficient_of_variation(&self) -> f64 {
        self.coefficient_of_variation
    }

    /// How many trials were attempted and not counted. `ADR-0003` forbids discarding one after its
    /// value is known; the count is carried so a report states it rather than a reader assuming it.
    #[must_use]
    pub const fn discarded_after_the_fact(&self) -> u32 {
        self.discarded_after_the_fact
    }
}
