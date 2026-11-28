// =============================================================================
// File: metrics.rs
// Description: The typed metric inventory of `ARCH-OBSERVABILITY` and `ARCH-BENCHMARKING`, each
//              entry carrying its unit and whether anything in this phase produces it, plus the
//              host overhead of one decode step as its own budgeted quantity.
// Example: assert_eq!(MetricKind::DecodeTokensPerSecond.unit(), MetricUnit::TokensPerSecond);
// =============================================================================

use crate::environment::{PercentBusy, Recorded};
use crate::error::{TelemetryError, TelemetryResult};
use std::fmt;
use std::num::NonZeroU32;

/// What a metric's number is counted in. A metric without a unit is a number nobody can compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MetricUnit {
    TokensPerSecond,
    RequestsPerSecond,
    /// Completed operations per second, which is what an IOPS or a token-consume rate is.
    OperationsPerSecond,
    BytesPerSecond,
    Nanoseconds,
    Bytes,
    Count,
    /// Energy, for the entries `ARCH-OBSERVABILITY` allows "where it is available".
    Joules,
    /// A dimensionless fraction, such as a hit rate or a utilisation.
    Ratio,
}

impl MetricUnit {
    /// A host-clock span as a number in this unit, or `None` when this unit is not a time.
    ///
    /// **The one place a duration becomes a number.** Before `TF-P02-038` the serving cell read its
    /// three duration quantities "in microseconds" at one line of its own while this inventory
    /// declared the metrics they are published under in nanoseconds — one metric name with two
    /// declarations of its unit, in two crates, with nothing binding them. Nothing was wrong in any
    /// recorded file, because the cell printed its own unit beside its own number; it became wrong
    /// the moment a serving cell could reach `GateResult::admit`, which reads this inventory. The
    /// repair is not to change one side: the unit lives here, and the other side reads it.
    #[must_use]
    pub fn of_duration(self, span: std::time::Duration) -> Option<f64> {
        match self {
            Self::Nanoseconds => Some(span.as_secs_f64() * 1.0e9),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TokensPerSecond => "tokens/s",
            Self::RequestsPerSecond => "requests/s",
            Self::OperationsPerSecond => "operations/s",
            Self::BytesPerSecond => "bytes/s",
            Self::Nanoseconds => "ns",
            Self::Bytes => "bytes",
            Self::Count => "count",
            Self::Joules => "joules",
            Self::Ratio => "ratio",
        }
    }
}

impl fmt::Display for MetricUnit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which way a metric improves.
///
/// It is derived from the unit rather than declared per metric, so a metric added to the inventory
/// cannot forget to say which way it points. `bench` folds its trials to the most favourable one,
/// and before this existed that fold was `f64::max` for everything — which returned the *slowest*
/// run for every latency in the inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Direction {
    LargerIsBetter,
    SmallerIsBetter,
}

impl Direction {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LargerIsBetter => "larger-is-better",
            Self::SmallerIsBetter => "smaller-is-better",
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl MetricUnit {
    /// Which way this unit improves.
    ///
    /// Throughputs and fractions rise, times, sizes, energies and counts fall. The entries where
    /// the unit-level answer is arguable are named in the evidence rather than special-cased
    /// here: `batch-size` is a count that is not simply better when smaller, and
    /// `contention-domain-contention`, `error-budget-consumption`, `hot-set-miss-rate`,
    /// `write-amplification` and `endurance-consumed` are fractions that are not better when
    /// larger. None of them is a best-of-N quantity, so nothing reads the direction for them
    /// today, and the evidence says so instead of a per-metric override saying it here.
    #[must_use]
    pub const fn direction(self) -> Direction {
        match self {
            Self::TokensPerSecond
            | Self::RequestsPerSecond
            | Self::OperationsPerSecond
            | Self::BytesPerSecond
            | Self::Ratio => Direction::LargerIsBetter,
            Self::Nanoseconds | Self::Bytes | Self::Count | Self::Joules => {
                Direction::SmallerIsBetter
            }
        }
    }

    /// Whether zero is a measurement in this unit.
    ///
    /// Zero page faults, zero bytes and a zero hit rate are answers. A rate of zero tokens per
    /// second, a throughput of zero bytes per second, a duration of zero nanoseconds and an
    /// energy of zero joules are not: each means the clock or the counter was not read, and each
    /// makes the coefficient of variation undefined.
    #[must_use]
    pub const fn admits_zero(self) -> bool {
        match self {
            Self::Bytes | Self::Count | Self::Ratio => true,
            Self::TokensPerSecond
            | Self::RequestsPerSecond
            | Self::OperationsPerSecond
            | Self::BytesPerSecond
            | Self::Nanoseconds
            | Self::Joules => false,
        }
    }
}

/// Whether anything in this phase produces the metric.
///
/// The inventory is written from the normative sections, which are larger than what P02 fills.
/// Saying so per entry is what stops an unfilled field from being read as a zero: a metric that is
/// a place in the schema is recorded `Unavailable(NoProducerYet)`, never `Measured(0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MetricPhaseStatus {
    /// A card of this phase produces it.
    HasProducerInPhaseTwo,
    /// It exists in the schema so that a later producer has somewhere to put it.
    SchemaPlaceOnly,
}

impl MetricPhaseStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HasProducerInPhaseTwo => "has-producer-in-phase-two",
            Self::SchemaPlaceOnly => "schema-place-only",
        }
    }
}

impl fmt::Display for MetricPhaseStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Declares the whole metric inventory once.
///
/// The enum, [`MetricKind::ALL`], the canonical name, the unit and the phase status are all
/// generated from the same rows, so a metric cannot be present in one of them and missing from
/// another — which is how a list kept in five places drifts.
macro_rules! metric_inventory {
    ($( $(#[$meta:meta])* $variant:ident => ($name:literal, $unit:ident, $status:ident), )+) => {
        /// The metric inventory of `ARCH-OBSERVABILITY` and `ARCH-BENCHMARKING`.
        ///
        /// Every normative bullet of those two sections has entries here. Most of them are
        /// [`MetricPhaseStatus::SchemaPlaceOnly`]: a place in the schema so that the card which
        /// eventually produces the quantity has somewhere to put it, and so that an unfilled
        /// field is recorded `Unavailable(NoProducerYet)` rather than read as a zero.
        ///
        /// Unknown is a refusal, not a variant: `parse` returns an error rather than a nearest
        /// match, so a misspelled metric cannot quietly become a different one in a report.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum MetricKind {
            $( $(#[$meta])* $variant, )+
        }

        impl MetricKind {
            /// Every metric in the inventory, so a schema dump and a test both read one list.
            pub const ALL: &[Self] = &[ $( Self::$variant, )+ ];

            /// The canonical name, which is what a report and the evidence schema print.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self { $( Self::$variant => $name, )+ }
            }

            /// What this metric is counted in. A metric without a unit is a number nobody can
            /// compare.
            #[must_use]
            pub const fn unit(self) -> MetricUnit {
                match self { $( Self::$variant => MetricUnit::$unit, )+ }
            }

            /// Whether a card of this phase produces the metric.
            ///
            /// The measured path of P02 is a prefill and a token continuation through a cache, so
            /// the throughput, latency and host-overhead entries have producers. Everything that
            /// belongs to the transactional layer, the tiering, the outbox, the interconnect or
            /// the energy counters is a place in the schema until the card that owns it lands.
            #[must_use]
            pub const fn phase_status(self) -> MetricPhaseStatus {
                match self { $( Self::$variant => MetricPhaseStatus::$status, )+ }
            }
        }
    };
}

metric_inventory! {

    /// `ARCH-OBSERVABILITY` line 1: TTFT, ITL quantiles, tokens/s and requests/s.
    TimeToFirstToken => ("time-to-first-token", Nanoseconds, HasProducerInPhaseTwo),
    InterTokenLatencyMedian => ("inter-token-latency-median", Nanoseconds, HasProducerInPhaseTwo),
    InterTokenLatencyP95 => ("inter-token-latency-p95", Nanoseconds, HasProducerInPhaseTwo),
    InterTokenLatencyP99 => ("inter-token-latency-p99", Nanoseconds, HasProducerInPhaseTwo),
    PromptTokensPerSecond => ("prompt-tokens-per-second", TokensPerSecond, HasProducerInPhaseTwo),
    DecodeTokensPerSecond => ("decode-tokens-per-second", TokensPerSecond, HasProducerInPhaseTwo),
    AggregateTokensPerSecond => ("aggregate-tokens-per-second", TokensPerSecond, HasProducerInPhaseTwo),
    RequestsPerSecond => ("requests-per-second", RequestsPerSecond, SchemaPlaceOnly),

    /// Queue depth, scheduler delay and batch size.
    QueueDepth => ("queue-depth", Count, SchemaPlaceOnly),
    SchedulerDelay => ("scheduler-delay", Nanoseconds, SchemaPlaceOnly),
    BatchSize => ("batch-size", Count, SchemaPlaceOnly),

    /// Cache hit rate and the hit/miss latencies `ARCH-BENCHMARKING` reports separately.
    CacheHitRate => ("cache-hit-rate", Ratio, SchemaPlaceOnly),
    CacheLatency => ("cache-latency", Nanoseconds, SchemaPlaceOnly),
    CacheHitLatency => ("cache-hit-latency", Nanoseconds, SchemaPlaceOnly),
    CacheMissLatency => ("cache-miss-latency", Nanoseconds, SchemaPlaceOnly),

    /// RAM/VRAM/NPU usage, page faults, evictions and migrations.
    HostMemoryUsage => ("host-memory-usage", Bytes, SchemaPlaceOnly),
    DeviceMemoryUsage => ("device-memory-usage", Bytes, SchemaPlaceOnly),
    NpuMemoryUsage => ("npu-memory-usage", Bytes, SchemaPlaceOnly),
    PageFaults => ("page-faults", Count, SchemaPlaceOnly),
    Evictions => ("evictions", Count, SchemaPlaceOnly),
    Migrations => ("migrations", Count, SchemaPlaceOnly),
    MemoryPerRequest => ("memory-per-request", Bytes, SchemaPlaceOnly),

    /// Residency and bytes per state tier/encoding/phase, hot-set miss, prefetch usefulness,
    /// writeback backlog and cross-tier replica lag. Names only: their semantics arrive with
    /// TF-P02-013.
    StateTierResidency => ("state-tier-residency", Ratio, SchemaPlaceOnly),
    StateTierBytes => ("state-tier-bytes", Bytes, SchemaPlaceOnly),
    HotSetMissRate => ("hot-set-miss-rate", Ratio, SchemaPlaceOnly),
    PrefetchUsefulness => ("prefetch-usefulness", Ratio, SchemaPlaceOnly),
    WritebackBacklog => ("writeback-backlog", Bytes, SchemaPlaceOnly),
    CrossTierReplicaLag => ("cross-tier-replica-lag", Nanoseconds, SchemaPlaceOnly),

    /// Profile/instance/policy/map-root cardinality, mixed-profile spans, calibration-state
    /// commits and derivable cache hits.
    StateEncodingCardinality => ("state-encoding-cardinality", Count, SchemaPlaceOnly),
    MixedProfileSpans => ("mixed-profile-spans", Count, SchemaPlaceOnly),
    CalibrationStateCommits => ("calibration-state-commits", Count, SchemaPlaceOnly),
    DerivableCacheHits => ("derivable-cache-hits", Count, SchemaPlaceOnly),

    /// Transcode edge cost, committed and aborted numerical transitions, error-budget
    /// consumption, calibration/outlier/residual-tail overhead and quality-profile rejections.
    TranscodeEdgeLatency => ("transcode-edge-latency", Nanoseconds, SchemaPlaceOnly),
    TranscodeEdgeBytes => ("transcode-edge-bytes", Bytes, SchemaPlaceOnly),
    NumericalTransitionsCommitted => ("numerical-transitions-committed", Count, SchemaPlaceOnly),
    NumericalTransitionsAborted => ("numerical-transitions-aborted", Count, SchemaPlaceOnly),
    ErrorBudgetConsumption => ("error-budget-consumption", Ratio, SchemaPlaceOnly),
    NumericalQualityOverhead => ("numerical-quality-overhead", Nanoseconds, SchemaPlaceOnly),
    QualityProfileRejections => ("quality-profile-rejections", Count, SchemaPlaceOnly),

    /// Per-block replica and representation generations, sealed writebacks, source-CAS
    /// conflicts, fault transitions, object-set dependency bytes and registry lease age.
    RepresentationGenerationAdvances => ("representation-generation-advances", Count, SchemaPlaceOnly),
    SealedWritebacks => ("sealed-writebacks", Count, SchemaPlaceOnly),
    SourceCasConflicts => ("source-cas-conflicts", Count, SchemaPlaceOnly),
    StateReplicaFaultTransitions => ("state-replica-fault-transitions", Count, SchemaPlaceOnly),
    StateObjectSetDependencyBytes => ("state-object-set-dependency-bytes", Bytes, SchemaPlaceOnly),
    RegistryLeaseAge => ("registry-lease-age", Nanoseconds, SchemaPlaceOnly),

    /// Local persistent tier: IOPS, bandwidth, queue depth, staging bytes, WAL/manifest
    /// latency, integrity failures, write amplification and endurance.
    PersistentTierIops => ("persistent-tier-iops", OperationsPerSecond, SchemaPlaceOnly),
    PersistentTierBandwidth => ("persistent-tier-bandwidth", BytesPerSecond, SchemaPlaceOnly),
    PersistentTierQueueDepth => ("persistent-tier-queue-depth", Count, SchemaPlaceOnly),
    StagingBytes => ("staging-bytes", Bytes, SchemaPlaceOnly),
    WalCommitLatency => ("wal-commit-latency", Nanoseconds, SchemaPlaceOnly),
    IntegrityCheckFailures => ("integrity-check-failures", Count, SchemaPlaceOnly),
    WriteAmplification => ("write-amplification", Ratio, SchemaPlaceOnly),
    EnduranceConsumed => ("endurance-consumed", Ratio, SchemaPlaceOnly),

    /// PCIe/NVLink/RDMA throughput and network latency.
    InterconnectThroughput => ("interconnect-throughput", BytesPerSecond, SchemaPlaceOnly),
    NetworkLatency => ("network-latency", Nanoseconds, SchemaPlaceOnly),

    /// Kernel latency, occupancy and device utilisation.
    KernelLatency => ("kernel-latency", Nanoseconds, SchemaPlaceOnly),
    DeviceOccupancy => ("device-occupancy", Ratio, SchemaPlaceOnly),
    DeviceUtilisation => ("device-utilisation", Ratio, SchemaPlaceOnly),

    /// Speculation acceptance and the draft and verify cost it is paid for with.
    SpeculationAcceptanceRate => ("speculation-acceptance-rate", Ratio, SchemaPlaceOnly),
    SpeculationDraftCost => ("speculation-draft-cost", Nanoseconds, SchemaPlaceOnly),
    SpeculationVerifyCost => ("speculation-verify-cost", Nanoseconds, SchemaPlaceOnly),

    /// Adapter locality.
    AdapterLocality => ("adapter-locality", Ratio, SchemaPlaceOnly),

    /// Request slots, contexts, queues and in-flight device work.
    RequestSlotUtilisation => ("request-slot-utilisation", Ratio, SchemaPlaceOnly),
    ContextUtilisation => ("context-utilisation", Ratio, SchemaPlaceOnly),
    QueueUtilisation => ("queue-utilisation", Ratio, SchemaPlaceOnly),
    InFlightRequests => ("in-flight-requests", Count, SchemaPlaceOnly),
    InFlightDeviceOperations => ("in-flight-device-operations", Count, SchemaPlaceOnly),

    /// The cost of state bind, prefix fork/COW, checkpoint, import/export and contiguous
    /// materialisation.
    StateBindCost => ("state-bind-cost", Nanoseconds, SchemaPlaceOnly),
    PrefixForkCost => ("prefix-fork-cost", Nanoseconds, SchemaPlaceOnly),
    CheckpointCost => ("checkpoint-cost", Nanoseconds, SchemaPlaceOnly),
    StateImportExportCost => ("state-import-export-cost", Nanoseconds, SchemaPlaceOnly),
    ContiguousMaterialisationCost => ("contiguous-materialisation-cost", Nanoseconds, SchemaPlaceOnly),
    StateTransferThroughput => ("state-transfer-throughput", BytesPerSecond, SchemaPlaceOnly),

    /// Step commit: latency per durability class, uncommitted preparation depth, commit chain
    /// length, payload kind, time to `CommittedSafePoint` and resumes per workload.
    StepCommitLatency => ("step-commit-latency", Nanoseconds, SchemaPlaceOnly),
    UncommittedPreparationDepth => ("uncommitted-preparation-depth", Count, SchemaPlaceOnly),
    CommitChainLength => ("commit-chain-length", Count, SchemaPlaceOnly),
    StepCommitPayloadKind => ("step-commit-payload-kind", Count, SchemaPlaceOnly),
    TimeToCommittedSafePoint => ("time-to-committed-safe-point", Nanoseconds, SchemaPlaceOnly),
    ResumeCount => ("resume-count", Count, SchemaPlaceOnly),

    /// `SubmissionIntent` lifecycle, orphaned allocation records, release retries and
    /// tombstones.
    SubmissionIntentStateDuration => ("submission-intent-state-duration", Nanoseconds, SchemaPlaceOnly),
    OrphanAllocationRecords => ("orphan-allocation-records", Count, SchemaPlaceOnly),
    ReleaseRetries => ("release-retries", Count, SchemaPlaceOnly),
    Tombstones => ("tombstones", Count, SchemaPlaceOnly),

    /// Isolation: cross-context and cross-tenant batches, zeroization and capability-verifier
    /// rejections.
    CrossContextBatches => ("cross-context-batches", Count, SchemaPlaceOnly),
    CrossTenantBatches => ("cross-tenant-batches", Count, SchemaPlaceOnly),
    ZeroizationOperations => ("zeroization-operations", Count, SchemaPlaceOnly),
    CapabilityVerifierRejections => ("capability-verifier-rejections", Count, SchemaPlaceOnly),

    /// Attempt recovery: queries, dedupe hits, takeovers and resolution latency.
    RecoveryQueries => ("recovery-queries", Count, SchemaPlaceOnly),
    RecoveryDedupeHits => ("recovery-dedupe-hits", Count, SchemaPlaceOnly),
    TakeoverAttempts => ("takeover-attempts", Count, SchemaPlaceOnly),
    RecoveryResolutionLatency => ("recovery-resolution-latency", Nanoseconds, SchemaPlaceOnly),

    /// Distributed handoff: version-set size, pending outbox bytes, proof quorum and
    /// retransmission.
    HandoffStateVersionCount => ("handoff-state-version-count", Count, SchemaPlaceOnly),
    HandoffPendingOutboxBytes => ("handoff-pending-outbox-bytes", Bytes, SchemaPlaceOnly),
    HandoffProofQuorumSize => ("handoff-proof-quorum-size", Count, SchemaPlaceOnly),
    HandoffRetransmissions => ("handoff-retransmissions", Count, SchemaPlaceOnly),

    /// Outbox: retransmissions, ACK lag, per-request buffer size and requests ended by an
    /// ambiguous resume.
    OutboxRetransmissions => ("outbox-retransmissions", Count, SchemaPlaceOnly),
    OutboxAckLag => ("outbox-ack-lag", Nanoseconds, SchemaPlaceOnly),
    OutboxBufferBytes => ("outbox-buffer-bytes", Bytes, SchemaPlaceOnly),
    AmbiguousResumeFailures => ("ambiguous-resume-failures", Count, SchemaPlaceOnly),

    /// Authorization: `AdmissionBinding` consume rate, revocation-epoch rejections and
    /// ambiguous outcomes.
    AdmissionBindingConsumeRate => ("admission-binding-consume-rate", OperationsPerSecond, SchemaPlaceOnly),
    RevocationEpochRejections => ("revocation-epoch-rejections", Count, SchemaPlaceOnly),
    AmbiguousAuthorizationOutcomes => ("ambiguous-authorization-outcomes", Count, SchemaPlaceOnly),

    /// Orphan GC: orphaned preparations, quarantined payloads and time to resource release.
    OrphanPreparations => ("orphan-preparations", Count, SchemaPlaceOnly),
    QuarantinedPayloads => ("quarantined-payloads", Count, SchemaPlaceOnly),
    TimeToResourceRelease => ("time-to-resource-release", Nanoseconds, SchemaPlaceOnly),

    /// Shared-bandwidth load and contention, each carried with the domain it was read from.
    BandwidthDomainLoad => ("bandwidth-domain-load", Ratio, SchemaPlaceOnly),
    ContentionDomainContention => ("contention-domain-contention", Ratio, SchemaPlaceOnly),
    ContentionThroughputDegradation => ("contention-throughput-degradation", Ratio, SchemaPlaceOnly),

    /// Retry, failure and degraded execution counts.
    RetryCount => ("retry-count", Count, SchemaPlaceOnly),
    FailureCount => ("failure-count", Count, SchemaPlaceOnly),
    DegradedExecutionCount => ("degraded-execution-count", Count, SchemaPlaceOnly),

    /// The host path of one decode step, summed over its parts, and the tokenization throughput
    /// `ARCH-BENCHMARKING` weighs against the prefill throughput. That weighing is the chapter's
    /// requirement in words (`ARCHITECTURE.md:3707`); the identifiers below are this inventory's
    /// spelling of it and chapter 37 does not contain them. Budgeted like a kernel: a
    /// regression here is a regression.
    HostOverheadPerDecodeStep => ("host-overhead-per-decode-step", Nanoseconds, HasProducerInPhaseTwo),
    TokenizationThroughput => ("tokenization-throughput", TokensPerSecond, HasProducerInPhaseTwo),
    PrefillThroughput => ("prefill-throughput", TokensPerSecond, HasProducerInPhaseTwo),

    /// `ARCH-BENCHMARKING` scale reporting: safe concurrency, scaling efficiency,
    /// concurrent-context throughput and tail latency, and the full-NPU plan against a
    /// heterogeneous one.
    MaxSafeConcurrency => ("max-safe-concurrency", Count, SchemaPlaceOnly),
    ScalingEfficiency => ("scaling-efficiency", Ratio, SchemaPlaceOnly),
    ConcurrentContextThroughput => ("concurrent-context-throughput", RequestsPerSecond, SchemaPlaceOnly),
    ConcurrentContextTailLatency => ("concurrent-context-tail-latency", Nanoseconds, SchemaPlaceOnly),
    HeterogeneousPlanSpeedup => ("heterogeneous-plan-speedup", Ratio, SchemaPlaceOnly),

    /// Energy per token, per solver step and per artefact, where the machine can answer.
    EnergyPerToken => ("energy-per-token", Joules, SchemaPlaceOnly),
    EnergyPerSolverStep => ("energy-per-solver-step", Joules, SchemaPlaceOnly),
    EnergyPerArtifact => ("energy-per-artifact", Joules, SchemaPlaceOnly),
}

impl MetricKind {
    /// Reads a metric out of untrusted text. Unknown is an error, never a default.
    pub fn parse(text: &str) -> TelemetryResult<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|metric| metric.as_str() == text)
            .ok_or(TelemetryError::UnknownMetric)
    }

    /// Which way this metric improves, from its unit.
    #[must_use]
    pub const fn direction(self) -> Direction {
        self.unit().direction()
    }

    /// What part this metric plays in the parity gate.
    ///
    /// The frozen rule of `TF-P02-GATE` — unchanged since 2026-08-24 — computes the per-model
    /// geometric mean over `tg256` **alone**, keeps `pp` out of every aggregation, and reads the
    /// per-cell floor against `tg256` only. `ADR-0003`'s amendment gives the reason `pp` is
    /// excluded a measured shape: the prompt phase had not reached plateau by pass 48 of a
    /// fifty-pass sweep, so it is an observation taken before the board settles.
    ///
    /// Written here as a property of the metric so that [`crate::record::GateGeomean`] can refuse a
    /// cell rather than a report remembering to leave it out. It states the frozen rule; it does
    /// not choose it.
    #[must_use]
    pub const fn gate_class(self) -> GateMetricClass {
        match self {
            Self::DecodeTokensPerSecond => GateMetricClass::GateMetric,
            Self::PromptTokensPerSecond => GateMetricClass::PrePlateauObservation,
            _ => GateMetricClass::OutsideTheGate,
        }
    }
}

/// What part a metric plays in the parity gate.
///
/// Three cases and no `Default`. It is a property of the metric, read off the inventory, and not a
/// flag a report sets beside a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GateMetricClass {
    /// `tg256`. The only metric the per-model geometric mean and the per-cell floor are read over.
    GateMetric,
    /// `pp`. Measured before the board reaches its plateau, reported beside the matrix, and part of
    /// no aggregation. `ADR-0003`'s amendment of 2026-08-24, P1.
    PrePlateauObservation,
    /// Everything else in the inventory: a real metric, and not one the parity gate decides on.
    OutsideTheGate,
}

impl GateMetricClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GateMetric => "gate-metric",
            Self::PrePlateauObservation => "pre-plateau-observation",
            Self::OutsideTheGate => "outside-the-gate",
        }
    }
}

impl fmt::Display for GateMetricClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl fmt::Display for MetricKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A duration in nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DurationNanos(u64);

impl DurationNanos {
    #[must_use]
    pub const fn new(nanos: u64) -> Self {
        Self(nanos)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for DurationNanos {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}ns", self.0)
    }
}

/// One part of the host path of a decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HostOverheadPart {
    SchedulerTick,
    Sampling,
    Constraints,
    Detokenization,
    Emission,
}

impl HostOverheadPart {
    pub const ALL: [Self; 5] = [
        Self::SchedulerTick,
        Self::Sampling,
        Self::Constraints,
        Self::Detokenization,
        Self::Emission,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SchedulerTick => "scheduler-tick",
            Self::Sampling => "sampling",
            Self::Constraints => "constraints",
            Self::Detokenization => "detokenization",
            Self::Emission => "emission",
        }
    }
}

impl fmt::Display for HostOverheadPart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The host path of one decode step, part by part.
///
/// `ARCH-BENCHMARKING` budgets this like a kernel, so it is a quantity rather than a note: with
/// the transactional layer on the measured path, a regression in scheduler tick or detokenization
/// has to be as visible as a regression in a matrix kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostStepOverhead {
    scheduler_tick: Recorded<DurationNanos>,
    sampling: Recorded<DurationNanos>,
    constraints: Recorded<DurationNanos>,
    detokenization: Recorded<DurationNanos>,
    emission: Recorded<DurationNanos>,
}

impl HostStepOverhead {
    #[must_use]
    pub const fn new(
        scheduler_tick: Recorded<DurationNanos>,
        sampling: Recorded<DurationNanos>,
        constraints: Recorded<DurationNanos>,
        detokenization: Recorded<DurationNanos>,
        emission: Recorded<DurationNanos>,
    ) -> Self {
        Self {
            scheduler_tick,
            sampling,
            constraints,
            detokenization,
            emission,
        }
    }

    #[must_use]
    pub const fn part(&self, part: HostOverheadPart) -> &Recorded<DurationNanos> {
        match part {
            HostOverheadPart::SchedulerTick => &self.scheduler_tick,
            HostOverheadPart::Sampling => &self.sampling,
            HostOverheadPart::Constraints => &self.constraints,
            HostOverheadPart::Detokenization => &self.detokenization,
            HostOverheadPart::Emission => &self.emission,
        }
    }

    /// The whole host path of the step.
    ///
    /// Refuses if any part was not measured, naming it. A sum over four of five parts is smaller
    /// than the overhead, and a budget compared against it would pass for the wrong reason.
    pub fn total(&self) -> TelemetryResult<DurationNanos> {
        let mut total: u64 = 0;
        for part in HostOverheadPart::ALL {
            match self.part(part).measured() {
                Some(duration) => total = total.saturating_add(duration.get()),
                None => return Err(TelemetryError::HostOverheadPartUnavailable { part }),
            }
        }
        Ok(DurationNanos::new(total))
    }
}

/// The durability a step commit was pinned to at admission.
///
/// `step-commit-latency` is not one number: an ephemeral commit and a replicated one differ by
/// orders of magnitude, and averaging them would hide whichever is rarer. The type is
/// `tenta-core-types`' — `TF-P02-016` made it the one definition, because a metric split by a
/// class this crate defined for itself would stop splitting the moment the two lists diverged.
pub use tenta_core_types::StepDurabilityClass;

/// `step-commit-latency` split the way the card asks for it: one figure per durability class.
///
/// Same shape as [`HostStepOverhead`], for the same reason — a dimension the architecture names is
/// a field, not a note beside a single number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCommitLatencyByDurability {
    ephemeral: Recorded<DurationNanos>,
    durable_local: Recorded<DurationNanos>,
    durable_replicated: Recorded<DurationNanos>,
}

impl StepCommitLatencyByDurability {
    #[must_use]
    pub const fn new(
        ephemeral: Recorded<DurationNanos>,
        durable_local: Recorded<DurationNanos>,
        durable_replicated: Recorded<DurationNanos>,
    ) -> Self {
        Self {
            ephemeral,
            durable_local,
            durable_replicated,
        }
    }

    #[must_use]
    pub const fn of(&self, class: StepDurabilityClass) -> &Recorded<DurationNanos> {
        match class {
            StepDurabilityClass::Ephemeral => &self.ephemeral,
            StepDurabilityClass::DurableLocal => &self.durable_local,
            StepDurabilityClass::DurableReplicated => &self.durable_replicated,
        }
    }
}

/// One shared-bandwidth domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandwidthDomainId(NonZeroU32);

/// One contention domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentionDomainId(NonZeroU32);

macro_rules! domain_identity {
    ($name:ident, $prefix:literal) => {
        impl $name {
            /// Builds the identity, refusing zero for the same reason `core-types` does: zero is
            /// what an unwritten field reads back as.
            pub fn new(raw: u32) -> TelemetryResult<Self> {
                match NonZeroU32::new(raw) {
                    Some(value) => Ok(Self(value)),
                    None => Err(TelemetryError::ZeroDomainIdentity),
                }
            }

            #[must_use]
            pub const fn get(self) -> u32 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}:{}", $prefix, self.0.get())
            }
        }
    };
}

domain_identity!(BandwidthDomainId, "bandwidth-domain");
domain_identity!(ContentionDomainId, "contention-domain");

/// A load reading attached to the domain it was read from.
///
/// `bandwidth-domain-load` and `contention-domain-contention` are per-domain quantities in
/// `ARCH-OBSERVABILITY`. Without the identity in the value, "per domain" is a name in a list; with
/// it, two readings from different domains cannot be added up by accident.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DomainLoad<D> {
    domain: D,
    load: Recorded<PercentBusy>,
}

/// The load of one shared-bandwidth domain.
pub type BandwidthDomainLoad = DomainLoad<BandwidthDomainId>;

/// The contention of one contention domain.
pub type ContentionDomainLoad = DomainLoad<ContentionDomainId>;

impl<D: Copy> DomainLoad<D> {
    #[must_use]
    pub const fn new(domain: D, load: Recorded<PercentBusy>) -> Self {
        Self { domain, load }
    }

    #[must_use]
    pub const fn domain(&self) -> D {
        self.domain
    }

    #[must_use]
    pub const fn load(&self) -> &Recorded<PercentBusy> {
        &self.load
    }
}
