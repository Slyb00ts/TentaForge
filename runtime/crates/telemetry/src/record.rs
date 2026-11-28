// =============================================================================
// File: record.rs
// Description: The measurement record: the conditions a number was taken under, the reduction it
//              was taken with, and the split between a gate result and a diagnostic observation
//              that no conversion crosses.
// Example: let result = GateResult::admit(measurement, &MeasurementProtocol::PARITY_GATE_SHORT)?;
// =============================================================================

use crate::environment::{EnvironmentLabel, EnvironmentRecord, HostEnvironment};
use crate::error::{CellField, ClauseFailure, StatisticKind, TelemetryError, TelemetryResult};
use crate::metrics::{Direction, GateMetricClass, MetricKind};
use crate::protocol::MeasurementProtocol;
use crate::reference::{FrozenReferenceBinary, ReferenceCell};
use crate::stats::{MeanStatistics, Reduction, ReductionKind};
use crate::trials::{AnswerAgreement, DeclaredWarmup};
use std::fmt;
use tenta_core_types::{CoreResult, PhysicalDeviceId, SchemaId};

/// The canonical name of this record schema.
///
/// The schema is versioned from its first day because this shape is meant to be cited by the
/// measurement cards of the phase, and a citation with no version is one nobody can check later.
/// The pair below is also the hash domain a signed or exported record would be separated by, which
/// is why it is spelled the way `core-types` spells a domain.
pub const MEASUREMENT_RECORD_SCHEMA_NAME: &str = "telemetry-measurement-record";

/// The version of this record schema. A field added to `Measurement` bumps it.
///
/// Version 2 is what the answer agreement cost: `TrialProvenance` gained
/// [`crate::trials::AnswerAgreement`], so every record renders one more field and the citation
/// carries `answers=`. The rule the crate states about itself is applied to the crate's own
/// change rather than excused, and `the_record_carries_exactly_the_fields_its_version_claims`
/// pins the field set so the next addition cannot slip through without this number moving.
///
/// Version 3 is what `TF-P02-037` cost: [`crate::environment::EnvironmentRecord`] gained a
/// mandatory [`HostEnvironment`] — kernel release, KFD ioctl minor, GPU firmware and the state of
/// the frozen-token recheck — so every record renders four more fields and the citation carries
/// them. The same rule applied to the same crate a second time.
///
/// Version 4 is what `TF-P02-038` cost: [`crate::environment::EnvironmentRecord`] gained board
/// power at the start and at the end of the cell, and its single temperature became the pair
/// `ADR-0003` P3 requires. Three fields where there was one. A `v1` record and a `v4` record are
/// not the same shape and the number says so.
///
/// Version 5 is what `ADR-0030` cost: [`HostEnvironment`] lost the state of the frozen-token recheck,
/// so every record renders one field fewer. Kernel release, KFD ioctl minor and GPU firmware stay as
/// observed provenance and render `unavailable(<reason>)` when the host did not report them; the
/// field set is unchanged, so that belongs to the same version.
pub const MEASUREMENT_RECORD_SCHEMA_VERSION: u32 = 5;

/// The schema identity of the measurement record.
pub fn measurement_record_schema() -> CoreResult<SchemaId> {
    SchemaId::new(
        MEASUREMENT_RECORD_SCHEMA_NAME,
        MEASUREMENT_RECORD_SCHEMA_VERSION,
    )
}

/// Which path the measurement went down.
///
/// `ARCH-BENCHMARKING` allows exactly one measured path — the one production traffic takes — and
/// makes anything else diagnostic. Which entry point *is* the production path in this phase is
/// settled by `TF-P02-001` and its `ADR-0004`: the one public entry of `tenta-serving`. There is no
/// `Default`, because a measurement whose path nobody recorded is the case this field exists to
/// catch.
///
/// ## Why the production variant cannot be named from outside
///
/// It used to be that a caller handed [`crate::trials::TrialSet::counted`] whichever variant it
/// liked. A harness that skipped the serving stack could therefore say `ProductionServing` and
/// build a [`GateResult`] out of a number the gate was never meant to see — the third channel
/// `TF-P02-005` did not close, named in `ADR-0004` point 7.
///
/// [`Self::ProductionServing`] carries `#[non_exhaustive]`, so **no crate but this one can write it
/// as an expression**: outside `tenta-telemetry` the name is a compile error, not a value. The one
/// way to obtain it is [`MeasuredPathToken`], and the intended way to obtain that is the
/// [`crate::production_serving_measured_path`] macro, which will not expand outside the serving
/// crate. Both of those refusals are the compiler's.
///
/// ## What the compiler does **not** refuse, said plainly (2026-08-22)
///
/// An earlier version of this note stopped at the paragraph above, and it was read as saying the
/// value cannot be obtained at all. It can. The macro expands in the *calling* crate, so whatever
/// it expands to is something a caller can also write by hand:
/// [`MeasuredPathToken::__production_for_crate`] takes the crate name as an ordinary argument, and
/// a crate that passes the literal `"tenta_serving"` compiles. The critic panel of 2026-08-22 did
/// exactly that, from a crate outside this workspace, and printed a full [`GateResult`].
///
/// There is no construction that closes that, because a `macro_rules!` mint has to call something
/// the caller could call. What closes it is that the hidden constructor is named **nowhere in this
/// tree** but this crate and `tenta-serving`, and that
/// `only_the_serving_crate_mints_the_production_path` reads every `.rs` file under the workspace
/// and fails if a third file names it. A crate outside this workspace is outside every rule this
/// workspace has; inside it, the name is swept for.
///
/// The route that was *not* covered until 2026-08-22, and now is: a **public function of an
/// entitled crate** that hands the token out. `tenta_serving::production_measured_path` was `pub`,
/// so every dependent of `tenta-serving` minted a production token in one line, and the sweep could
/// not see it because that name contains neither string it searched for. The same test now also
/// refuses any publicly reachable item outside this crate whose type hands a [`MeasuredPathToken`]
/// out, under any name.
///
/// ## What the sweep can and cannot see, exactly (2026-08-25, second pass)
///
/// The replacement written on 2026-08-22 was a substring match on the literal
/// `-> MeasuredPathToken` over lines *beginning* `pub fn ` — so the guarantee above held only for
/// one way of writing the door. The critic panel of 2026-08-24 named the gaps and each was
/// reproduced against that sweep: a return type on the next line, a `where` clause, a wrapper such
/// as `ServingResult<…>` or `Option<…>`, a fully qualified `tenta_telemetry::MeasuredPathToken`, a
/// type alias, and a method of a `pub trait`, whose declaration line starts with `fn`. The sweep no
/// longer reads lines: it strips comments and literals, resolves aliases within a file, and reads
/// item declarations — a `fn` by its return type, and any other publicly reachable item (a `const`,
/// a `static`, a `pub` field, a tuple-struct element) by its type. `pub(crate)`, `pub(super)` and
/// `pub(in …)` are not doors and are not reported.
///
/// **That list said four and the true number was five, corrected 2026-08-25.** The critic panel
/// wrote `impl From<CriticProbe> for MeasuredPathToken` into `tenta-serving` — which the orphan rule
/// allows — and every gate in the tree stayed green: `tenta-telemetry` 52 + 13, `tenta-serving` 69,
/// `only_the_serving_crate_mints_the_production_path` among them. A method of an `impl` block
/// carries no `pub`, so its visibility read as `None` and the one rescue was the body of a
/// `pub trait`, which an `impl` block is not; and its return type is written `Self`, so the match on
/// the type's name did not fire either. From a crate outside the workspace the panel then built an
/// admitted cell of `999.0 tokens/s` out of numbers it typed in.
///
/// The sweep now reads `impl` blocks: it resolves `Self` and `Self::Assoc` to what the block binds
/// them to, treats a method or an associated item of an `impl Trait for Type` as exactly as
/// reachable as the trait, and leaves a bare method of an inherent `impl` private. It also refuses a
/// tree it did not fully read — an unreadable directory or a file that is not UTF-8 is recorded and
/// fails the test rather than being passed over — and refuses a manifest under the swept root that
/// declares a `path` leading out of it.
///
/// Four things it still does not see, named so that nobody has to guess where the edge is. Each was
/// checked against the repaired sweep rather than carried over:
///
/// - a crate **outside this workspace**, which is outside every rule this workspace has. Two of the
///   three ways one could arrive are now closed: a workspace *member* outside the root is refused by
///   `cargo` itself, and a `path` dependency leading out of the root fails the sweep. What remains
///   is a registry or git dependency, and a crate this workspace does not compile at all;
/// - an item a **macro** expands to, because the text swept is what is written;
/// - a type **alias defined in another file** than the door that uses it. `Self` and `Self::Assoc`
///   are resolved, because an `impl` block binds them in the file it is written in; a `type` alias
///   at module scope in another file is not;
/// - a `pub use` **re-export**, deliberately: it can only re-export something already public where
///   it is defined, and every public definition in the workspace is swept.
///
/// `the_token_sweep_sees_the_shapes_that_walked_past_the_old_one` holds each of the covered shapes
/// as source — the five `impl` shapes among them — and fails if one stops being seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MeasuredPath {
    /// The same stack production traffic goes through, entered the same way.
    ///
    /// Not constructible outside this crate. See the type's own note for why, and
    /// [`MeasuredPathToken`] for the one door.
    #[non_exhaustive]
    ProductionServing,
    /// A harness that skips part of that stack. Useful for locating an operator regression and
    /// never quotable as an advantage.
    DiagnosticHarness,
    /// One of the two frozen `llama.cpp` builds `ADR-0003` names as the reference of a cell, run
    /// under the same protocol on the same card.
    ///
    /// **Not a third grade of our own number, and not a loophole in the two above.** `ADR-0005`
    /// §1 defines the measured path as one public entry of `tenta-serving` realising
    /// `ARCH-REQUEST-FLOW`, and §6 forbids a diagnostic harness result of ours from being entered
    /// into a cell of the gate matrix. Neither reaches a binary that is not ours and has no such
    /// entry to go through: `ADR-0003` requires the reference to be an external frozen build and
    /// names the flag it is selected with (`-dev Vulkan1`), so reading §1 onto it would make the
    /// reference — and therefore every ratio, and therefore the gate — unreachable.
    ///
    /// What keeps this from becoming the door §6 closes is that it cannot be written by name
    /// outside this crate and the only mint takes a
    /// [`crate::reference::FrozenReferenceBinary`], which exists only for a file whose SHA-256 is
    /// one of the two `ADR-0003` froze. A number of ours can never hold that digest, so it can
    /// never occupy the reference side of a ratio; and a reference number can never occupy the
    /// candidate side, which still requires the production token.
    #[non_exhaustive]
    ExternalFrozenReference,
}

impl MeasuredPath {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProductionServing => "production-serving",
            Self::DiagnosticHarness => "diagnostic-harness",
            Self::ExternalFrozenReference => "external-frozen-reference",
        }
    }
}

impl fmt::Display for MeasuredPath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The crate that owns the measured path, spelled the way `CARGO_CRATE_NAME` spells it.
///
/// One string, in one place. `ADR-0004` point 1 names the entry; this is that name in a form the
/// compiler can compare, and [`crate::production_serving_measured_path`] is what compares it.
pub const MEASURED_PATH_ENTRY_CRATE: &str = "tenta_serving";

/// Permission to say that a number came down the production serving path.
///
/// A token rather than an argument. `ADR-0004` point 7 puts it exactly: "the `path` parameter stops
/// being supplied by the caller and comes only from a token that only the `tenta-serving` entry can
/// issue". [`Self::diagnostic`] is public because declaring a harness result is nobody's privilege;
/// the production half has no public constructor at all, and the macro that reaches the hidden one
/// refuses to expand anywhere but the serving crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeasuredPathToken(MeasuredPath);

impl MeasuredPathToken {
    /// The token any caller may mint: this run went down a diagnostic harness.
    ///
    /// Public on purpose. A harness that cannot say what it is would either lie or say nothing, and
    /// `ADR-0004` point 10 makes saying nothing a refusal to publish rather than an assumption of
    /// the production path.
    #[must_use]
    pub const fn diagnostic() -> Self {
        Self(MeasuredPath::DiagnosticHarness)
    }

    /// The token for a run of one of the two frozen reference builds.
    ///
    /// Public, and the argument is what makes that safe: a [`FrozenReferenceBinary`] exists only
    /// for a file whose SHA-256 is one of the two digests `ADR-0003` froze, so the permission is
    /// granted by a fact about the executable that produced the trials rather than by a name the
    /// caller chose. Our own binary cannot hold either digest.
    #[must_use]
    pub(crate) const fn external_frozen_reference(_binary: &FrozenReferenceBinary) -> Self {
        Self(MeasuredPath::ExternalFrozenReference)
    }

    /// The path this token permits.
    #[must_use]
    pub const fn path(self) -> MeasuredPath {
        self.0
    }

    /// The production token, for this crate's own tests only.
    ///
    /// `pub(crate)`, so it is not a door: the sweep reports public items, and this one cannot be
    /// named from any other crate. It exists because [`crate::trials::TrialSet::counted`] takes a
    /// token rather than a [`MeasuredPath`], and this crate's tests have to be able to build the
    /// production case of every clause that keys on it.
    #[cfg(test)]
    pub(crate) const fn production_for_this_crate_s_tests() -> Self {
        Self(MeasuredPath::ProductionServing)
    }

    /// Not API. [`crate::production_serving_measured_path`] is the API.
    ///
    /// It takes the calling crate's name because the macro hands it `env!("CARGO_CRATE_NAME")`,
    /// which Cargo sets for the crate being compiled — so the check runs at the call site, in a
    /// `const` block, and a wrong name is a compilation error rather than a panic at run time.
    ///
    /// **The argument is an argument, and a caller can pass the literal.** That is not a bug this
    /// function can fix: the macro expands in the calling crate, so anything it expands to is
    /// writable by hand there. What stands guard is
    /// `only_the_serving_crate_mints_the_production_path`, which reads every `.rs` file under the
    /// workspace and fails when this name appears outside `tenta-telemetry` and `tenta-serving`.
    /// See [`MeasuredPath`]'s note for the whole shape of the guarantee and its limits.
    #[doc(hidden)]
    #[must_use]
    pub const fn __production_for_crate(crate_name: &str) -> Self {
        assert!(
            same_name(crate_name, MEASURED_PATH_ENTRY_CRATE),
            "only tenta-serving may mint a production-serving measured path (TF-P02-001, ADR-0004)"
        );
        Self(MeasuredPath::ProductionServing)
    }
}

/// Byte equality of two names, in a form `const` evaluation can run.
///
/// `str::eq` is not `const` on this toolchain, and the comparison has to happen while the constant
/// is being evaluated or the refusal would be a run-time panic instead of a compilation error.
///
/// The indexing is bounded by the loop's own condition — `index < left.len()` on the line above
/// each read, and the two lengths were shown equal before the loop — and `<[u8]>::get` is not
/// `const` on this toolchain, so there is no checked form of the read available here.
#[allow(clippy::indexing_slicing)]
const fn same_name(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    if left.len() != right.len() {
        return false;
    }
    let mut index = 0;
    while index < left.len() {
        if left[index] != right[index] {
            return false;
        }
        index += 1;
    }
    true
}

/// A context length in tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextTokens(u32);

impl ContextTokens {
    /// Builds the length, refusing zero: a cell of the matrix has a context.
    pub fn new(tokens: u32) -> TelemetryResult<Self> {
        if tokens == 0 {
            return Err(TelemetryError::ZeroContextLength);
        }
        Ok(Self(tokens))
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for ContextTokens {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// What was measured and on what.
///
/// The path and the metric are **not** here. They live on the trials, because a field a report
/// fills in next to a finished number can be filled in with anything: ten lines could re-declare a
/// diagnostic-harness number as a production one and the gate would have admitted it. Reading them
/// off the statistics means a production-path record can only exist if production-path runs were
/// handed in.
///
/// The card is a `PhysicalDeviceId` rather than a `DeviceId`: two adapters can lead to the same
/// silicon, and this project already has a measured difference between its two identical cards —
/// one of them faults every eighth run — so a number accounted against an adapter is a number
/// whose card is unknown.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasurementConditions {
    device: PhysicalDeviceId,
    model: EnvironmentLabel,
    context: ContextTokens,
}

impl MeasurementConditions {
    #[must_use]
    pub const fn new(
        device: PhysicalDeviceId,
        model: EnvironmentLabel,
        context: ContextTokens,
    ) -> Self {
        Self {
            device,
            model,
            context,
        }
    }

    /// The card the measurement was taken on. A number without it is not a complete record.
    #[must_use]
    pub const fn device(&self) -> PhysicalDeviceId {
        self.device
    }

    #[must_use]
    pub const fn model(&self) -> &EnvironmentLabel {
        &self.model
    }

    #[must_use]
    pub const fn context(&self) -> ContextTokens {
        self.context
    }
}

/// One measurement, complete: conditions, declared warm-up, reduction and environment.
///
/// The reduction is a positional parameter of the only constructor, so a measurement without a
/// declared reduction does not exist — not as a partially built value, not as a `Default`, and not
/// as a struct literal, because the fields are private.
///
/// ```compile_fail
/// use tenta_telemetry::environment::{
///     EnvironmentLabel, EnvironmentRecord, HostEnvironment, Recorded, UnavailableReason,
/// };
/// use tenta_telemetry::record::{ContextTokens, Measurement, MeasurementConditions};
/// use tenta_telemetry::trials::DeclaredWarmup;
/// use tenta_core_types::PhysicalDeviceId;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let conditions = MeasurementConditions::new(
///     PhysicalDeviceId::new(7)?,
///     EnvironmentLabel::new("bielik-7b")?,
///     ContextTokens::new(4096)?,
/// );
/// let environment = EnvironmentRecord::new(
///     HostEnvironment::new(
///         Recorded::Measured(EnvironmentLabel::new("6.12.0-fixture")?),
///         Recorded::Measured(23),
///         Recorded::Measured(3430),
///     ),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
///     Recorded::Unavailable(UnavailableReason::NoSensor),
///     Recorded::Unavailable(UnavailableReason::NoSensor),
///     Recorded::Unavailable(UnavailableReason::NoSensor),
///     Recorded::Unavailable(UnavailableReason::NoSensor),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
/// );
/// let measurement = Measurement::new(conditions, DeclaredWarmup::of(1), environment);
/// # Ok(())
/// # }
/// ```
///
/// And the host left out, which is the refusal `TF-P02-037` added: a measurement record without a
/// kernel release, a KFD ioctl minor and a firmware version is not constructible.
///
/// **Written as a type error rather than an arity error, on purpose.** A `compile_fail` doctest
/// passes on *any* compile error, so the earlier form — five arguments handed to a six-argument
/// constructor — would have gone on passing after a change that made the host a `Recorded` and
/// destroyed the contract, because five against six is still an arity error. This one supplies all
/// six and offers `Recorded::Unavailable` in the host position: it fails today because the host is
/// not optional, and the day somebody makes it optional this doctest compiles and the test suite
/// says so.
///
/// ```compile_fail
/// use tenta_telemetry::environment::{EnvironmentRecord, Recorded, UnavailableReason};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let environment = EnvironmentRecord::new(
///     Recorded::Unavailable(UnavailableReason::NotCollected),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
///     Recorded::Unavailable(UnavailableReason::NoSensor),
///     Recorded::Unavailable(UnavailableReason::NotCollected),
/// );
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    conditions: MeasurementConditions,
    warmup: DeclaredWarmup,
    reduction: Reduction,
    environment: EnvironmentRecord,
}

impl Measurement {
    /// Builds the record. Every part is required; there is no builder that can be finished without
    /// one of them.
    #[must_use]
    pub const fn new(
        conditions: MeasurementConditions,
        warmup: DeclaredWarmup,
        reduction: Reduction,
        environment: EnvironmentRecord,
    ) -> Self {
        Self {
            conditions,
            warmup,
            reduction,
            environment,
        }
    }

    #[must_use]
    pub const fn conditions(&self) -> &MeasurementConditions {
        &self.conditions
    }

    /// How many trials were declared warm-up in advance. Separate from the counted trials, and
    /// their values are not stored anywhere.
    #[must_use]
    pub const fn declared_warmup(&self) -> DeclaredWarmup {
        self.warmup
    }

    #[must_use]
    pub const fn reduction(&self) -> &Reduction {
        &self.reduction
    }

    #[must_use]
    pub const fn environment(&self) -> &EnvironmentRecord {
        &self.environment
    }

    /// The kernel release, KFD ioctl minor and firmware this number was produced under.
    #[must_use]
    pub const fn host(&self) -> &HostEnvironment {
        self.environment.host()
    }

    /// The path the runs went down, read off the trials rather than declared beside them.
    #[must_use]
    pub const fn path(&self) -> MeasuredPath {
        self.reduction.provenance().path()
    }

    /// What the runs measured, read off the trials.
    #[must_use]
    pub const fn metric(&self) -> MetricKind {
        self.reduction.provenance().metric()
    }

    /// How many counted runs were made and then left out of the statistic.
    ///
    /// A subtraction over what the trial set was told, not a constant. Anything above zero is a
    /// discard after the fact and the gate refuses the record. The type cannot make a caller
    /// truthful about runs it never mentioned; it can make the discard representable, refusable
    /// and printed, which is what the previous hard-coded zero was not.
    #[must_use]
    pub const fn discarded_after_the_fact(&self) -> u32 {
        self.reduction.provenance().discarded_after_the_fact()
    }

    /// Whether the trials behind this number were shown to have answered the same.
    #[must_use]
    pub const fn answers(&self) -> AnswerAgreement {
        self.reduction.provenance().answers()
    }
}

/// What a number may be quoted as.
///
/// This is derived from the type holding the record, never set by a caller. It is here so that an
/// aggregate can carry it too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ResultClass {
    GateGrade,
    Diagnostic,
    /// A cell of one of the two frozen external builds: the denominator of a ratio and never its
    /// numerator, and never a cell of our own matrix.
    FrozenReferenceOracle,
}

impl ResultClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GateGrade => "gate",
            Self::Diagnostic => "diagnostic",
            Self::FrozenReferenceOracle => "frozen-reference",
        }
    }
}

impl fmt::Display for ResultClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::GateResult {}
    impl Sealed for super::DiagnosticObservation {}
    impl Sealed for crate::reference::ReferenceCell {}
}

/// Something that may be reported. Sealed: the two classes below are the only ones, and nobody
/// outside this crate can add a third that answers `GateGrade`.
pub trait Reported: sealed::Sealed {
    /// The class of every value of this type. A constant of the type, not a field of the value.
    const CLASS: ResultClass;

    fn measurement(&self) -> &Measurement;

    /// The measurement profile this number was admitted under, when it was admitted under one.
    ///
    /// A diagnostic observation is admitted under no profile and answers `None`; a gate cell
    /// answers the identifier `ADR-0003` requires recorded with it. The citation prints whichever
    /// it is, so a quoted number states its instrument instead of leaving the reader to assume the
    /// current one.
    fn protocol_profile(&self) -> Option<&'static str> {
        None
    }

    /// The one-line form in which a number may be quoted.
    ///
    /// It carries the reduction, the trial count, the card, the path and the class, because the
    /// whole reason this crate exists is that a number quoted without them has been quoted twice
    /// in this project and withdrawn twice.
    #[must_use]
    fn citation(&self) -> String {
        let measurement = self.measurement();
        let conditions = measurement.conditions();
        let interval = match measurement.reduction().mean_statistics() {
            Some(statistics) => format!(
                " ci95=±{:.4}(t={},df={}) cv={:.4}",
                statistics.interval().half_width(),
                statistics.interval().t(),
                statistics.interval().degrees_of_freedom(),
                statistics.coefficient_of_variation()
            ),
            None => String::new(),
        };
        format!(
            "{:.4} {} {}{} {} on {} model={} context={} metric={} path={} protocol={} warmup={} \
             discarded-after-the-fact={} answers={} {}",
            measurement.reduction().value(),
            measurement.metric().unit(),
            measurement.reduction(),
            interval,
            Self::CLASS,
            conditions.device(),
            conditions.model(),
            conditions.context(),
            measurement.metric(),
            measurement.path(),
            self.protocol_profile().unwrap_or("none"),
            measurement.declared_warmup().get(),
            measurement.discarded_after_the_fact(),
            measurement.answers(),
            measurement.host(),
        )
    }
}

/// A measurement that met the gate profile.
///
/// The only way to build one is `admit`, which checks every clause of the profile. There is no
/// other constructor, no `From`, no field to set and no flag to raise.
/// A measurement that met the gate profile, **and the profile it met**.
///
/// The profile used to be an argument of `admit` that was checked and dropped. `ADR-0003` as
/// amended 2026-08-24 makes the identifier part of the cell — "a matrix taken under profile `v1`
/// is not comparable with a matrix taken under profile `v2`; the profile identifier is recorded
/// together with every cell" — and without it a `v2` candidate and a `v1` reference on one host
/// build a [`CellRatio`] in silence, which is the one axis of comparability this crate did not
/// model. Now it is stored, printed in the citation, and compared when two cells meet.
#[derive(Clone, Debug, PartialEq)]
pub struct GateResult {
    measurement: Measurement,
    protocol: MeasurementProtocol,
}

impl GateResult {
    /// Admits a measurement as a gate result, or refuses with the clause it failed.
    ///
    /// The clauses are `ADR-0003` read out in order: the production path, the arithmetic mean,
    /// nothing discarded after the fact, every trial having answered the same, the profile's trial
    /// count, a warm-up declared in advance, a context that is a cell of the gate matrix, and the
    /// bound on variation.
    pub fn admit(
        measurement: Measurement,
        protocol: &MeasurementProtocol,
    ) -> TelemetryResult<Self> {
        let path = measurement.path();
        if path != MeasuredPath::ProductionServing {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::MeasuredPathIsNotProduction { path },
            ));
        }
        let Some(statistics) = measurement.reduction().mean_statistics() else {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReductionIsNotTheMean {
                    reduction: measurement.reduction().kind(),
                },
            ));
        };
        let provenance = statistics.provenance();
        if provenance.discarded_after_the_fact() > 0 {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::TrialsDiscardedAfterTheFact {
                    attempted: provenance.attempted(),
                    counted: provenance.counted(),
                },
            ));
        }
        let agreement = provenance.answers();
        if agreement != AnswerAgreement::Checked {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::TrialsDidNotAgree { agreement },
            ));
        }
        if statistics.trials() < protocol.counted_trials() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::TooFewCountedTrials {
                    required: protocol.counted_trials(),
                    counted: statistics.trials(),
                },
            ));
        }
        let declared = measurement.declared_warmup().get();
        if declared < protocol.minimum_declared_warmup() {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::WarmupNotDeclared {
                    required: protocol.minimum_declared_warmup(),
                    declared,
                },
            ));
        }
        let context = measurement.conditions().context();
        if !protocol.is_gate_matrix_context(context.get()) {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ContextOutsideGateMatrix {
                    context,
                    matrix: protocol.gate_matrix_contexts(),
                },
            ));
        }
        // Gate-only, and deliberately not in `EnvironmentRecord::new`. A profile may require a
        // field of the environment; a `DiagnosticObservation` of the same measurement is still
        // constructible, because a machine with no sensor answering `Unavailable(NoSensor)` is
        // telling the truth and a gate cell that quotes a number without it is not.
        if let Some(field) = measurement
            .environment()
            .first_missing(protocol.required_environment_fields())
        {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::EnvironmentFieldMissingForGate { field },
            ));
        }
        let observed = statistics.coefficient_of_variation();
        // Written as "within the bound" rather than "above" it. `observed` is finite by
        // construction, but a comparison that has to be false to pass is one a `NaN` satisfies.
        let within_bound = observed <= protocol.maximum_variation();
        if !within_bound {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::VariationAboveThreshold {
                    observed,
                    threshold: protocol.maximum_variation(),
                },
            ));
        }
        Ok(Self {
            measurement,
            protocol: *protocol,
        })
    }

    /// The measurement profile this cell was admitted under, carried with it.
    #[must_use]
    pub const fn protocol(&self) -> &MeasurementProtocol {
        &self.protocol
    }
}

impl Reported for GateResult {
    const CLASS: ResultClass = ResultClass::GateGrade;

    fn measurement(&self) -> &Measurement {
        &self.measurement
    }

    fn protocol_profile(&self) -> Option<&'static str> {
        Some(self.protocol.profile())
    }
}

/// A measurement that is an observation and nothing more.
///
/// There is no method here, and no trait implementation anywhere in the crate, that produces a
/// `GateResult` from one of these. Raising a diagnostic number to a gate number is not a
/// permission this crate withholds; it is an operation that does not exist.
///
/// ```compile_fail
/// use tenta_telemetry::record::{DiagnosticObservation, GateResult};
///
/// fn promote(observation: DiagnosticObservation) -> GateResult {
///     observation.into()
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DiagnosticObservation(Measurement);

impl DiagnosticObservation {
    /// Records the measurement as an observation. Always possible: an observation makes no claim.
    #[must_use]
    pub const fn of(measurement: Measurement) -> Self {
        Self(measurement)
    }
}

impl Reported for DiagnosticObservation {
    const CLASS: ResultClass = ResultClass::Diagnostic;

    fn measurement(&self) -> &Measurement {
        &self.0
    }
}

/// Several records of the **same measured quantity** combined into one number.
///
/// The combination is generic over one `Reported` type, so a slice cannot hold a gate result and a
/// diagnostic observation at once — that mixture is refused by the compiler rather than by a check.
/// Within one class, mixing reductions, metrics or cards is refused as a value naming what
/// differed and where.
///
/// This is **not** the gate quantity of `ADR-0003`. That one is a geometric mean of per-cell
/// *ratios* against a named frozen reference, and it lives in [`GateGeomean`] over [`CellRatio`].
/// This type folds absolute values — tokens per second, not a speed-up — and is what a report uses
/// when it wants one number over several cells of one model on one side of the comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct Aggregate {
    class: ResultClass,
    reduction: ReductionKind,
    metric: MetricKind,
    model: EnvironmentLabel,
    device: PhysicalDeviceId,
    cells: u32,
    value: f64,
}

impl Aggregate {
    /// The geometric mean over the records' reported absolute values.
    ///
    /// One side of the comparison only. For the ratio the gate is decided on, see [`GateGeomean`].
    pub fn geometric_mean<R: Reported>(records: &[R]) -> TelemetryResult<Self> {
        let Some(first) = records.first() else {
            return Err(TelemetryError::NothingToAggregate);
        };
        let reduction = first.measurement().reduction().kind();
        let metric = first.measurement().metric();
        let model = first.measurement().conditions().model().clone();
        let device = first.measurement().conditions().device();

        let mut logarithms = 0.0_f64;
        for (at, record) in records.iter().enumerate() {
            let measurement = record.measurement();
            let found = measurement.reduction().kind();
            if found != reduction {
                return Err(TelemetryError::ReductionMismatch {
                    expected: reduction,
                    found,
                    at,
                });
            }
            let found = measurement.metric();
            if found != metric {
                return Err(TelemetryError::MetricMismatch {
                    expected: metric,
                    found,
                    at,
                });
            }
            let found = measurement.conditions().model();
            if found != &model {
                return Err(TelemetryError::ModelMismatch {
                    expected: model,
                    found: found.clone(),
                    at,
                });
            }
            let found = measurement.conditions().device();
            if found != device {
                return Err(TelemetryError::DeviceMismatch {
                    expected: device,
                    found,
                    at,
                });
            }
            logarithms += measurement.reduction().value().ln();
        }
        let cells = u32::try_from(records.len()).unwrap_or(u32::MAX);
        Ok(Self {
            class: R::CLASS,
            reduction,
            metric,
            model,
            device,
            cells,
            value: (logarithms / f64::from(cells)).exp(),
        })
    }

    #[must_use]
    pub const fn class(&self) -> ResultClass {
        self.class
    }

    #[must_use]
    pub const fn reduction(&self) -> ReductionKind {
        self.reduction
    }

    #[must_use]
    pub const fn metric(&self) -> MetricKind {
        self.metric
    }

    /// The model whose cells these are. `ADR-0003` computes the geometric mean per model.
    #[must_use]
    pub const fn model(&self) -> &EnvironmentLabel {
        &self.model
    }

    #[must_use]
    pub const fn device(&self) -> PhysicalDeviceId {
        self.device
    }

    #[must_use]
    pub const fn cells(&self) -> u32 {
        self.cells
    }

    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }
}

impl fmt::Display for Aggregate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:.4} {} geomean of {} cells of {}, {} {} on {}",
            self.value,
            self.metric.unit(),
            self.cells,
            self.model,
            self.reduction,
            self.class,
            self.device
        )
    }
}

/// Which of the two frozen references a cell was compared against.
///
/// `ADR-0003`: "the reference of a cell is the faster of the two frozen references
/// (`build-clean`, `build-tuned`) measured with the same protocol… The choice is per cell and has
/// to be recorded together with the result." Recorded means carried in the value, so there is no
/// constructor of a ratio that does not name one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FrozenReference {
    BuildClean,
    BuildTuned,
}

impl FrozenReference {
    pub const ALL: [Self; 2] = [Self::BuildClean, Self::BuildTuned];

    /// The reference of a cell, chosen between the two frozen builds.
    ///
    /// `ADR-0003` says "the reference of a cell is the **faster** of the two frozen references",
    /// and said nothing about equal means — which is not hypothetical: Bielik 11B / `4096` /
    /// `tg256` had both frozen references on `69.860`. The amendment of 2026-08-25 closes it:
    ///
    /// 1. the faster mean wins, in the direction the metric improves;
    /// 2. **at equal means, the narrower 95% Student interval wins** — at equal means the better
    ///    oracle is the one that measured more precisely, so the cell built on it says more;
    /// 3. at equal intervals, the **lexicographically smaller identifier** wins — arbitrary,
    ///    deterministic, and written down in advance so the last possible tie does not leave the
    ///    choice to whoever is holding the report.
    ///
    /// Two references that are not two readings of one cell are refused rather than ranked.
    pub fn faster_of(
        clean: &ReferenceCell,
        tuned: &ReferenceCell,
    ) -> TelemetryResult<(Self, MeanStatistics, ReferenceChoice)> {
        let left = clean.measurement();
        let right = tuned.measurement();
        for (field, same) in [
            (CellField::Metric, left.metric() == right.metric()),
            (
                CellField::Model,
                left.conditions().model() == right.conditions().model(),
            ),
            (
                CellField::Context,
                left.conditions().context() == right.conditions().context(),
            ),
            (
                CellField::Protocol,
                clean.protocol().profile() == tuned.protocol().profile(),
            ),
        ] {
            if !same {
                return Err(TelemetryError::ReferencesAreNotComparable { field });
            }
        }
        let (Some(clean_statistics), Some(tuned_statistics)) = (
            left.reduction().mean_statistics(),
            right.reduction().mean_statistics(),
        ) else {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReductionIsNotTheMean {
                    reduction: left.reduction().kind(),
                },
            ));
        };
        let faster = match left.metric().direction() {
            Direction::LargerIsBetter => clean_statistics.mean() > tuned_statistics.mean(),
            Direction::SmallerIsBetter => clean_statistics.mean() < tuned_statistics.mean(),
        };
        if faster {
            return Ok((
                Self::BuildClean,
                *clean_statistics,
                ReferenceChoice::FasterMean,
            ));
        }
        // Not `<`: the remaining cases are "tuned is faster" and "the two are equal", and only the
        // second one reaches the tie-break below.
        let equal_means = clean_statistics
            .mean()
            .to_bits()
            .eq(&tuned_statistics.mean().to_bits())
            || (clean_statistics.mean() - tuned_statistics.mean()).abs() == 0.0;
        if !equal_means {
            return Ok((
                Self::BuildTuned,
                *tuned_statistics,
                ReferenceChoice::FasterMean,
            ));
        }
        let clean_width = clean_statistics.interval().half_width();
        let tuned_width = tuned_statistics.interval().half_width();
        if clean_width < tuned_width {
            return Ok((
                Self::BuildClean,
                *clean_statistics,
                ReferenceChoice::NarrowerInterval,
            ));
        }
        if tuned_width < clean_width {
            return Ok((
                Self::BuildTuned,
                *tuned_statistics,
                ReferenceChoice::NarrowerInterval,
            ));
        }
        // The last tie, decided by the identifiers themselves so that nothing is left to the
        // reader. `build-clean` sorts before `build-tuned`.
        if Self::BuildClean.as_str() <= Self::BuildTuned.as_str() {
            Ok((
                Self::BuildClean,
                *clean_statistics,
                ReferenceChoice::SmallerIdentifier,
            ))
        } else {
            Ok((
                Self::BuildTuned,
                *tuned_statistics,
                ReferenceChoice::SmallerIdentifier,
            ))
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BuildClean => "build-clean",
            Self::BuildTuned => "build-tuned",
        }
    }
}

/// Which clause of the reference rule decided this cell's reference.
///
/// `ADR-0005` §1a consequence 3 requires the choice to be recorded per cell together with its
/// justification, and "the faster of the two" is three clauses rather than one since the amendment
/// of 2026-08-25. A report that prints only the winner cannot say whether the two builds were
/// separated by their means or by a tie-break, and those are different facts about the cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReferenceChoice {
    /// One build's mean was better in the direction the metric improves.
    FasterMean,
    /// Equal means, and the narrower 95% Student interval won.
    NarrowerInterval,
    /// Equal means and equal intervals; the lexicographically smaller identifier won.
    SmallerIdentifier,
}

impl ReferenceChoice {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FasterMean => "faster-mean",
            Self::NarrowerInterval => "narrower-interval",
            Self::SmallerIdentifier => "smaller-identifier",
        }
    }
}

impl fmt::Display for ReferenceChoice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl fmt::Display for FrozenReference {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Refuses a pair that is not one candidate and one reference.
///
/// `ADR-0005` §1a consequence 1, written as a function rather than as an assumption: "two
/// `ProductionServing` sides are not a gate ratio; two `ExternalFrozenReference` sides are not
/// either. `CellRatio` has to refuse it with a refusal-path test of its own, not assume the caller
/// hands in one of each."
pub(crate) fn one_side_of_each_kind(
    candidate: MeasuredPath,
    reference: MeasuredPath,
) -> TelemetryResult<()> {
    if candidate != MeasuredPath::ProductionServing {
        return Err(TelemetryError::NotGateGrade(
            ClauseFailure::MeasuredPathIsNotProduction { path: candidate },
        ));
    }
    if reference != MeasuredPath::ExternalFrozenReference {
        return Err(TelemetryError::NotGateGrade(
            ClauseFailure::MeasuredPathIsNotAFrozenReference { path: reference },
        ));
    }
    Ok(())
}

/// One cell of the gate matrix as a ratio of two means, with the reference it was taken against.
///
/// `ADR-0003`: "**the ratio is taken from the means**, not from the best runs of either side. With
/// the ratio, the interval of both sides is reported, so it is visible whether the difference
/// exceeds the noise."
///
/// Both sides are `GateResult`s, so both have already been through every clause of the profile:
/// production path, arithmetic mean, ten counted trials, nothing discarded, trials that answered
/// the same, a matrix context and `CV` within bound. A ratio therefore cannot be built out of a
/// best-of-N, out of a diagnostic observation, or out of a cell the gate would not have counted.
#[derive(Clone, Debug, PartialEq)]
pub struct CellRatio {
    metric: MetricKind,
    model: EnvironmentLabel,
    device: PhysicalDeviceId,
    context: ContextTokens,
    /// The profile both sides were admitted under. Both, because a ratio whose sides disagree on it
    /// does not come into existence.
    protocol: &'static str,
    /// The warm-up both sides declared. Same reason.
    declared_warmup: DeclaredWarmup,
    reference_build: FrozenReference,
    candidate: MeanStatistics,
    reference: MeanStatistics,
    ratio: f64,
}

impl CellRatio {
    /// Divides the candidate's mean by the reference's, refusing two measurements that are not the
    /// same cell.
    ///
    /// Which of the two frozen references was measured is **read off the reference cell**, which
    /// read it off the digest of the binary that produced its trials. It used to be a parameter,
    /// and a parameter is a place a report can name a build it did not run.
    ///
    /// The two sides are two types, so neither can stand in the other's position. A gate cell of
    /// ours cannot be its own reference:
    ///
    /// ```compile_fail
    /// use tenta_telemetry::record::{CellRatio, GateResult};
    /// use tenta_telemetry::error::TelemetryResult;
    ///
    /// // No value is built here on purpose: a `GateResult` needs a production token that cannot
    /// // be minted from a doctest, so this says what it means to say — that the *type* is
    /// // refused — rather than failing for want of a constructor.
    /// fn ratio(candidate: &GateResult) -> TelemetryResult<CellRatio> {
    ///     CellRatio::of(candidate, candidate)
    /// }
    /// ```
    ///
    /// And a reference cell cannot be the candidate:
    ///
    /// ```compile_fail
    /// use tenta_telemetry::record::CellRatio;
    /// use tenta_telemetry::reference::ReferenceCell;
    /// use tenta_telemetry::error::TelemetryResult;
    ///
    /// fn ratio(reference: &ReferenceCell) -> TelemetryResult<CellRatio> {
    ///     CellRatio::of(reference, reference)
    /// }
    /// ```
    ///
    /// The two sides' host software versions are provenance and are not compared (ADR-0030).
    pub fn of(candidate: &GateResult, reference: &ReferenceCell) -> TelemetryResult<Self> {
        let reference_build = reference.build();
        let left = candidate.measurement();
        let right = reference.measurement();
        // `ADR-0005` §1a consequence 1: exactly one side of each kind. The two types already make
        // the ordinary mistake unrepresentable — the `compile_fail` doctests above hold that — and
        // this is the same rule read off the values, so that a cell admitted through some future
        // constructor cannot arrive carrying the wrong label and divide anyway.
        one_side_of_each_kind(left.path(), right.path())?;
        if left.metric() != right.metric() {
            return Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Metric,
            });
        }
        if left.conditions().model() != right.conditions().model() {
            return Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Model,
            });
        }
        if left.conditions().device() != right.conditions().device() {
            return Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Device,
            });
        }
        if left.conditions().context() != right.conditions().context() {
            return Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Context,
            });
        }
        // The instrument, which is not a property of the cell but of how the cell was taken.
        // `ADR-0003` as amended 2026-08-24 forbids a `v1` matrix and a `v2` matrix meeting, and
        // the two profiles differ in their declared warm-up, so a candidate taken under a plateau
        // warm-up and a reference taken with `--warmup 1` on the same host would otherwise divide
        // cleanly into a ratio nothing marks.
        if candidate.protocol().profile() != reference.protocol().profile() {
            return Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::Protocol,
            });
        }
        // And the warm-up each side actually declared, which the profile only bounds from below: a
        // profile whose minimum is one admits a cell that declared one and a cell that declared
        // twenty, and those two cells measured two different machines.
        if left.declared_warmup() != right.declared_warmup() {
            return Err(TelemetryError::ReferenceIsNotTheSameCell {
                field: CellField::DeclaredWarmup,
            });
        }
        let (Some(candidate_statistics), Some(reference_statistics)) = (
            left.reduction().mean_statistics(),
            right.reduction().mean_statistics(),
        ) else {
            return Err(TelemetryError::NotGateGrade(
                ClauseFailure::ReductionIsNotTheMean {
                    reduction: left.reduction().kind(),
                },
            ));
        };
        let ratio = candidate_statistics.mean() / reference_statistics.mean();
        if !ratio.is_finite() {
            return Err(TelemetryError::StatisticIsNotFinite {
                statistic: StatisticKind::Mean,
                value: ratio,
            });
        }
        Ok(Self {
            metric: left.metric(),
            model: left.conditions().model().clone(),
            device: left.conditions().device(),
            context: left.conditions().context(),
            protocol: candidate.protocol().profile(),
            declared_warmup: left.declared_warmup(),
            reference_build,
            candidate: *candidate_statistics,
            reference: *reference_statistics,
            ratio,
        })
    }

    #[must_use]
    pub const fn metric(&self) -> MetricKind {
        self.metric
    }

    #[must_use]
    pub const fn model(&self) -> &EnvironmentLabel {
        &self.model
    }

    #[must_use]
    pub const fn device(&self) -> PhysicalDeviceId {
        self.device
    }

    #[must_use]
    pub const fn context(&self) -> ContextTokens {
        self.context
    }

    /// The measurement profile both sides of this ratio were admitted under.
    #[must_use]
    pub const fn protocol(&self) -> &'static str {
        self.protocol
    }

    /// The warm-up both sides of this ratio declared in advance.
    #[must_use]
    pub const fn declared_warmup(&self) -> DeclaredWarmup {
        self.declared_warmup
    }

    /// Which frozen reference this cell was compared against. Recorded with the result, as the
    /// document requires, rather than agreed on somewhere else.
    #[must_use]
    pub const fn reference_build(&self) -> FrozenReference {
        self.reference_build
    }

    #[must_use]
    pub const fn candidate(&self) -> &MeanStatistics {
        &self.candidate
    }

    #[must_use]
    pub const fn reference(&self) -> &MeanStatistics {
        &self.reference
    }

    /// The ratio of the two means. Above one means the candidate is faster for a
    /// larger-is-better metric.
    #[must_use]
    pub const fn ratio(&self) -> f64 {
        self.ratio
    }
}

impl fmt::Display for CellRatio {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:.4}x {} context={} against {} \
             (candidate {:.4}±{:.4}, reference {:.4}±{:.4}) metric={} protocol={} warmup={} on {}",
            self.ratio,
            self.model,
            self.context,
            self.reference_build,
            self.candidate.mean(),
            self.candidate.interval().half_width(),
            self.reference.mean(),
            self.reference.interval().half_width(),
            self.metric,
            self.protocol,
            self.declared_warmup.get(),
            self.device
        )
    }
}

/// The gate quantity of `ADR-0003`: the geometric mean of one model's cell ratios.
///
/// "The geometric mean per model is taken over the cells of the gate matrix." Every cell is a
/// [`CellRatio`], so every one of them is a ratio of means against a named frozen reference, and
/// the mean is over ratios rather than over absolute numbers. A context appears once: a repeated
/// context is refused rather than counted twice.
#[derive(Clone, Debug, PartialEq)]
pub struct GateGeomean {
    metric: MetricKind,
    model: EnvironmentLabel,
    device: PhysicalDeviceId,
    cells: u32,
    lowest_cell: f64,
    value: f64,
}

impl GateGeomean {
    /// Folds the cells of one model into the gate's per-model number.
    pub fn over(cells: &[CellRatio]) -> TelemetryResult<Self> {
        let Some(first) = cells.first() else {
            return Err(TelemetryError::NothingToAggregate);
        };
        let metric = first.metric();
        let model = first.model().clone();
        let device = first.device();

        let mut seen: Vec<ContextTokens> = Vec::with_capacity(cells.len());
        let mut logarithms = 0.0_f64;
        let mut lowest_cell = f64::INFINITY;
        for (at, cell) in cells.iter().enumerate() {
            // The frozen rule aggregates over `tg256` and nothing else, and keeps `pp` out of every
            // aggregation. Read off the metric rather than remembered by the caller: a `pp` cell is
            // a real measured cell, and this is the only place it must not reach.
            let class = cell.metric().gate_class();
            if class != GateMetricClass::GateMetric {
                return Err(TelemetryError::MetricIsNotTheGateMetric {
                    metric: cell.metric(),
                    class,
                    at,
                });
            }
            if cell.metric() != metric {
                return Err(TelemetryError::MetricMismatch {
                    expected: metric,
                    found: cell.metric(),
                    at,
                });
            }
            if cell.model() != &model {
                return Err(TelemetryError::ModelMismatch {
                    expected: model,
                    found: cell.model().clone(),
                    at,
                });
            }
            if cell.device() != device {
                return Err(TelemetryError::DeviceMismatch {
                    expected: device,
                    found: cell.device(),
                    at,
                });
            }
            // One matrix, one instrument. A `v1` cell beside a `v2` cell is two matrices.
            if cell.protocol() != first.protocol() {
                return Err(TelemetryError::ReferenceIsNotTheSameCell {
                    field: CellField::Protocol,
                });
            }
            if seen.contains(&cell.context()) {
                return Err(TelemetryError::DuplicateGateMatrixCell {
                    context: cell.context(),
                    at,
                });
            }
            seen.push(cell.context());
            logarithms += cell.ratio().ln();
            lowest_cell = lowest_cell.min(cell.ratio());
        }
        let count = u32::try_from(cells.len()).unwrap_or(u32::MAX);
        let value = (logarithms / f64::from(count)).exp();
        if !value.is_finite() || !lowest_cell.is_finite() {
            return Err(TelemetryError::StatisticIsNotFinite {
                statistic: StatisticKind::Mean,
                value,
            });
        }
        Ok(Self {
            metric,
            model,
            device,
            cells: count,
            lowest_cell,
            value,
        })
    }

    #[must_use]
    pub const fn metric(&self) -> MetricKind {
        self.metric
    }

    #[must_use]
    pub const fn model(&self) -> &EnvironmentLabel {
        &self.model
    }

    #[must_use]
    pub const fn device(&self) -> PhysicalDeviceId {
        self.device
    }

    #[must_use]
    pub const fn cells(&self) -> u32 {
        self.cells
    }

    /// The weakest cell of the model, which the roadmap's per-scenario floor is read against. The
    /// floor itself is not this crate's number and is not applied here.
    #[must_use]
    pub const fn lowest_cell(&self) -> f64 {
        self.lowest_cell
    }

    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }
}

impl fmt::Display for GateGeomean {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:.4}x geomean of {} ratio cells of {}, lowest cell {:.4}x, metric={} on {}",
            self.value, self.cells, self.model, self.lowest_cell, self.metric, self.device
        )
    }
}

/// One position of a sweep: which model's cell, at which context, was taken there.
///
/// `ADR-0003` P2 makes the order part of the profile, not a note beside the matrix: the same
/// unchanged cell re-taken **out of order** moved `3.6%`, while a whole nine-cell sweep re-taken in
/// the **same** order moved at most `0.36%` on `tg256`. The order is therefore a recorded property
/// of a matrix and two matrices taken in different orders are not a comparison.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SweepPosition {
    model: EnvironmentLabel,
    context: ContextTokens,
}

impl SweepPosition {
    #[must_use]
    pub const fn of(model: EnvironmentLabel, context: ContextTokens) -> Self {
        Self { model, context }
    }

    #[must_use]
    pub const fn model(&self) -> &EnvironmentLabel {
        &self.model
    }

    #[must_use]
    pub const fn context(&self) -> ContextTokens {
        self.context
    }
}

impl fmt::Display for SweepPosition {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.model, self.context)
    }
}

/// The order one sweep's cells were taken in, recorded with the matrix.
///
/// A cell appears once: a repeated position would make "the order" ambiguous about which of the two
/// readings the other side has to line up with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SweepOrder(Vec<SweepPosition>);

impl SweepOrder {
    /// Records the order, refusing an empty one and a repeated position.
    pub fn taken(positions: &[SweepPosition]) -> TelemetryResult<Self> {
        if positions.is_empty() {
            return Err(TelemetryError::EmptySweepOrder);
        }
        for (at, position) in positions.iter().enumerate() {
            let seen = positions.iter().take(at).any(|earlier| earlier == position);
            if seen {
                return Err(TelemetryError::DuplicateSweepPosition { at });
            }
        }
        Ok(Self(positions.to_vec()))
    }

    #[must_use]
    pub fn positions(&self) -> &[SweepPosition] {
        &self.0
    }

    /// Refuses two sweeps that were not taken in the same order, naming the first position at which
    /// they diverge.
    ///
    /// **A refusal and not a warning.** `ADR-0003` P2: "a matrix taken in a different order from
    /// the one it is compared with **is not a comparison** and does not enter the gate's verdict."
    /// The whole thermal argument for the order rests on the two sides walking the same path
    /// through the same heat, so a tool that compared them anyway would be reporting a difference
    /// the procedure created.
    pub fn agrees_with(&self, other: &Self) -> TelemetryResult<()> {
        for (at, position) in self.0.iter().enumerate() {
            match other.0.get(at) {
                Some(theirs) if theirs == position => {}
                _ => return Err(TelemetryError::SweepOrderDiffers { at }),
            }
        }
        if other.0.len() > self.0.len() {
            return Err(TelemetryError::SweepOrderDiffers { at: self.0.len() });
        }
        Ok(())
    }
}

impl fmt::Display for SweepOrder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rendered = self
            .0
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        write!(formatter, "sweep-order[{rendered}]")
    }
}

/// How far apart one model's geometric mean came out on two full sweeps of each side.
///
/// `ADR-0003` P5 requires this **of every gate report**, and requires it without moving any
/// threshold: the `1.00x` bar on the per-model geometric mean is zero, the reproducibility of that
/// mean is not, and "a verdict decided on a difference smaller than the reproducibility measured
/// this way has to say so about itself". This type is that measurement, and
/// [`Self::verdict_is_inside_the_noise`] is that sentence in a form a report cannot forget to
/// print.
///
/// Both sweeps must have been taken in the same order, which is P2, and over the same model, the
/// same card and the same metric.
#[derive(Clone, Debug, PartialEq)]
pub struct GeomeanReproducibility {
    model: EnvironmentLabel,
    device: PhysicalDeviceId,
    metric: MetricKind,
    order: SweepOrder,
    first: f64,
    second: f64,
    spread: f64,
}

impl GeomeanReproducibility {
    /// Measures the reproducibility of one model's geometric mean over two full sweeps.
    pub fn over(
        first: &GateGeomean,
        first_order: &SweepOrder,
        second: &GateGeomean,
        second_order: &SweepOrder,
    ) -> TelemetryResult<Self> {
        first_order.agrees_with(second_order)?;
        if first.model() != second.model() {
            return Err(TelemetryError::ModelMismatch {
                expected: first.model().clone(),
                found: second.model().clone(),
                at: 1,
            });
        }
        if first.device() != second.device() {
            return Err(TelemetryError::DeviceMismatch {
                expected: first.device(),
                found: second.device(),
                at: 1,
            });
        }
        if first.metric() != second.metric() {
            return Err(TelemetryError::MetricMismatch {
                expected: first.metric(),
                found: second.metric(),
                at: 1,
            });
        }
        let spread = (first.value() - second.value()).abs();
        if !spread.is_finite() {
            return Err(TelemetryError::StatisticIsNotFinite {
                statistic: StatisticKind::Mean,
                value: spread,
            });
        }
        Ok(Self {
            model: first.model().clone(),
            device: first.device(),
            metric: first.metric(),
            order: first_order.clone(),
            first: first.value(),
            second: second.value(),
            spread,
        })
    }

    #[must_use]
    pub const fn model(&self) -> &EnvironmentLabel {
        &self.model
    }

    #[must_use]
    pub const fn device(&self) -> PhysicalDeviceId {
        self.device
    }

    #[must_use]
    pub const fn metric(&self) -> MetricKind {
        self.metric
    }

    /// The order both sweeps were taken in. Identical by construction.
    #[must_use]
    pub const fn order(&self) -> &SweepOrder {
        &self.order
    }

    #[must_use]
    pub const fn first(&self) -> f64 {
        self.first
    }

    #[must_use]
    pub const fn second(&self) -> f64 {
        self.second
    }

    /// The absolute distance between the two sweeps' geometric means.
    #[must_use]
    pub const fn spread(&self) -> f64 {
        self.spread
    }

    /// Whether a verdict at `value` is indistinguishable from the threshold it is read against.
    ///
    /// True when the distance from the threshold is no larger than what two identical sweeps of
    /// this model already differ by. A report that answers `true` here has to say so out loud:
    /// `1.001x` against a measured spread of `0.002` is not a pass, it is a number inside its own
    /// noise.
    #[must_use]
    pub fn verdict_is_inside_the_noise(&self, value: f64, threshold: f64) -> bool {
        (value - threshold).abs() <= self.spread
    }
}

impl fmt::Display for GeomeanReproducibility {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "geomean-reproducibility {:.4}x vs {:.4}x spread={:.4} of {}, metric={} on {} {}",
            self.first, self.second, self.spread, self.model, self.metric, self.device, self.order
        )
    }
}
