// =============================================================================
// File: config.rs
// Description: Chapter 40's three override hierarchies, where every resolved value names the level
//              it came from, the priority that level has, and what was checked about it.
// Example: let resolved = model.resolve(ConfigKey::MaxTokens, &verifier, &limits)?;
// =============================================================================

//! Chapter 40 gives three hierarchies and two rules. The hierarchies are lists of levels in a fixed
//! order; the rules are that **every value has a source, a priority and a validation status**, and
//! that **an override may not violate the capability verifier or a hard security limit**.
//!
//! Both rules are in the types rather than in the resolver's discipline.
//!
//! **A value cannot exist without a source.** [`DeclaredValue`] has no constructor that omits one.
//! What *can* exist is a [`LevelDraft`] with a value and no source — that is what an operator's
//! half-written configuration looks like — and [`LevelDraft::seal`] refuses it by naming the key.
//! So the error is reachable and testable, and the sealed type is still one where the question
//! cannot arise.
//!
//! **An override that crosses a hard limit is refused, not trimmed.** [`Hierarchy::resolve`] walks
//! the levels in the chapter's order, keeps the last level that declared the key, and *then* puts
//! the winner past the capability verifier and the hard limits. A refusal names the level that
//! tried it, because "this request asked for too much" and "the model family's defaults ask for too
//! much" are different problems.
//!
//! ## Why the levels are three enums and not one
//!
//! The three hierarchies have different lengths, different names and different meanings, and a
//! single `Level(u8)` would let a hardware level be passed to a model resolution. They share
//! [`HierarchyLevel`], which is what [`Hierarchy`] is generic over, so the walk is written once.

use crate::error::{ServingRefusal, ServingResult};
use std::collections::BTreeMap;
use std::fmt;

/// Which of chapter 40's three hierarchies something belongs to.
///
/// One representation, used both by the key and by the level, so "the key's hierarchy" and "the
/// level's hierarchy" are values of one type and comparing them is a comparison rather than a
/// string match.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ConfigDomain {
    Model,
    Hardware,
    State,
}

impl ConfigDomain {
    pub const ALL: &'static [Self] = &[Self::Model, Self::Hardware, Self::State];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Hardware => "hardware",
            Self::State => "state",
        }
    }
}

impl fmt::Display for ConfigDomain {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One level of one hierarchy.
///
/// Implemented by the three level enums below and by nothing else outside this module. The trait is
/// what lets [`Hierarchy`] be written once for three different orders.
pub trait HierarchyLevel: Copy + Eq + fmt::Debug + 'static {
    /// The chapter's order, from the weakest level to the strongest.
    const ORDER: &'static [Self];

    /// Which of the three hierarchies this level belongs to.
    const HIERARCHY: ConfigDomain;

    fn as_str(self) -> &'static str;

    /// The level's priority: its position in the chapter's order, one-based.
    ///
    /// Derived from [`Self::ORDER`] rather than written down a second time, so a level inserted in
    /// the middle cannot end up with a priority that disagrees with where it sits.
    fn priority(self) -> u8 {
        let mut index = 0;
        while index < Self::ORDER.len() {
            if Self::ORDER.get(index).copied() == Some(self) {
                // The order has at most seven entries, so the cast cannot lose anything.
                return (index as u8).saturating_add(1);
            }
            index += 1;
        }
        0
    }
}

/// The model-configuration hierarchy of chapter 40, in the chapter's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ModelLevel {
    GlobalGenerationDefaults,
    Modality,
    Architecture,
    Family,
    ConcreteModel,
    RequestOverride,
}

impl HierarchyLevel for ModelLevel {
    const ORDER: &'static [Self] = &[
        Self::GlobalGenerationDefaults,
        Self::Modality,
        Self::Architecture,
        Self::Family,
        Self::ConcreteModel,
        Self::RequestOverride,
    ];
    const HIERARCHY: ConfigDomain = ConfigDomain::Model;

    fn as_str(self) -> &'static str {
        match self {
            Self::GlobalGenerationDefaults => "global generation defaults",
            Self::Modality => "modality",
            Self::Architecture => "architecture",
            Self::Family => "family",
            Self::ConcreteModel => "concrete model",
            Self::RequestOverride => "request override",
        }
    }
}

/// The hardware-configuration hierarchy of chapter 40, in the chapter's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum HardwareLevel {
    GlobalRuntimeDefaults,
    DeviceType,
    Vendor,
    Family,
    ConcreteDevice,
    ValidatedAutotuneData,
    BoundedRuntimeAdaptation,
}

impl HierarchyLevel for HardwareLevel {
    const ORDER: &'static [Self] = &[
        Self::GlobalRuntimeDefaults,
        Self::DeviceType,
        Self::Vendor,
        Self::Family,
        Self::ConcreteDevice,
        Self::ValidatedAutotuneData,
        Self::BoundedRuntimeAdaptation,
    ];
    const HIERARCHY: ConfigDomain = ConfigDomain::Hardware;

    fn as_str(self) -> &'static str {
        match self {
            Self::GlobalRuntimeDefaults => "global runtime defaults",
            Self::DeviceType => "device type",
            Self::Vendor => "vendor",
            Self::Family => "family",
            Self::ConcreteDevice => "concrete device",
            Self::ValidatedAutotuneData => "validated autotune data",
            Self::BoundedRuntimeAdaptation => "bounded runtime adaptation",
        }
    }
}

/// The state-configuration hierarchy of chapter 40, in the chapter's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateLevel {
    GlobalSafeEncodingDefaults,
    WorkloadClassAndComponent,
    BundleRequirement,
    DeviceCapabilityAndMemorySpace,
    TenantPolicyAndErrorBudget,
    RequestOverrideWithinPolicy,
    BoundedAdaptationPerBlockAndAge,
}

impl HierarchyLevel for StateLevel {
    const ORDER: &'static [Self] = &[
        Self::GlobalSafeEncodingDefaults,
        Self::WorkloadClassAndComponent,
        Self::BundleRequirement,
        Self::DeviceCapabilityAndMemorySpace,
        Self::TenantPolicyAndErrorBudget,
        Self::RequestOverrideWithinPolicy,
        Self::BoundedAdaptationPerBlockAndAge,
    ];
    const HIERARCHY: ConfigDomain = ConfigDomain::State;

    fn as_str(self) -> &'static str {
        match self {
            Self::GlobalSafeEncodingDefaults => "global safe encoding and tiering defaults",
            Self::WorkloadClassAndComponent => "workload class and state component",
            Self::BundleRequirement => "bundle and model requirement",
            Self::DeviceCapabilityAndMemorySpace => "device capability and memory space",
            Self::TenantPolicyAndErrorBudget => "tenant policy, SLA and error budget",
            Self::RequestOverrideWithinPolicy => "request override within policy",
            Self::BoundedAdaptationPerBlockAndAge => "bounded adaptation per block and age",
        }
    }
}

/// Where a declared value physically came from.
///
/// The level says *which layer of the chapter* set it; this says *what artefact* the layer read it
/// out of. Both are part of chapter 40's "source", and keeping only one of them would leave a
/// reader unable to answer either "why did the request's value not win" or "which file do I edit".
///
/// **Corrected 2026-08-26, `TF-P02-024` round 18, `ADR-0007`.** The vocabulary had seven words and
/// three of the things a value in this tree actually comes from had no word among them: a constant
/// the build was compiled around, a capability the device declared, and a command-line argument.
/// Each of the three was being spelled with a word that meant something else, and the shipped
/// composition printed all three of those spellings on every `tenta run`:
///
/// - `prefill-chunk-tokens` printed `source=autotune record the gfx1201 chunk grid, CHUNK_TOKENS`.
///   The value is `tenta_backend_amd::kernels::chunk::CHUNK_TOKENS`, a `pub const usize = 256`. No
///   autotuning ran, `tenta-autotune` is not in this binary's manifest closure, and there is no
///   record. The line also contradicted itself: chapter 40 puts autotune records at the
///   `validated autotune data` level, and this one printed `level=concrete device`.
/// - `max-concurrent-requests` printed the same word for a value read out of
///   `ExecutionConcurrencyCapabilities::request_slots`. That is honest as far as the number goes
///   and wrong about how it was obtained: a device declaration is a statement the device makes, an
///   autotune record is a measurement somebody took and validated, and an operator who reads the
///   second cannot tell that nothing was measured.
/// - `prompt-framing-ordinal` printed `source=environment --prompt (token identifiers)`. No
///   environment variable was read; `--prompt` is an argument.
///
/// [`Self::evidence`] is the rule that keeps the three new words from going the same way.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigProvenance {
    /// Written into this build as a decision of this binary, and overridable by a level above it.
    ///
    /// The word is `default` and it means it: something else is expected to say otherwise. A
    /// number the build is *built around* is [`Self::CompiledConstant`], not this.
    CompiledDefault,
    /// A constant this build was compiled with, named by the symbol a reader finds it at.
    ///
    /// **Not a default.** A default invites an override; a compiled constant is a number the code
    /// around it was written for — a kernel's chunk width, a tile size — and a level that declared
    /// a different one would not be overriding a preference, it would be disagreeing with the
    /// binary about what the binary does. Naming the symbol is the point: an operator who reads
    /// `compiled constant tenta_backend_amd::kernels::chunk::CHUNK_TOKENS` can find the number,
    /// and one who reads `compiled default` cannot.
    CompiledConstant { symbol: String },
    /// A capability the device declared, named by the field it was read out of.
    ///
    /// Distinct from [`Self::ValidatedAutotune`] because the two answer different questions. A
    /// declaration is what the device *says* it can do and costs nothing to obtain; a validated
    /// autotune record is what somebody *measured* it doing and then checked. A report that
    /// spelled the first as the second would be claiming a measurement that never happened.
    DeviceDeclaration { capability: String },
    /// A configuration file, named by the path the operator gave.
    File { path: String },
    /// An environment variable, named.
    Environment { variable: String },
    /// A command-line argument, named by the flag that carries it.
    ///
    /// Separate from [`Self::Environment`] and from [`Self::RequestBody`] because the answer to
    /// "which artefact do I edit" is different for all three, and that answer is the whole reason
    /// chapter 40 records a source at all.
    CommandLine { argument: String },
    /// The body of the request being served.
    RequestBody,
    /// A tenant policy record, named by its version.
    TenantPolicy { version: u64 },
    /// An autotuning record that passed validation.
    ///
    /// A measurement that was taken, recorded and checked. Nothing that was not measured may carry
    /// this word — see the type's own note, and [`Self::evidence`] for what a reader is entitled to
    /// demand of a claim that carries it.
    ValidatedAutotune { record: String },
    /// A bounded adaptation the runtime made, named by what triggered it.
    RuntimeAdaptation { trigger: &'static str },
}

impl fmt::Display for ConfigProvenance {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CompiledDefault => formatter.write_str("compiled default"),
            Self::CompiledConstant { symbol } => write!(formatter, "compiled constant {symbol}"),
            Self::DeviceDeclaration { capability } => {
                write!(formatter, "device declaration {capability}")
            }
            Self::File { path } => write!(formatter, "file {path}"),
            Self::Environment { variable } => write!(formatter, "environment {variable}"),
            Self::CommandLine { argument } => write!(formatter, "command line {argument}"),
            Self::RequestBody => formatter.write_str("request body"),
            Self::TenantPolicy { version } => write!(formatter, "tenant policy v{version}"),
            Self::ValidatedAutotune { record } => write!(formatter, "autotune record {record}"),
            Self::RuntimeAdaptation { trigger } => {
                write!(formatter, "runtime adaptation ({trigger})")
            }
        }
    }
}

/// What a reader is entitled to demand before believing a provenance claim.
///
/// **This is the anti-rot half of [`ConfigProvenance`], and it is a type rather than a convention
/// on purpose.** The defect this repairs was not that somebody wrote the wrong word once; it was
/// that nothing anywhere could tell that the word was wrong. A `source=` field is a claim about the
/// world outside the process, and a claim nothing can check is a claim nothing constrains — the
/// same shape as the `status=verified` on an unbounded value that round 9 removed from
/// [`ValidationStatus`].
///
/// So every variant of [`ConfigProvenance`] answers, here, what artefact a checker must be able to
/// find. A composition root then runs the checker over its own snapshot and refuses to ship a
/// claim it cannot support; `tenta`'s
/// `every_provenance_this_binary_prints_is_one_it_can_produce_the_evidence_for` is that check for
/// the shipped composition.
///
/// The match in [`ConfigProvenance::evidence`] is exhaustive inside this crate, so a variant added
/// later cannot avoid the question. This enum is deliberately **not** `#[non_exhaustive]` for the
/// mirror-image reason: an out-of-crate checker must be made to handle every kind of evidence, and
/// a wildcard arm there is exactly the hole this type exists to close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProvenanceEvidence<'claim> {
    /// Nothing outside this build. The value is written in the source that produced the binary, so
    /// the source *is* the evidence and there is no artefact to go looking for.
    InThisBuild,
    /// A constant this build must declare, named by its symbol. A checker resolves the symbol.
    CompiledConstant(&'claim str),
    /// A device capability this build must read, named by the field. A checker shows the read.
    DeviceCapability(&'claim str),
    /// A file that must exist at this path.
    File(&'claim str),
    /// An environment variable that must be set in the process that produced the value.
    EnvironmentVariable(&'claim str),
    /// A command-line argument this binary must declare.
    CommandLineArgument(&'claim str),
    /// The request being served carries it, and there is no artefact outside the request.
    TheRequestItself,
    /// A tenant policy record of this version, which a checker must be able to fetch.
    TenantPolicyVersion(u64),
    /// An autotuning record, which a checker must be able to read — which at minimum means the
    /// build has something that reads autotuning records at all.
    AutotuneRecord(&'claim str),
    /// A bounded adaptation this build must implement, named by its trigger.
    AdaptationTrigger(&'claim str),
}

impl ConfigProvenance {
    /// What a checker must find to show this claim is true. See [`ProvenanceEvidence`].
    #[must_use]
    pub fn evidence(&self) -> ProvenanceEvidence<'_> {
        match self {
            Self::CompiledDefault => ProvenanceEvidence::InThisBuild,
            Self::CompiledConstant { symbol } => ProvenanceEvidence::CompiledConstant(symbol),
            Self::DeviceDeclaration { capability } => {
                ProvenanceEvidence::DeviceCapability(capability)
            }
            Self::File { path } => ProvenanceEvidence::File(path),
            Self::Environment { variable } => ProvenanceEvidence::EnvironmentVariable(variable),
            Self::CommandLine { argument } => ProvenanceEvidence::CommandLineArgument(argument),
            Self::RequestBody => ProvenanceEvidence::TheRequestItself,
            Self::TenantPolicy { version } => ProvenanceEvidence::TenantPolicyVersion(*version),
            Self::ValidatedAutotune { record } => ProvenanceEvidence::AutotuneRecord(record),
            Self::RuntimeAdaptation { trigger } => ProvenanceEvidence::AdaptationTrigger(trigger),
        }
    }
}

/// What was checked about a resolved value.
///
/// Not a boolean. "Inside the hard security limits" and "inside the hard security limits *and*
/// admitted by the capability verifier" are different statements, and a report that flattened them
/// would let a value that no capability constrains look like one a capability approved.
///
/// **Corrected 2026-08-25, `TF-P02-024` round 9.** The enum had two variants and both of them
/// asserted a check. [`Hierarchy::resolve`] chose between them on `verifier.bound(key).is_some()`
/// alone, so a key that *neither* the verifier *nor* the hard limits bound — `state-block-bytes`
/// and `device-budget-units` in the shipped composition, `prefill-chunk-tokens` in the fixture —
/// was compared against nothing and reported as `verified against limits`. That is a default where
/// a refusal or a plain statement is required, and it is the defect class this tree names by name.
/// Each of the four states a key can be in now has its own variant, and the two doc lines that
/// claimed a check "against the key's declared range" are gone with it: there is no range in this
/// module and there never was one.
///
/// Reporting the unchecked case rather than refusing it is deliberate and is the narrower change:
/// a key with no bound declared is legal — chapter 40 requires a source, a priority and a
/// validation status, not a bound for every key — and a resolve that refused one would refuse the
/// two keys the binary's own composition root leaves unbounded. What the report may not do is call
/// it verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ValidationStatus {
    /// Compared against the capability verifier and against the hard security limits. Both declare
    /// a bound for this key.
    VerifiedAgainstCapabilitiesAndLimits,
    /// Compared against the hard security limits, which declare a bound for this key. The
    /// capability verifier declares none.
    VerifiedAgainstLimits,
    /// Compared against the capability verifier, which declares a bound for this key. The hard
    /// security limits declare none.
    VerifiedAgainstCapabilities,
    /// Compared against nothing: neither the capability verifier nor the hard security limits
    /// declare a bound for this key. The value is the hierarchy's, and no bound was applied to it.
    Unchecked,
}

impl ValidationStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedAgainstCapabilitiesAndLimits => {
                "verified against capabilities and limits"
            }
            Self::VerifiedAgainstLimits => "verified against limits",
            Self::VerifiedAgainstCapabilities => "verified against capabilities",
            Self::Unchecked => "unchecked: no capability bound and no hard limit",
        }
    }

    /// Whether any bound was applied to the value at all.
    ///
    /// Present so a reader of a snapshot does not have to know which of the four names mean "a
    /// bound was compared" — the question an operator asks of an audit line is this one.
    #[must_use]
    pub const fn is_checked(self) -> bool {
        !matches!(self, Self::Unchecked)
    }
}

impl fmt::Display for ValidationStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A configuration key of one of the three hierarchies.
///
/// Closed. A key this build does not know is not a key, and there is no way to name one with a
/// string at a call site — which is what stops a typo in a configuration file from becoming a
/// silently ignored setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ConfigKey {
    /// Model: the most tokens a request may generate.
    MaxTokens,
    /// Model: sampling temperature, as a count of thousandths so the key is an integer everywhere.
    TemperatureMilli,
    /// Model: nucleus mass, in thousandths.
    TopPMilli,
    /// Model: the top-k bound, a count of tokens; zero is no bound.
    TopK,
    /// Model: how long a prompt may be.
    ContextWindowTokens,
    /// Model: which framing tokens step 5 adds, as its ordering index.
    ///
    /// **There is deliberately no compiled default for this key anywhere in this tree.** Qwen 3.8
    /// 27B declares no `tokenizer.ggml.add_eos_token`, so `AddedTokens::AsModelDeclares` refuses
    /// rather than choosing, and `AdmittedModel` offers exactly two encoders with nothing that
    /// picks between them per file. A default here would be that guess written down. A deployment
    /// that serves a model has to say which framing its prompts carry, and a deployment that has
    /// not said it is refused with `ConfigurationValueMissing`.
    PromptFramingOrdinal,
    /// Hardware: how many prompt tokens one prefill chunk covers.
    PrefillChunkTokens,
    /// Hardware: how many requests may be in flight at once.
    MaxConcurrentRequests,
    /// Hardware: the device budget one request is granted, in the scheduler's work units.
    DeviceBudgetUnits,
    /// State: the durability class pinned at admission, as its ordering index.
    StepDurabilityOrdinal,
    /// State: the block size the request's logical state is measured in.
    StateBlockBytes,
    /// State: the memory reservation one request is granted.
    MemoryReservationBytes,
}

impl ConfigKey {
    pub const ALL: &'static [Self] = &[
        Self::MaxTokens,
        Self::TemperatureMilli,
        Self::TopPMilli,
        Self::TopK,
        Self::ContextWindowTokens,
        Self::PromptFramingOrdinal,
        Self::PrefillChunkTokens,
        Self::MaxConcurrentRequests,
        Self::DeviceBudgetUnits,
        Self::StepDurabilityOrdinal,
        Self::StateBlockBytes,
        Self::MemoryReservationBytes,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxTokens => "max-tokens",
            Self::TemperatureMilli => "temperature-milli",
            Self::TopPMilli => "top-p-milli",
            Self::TopK => "top-k",
            Self::ContextWindowTokens => "context-window-tokens",
            Self::PromptFramingOrdinal => "prompt-framing-ordinal",
            Self::PrefillChunkTokens => "prefill-chunk-tokens",
            Self::MaxConcurrentRequests => "max-concurrent-requests",
            Self::DeviceBudgetUnits => "device-budget-units",
            Self::StepDurabilityOrdinal => "step-durability-ordinal",
            Self::StateBlockBytes => "state-block-bytes",
            Self::MemoryReservationBytes => "memory-reservation-bytes",
        }
    }

    /// Which hierarchy owns the key. A key resolved in the wrong hierarchy is a refusal, not a
    /// miss, and this is what the resolver compares against.
    #[must_use]
    pub const fn hierarchy(self) -> ConfigDomain {
        match self {
            Self::MaxTokens
            | Self::TemperatureMilli
            | Self::TopPMilli
            | Self::TopK
            | Self::ContextWindowTokens
            | Self::PromptFramingOrdinal => ConfigDomain::Model,
            Self::PrefillChunkTokens | Self::MaxConcurrentRequests | Self::DeviceBudgetUnits => {
                ConfigDomain::Hardware
            }
            Self::StepDurabilityOrdinal | Self::StateBlockBytes | Self::MemoryReservationBytes => {
                ConfigDomain::State
            }
        }
    }
}

impl fmt::Display for ConfigKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A value with its source recorded. There is no constructor that omits the source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredValue {
    value: u64,
    provenance: ConfigProvenance,
}

impl DeclaredValue {
    #[must_use]
    pub const fn from(value: u64, provenance: ConfigProvenance) -> Self {
        Self { value, provenance }
    }

    #[must_use]
    pub const fn value(&self) -> u64 {
        self.value
    }

    #[must_use]
    pub const fn provenance(&self) -> &ConfigProvenance {
        &self.provenance
    }
}

/// One level of a hierarchy, before it has been checked.
///
/// This is the shape an operator's half-written configuration has: a value may be present with no
/// source. [`Self::seal`] is where that becomes a refusal.
#[derive(Clone, Debug)]
pub struct LevelDraft<L: HierarchyLevel> {
    level: L,
    declared: Vec<(ConfigKey, u64, Option<ConfigProvenance>)>,
}

impl<L: HierarchyLevel> LevelDraft<L> {
    #[must_use]
    pub const fn at(level: L) -> Self {
        Self {
            level,
            declared: Vec::new(),
        }
    }

    /// Declares a key with its source.
    #[must_use]
    pub fn set(mut self, key: ConfigKey, value: u64, provenance: ConfigProvenance) -> Self {
        self.declared.push((key, value, Some(provenance)));
        self
    }

    /// Declares a key with **no** source. Only a sealing refuses it; nothing else can.
    ///
    /// Present so the refusal is reachable from a test with a real configuration rather than only
    /// describable in a comment.
    #[must_use]
    pub fn set_without_source(mut self, key: ConfigKey, value: u64) -> Self {
        self.declared.push((key, value, None));
        self
    }

    /// Checks the level and produces one nothing can ask an unanswerable question of.
    ///
    /// Two refusals: a value with no source, and a key declared twice at one level. The second is
    /// not a "last one wins" — a level that says two things about one key does not have an answer,
    /// and picking one of them would be this code choosing for the operator.
    pub fn seal(self) -> ServingResult<Level<L>> {
        let mut values: BTreeMap<ConfigKey, DeclaredValue> = BTreeMap::new();
        for (key, value, provenance) in self.declared {
            let Some(provenance) = provenance else {
                return Err(ServingRefusal::ConfigurationValueHasNoSource {
                    key: key.as_str(),
                    level: self.level.as_str(),
                });
            };
            if values.contains_key(&key) {
                return Err(ServingRefusal::ConfigurationLevelDeclaredTwice {
                    key: key.as_str(),
                    level: self.level.as_str(),
                });
            }
            values.insert(key, DeclaredValue::from(value, provenance));
        }
        Ok(Level {
            level: self.level,
            values,
        })
    }
}

/// A sealed level: every value in it has a source.
#[derive(Clone, Debug)]
pub struct Level<L: HierarchyLevel> {
    level: L,
    values: BTreeMap<ConfigKey, DeclaredValue>,
}

impl<L: HierarchyLevel> Level<L> {
    #[must_use]
    pub const fn level(&self) -> L {
        self.level
    }

    #[must_use]
    pub fn declares(&self, key: ConfigKey) -> Option<&DeclaredValue> {
        self.values.get(&key)
    }
}

/// A resolved configuration value, carrying everything chapter 40 requires of one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedValue<L: HierarchyLevel> {
    key: ConfigKey,
    value: u64,
    level: L,
    priority: u8,
    provenance: ConfigProvenance,
    validation: ValidationStatus,
}

impl<L: HierarchyLevel> ResolvedValue<L> {
    #[must_use]
    pub const fn key(&self) -> ConfigKey {
        self.key
    }

    #[must_use]
    pub const fn value(&self) -> u64 {
        self.value
    }

    /// The level that won. Chapter 40's "source", upper half.
    #[must_use]
    pub const fn level(&self) -> L {
        self.level
    }

    /// That level's position in the chapter's order. Chapter 40's "priority".
    #[must_use]
    pub const fn priority(&self) -> u8 {
        self.priority
    }

    /// The artefact the value was read out of. Chapter 40's "source", lower half.
    #[must_use]
    pub const fn provenance(&self) -> &ConfigProvenance {
        &self.provenance
    }

    /// What was checked. Chapter 40's "validation status".
    #[must_use]
    pub const fn validation(&self) -> ValidationStatus {
        self.validation
    }

    /// The one-line form a report and an audit record both quote.
    #[must_use]
    pub fn citation(&self) -> String {
        format!(
            "{}={} level={} priority={} source={} validation={}",
            self.key,
            self.value,
            self.level.as_str(),
            self.priority,
            self.provenance,
            self.validation
        )
    }
}

/// What the capability verifier admits, per key.
///
/// Chapter 40 says an override may not violate it. The verifier is a set of declared maxima rather
/// than a function, because what a device admits is a declaration the device made — the same rule
/// the rest of this tree follows about capabilities.
#[derive(Clone, Debug, Default)]
pub struct CapabilityVerifier {
    admitted: BTreeMap<ConfigKey, u64>,
}

impl CapabilityVerifier {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn admits(mut self, key: ConfigKey, most: u64) -> Self {
        self.admitted.insert(key, most);
        self
    }

    #[must_use]
    pub fn bound(&self, key: ConfigKey) -> Option<u64> {
        self.admitted.get(&key).copied()
    }
}

/// The limits no configuration may cross, whatever any device admits.
///
/// Separate from the capability verifier because they answer different questions. A verifier says
/// "this device cannot do more than this"; a hard limit says "we will not do more than this even on
/// a device that could". Chapter 40 names both, and a single map would let raising a device's
/// declaration raise a security bound.
#[derive(Clone, Debug, Default)]
pub struct HardSecurityLimits {
    limits: BTreeMap<ConfigKey, u64>,
}

impl HardSecurityLimits {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn at_most(mut self, key: ConfigKey, most: u64) -> Self {
        self.limits.insert(key, most);
        self
    }

    #[must_use]
    pub fn bound(&self, key: ConfigKey) -> Option<u64> {
        self.limits.get(&key).copied()
    }
}

/// One hierarchy of chapter 40: its levels, in the chapter's order, and the resolution over them.
#[derive(Clone, Debug)]
pub struct Hierarchy<L: HierarchyLevel> {
    levels: Vec<Level<L>>,
}

impl<L: HierarchyLevel> Hierarchy<L> {
    /// Builds the hierarchy from the levels that have anything to say.
    ///
    /// A level absent from the list simply declares nothing; the order is [`HierarchyLevel::ORDER`]
    /// and is applied here rather than being the order the caller happened to pass them in. That is
    /// the difference between a hierarchy and a list.
    #[must_use]
    pub fn of(levels: Vec<Level<L>>) -> Self {
        let mut ordered = Vec::new();
        for level in L::ORDER {
            for candidate in &levels {
                if candidate.level() == *level {
                    ordered.push(candidate.clone());
                }
            }
        }
        Self { levels: ordered }
    }

    /// The levels, in the chapter's order.
    #[must_use]
    pub fn levels(&self) -> &[Level<L>] {
        &self.levels
    }

    /// Resolves one key: the strongest level that declares it wins, then the winner is checked.
    ///
    /// The check is after the walk, not during it. Checking each level as it is read would let a
    /// low level fail on a value a higher level was going to replace, and would make a request's
    /// legality depend on what the defaults happen to say.
    pub fn resolve(
        &self,
        key: ConfigKey,
        verifier: &CapabilityVerifier,
        limits: &HardSecurityLimits,
    ) -> ServingResult<ResolvedValue<L>> {
        if key.hierarchy() != L::HIERARCHY {
            return Err(ServingRefusal::ConfigurationValueWrongType {
                key: key.as_str(),
                expected: key.hierarchy().as_str(),
                found: L::HIERARCHY.as_str(),
            });
        }
        let mut winner: Option<(&Level<L>, &DeclaredValue)> = None;
        for level in &self.levels {
            if let Some(declared) = level.declares(key) {
                winner = Some((level, declared));
            }
        }
        let Some((level, declared)) = winner else {
            return Err(ServingRefusal::ConfigurationValueMissing { key: key.as_str() });
        };

        let capability = verifier.bound(key);
        let limit = limits.bound(key);
        if let Some(admitted) = capability
            && declared.value() > admitted
        {
            return Err(ServingRefusal::OverrideExceedsCapability {
                key: key.as_str(),
                level: level.level().as_str(),
                requested: declared.value(),
                admitted,
            });
        }
        if let Some(limit) = limit
            && declared.value() > limit
        {
            return Err(ServingRefusal::OverrideExceedsSecurityLimit {
                key: key.as_str(),
                level: level.level().as_str(),
                requested: declared.value(),
                limit,
            });
        }
        Ok(ResolvedValue {
            key,
            value: declared.value(),
            level: level.level(),
            priority: level.level().priority(),
            provenance: declared.provenance().clone(),
            // Both options are read, because both of them decide. Keying this on the capability
            // alone is what made a value nothing bounded report itself as verified.
            validation: match (capability, limit) {
                (Some(_), Some(_)) => ValidationStatus::VerifiedAgainstCapabilitiesAndLimits,
                (None, Some(_)) => ValidationStatus::VerifiedAgainstLimits,
                (Some(_), None) => ValidationStatus::VerifiedAgainstCapabilities,
                (None, None) => ValidationStatus::Unchecked,
            },
        })
    }
}

/// One resolved value, flattened so a report, an audit line and a test can all read it without
/// knowing which of the three level types it came from.
///
/// The level is carried as its own name rather than as a value of one of the three enums, because
/// the three enums are different types and a snapshot of all three has to be one list. The priority
/// is carried as the number it was, so nothing recomputes it from the name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigValueSnapshot {
    pub key: ConfigKey,
    pub domain: ConfigDomain,
    pub value: u64,
    pub level: &'static str,
    pub priority: u8,
    pub provenance: ConfigProvenance,
    pub validation: ValidationStatus,
}

impl ConfigValueSnapshot {
    /// The one-line form a report and an audit record both quote.
    #[must_use]
    pub fn citation(&self) -> String {
        format!(
            "{}={} hierarchy={} level={} priority={} source={} validation={}",
            self.key,
            self.value,
            self.domain,
            self.level,
            self.priority,
            self.provenance,
            self.validation
        )
    }
}

impl<L: HierarchyLevel> ResolvedValue<L> {
    /// The flattened form.
    #[must_use]
    pub fn snapshot(&self) -> ConfigValueSnapshot {
        ConfigValueSnapshot {
            key: self.key,
            domain: L::HIERARCHY,
            value: self.value,
            level: self.level.as_str(),
            priority: self.priority,
            provenance: self.provenance.clone(),
            validation: self.validation,
        }
    }
}

/// The three hierarchies together, as one request resolves them.
#[derive(Clone, Debug)]
pub struct ServingConfiguration {
    model: Hierarchy<ModelLevel>,
    hardware: Hierarchy<HardwareLevel>,
    state: Hierarchy<StateLevel>,
    verifier: CapabilityVerifier,
    limits: HardSecurityLimits,
}

impl ServingConfiguration {
    #[must_use]
    pub const fn new(
        model: Hierarchy<ModelLevel>,
        hardware: Hierarchy<HardwareLevel>,
        state: Hierarchy<StateLevel>,
        verifier: CapabilityVerifier,
        limits: HardSecurityLimits,
    ) -> Self {
        Self {
            model,
            hardware,
            state,
            verifier,
            limits,
        }
    }

    pub fn model(&self, key: ConfigKey) -> ServingResult<ResolvedValue<ModelLevel>> {
        self.model.resolve(key, &self.verifier, &self.limits)
    }

    pub fn hardware(&self, key: ConfigKey) -> ServingResult<ResolvedValue<HardwareLevel>> {
        self.hardware.resolve(key, &self.verifier, &self.limits)
    }

    pub fn state(&self, key: ConfigKey) -> ServingResult<ResolvedValue<StateLevel>> {
        self.state.resolve(key, &self.verifier, &self.limits)
    }

    #[must_use]
    pub const fn verifier(&self) -> &CapabilityVerifier {
        &self.verifier
    }

    #[must_use]
    pub const fn limits(&self) -> &HardSecurityLimits {
        &self.limits
    }

    /// The same configuration with this request's overrides installed as the strongest model level.
    ///
    /// Chapter 40 puts `request overrides` at the top of the model hierarchy, so this is where a
    /// request's own parameters enter — and they enter as a **level**, not as a special case, which
    /// is why they are still checked against the capability verifier and the hard limits by exactly
    /// the same code as everything else. `override_cannot_break_hard_limit` is that check seen from
    /// the request's side.
    ///
    /// An override naming a key of another hierarchy is refused rather than ignored: a request that
    /// asked to change the durability class and was silently not given it is worse than one that was
    /// told no.
    pub fn with_request_overrides(&self, overrides: &[(ConfigKey, u64)]) -> ServingResult<Self> {
        if overrides.is_empty() {
            return Ok(self.clone());
        }
        let mut draft = LevelDraft::at(ModelLevel::RequestOverride);
        for (key, value) in overrides {
            if key.hierarchy() != ConfigDomain::Model {
                return Err(ServingRefusal::ConfigurationValueWrongType {
                    key: key.as_str(),
                    expected: key.hierarchy().as_str(),
                    found: ConfigDomain::Model.as_str(),
                });
            }
            draft = draft.set(*key, *value, ConfigProvenance::RequestBody);
        }
        let mut levels: Vec<Level<ModelLevel>> = self
            .model
            .levels()
            .iter()
            .filter(|level| level.level() != ModelLevel::RequestOverride)
            .cloned()
            .collect();
        levels.push(draft.seal()?);
        Ok(Self {
            model: Hierarchy::of(levels),
            hardware: self.hardware.clone(),
            state: self.state.clone(),
            verifier: self.verifier.clone(),
            limits: self.limits.clone(),
        })
    }

    /// Every key that resolves, flattened. A key that does not resolve is absent from the snapshot
    /// and present in [`Self::citations`], which is where the refusal is readable.
    #[must_use]
    pub fn snapshot(&self) -> Vec<ConfigValueSnapshot> {
        let mut values = Vec::new();
        for key in ConfigKey::ALL {
            let resolved = match key.hierarchy() {
                ConfigDomain::Model => self.model(*key).map(|value| value.snapshot()),
                ConfigDomain::Hardware => self.hardware(*key).map(|value| value.snapshot()),
                ConfigDomain::State => self.state(*key).map(|value| value.snapshot()),
            };
            if let Ok(value) = resolved {
                values.push(value);
            }
        }
        values
    }

    /// The whole resolution, one line per key, in a form the trace and the audit both carry.
    ///
    /// A key that does not resolve appears with its refusal rather than being dropped: a report
    /// that silently omitted the key that failed would be a report about the keys that worked.
    #[must_use]
    pub fn citations(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for key in ConfigKey::ALL {
            let rendered = match key.hierarchy() {
                ConfigDomain::Model => self.model(*key).map(|value| value.citation()),
                ConfigDomain::Hardware => self.hardware(*key).map(|value| value.citation()),
                ConfigDomain::State => self.state(*key).map(|value| value.citation()),
            };
            lines.push(match rendered {
                Ok(line) => line,
                Err(refusal) => format!("{key}=<unresolved> reason={refusal}"),
            });
        }
        lines
    }
}
