// =============================================================================
// File: weights/load.rs
// Description: The retained model-load body: one owner of the supplied source, the purpose's
//              inputs, the cumulative construction budget, every partial registry and mapping
//              destination and the first cause, and the ordered stages that run as loans of it.
// Example: let mut body = ModelLoadBody::prepare(source, ModelLoadPurpose::RegistryOnly, budget);
//          TensorRegistry::of(&mut body)?;
// =============================================================================

//! The common format path of chapter 19 — metadata, manifest, tensor registry, canonical weight
//! mapping, graph builder — run on one retained owner (ADR-0012 amendment, "original model-load
//! stages and ONNX source association ownership"; the charge contract and table of
//! `evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/`).
//!
//! [`ModelLoadBody`] owns the supplied source, the purpose's declared inputs, the one cumulative
//! [`ModelLoadBudget`], every partial registry and mapping destination, and the first cause of a
//! stop. The stages are loans of that body: a refusal, a budget stop or a panic leaves the source,
//! the partial progress and the typed cause in the body, and every stage returns only a `Copy`
//! [`ModelLoadInterrupted`] marker naming the phase and the kind of stop. Diagnostics select the
//! cause by reference through [`ModelLoadBody::cause`]; nothing copies or renders it.
//!
//! Every event of the charge table is requested immediately before the original operations it
//! pays for, and those operations then run in their original order. The charge is logical: it
//! grants no allocation, funding, admission or device authority.

use super::{
    ArtifactMetadata, CanonicalNameScheme, CanonicalTensorMapping, CanonicalTensorName,
    HUGGING_FACE_LAYER_MODULES, HUGGING_FACE_TOP_LEVEL, MAX_ARTIFACT_TENSORS, MetadataScalar,
    ResolvedWeightMapping, SourceArtifactFact, SourceDerivation, SourceEncoding, SourcePayload,
    SourceTensorDescriptor, SourceTransformIdentity, SourceUse, SourceValueIdentity,
    TensorRegistry, WeightArtifactFormat, WeightArtifactSource, source_artifact_facts_digest,
};
use crate::component::ModelComponentRef;
use crate::error::{LoadProtocolViolation, ModelLoadInterrupted, ModelRuntimeRefusal};
use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use tenta_core_types::ContentHash;
use tenta_graph::{
    ChargeAmount, ConstructionBudget, ConstructionCharge, ConstructionChargeEvent,
    ConstructionChargeRefusal, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionCharges, ConstructionInterrupted, ConstructionPhase, RetainedPanicView,
};
use tenta_ir::StateSchemaRef;

/// The next body identity. Every `ModelLoadBody::prepare` takes a fresh value, so a body that
/// replaces another (for example through `ModelGraphConstruction::stage_body`) never carries the
/// identity its construction recorded, even if its allocation reuses a freed address.
static BODY_IDENTITY: AtomicU64 = AtomicU64::new(1);

/// The owned 33-byte literal `CanonicalTensorName::new` refuses a malformed name with; the
/// `DeriveEntry` reservation covers it whatever the input length (charge table, n-1).
const MALFORMED_CANONICAL_NAME_BYTES: u64 = 33;

// =================================================================================================
// The lender
// =================================================================================================

/// The one cumulative lender of a load. It holds one [`ConstructionBudget`], the only
/// implementation of the charge arithmetic, and forwards every request to it. Neither `Clone` nor
/// `Copy`; it is moved into the body once, at `prepare`, and its limits never change afterwards.
#[derive(Debug)]
pub struct ModelLoadBudget {
    lender: ConstructionBudget,
    /// Test-only panic injection (charge contract section 3.4). Absent from a default build.
    #[cfg(any(test, feature = "fixture"))]
    injected: Option<InjectedPanic>,
    /// Test-only request log (`recording`): every request in arrival order, before delegating.
    #[cfg(any(test, feature = "fixture"))]
    recorded: Option<Vec<(ConstructionChargeSite, ConstructionChargeRequest)>>,
}

/// Where a test-only lender panics: the `occurrence`-th request at `site`, before delegating.
#[cfg(any(test, feature = "fixture"))]
#[derive(Debug)]
struct InjectedPanic {
    site: ConstructionChargeSite,
    occurrence: u64,
    seen: u64,
    tag: u64,
    /// The data address of the payload box the lender raised, recorded before it unwinds.
    raised: Option<usize>,
}

impl ModelLoadBudget {
    /// A lender with these caller-chosen finite limits, retained unchanged for the whole load.
    pub const fn new(limits: ConstructionCharge) -> Self {
        Self {
            lender: ConstructionBudget::new(limits),
            #[cfg(any(test, feature = "fixture"))]
            injected: None,
            #[cfg(any(test, feature = "fixture"))]
            recorded: None,
        }
    }

    /// A test-only lender that records every request it receives, in arrival order and before
    /// delegating, so a harness can check the exact event sequence and every bundle of a phase
    /// (TF-P02-080 S1, charge-order controls). It changes no charge, limit or cause. It exists only
    /// under `cfg(any(test, feature = "fixture"))`, like `panicking_at` (decision D5).
    #[cfg(any(test, feature = "fixture"))]
    pub const fn recording(limits: ConstructionCharge) -> Self {
        Self {
            lender: ConstructionBudget::new(limits),
            injected: None,
            recorded: Some(Vec::new()),
        }
    }

    /// A test-only lender that unwinds with a boxed `tag` at the `occurrence`-th request for
    /// `site`, before delegating, so the panicking event charges nothing; it records the box's
    /// address first ([`Self::raised_payload_address`]). It exists only under
    /// `cfg(any(test, feature = "fixture"))`; the `fixture` feature is enabled only from
    /// `[dev-dependencies]`, which `task-validator` checks mechanically (decision D5).
    #[cfg(any(test, feature = "fixture"))]
    pub const fn panicking_at(
        limits: ConstructionCharge,
        site: ConstructionChargeSite,
        occurrence: u64,
        tag: u64,
    ) -> Self {
        Self {
            lender: ConstructionBudget::new(limits),
            injected: Some(InjectedPanic {
                site,
                occurrence,
                seen: 0,
                tag,
                raised: None,
            }),
            recorded: None,
        }
    }
}

#[cfg(any(test, feature = "fixture"))]
impl ModelLoadBudget {
    /// The address of the payload box the test-only lender raised, if it did.
    #[must_use]
    pub fn raised_payload_address(&self) -> Option<usize> {
        self.injected.as_ref().and_then(|injected| injected.raised)
    }

    /// The requests a `recording` lender received, in arrival order; empty for any other lender.
    #[must_use]
    pub fn recorded_requests(&self) -> &[(ConstructionChargeSite, ConstructionChargeRequest)] {
        self.recorded.as_deref().unwrap_or(&[])
    }
}

impl ConstructionCharges for ModelLoadBudget {
    fn charge(
        &mut self,
        site: ConstructionChargeSite,
        request: ConstructionChargeRequest,
    ) -> Result<(), ConstructionInterrupted> {
        #[cfg(any(test, feature = "fixture"))]
        if let Some(injected) = self.injected.as_mut()
            && site == injected.site
        {
            injected.seen = injected.seen.saturating_add(1);
            if injected.seen == injected.occurrence {
                // The one deliberate unwind of the test-only injection lender (decision D5): a
                // real unwind at a real event boundary, caught by the stage's effects guard,
                // whose payload allocation the controls identify by address.
                let payload: Box<dyn Any + Send> = Box::new(injected.tag);
                injected.raised = Some(std::ptr::from_ref(payload.as_ref()).cast::<()>() as usize);
                std::panic::resume_unwind(payload);
            }
        }
        #[cfg(any(test, feature = "fixture"))]
        if let Some(recorded) = self.recorded.as_mut() {
            recorded.push((site, request));
        }
        self.lender.charge(site, request)
    }

    fn usage(&self) -> ConstructionCharge {
        self.lender.usage()
    }

    fn limits(&self) -> ConstructionCharge {
        self.lender.limits()
    }

    fn cause(&self) -> Option<&ConstructionChargeRefusal> {
        self.lender.cause()
    }
}

// =================================================================================================
// Sources, purposes and lifecycle vocabulary
// =================================================================================================

/// What a load body owns as its source: a projection of the completed declaration, and a borrowed
/// view of the source owner's own cause when the declaration is not complete. Grants no authority.
pub trait ModelLoadSource {
    /// The completed declaration, or `None` when the source child is not complete.
    fn declaration(&self) -> Option<&dyn WeightArtifactSource>;
    /// The source owner's own first cause, when it holds one.
    fn source_cause(&self) -> Option<ModelLoadSourceCauseView<'_>>;
}

/// A completed declaration object is its own source projection. It owns no cause: its constructor
/// either returned it or refused before it existed.
impl<T: WeightArtifactSource> ModelLoadSource for T {
    fn declaration(&self) -> Option<&dyn WeightArtifactSource> {
        Some(self)
    }

    fn source_cause(&self) -> Option<ModelLoadSourceCauseView<'_>> {
        None
    }
}

/// A borrowed view of a source owner's own cause.
pub enum ModelLoadSourceCauseView<'a> {
    /// The source's typed refusal.
    Refusal(&'a ModelRuntimeRefusal),
    /// The raw payload of a panic the source owner caught, lent opaquely.
    Panic(RetainedPanicView<'a>),
}

impl fmt::Debug for ModelLoadSourceCauseView<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refusal(refusal) => formatter.debug_tuple("Refusal").field(refusal).finish(),
            Self::Panic(view) => formatter.debug_tuple("Panic").field(view).finish(),
        }
    }
}

/// A mapping request, retained before any registry or derivation effect.
#[derive(Debug)]
pub enum ModelMappingInput {
    /// A caller-built mapping, resolved as given.
    Explicit(CanonicalTensorMapping),
    /// The original derivation of a mapping from the registry's names under one scheme.
    Derive(CanonicalNameScheme),
}

/// Why a body is loaded. Closed: a fact-only purpose never becomes a Graph construction.
#[derive(Debug)]
pub enum ModelLoadPurpose {
    /// Read the artifact stage only.
    ArtifactOnly,
    /// Build the tensor registry directly, with no artifact or bind prerequisite.
    RegistryOnly,
    /// Build the registry, then derive or take the mapping and resolve it.
    MappingOnly(ModelMappingInput),
    /// The whole path to a graph builder, with the declared component, the mapping request and the
    /// component's state schema, each retained through every operation and the outcome.
    Graph {
        component: ModelComponentRef,
        mapping: ModelMappingInput,
        state_schema: Vec<StateSchemaRef>,
    },
}

/// One stage of a load, in the order a Graph-purpose load runs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelLoadStep {
    Artifact,
    Bind,
    Registry,
    Derive,
    Resolve,
    Build,
}

impl ModelLoadStep {
    /// The construction phase this stage charges and stops at.
    #[must_use]
    pub const fn phase(self) -> ConstructionPhase {
        match self {
            Self::Artifact => ConstructionPhase::Artifact,
            Self::Bind => ConstructionPhase::Bind,
            Self::Registry => ConstructionPhase::Registry,
            Self::Derive | Self::Resolve => ConstructionPhase::Mapping,
            Self::Build => ConstructionPhase::Build,
        }
    }

    const fn slot(self) -> usize {
        match self {
            Self::Artifact => 0,
            Self::Bind => 1,
            Self::Registry => 2,
            Self::Derive => 3,
            Self::Resolve => 4,
            Self::Build => 5,
        }
    }
}

/// Where one stage stands. `Entered` is set before its first callback or allocation, `Returned`
/// only after its real reply is deposited.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelLoadPhaseState {
    Unentered,
    Entered,
    Returned,
}

impl ModelLoadPurpose {
    /// The stages this purpose runs, in order.
    const fn steps(&self) -> &'static [ModelLoadStep] {
        use ModelLoadStep::{Artifact, Bind, Build, Derive, Registry, Resolve};
        match self {
            Self::ArtifactOnly => &[Artifact],
            Self::RegistryOnly => &[Registry],
            Self::MappingOnly(ModelMappingInput::Explicit(_)) => &[Registry, Resolve],
            Self::MappingOnly(ModelMappingInput::Derive(_)) => &[Registry, Derive, Resolve],
            Self::Graph {
                mapping: ModelMappingInput::Explicit(_),
                ..
            } => &[Artifact, Bind, Registry, Resolve, Build],
            Self::Graph {
                mapping: ModelMappingInput::Derive(_),
                ..
            } => &[Artifact, Bind, Registry, Derive, Resolve, Build],
        }
    }

    const fn mapping(&self) -> Option<&ModelMappingInput> {
        match self {
            Self::MappingOnly(mapping) | Self::Graph { mapping, .. } => Some(mapping),
            Self::ArtifactOnly | Self::RegistryOnly => None,
        }
    }

    /// The declared component of a Graph purpose.
    #[must_use]
    pub const fn component(&self) -> Option<&ModelComponentRef> {
        match self {
            Self::Graph { component, .. } => Some(component),
            _ => None,
        }
    }

    /// The retained state schema of a Graph purpose.
    #[must_use]
    pub fn state_schema(&self) -> Option<&[StateSchemaRef]> {
        match self {
            Self::Graph { state_schema, .. } => Some(state_schema),
            _ => None,
        }
    }
}

/// Which owner holds a load's first cause. Written once, never cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FirstCauseOwner {
    Source,
    Refusal,
    Budget,
    Panic,
    Builder,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FirstCause {
    owner: FirstCauseOwner,
    marker: ModelLoadInterrupted,
}

/// A borrowed view of a load's first cause. Never a copy.
pub enum ModelLoadCauseView<'a> {
    /// The source owner's own cause.
    Source(ModelLoadSourceCauseView<'a>),
    /// The typed refusal in the body's refusal slot.
    Refusal(&'a ModelRuntimeRefusal),
    /// The lender's stored first refusal — the same reference the lender returns.
    Budget(&'a ConstructionChargeRefusal),
    /// The raw payload in the body's panic slot, lent opaquely.
    Panic(RetainedPanicView<'a>),
    /// The builder's refusal; `ModelGraphConstruction::cause` returns it.
    Builder,
}

impl fmt::Debug for ModelLoadCauseView<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(view) => formatter.debug_tuple("Source").field(view).finish(),
            Self::Refusal(refusal) => formatter.debug_tuple("Refusal").field(refusal).finish(),
            Self::Budget(cause) => formatter.debug_tuple("Budget").field(cause).finish(),
            Self::Panic(view) => formatter.debug_tuple("Panic").field(view).finish(),
            Self::Builder => formatter.write_str("Builder"),
        }
    }
}

// =================================================================================================
// Retained partial destinations
// =================================================================================================

/// The registry algorithm's destinations, retained in the body through every return: the cloned
/// format and facts, the artifact lengths, the registered descriptors, the owned names and indices,
/// the sidecar degrees, users, queue and visited count, and the completed registry.
#[derive(Debug, Default)]
pub struct TensorRegistryProgress {
    format: Option<WeightArtifactFormat>,
    source_artifacts: Vec<SourceArtifactFact>,
    artifact_lengths: Vec<u64>,
    tensors: BTreeMap<String, SourceTensorDescriptor>,
    names: Vec<String>,
    indices: BTreeMap<String, usize>,
    dependencies: Vec<usize>,
    users: Vec<Vec<usize>>,
    ready: VecDeque<usize>,
    visited: usize,
    completed: Option<TensorRegistry>,
}

impl TensorRegistryProgress {
    /// The format clone, until the completed registry takes it.
    #[must_use]
    pub const fn format(&self) -> Option<&WeightArtifactFormat> {
        self.format.as_ref()
    }
    /// The cloned fact table, until the completed registry takes it.
    #[must_use]
    pub fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.source_artifacts
    }
    #[must_use]
    pub fn artifact_lengths(&self) -> &[u64] {
        &self.artifact_lengths
    }
    /// The descriptors registered so far, until the completed registry takes them.
    #[must_use]
    pub const fn tensors(&self) -> &BTreeMap<String, SourceTensorDescriptor> {
        &self.tensors
    }
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }
    #[must_use]
    pub const fn indices(&self) -> &BTreeMap<String, usize> {
        &self.indices
    }
    #[must_use]
    pub fn dependencies(&self) -> &[usize] {
        &self.dependencies
    }
    #[must_use]
    pub fn users(&self) -> &[Vec<usize>] {
        &self.users
    }
    #[must_use]
    pub const fn ready(&self) -> &VecDeque<usize> {
        &self.ready
    }
    #[must_use]
    pub const fn visited(&self) -> usize {
        self.visited
    }
}

/// The mapping algorithm's destinations: the partial derived mapping, the resolved entries so far
/// and the completed resolved mapping.
#[derive(Debug, Default)]
pub struct CanonicalMappingProgress {
    derived: CanonicalTensorMapping,
    resolved_entries: BTreeMap<CanonicalTensorName, SourceTensorDescriptor>,
    completed: Option<ResolvedWeightMapping>,
}

impl CanonicalMappingProgress {
    /// The derived mapping, complete or partial (empty for an explicit request).
    #[must_use]
    pub const fn derived(&self) -> &CanonicalTensorMapping {
        &self.derived
    }
    /// The resolved entries so far, until the completed mapping takes them.
    #[must_use]
    pub const fn resolved_entries(&self) -> &BTreeMap<CanonicalTensorName, SourceTensorDescriptor> {
        &self.resolved_entries
    }
}

// =================================================================================================
// The body
// =================================================================================================

/// One retained model load. Owns the supplied source `S`, the purpose's declared inputs, the
/// cumulative budget, every partial registry and mapping destination, the first-cause discriminator,
/// the typed refusal slot and the raw panic slot. Neither `Clone` nor `Copy`.
///
/// The whole owner lives in one allocation, so moving the body (into its outcome, or into a Graph
/// construction) never moves the source, a child or a cause: every borrowed projection keeps its
/// address from the first stage through the outcome (pointer controls O05, PP05–PP07).
///
/// # Lifetime controls (corpus W03–W05)
///
/// A registry borrowed from the body cannot be used after the body moved into its outcome (W03):
///
/// ```compile_fail,E0505
/// use tenta_model_runtime::{ModelLoadBody, ModelLoadBudget, ModelLoadPurpose, TensorRegistry,
///     WeightArtifactSource};
/// fn w03<S: WeightArtifactSource>(source: S, budget: ModelLoadBudget) {
///     let mut body = ModelLoadBody::prepare(source, ModelLoadPurpose::RegistryOnly, budget);
///     let _ = TensorRegistry::of(&mut body);
///     let registry = body.registry();
///     let outcome = body.into_outcome();
///     let _ = registry.map(TensorRegistry::len);
///     drop(outcome);
/// }
/// ```
///
/// and the same code compiles when the borrow ends first:
///
/// ```
/// use tenta_model_runtime::{ModelLoadBody, ModelLoadBudget, ModelLoadPurpose, TensorRegistry,
///     WeightArtifactSource};
/// fn w03<S: WeightArtifactSource>(source: S, budget: ModelLoadBudget) {
///     let mut body = ModelLoadBody::prepare(source, ModelLoadPurpose::RegistryOnly, budget);
///     let _ = TensorRegistry::of(&mut body);
///     let registry = body.registry();
///     let _ = registry.map(TensorRegistry::len);
///     let outcome = body.into_outcome();
///     drop(outcome);
/// }
/// ```
///
/// A cause view cannot outlive the outcome it borrows (W04):
///
/// ```compile_fail,E0505
/// use tenta_model_runtime::{ModelLoadBody, WeightArtifactSource};
/// fn w04<S: WeightArtifactSource>(body: ModelLoadBody<S>) {
///     let outcome = body.into_outcome();
///     let cause = outcome.body().cause();
///     drop(outcome);
///     let _ = cause.is_some();
/// }
/// ```
///
/// ```
/// use tenta_model_runtime::{ModelLoadBody, WeightArtifactSource};
/// fn w04<S: WeightArtifactSource>(body: ModelLoadBody<S>) {
///     let outcome = body.into_outcome();
///     let cause = outcome.body().cause();
///     let _ = cause.is_some();
///     drop(outcome);
/// }
/// ```
///
/// The body and its lender are not `Clone` (W05):
///
/// ```compile_fail,E0277
/// fn assert_clone<T: Clone>() {}
/// assert_clone::<tenta_model_runtime::ModelLoadBody<tenta_model_runtime::GgufWeightSource>>();
/// ```
///
/// ```compile_fail,E0277
/// fn assert_clone<T: Clone>() {}
/// assert_clone::<tenta_model_runtime::ModelLoadBudget>();
/// ```
///
/// ```
/// fn assert_clone<T: Clone>() {}
/// // The source a body owns is itself `Clone`; only the owner is not.
/// assert_clone::<tenta_model_runtime::GgufWeightSource>();
/// ```
pub struct ModelLoadBody<S> {
    state: Box<ModelLoadState<S>>,
}

/// The fields of one retained load.
struct ModelLoadState<S> {
    /// This body's identity, written once by `prepare` and never reused (see `BODY_IDENTITY`).
    identity: u64,
    source: S,
    purpose: ModelLoadPurpose,
    steps: [ModelLoadPhaseState; 6],
    charges: ModelLoadBudget,
    progress: Option<ConstructionChargeSite>,
    registry: TensorRegistryProgress,
    mapping: CanonicalMappingProgress,
    first: Option<FirstCause>,
    refusal: Option<ModelRuntimeRefusal>,
    panic: Option<Box<dyn Any + Send>>,
}

impl<S> fmt::Debug for ModelLoadBody<S> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelLoadBody")
            .field("purpose", &self.state.purpose)
            .field("steps", &self.state.steps)
            .field("usage", &self.state.charges.usage())
            .field("progress", &self.state.progress)
            .field("first", &self.state.first)
            .field("refusal", &self.state.refusal)
            .field("panic", &self.state.panic.is_some())
            .finish_non_exhaustive()
    }
}

/// A stop inside one stage's effects guard, before it is deposited.
enum Halt {
    Budget,
    Refused(ModelRuntimeRefusal),
}

impl From<ModelRuntimeRefusal> for Halt {
    fn from(refusal: ModelRuntimeRefusal) -> Self {
        Self::Refused(refusal)
    }
}

/// The lender and the progress slot of one stage call, borrowed together.
struct Meter<'a> {
    charges: &'a mut ModelLoadBudget,
    progress: &'a mut Option<ConstructionChargeSite>,
    phase: ConstructionPhase,
}

impl Meter<'_> {
    /// Records the site first, then requests the charge (charge contract section 5, steps 1–3).
    fn charge(
        &mut self,
        event: ConstructionChargeEvent,
        item: usize,
        request: ConstructionChargeRequest,
    ) -> Result<(), Halt> {
        let site =
            ConstructionChargeSite::new(self.phase, event, u64::try_from(item).unwrap_or(u64::MAX));
        *self.progress = Some(site);
        self.charges.charge(site, request).map_err(|_| Halt::Budget)
    }
}

/// The disjoint fields one stage's guarded operations borrow.
struct StageFields<'a, S> {
    source: &'a S,
    purpose: &'a ModelLoadPurpose,
    meter: Meter<'a>,
    registry: &'a mut TensorRegistryProgress,
    mapping: &'a mut CanonicalMappingProgress,
}

impl<S: ModelLoadSource> ModelLoadBody<S> {
    /// Moves the actual supplied source, the purpose's inputs and the lender into one body, in the
    /// body's one allocation, and gives the body its identity. Runs no source callback, clone or
    /// comparison.
    pub fn prepare(source: S, purpose: ModelLoadPurpose, budget: ModelLoadBudget) -> Self {
        Self {
            state: Box::new(ModelLoadState {
                identity: BODY_IDENTITY.fetch_add(1, Ordering::Relaxed),
                source,
                purpose,
                steps: [ModelLoadPhaseState::Unentered; 6],
                charges: budget,
                progress: None,
                registry: TensorRegistryProgress::default(),
                mapping: CanonicalMappingProgress::default(),
                first: None,
                refusal: None,
                panic: None,
            }),
        }
    }

    /// The supplied source, retained for the body's whole life.
    pub const fn source(&self) -> &S {
        &self.state.source
    }

    /// The purpose and its retained inputs.
    pub const fn purpose(&self) -> &ModelLoadPurpose {
        &self.state.purpose
    }

    /// Where one stage stands.
    pub fn step(&self, step: ModelLoadStep) -> ModelLoadPhaseState {
        self.state
            .steps
            .get(step.slot())
            .copied()
            .unwrap_or(ModelLoadPhaseState::Unentered)
    }

    /// Read-only lender projection: usage, limits and cause. No mutable access escapes.
    pub const fn charges(&self) -> &ModelLoadBudget {
        &self.state.charges
    }

    /// The site of the last charge requested, recorded before the request.
    pub const fn progress(&self) -> Option<ConstructionChargeSite> {
        self.state.progress
    }

    /// The registry algorithm's retained destinations.
    pub const fn registry_progress(&self) -> &TensorRegistryProgress {
        &self.state.registry
    }

    /// The mapping algorithm's retained destinations.
    pub const fn mapping_progress(&self) -> &CanonicalMappingProgress {
        &self.state.mapping
    }

    /// The completed registry, once the registry stage returned.
    pub const fn registry(&self) -> Option<&TensorRegistry> {
        self.state.registry.completed.as_ref()
    }

    /// The completed resolved mapping, once the resolve stage returned.
    pub const fn resolved(&self) -> Option<&ResolvedWeightMapping> {
        self.state.mapping.completed.as_ref()
    }

    /// The first cause, selected by reference from its one owner.
    pub fn cause(&self) -> Option<ModelLoadCauseView<'_>> {
        let first = self.state.first?;
        match first.owner {
            FirstCauseOwner::Source => self
                .state
                .source
                .source_cause()
                .map(ModelLoadCauseView::Source),
            FirstCauseOwner::Refusal => {
                self.state.refusal.as_ref().map(ModelLoadCauseView::Refusal)
            }
            FirstCauseOwner::Budget => self.state.charges.cause().map(ModelLoadCauseView::Budget),
            FirstCauseOwner::Panic => self
                .state
                .panic
                .as_deref()
                .map(|payload| ModelLoadCauseView::Panic(RetainedPanicView::new(payload))),
            FirstCauseOwner::Builder => Some(ModelLoadCauseView::Builder),
        }
    }

    /// The marker a stage returned when the first cause was stored.
    pub fn interruption(&self) -> Option<ModelLoadInterrupted> {
        self.state.first.map(|first| first.marker)
    }

    /// Moves the whole body into its outcome. A Complete branch is selected only when the
    /// purpose's last stage returned, its destination is filled and no cause is held; every other
    /// state — refused, budget, panic, reentered, wrong purpose, or a Graph purpose, which a bare
    /// body cannot complete — is Interrupted with the same whole owner.
    pub fn into_outcome(self) -> ModelLoadOutcome<S> {
        let complete = self.state.first.is_none()
            && match self.state.purpose {
                ModelLoadPurpose::ArtifactOnly => {
                    self.step(ModelLoadStep::Artifact) == ModelLoadPhaseState::Returned
                }
                ModelLoadPurpose::RegistryOnly => {
                    self.step(ModelLoadStep::Registry) == ModelLoadPhaseState::Returned
                        && self.state.registry.completed.is_some()
                }
                ModelLoadPurpose::MappingOnly(_) => {
                    self.step(ModelLoadStep::Resolve) == ModelLoadPhaseState::Returned
                        && self.state.mapping.completed.is_some()
                }
                ModelLoadPurpose::Graph { .. } => false,
            };
        let retained = RetainedModelLoad { body: self };
        if !complete {
            return ModelLoadOutcome::Interrupted(retained);
        }
        match retained.body.state.purpose {
            ModelLoadPurpose::ArtifactOnly => ModelLoadOutcome::ArtifactComplete(retained),
            ModelLoadPurpose::RegistryOnly => ModelLoadOutcome::RegistryComplete(retained),
            ModelLoadPurpose::MappingOnly(_) | ModelLoadPurpose::Graph { .. } => {
                ModelLoadOutcome::MappingComplete(retained)
            }
        }
    }

    fn set(&mut self, step: ModelLoadStep, state: ModelLoadPhaseState) {
        if let Some(slot) = self.state.steps.get_mut(step.slot()) {
            *slot = state;
        }
    }

    /// Stores the first cause once and returns its marker.
    fn record(
        &mut self,
        owner: FirstCauseOwner,
        marker: ModelLoadInterrupted,
    ) -> ModelLoadInterrupted {
        match self.state.first {
            Some(first) => first.marker,
            None => {
                self.state.first = Some(FirstCause { owner, marker });
                marker
            }
        }
    }

    /// Deposits a typed refusal in the refusal slot and records it as the first cause.
    fn deposit(
        &mut self,
        phase: ConstructionPhase,
        refusal: ModelRuntimeRefusal,
    ) -> ModelLoadInterrupted {
        if self.state.first.is_none() && self.state.refusal.is_none() {
            self.state.refusal = Some(refusal);
        }
        self.record(
            FirstCauseOwner::Refusal,
            ModelLoadInterrupted::Refused { phase },
        )
    }

    fn deposit_protocol(
        &mut self,
        phase: ConstructionPhase,
        violation: LoadProtocolViolation,
    ) -> ModelLoadInterrupted {
        self.deposit(
            phase,
            ModelRuntimeRefusal::LoadProtocol { phase, violation },
        )
    }

    /// A budget marker is accepted only with a lender cause (rule R2); otherwise the lender broke
    /// its contract and a protocol refusal is deposited instead.
    fn budget_stop(&mut self, phase: ConstructionPhase) -> ModelLoadInterrupted {
        if self.state.charges.cause().is_some() {
            self.record(
                FirstCauseOwner::Budget,
                ModelLoadInterrupted::Budget { phase },
            )
        } else {
            self.deposit_protocol(phase, LoadProtocolViolation::LenderContract)
        }
    }

    /// Keeps the actual raw payload and records it as the first cause (rule R4).
    fn panic_stop(
        &mut self,
        phase: ConstructionPhase,
        payload: Box<dyn Any + Send>,
    ) -> ModelLoadInterrupted {
        if self.state.first.is_none() && self.state.panic.is_none() {
            self.state.panic = Some(payload);
        }
        self.record(
            FirstCauseOwner::Panic,
            ModelLoadInterrupted::Panic { phase },
        )
    }

    /// The fences of rule R1, in order, with no charge: a stored first cause, a wrong purpose, a
    /// missing source child, reentry, then stage order. Sets the stage Entered on success.
    fn enter(&mut self, step: ModelLoadStep) -> Result<(), ModelLoadInterrupted> {
        let phase = step.phase();
        if let Some(first) = self.state.first {
            return Err(first.marker);
        }
        let steps = self.state.purpose.steps();
        let Some(position) = steps.iter().position(|candidate| *candidate == step) else {
            return Err(self.deposit_protocol(phase, LoadProtocolViolation::WrongPurpose));
        };
        if self.state.source.declaration().is_none() {
            if self.state.source.source_cause().is_some() {
                return Err(self.record(FirstCauseOwner::Source, ModelLoadInterrupted::Source));
            }
            return Err(self.deposit_protocol(phase, LoadProtocolViolation::SourceIncomplete));
        }
        if self.step(step) != ModelLoadPhaseState::Unentered {
            return Err(self.deposit_protocol(phase, LoadProtocolViolation::Reentry));
        }
        let previous = position
            .checked_sub(1)
            .and_then(|index| steps.get(index).copied());
        if let Some(previous) = previous
            && self.step(previous) != ModelLoadPhaseState::Returned
        {
            return Err(self.deposit_protocol(phase, LoadProtocolViolation::StageMismatch));
        }
        self.set(step, ModelLoadPhaseState::Entered);
        Ok(())
    }

    /// Runs one stage: the fences, then its charges and operations inside one effects guard whose
    /// closure only borrows destinations that already exist in the body.
    fn run(
        &mut self,
        step: ModelLoadStep,
        operations: impl FnOnce(StageFields<'_, S>) -> Result<(), Halt>,
    ) -> Result<(), ModelLoadInterrupted> {
        self.enter(step)?;
        let phase = step.phase();
        let outcome = {
            let state = &mut *self.state;
            let fields = StageFields {
                source: &state.source,
                purpose: &state.purpose,
                meter: Meter {
                    charges: &mut state.charges,
                    progress: &mut state.progress,
                    phase,
                },
                registry: &mut state.registry,
                mapping: &mut state.mapping,
            };
            catch_unwind(AssertUnwindSafe(move || operations(fields)))
        };
        match outcome {
            Ok(Ok(())) => {
                self.set(step, ModelLoadPhaseState::Returned);
                Ok(())
            }
            Ok(Err(Halt::Refused(refusal))) => Err(self.deposit(phase, refusal)),
            Ok(Err(Halt::Budget)) => Err(self.budget_stop(phase)),
            Err(payload) => Err(self.panic_stop(phase, payload)),
        }
    }
}

/// The source's completed declaration inside a guarded stage. The fences guarantee it exists; a
/// source that withdraws it between the fence and the stage is a protocol refusal, not a panic.
fn declaration_of<S: ModelLoadSource>(
    source: &S,
    phase: ConstructionPhase,
) -> Result<&dyn WeightArtifactSource, Halt> {
    source
        .declaration()
        .ok_or(Halt::Refused(ModelRuntimeRefusal::LoadProtocol {
            phase,
            violation: LoadProtocolViolation::SourceIncomplete,
        }))
}

/// A completed predecessor child the stage order guarantees.
fn required<T>(child: Option<&T>, phase: ConstructionPhase) -> Result<&T, Halt> {
    child.ok_or(Halt::Refused(ModelRuntimeRefusal::LoadProtocol {
        phase,
        violation: LoadProtocolViolation::StageMismatch,
    }))
}

// =================================================================================================
// Outcomes
// =================================================================================================

/// The whole body, retained by an outcome. Exposes it read-only.
#[derive(Debug)]
pub struct RetainedModelLoad<S> {
    body: ModelLoadBody<S>,
}

impl<S> RetainedModelLoad<S> {
    /// The same body, read-only: source, registry, mapping, charges and cause projections.
    pub const fn body(&self) -> &ModelLoadBody<S> {
        &self.body
    }
}

/// The terminal state of a fact-only load. Every branch contains the same entire body.
#[derive(Debug)]
pub enum ModelLoadOutcome<S> {
    ArtifactComplete(RetainedModelLoad<S>),
    RegistryComplete(RetainedModelLoad<S>),
    MappingComplete(RetainedModelLoad<S>),
    Interrupted(RetainedModelLoad<S>),
}

impl<S> ModelLoadOutcome<S> {
    /// The retained body, whichever branch was selected.
    pub const fn body(&self) -> &ModelLoadBody<S> {
        match self {
            Self::ArtifactComplete(retained)
            | Self::RegistryComplete(retained)
            | Self::MappingComplete(retained)
            | Self::Interrupted(retained) => &retained.body,
        }
    }
}

// =================================================================================================
// Size measures (charge table section 5.1)
// =================================================================================================

/// `htext(h)`: the bytes of a hash's schema name.
fn htext(hash: &ContentHash) -> ChargeAmount {
    ChargeAmount::count(hash.domain().name().len())
}

/// `rtext(r)`: namespace + name + `htext` of the schema hash and of the body hash.
fn rtext(reference: &tenta_quant::RegisteredSemanticRef) -> ChargeAmount {
    let id = reference.id();
    ChargeAmount::count(id.namespace().as_str().len())
        + ChargeAmount::count(id.name().as_str().len())
        + htext(id.schema_hash())
        + htext(reference.body_hash())
}

/// `fmt(f)`: the text a format owns.
fn fmt_text(format: &WeightArtifactFormat) -> ChargeAmount {
    match format {
        WeightArtifactFormat::Gguf | WeightArtifactFormat::Safetensors => ChargeAmount::ZERO,
        WeightArtifactFormat::Sharded { format, .. } => ChargeAmount::count(format.as_str().len()),
        WeightArtifactFormat::Vendor { vendor, format, .. } => {
            ChargeAmount::count(vendor.as_str().len()) + ChargeAmount::count(format.as_str().len())
        }
    }
}

fn parameters_text(parameters: Option<&(ContentHash, ContentHash)>) -> ChargeAmount {
    parameters.map_or(ChargeAmount::ZERO, |(schema, body)| {
        htext(schema) + htext(body)
    })
}

fn derivation_text(derivation: &SourceDerivation) -> ChargeAmount {
    let transform = match &derivation.transform {
        SourceTransformIdentity::Registered(reference) => rtext(reference),
        SourceTransformIdentity::SourceOnly {
            container,
            spelling,
            ..
        } => ChargeAmount::count(container.len()) + ChargeAmount::count(spelling.len()),
    };
    transform
        + parameters_text(derivation.parameters.as_ref())
        + derivation
            .declared_output_hash
            .as_ref()
            .map_or(ChargeAmount::ZERO, htext)
}

/// `(Σfact, Σfactobjs)` of a fact table.
fn facts_measure(facts: &[SourceArtifactFact]) -> (ChargeAmount, ChargeAmount) {
    facts.iter().fold(
        (ChargeAmount::ZERO, ChargeAmount::ZERO),
        |(text, objects), fact| {
            let fact_text = ChargeAmount::count(fact.relative_locator.len())
                + fact
                    .archive_member
                    .as_ref()
                    .map_or(ChargeAmount::ZERO, |member| {
                        ChargeAmount::count(member.len())
                    })
                + fmt_text(&fact.format)
                + fact
                    .declared_hash
                    .as_ref()
                    .map_or(ChargeAmount::ZERO, htext)
                + fact
                    .derivation
                    .as_ref()
                    .map_or(ChargeAmount::ZERO, derivation_text);
            let fact_objects = ChargeAmount::of(1)
                + fact
                    .derivation
                    .as_ref()
                    .map_or(ChargeAmount::ZERO, |derivation| {
                        ChargeAmount::count(derivation.inputs.len())
                    });
            (text + fact_text, objects + fact_objects)
        },
    )
}

/// `etext(e)`: the text a source encoding owns.
fn encoding_text(encoding: &SourceEncoding) -> ChargeAmount {
    let value = match encoding.value_identity() {
        SourceValueIdentity::EncodedStorage(reference) => rtext(reference),
        SourceValueIdentity::Scalar(_) | SourceValueIdentity::SourceOnly => ChargeAmount::ZERO,
    };
    ChargeAmount::count(encoding.container().len())
        + ChargeAmount::count(encoding.spelling().len())
        + value
        + encoding
            .storage_reference()
            .map_or(ChargeAmount::ZERO, rtext)
        + encoding
            .layout_reference()
            .map_or(ChargeAmount::ZERO, rtext)
        + parameters_text(encoding.parameters())
}

/// `objs(d)`, `text(d)`, `shape(d)` and `validate(d)` of one descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DescriptorMeasure {
    objs: ChargeAmount,
    text: ChargeAmount,
    shape: ChargeAmount,
    validate: ChargeAmount,
}

impl DescriptorMeasure {
    /// `work(d) = objs(d) + text(d) + shape(d)`.
    fn work(self) -> ChargeAmount {
        self.objs + self.text + self.shape
    }
}

fn descriptor_measure(descriptor: &SourceTensorDescriptor) -> DescriptorMeasure {
    let sidecars = descriptor.sidecars();
    let sidecar_text = sidecars.iter().fold(ChargeAmount::ZERO, |sum, binding| {
        sum + ChargeAmount::count(binding.tensor_name.len())
            + binding
                .binding_semantic
                .as_ref()
                .map_or(ChargeAmount::ZERO, rtext)
            + parameters_text(binding.parameters.as_ref())
    });
    let mut measure = DescriptorMeasure {
        objs: ChargeAmount::of(1) + ChargeAmount::count(sidecars.len()),
        text: ChargeAmount::count(descriptor.name().len())
            + encoding_text(descriptor.source_encoding())
            + sidecar_text,
        shape: ChargeAmount::count(descriptor.dimensions().len()),
        validate: ChargeAmount::count(descriptor.dimensions().len())
            + ChargeAmount::count(sidecars.len()),
    };
    match descriptor.payload() {
        SourcePayload::WireList { chunks, .. } => {
            measure.objs = measure.objs + ChargeAmount::count(chunks.len());
            measure.validate = measure.validate + ChargeAmount::count(chunks.len());
        }
        SourcePayload::ByteStrings { items } => {
            measure.objs = measure.objs + ChargeAmount::count(items.len());
            measure.validate = measure.validate + ChargeAmount::count(items.len());
        }
        SourcePayload::BitPacked { bit_strides, .. } => {
            measure.shape = measure.shape + ChargeAmount::count(bit_strides.len());
        }
        SourcePayload::Sparse {
            values, indices, ..
        } => {
            for child in [values.as_ref(), indices.as_ref()] {
                let inner = descriptor_measure(child);
                measure.objs = measure.objs + inner.objs;
                measure.text = measure.text + inner.text;
                measure.shape = measure.shape + inner.shape;
                measure.validate = measure.validate + inner.validate;
            }
        }
        SourcePayload::Dense { .. } | SourcePayload::Blocks { .. } | SourcePayload::Empty => {}
    }
    measure
}

/// `(K, mtext)`: entry count, and key bytes plus owned value bytes (`Text`, `Bytes`; `htext` for
/// `Array`; nothing for numbers).
fn metadata_measure(metadata: &ArtifactMetadata) -> (ChargeAmount, ChargeAmount) {
    let text = metadata
        .entries
        .iter()
        .fold(ChargeAmount::ZERO, |sum, (key, value)| {
            let owned = match value {
                MetadataScalar::Text(text) => ChargeAmount::count(text.len()),
                MetadataScalar::Bytes(bytes) => ChargeAmount::count(bytes.len()),
                MetadataScalar::Array(hash) => htext(hash),
                MetadataScalar::Unsigned(_)
                | MetadataScalar::Signed(_)
                | MetadataScalar::Float(_)
                | MetadataScalar::Bool(_)
                | MetadataScalar::Float32Bits(_) => ChargeAmount::ZERO,
            };
            sum + ChargeAmount::count(key.len()) + owned
        });
    (ChargeAmount::count(metadata.entries.len()), text)
}

/// `id`: the bytes of `component.id().to_string()` (`name/v{version}`), computed without
/// allocating.
fn component_id_text(component: &ModelComponentRef) -> ChargeAmount {
    let id = component.id();
    let mut digits = 1_usize;
    let mut version = id.version();
    while version >= 10 {
        version /= 10;
        digits += 1;
    }
    ChargeAmount::count(id.name().as_str().len()) + 2 + ChargeAmount::count(digits)
}

fn request(
    objects: ChargeAmount,
    text_bytes: ChargeAmount,
    work: ChargeAmount,
    shape_slots: ChargeAmount,
) -> ConstructionChargeRequest {
    ConstructionChargeRequest::bundle(objects, text_bytes, work, shape_slots)
}

/// The `RegisterTensor` bundle (charge table section 5.2): objects `1 + objs(d)`, text
/// `2q + text(d)`, work `2 + validate(d) + 2·text_probe(n, q) + q + work(d)`, slots `shape(d)`.
/// The components are computed in the order Objects, TextBytes, Work, ShapeSlots, so the first
/// overflowing component names the `CalculationOverflow` (control P12b).
fn register_tensor_request(
    q: ChargeAmount,
    measure: DescriptorMeasure,
    n: ChargeAmount,
) -> ConstructionChargeRequest {
    request(
        ChargeAmount::of(1) + measure.objs,
        q * 2 + measure.text,
        ChargeAmount::of(2)
            + measure.validate
            + ChargeAmount::text_probe(n, q) * 2
            + q
            + measure.work(),
        measure.shape,
    )
}

// =================================================================================================
// Stages as loans of the body
// =================================================================================================

/// Stage one: the container's metadata has been read. A unique loan of the body.
#[derive(Debug)]
pub struct ArtifactStage<'owner, S> {
    body: &'owner mut ModelLoadBody<S>,
}

/// Stage two: the artifact is bound to the declared component.
#[derive(Debug)]
pub struct ManifestStage<'owner, S> {
    body: &'owner mut ModelLoadBody<S>,
}

/// Stage three: every tensor named and bounds-checked.
#[derive(Debug)]
pub struct RegistryStage<'owner, S> {
    body: &'owner mut ModelLoadBody<S>,
}

/// Stage four: canonical names bound to tensors.
#[derive(Debug)]
pub struct MappedStage<'owner, S> {
    body: &'owner mut ModelLoadBody<S>,
}

impl<'owner, S: ModelLoadSource> ArtifactStage<'owner, S> {
    /// Reads the source's metadata stage, refusing a container this build cannot read. Event
    /// `ArtifactRead` `(1, fmt, 1 + fmt, 0)`: `require_reader` on the borrowed format, with the
    /// `NoReaderForFormat` diagnostic reserved. The body retains the source, so nothing is copied.
    pub fn of(original: &'owner mut ModelLoadBody<S>) -> Result<Self, ModelLoadInterrupted> {
        original.run(ModelLoadStep::Artifact, |fields| {
            let StageFields {
                source, mut meter, ..
            } = fields;
            let declaration = declaration_of(source, ConstructionPhase::Artifact)?;
            let format = declaration.format();
            let f = fmt_text(format);
            meter.charge(
                ConstructionChargeEvent::ArtifactRead,
                0,
                request(
                    ChargeAmount::of(1),
                    f,
                    ChargeAmount::of(1) + f,
                    ChargeAmount::ZERO,
                ),
            )?;
            format.require_reader()?;
            Ok(())
        })?;
        Ok(Self { body: original })
    }

    /// The source's original metadata.
    pub fn metadata(&self) -> Option<&ArtifactMetadata> {
        self.body
            .state
            .source
            .declaration()
            .map(WeightArtifactSource::metadata)
    }

    /// Stage two: the declared component's artifact hash and format are matched against what was
    /// read, and a source with more than one artifact is refused until owner-authenticated
    /// association exists (decision D6). Event `BindChecks` `(2, max(id, ha + hc), 36 + fmt, 0)`.
    pub fn bind(self) -> Result<ManifestStage<'owner, S>, ModelLoadInterrupted> {
        self.body.run(ModelLoadStep::Bind, |fields| {
            let StageFields {
                source,
                purpose,
                mut meter,
                ..
            } = fields;
            let declaration = declaration_of(source, ConstructionPhase::Bind)?;
            let component = required(purpose.component(), ConstructionPhase::Bind)?;
            let f = fmt_text(declaration.format());
            let id = component_id_text(component);
            let hashes = htext(declaration.artifact_hash()) + htext(component.artifact_hash());
            let reservation = match (id.units(), hashes.units()) {
                (Some(id), Some(hashes)) => ChargeAmount::of(id.max(hashes)),
                (None, _) => id,
                (_, None) => hashes,
            };
            meter.charge(
                ConstructionChargeEvent::BindChecks,
                0,
                request(
                    ChargeAmount::of(2),
                    reservation,
                    ChargeAmount::of(36) + f,
                    ChargeAmount::ZERO,
                ),
            )?;
            let matches = declaration
                .artifact_hash()
                .try_equals(component.artifact_hash())
                .map_err(ModelRuntimeRefusal::Core)?;
            if !matches {
                return Err(Halt::Refused(
                    ModelRuntimeRefusal::ComponentContractViolated {
                        component: component.id().to_string(),
                        check: crate::error::ComponentCheck::ArtifactHash,
                    },
                ));
            }
            if declaration.format() != component.format() {
                return Err(Halt::Refused(
                    ModelRuntimeRefusal::ComponentContractViolated {
                        component: component.id().to_string(),
                        check: crate::error::ComponentCheck::ArtifactFormat,
                    },
                ));
            }
            if declaration.source_artifacts().len() != 1 {
                return Err(Halt::Refused(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "multiple artifacts require owner-authenticated association",
                )));
            }
            Ok(())
        })?;
        Ok(ManifestStage { body: self.body })
    }
}

impl<'owner, S: ModelLoadSource> ManifestStage<'owner, S> {
    /// The declared component the artifact was bound to; the body retains it, nothing is cloned.
    pub fn component(&self) -> Option<&crate::component::ComponentId> {
        self.body
            .state
            .purpose
            .component()
            .map(ModelComponentRef::id)
    }

    /// Stage three: the tensor registry, built by the original algorithm on the same body.
    pub fn registry(self) -> Result<RegistryStage<'owner, S>, ModelLoadInterrupted> {
        TensorRegistry::of(self.body)?;
        Ok(RegistryStage { body: self.body })
    }
}

impl<'owner, S: ModelLoadSource> RegistryStage<'owner, S> {
    /// The completed registry.
    pub fn registry(&self) -> Option<&TensorRegistry> {
        self.body.registry()
    }

    /// Stage four: derives the mapping when the purpose requested a derivation, then resolves the
    /// retained mapping request against the registry.
    pub fn map(self) -> Result<MappedStage<'owner, S>, ModelLoadInterrupted> {
        if matches!(
            self.body.state.purpose.mapping(),
            Some(ModelMappingInput::Derive(_))
        ) {
            CanonicalTensorMapping::derive(self.body)?;
        }
        CanonicalTensorMapping::resolve(self.body)?;
        Ok(MappedStage { body: self.body })
    }
}

impl<S: ModelLoadSource> MappedStage<'_, S> {
    /// The completed resolved mapping.
    pub fn resolved(&self) -> Option<&ResolvedWeightMapping> {
        self.body.resolved()
    }

    /// The declared component.
    pub fn component(&self) -> Option<&crate::component::ComponentId> {
        self.body
            .state
            .purpose
            .component()
            .map(ModelComponentRef::id)
    }

    /// Stage five: the graph builder, on the same retained Graph construction, after its mapped
    /// loan ended. It checks the construction's own completed mapping state; no tag or unrelated
    /// mapped view can satisfy it.
    pub fn build<B: ModelGraphBuilder<Source = S>>(
        original: &mut ModelGraphConstruction<B>,
    ) -> Result<(), ModelLoadInterrupted> {
        original.build()
    }
}

// =================================================================================================
// The registry and mapping algorithms on the body
// =================================================================================================

impl TensorRegistry {
    /// Builds the registry from the body's source, refusing a duplicate name, a tensor that does
    /// not fit the artifact, an extent whose arithmetic would wrap, a missing or cyclic sidecar and
    /// more tensors than this crate admits — in the original order — and charging every event of
    /// charge table section 5.2 before the operations it pays for. Every partial destination stays
    /// in the body.
    pub fn of<S: ModelLoadSource>(
        original: &mut ModelLoadBody<S>,
    ) -> Result<(), ModelLoadInterrupted> {
        original.run(ModelLoadStep::Registry, |fields| {
            let StageFields {
                source,
                mut meter,
                registry,
                ..
            } = fields;
            let declaration = declaration_of(source, ConstructionPhase::Registry)?;
            registry_operations(declaration, &mut meter, registry)
        })
    }
}

fn registry_operations(
    source: &dyn WeightArtifactSource,
    meter: &mut Meter<'_>,
    registry: &mut TensorRegistryProgress,
) -> Result<(), Halt> {
    use ConstructionChargeEvent as Event;
    let TensorRegistryProgress {
        format: format_clone,
        source_artifacts,
        artifact_lengths,
        tensors,
        names,
        indices,
        dependencies,
        users,
        ready,
        visited,
        completed,
    } = registry;
    let one = ChargeAmount::of(1);
    let zero = ChargeAmount::ZERO;

    let format = source.format();
    let f = fmt_text(format);
    meter.charge(
        Event::RegistryStart,
        0,
        request(
            ChargeAmount::of(2),
            f * 2,
            ChargeAmount::of(2) + f * 2,
            zero,
        ),
    )?;
    *format_clone = Some(format.clone());
    format.require_reader()?;
    let declared = source.tensors();
    let count = declared.len() as u64;
    if count > MAX_ARTIFACT_TENSORS {
        return Err(Halt::Refused(ModelRuntimeRefusal::LimitExceeded {
            name: "artifact tensors",
            value: count,
            limit: MAX_ARTIFACT_TENSORS,
        }));
    }
    let artifact_len = source.artifact_len();
    let facts = source.source_artifacts();
    let (fact_text, fact_objects) = facts_measure(facts);
    meter.charge(
        Event::CopyArtifactFacts,
        0,
        request(fact_objects, fact_text, fact_objects + fact_text, zero),
    )?;
    source_artifacts.extend_from_slice(facts);
    let a = ChargeAmount::count(facts.len());
    meter.charge(
        Event::DigestArtifactFacts,
        0,
        request(zero, zero, one + a + fact_text, zero),
    )?;
    source_artifact_facts_digest(source_artifacts)?;
    meter.charge(
        Event::SortArtifactFacts,
        0,
        request(zero, zero, a * (one + a.bits()), zero),
    )?;
    source_artifacts.sort_by_key(|artifact| artifact.ordinal);
    meter.charge(
        Event::ArtifactLengths,
        0,
        request(a, zero, ChargeAmount::of(34) + a + f, zero),
    )?;
    let primary = source_artifacts
        .first()
        .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
            "missing primary source artifact",
        ))?;
    if primary.role != 0
        || primary.format != *format
        || primary.byte_length != artifact_len
        || primary.declared_hash.as_ref() != Some(source.artifact_hash())
    {
        return Err(Halt::Refused(ModelRuntimeRefusal::SourceGeometryInvalid(
            "primary source declaration",
        )));
    }
    artifact_lengths.extend(source_artifacts.iter().map(|artifact| artifact.byte_length));

    for (index, descriptor) in declared.iter().enumerate() {
        let q = ChargeAmount::count(descriptor.name().len());
        let measure = descriptor_measure(descriptor);
        meter.charge(
            Event::RegisterTensor,
            index,
            register_tensor_request(q, measure, ChargeAmount::count(tensors.len())),
        )?;
        if descriptor.name().is_empty() {
            return Err(Halt::Refused(ModelRuntimeRefusal::SourceGeometryInvalid(
                "unnamed source binding",
            )));
        }
        // The element count is computed for its overflow check even where nothing reads the
        // number: a tensor whose dimensions multiply past `u64` has a `byte_len` that means
        // nothing, and the refusal is the point rather than the value.
        descriptor.validate_source(artifact_lengths)?;
        if tensors.contains_key(descriptor.name()) {
            return Err(Halt::Refused(ModelRuntimeRefusal::DuplicateSourceTensor {
                name: descriptor.name().to_owned(),
            }));
        }
        tensors.insert(descriptor.name().to_owned(), descriptor.clone());
    }

    // Owned names and indices (N-3): nothing retained borrows the body's own registry keys.
    for (index, name) in tensors.keys().enumerate() {
        let q = ChargeAmount::count(name.len());
        meter.charge(
            Event::IndexTensorName,
            index,
            request(
                ChargeAmount::of(2),
                q * 2,
                one + q * 2 + ChargeAmount::text_probe(ChargeAmount::count(index), q),
                zero,
            ),
        )?;
        names.push(name.clone());
        indices.insert(name.clone(), index);
    }

    let d = ChargeAmount::count(names.len());
    meter.charge(Event::SidecarTables, 0, request(d * 2, zero, d * 2, zero))?;
    dependencies.resize(names.len(), 0);
    users.resize(names.len(), Vec::new());
    for (index, descriptor) in tensors.values().enumerate() {
        let sidecars = descriptor.sidecars();
        let work = sidecars.iter().fold(one, |sum, binding| {
            sum + ChargeAmount::of(2)
                + ChargeAmount::text_probe(d, ChargeAmount::count(binding.tensor_name.len()))
        });
        meter.charge(
            Event::SidecarEdges,
            index,
            request(ChargeAmount::count(sidecars.len()), zero, work, zero),
        )?;
        for binding in sidecars {
            let referenced = *indices.get(binding.tensor_name.as_str()).ok_or(
                ModelRuntimeRefusal::SourceGeometryInvalid("missing sidecar source tensor"),
            )?;
            let degree =
                dependencies
                    .get_mut(index)
                    .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "missing sidecar source tensor",
                    ))?;
            *degree = degree
                .checked_add(1)
                .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "sidecar source degree",
                ))?;
            users
                .get_mut(referenced)
                .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "missing sidecar source tensor",
                ))?
                .push(index);
            if binding.group_axis.is_some() != binding.group_size.is_some() {
                return Err(Halt::Refused(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "incomplete sidecar group geometry",
                )));
            }
        }
    }
    meter.charge(Event::ReadyInit, 0, request(d, zero, d, zero))?;
    for (index, count) in dependencies.iter().enumerate() {
        if *count == 0 {
            ready.push_back(index);
        }
    }
    // The queue never holds more than `D` entries in total; its slots were reserved above. Each
    // event is sized from the entry at the front before the pop, so a refused event leaves it queued.
    while let Some(&referenced) = ready.front() {
        let released = users
            .get(referenced)
            .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                "missing sidecar source tensor",
            ))?;
        meter.charge(
            Event::ReleaseTensor,
            referenced,
            request(
                zero,
                zero,
                one + ChargeAmount::count(released.len()) * 2,
                zero,
            ),
        )?;
        ready.pop_front();
        *visited += 1;
        for user in released {
            let degree =
                dependencies
                    .get_mut(*user)
                    .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "missing sidecar source tensor",
                    ))?;
            *degree = degree
                .checked_sub(1)
                .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "sidecar source degree",
                ))?;
            if *degree == 0 {
                ready.push_back(*user);
            }
        }
    }
    if *visited != names.len() {
        return Err(Halt::Refused(ModelRuntimeRefusal::SourceGeometryInvalid(
            "sidecar source cycle",
        )));
    }
    let metadata = source.metadata();
    let (k, mtext) = metadata_measure(metadata);
    let h = htext(source.artifact_hash());
    meter.charge(
        Event::RegistryFinish,
        0,
        request(one + k, h + mtext, one + h + k + mtext, zero),
    )?;
    let format = format_clone
        .take()
        .ok_or(ModelRuntimeRefusal::LoadProtocol {
            phase: ConstructionPhase::Registry,
            violation: LoadProtocolViolation::StageMismatch,
        })?;
    *completed = Some(TensorRegistry {
        format,
        artifact_hash: source.artifact_hash().clone(),
        artifact_len,
        source_artifacts: std::mem::take(source_artifacts),
        metadata: metadata.clone(),
        tensors: std::mem::take(tensors),
    });
    Ok(())
}

impl CanonicalTensorMapping {
    /// Builds the whole mapping for the body's registry by canonicalising every name it declares,
    /// into the body's partial derived mapping (purpose `Derive` only).
    ///
    /// Total or nothing: one container name the scheme cannot canonicalise refuses the whole
    /// mapping, and two container names that canonicalise onto one name refuse through
    /// [`Self::map`]'s existing both-directions check. A partial mapping is not a smaller answer,
    /// it is a model with a hole in it, and [`Self::resolve`] would refuse it one stage later
    /// anyway — refusing here says which spelling was the problem. The partial mapping stays in
    /// the body either way. Each name is one `DeriveEntry` event.
    pub fn derive<S: ModelLoadSource>(
        original: &mut ModelLoadBody<S>,
    ) -> Result<(), ModelLoadInterrupted> {
        original.run(ModelLoadStep::Derive, |fields| {
            let StageFields {
                purpose,
                mut meter,
                registry,
                mapping,
                ..
            } = fields;
            let Some(ModelMappingInput::Derive(scheme)) = purpose.mapping() else {
                return Err(Halt::Refused(ModelRuntimeRefusal::LoadProtocol {
                    phase: ConstructionPhase::Mapping,
                    violation: LoadProtocolViolation::WrongPurpose,
                }));
            };
            let registry = required(registry.completed.as_ref(), ConstructionPhase::Mapping)?;
            derive_operations(*scheme, registry, &mut meter, &mut mapping.derived)
        })
    }

    /// Resolves the retained mapping request against the body's registry, total in both
    /// directions, into the body's resolved destination.
    ///
    /// A canonical name with no source tensor is a hole in the model; a source tensor no canonical
    /// name claims is a weight nobody declared, which is how an extra tensor rides into a bundle.
    /// Both are refused.
    pub fn resolve<S: ModelLoadSource>(
        original: &mut ModelLoadBody<S>,
    ) -> Result<(), ModelLoadInterrupted> {
        original.run(ModelLoadStep::Resolve, |fields| {
            let StageFields {
                purpose,
                mut meter,
                registry,
                mapping,
                ..
            } = fields;
            let CanonicalMappingProgress {
                derived,
                resolved_entries,
                completed,
            } = mapping;
            let requested = match purpose.mapping() {
                Some(ModelMappingInput::Explicit(mapping)) => mapping,
                Some(ModelMappingInput::Derive(_)) => &*derived,
                None => {
                    return Err(Halt::Refused(ModelRuntimeRefusal::LoadProtocol {
                        phase: ConstructionPhase::Mapping,
                        violation: LoadProtocolViolation::WrongPurpose,
                    }));
                }
            };
            let registry = required(registry.completed.as_ref(), ConstructionPhase::Mapping)?;
            resolve_operations(requested, registry, &mut meter, resolved_entries, completed)
        })
    }
}

fn derive_operations(
    scheme: CanonicalNameScheme,
    registry: &TensorRegistry,
    meter: &mut Meter<'_>,
    derived: &mut CanonicalTensorMapping,
) -> Result<(), Halt> {
    // Hugging Face paths: `c` bounds the canonical length ("blk." + ten digits + "." + the longest
    // canonical suffix), and the translation scans the table's rows.
    let rows = HUGGING_FACE_LAYER_MODULES.len() + HUGGING_FACE_TOP_LEVEL.len();
    let longest = HUGGING_FACE_LAYER_MODULES
        .iter()
        .chain(HUGGING_FACE_TOP_LEVEL)
        .map(|(_, canonical)| canonical.len())
        .max()
        .unwrap_or(0);
    let hugging_face_bound = ChargeAmount::of(15) + ChargeAmount::count(longest);
    for (index, name) in registry.names().enumerate() {
        let q = ChargeAmount::count(name.len());
        let n = ChargeAmount::count(derived.len());
        let (c, canon) = match scheme {
            CanonicalNameScheme::GgufBlockNames => (q, ChargeAmount::of(1) + q),
            CanonicalNameScheme::HuggingFaceModulePaths => (
                hugging_face_bound,
                ChargeAmount::of(1) + q + ChargeAmount::scan(ChargeAmount::count(rows), q),
            ),
        };
        let reservation = match (c.units(), q.units()) {
            (Some(c), Some(q)) => ChargeAmount::of(c.max(q).max(MALFORMED_CANONICAL_NAME_BYTES)),
            (None, _) => c,
            (_, None) => q,
        };
        meter.charge(
            ConstructionChargeEvent::DeriveEntry,
            index,
            request(
                ChargeAmount::of(2),
                c + q + reservation,
                canon + ChargeAmount::text_probe(n, c) * 2 + ChargeAmount::scan(n, q) + c + q,
                ChargeAmount::ZERO,
            ),
        )?;
        let canonical = scheme.canonicalize(name)?;
        derived.map(canonical, name)?;
    }
    Ok(())
}

fn resolve_operations(
    requested: &CanonicalTensorMapping,
    registry: &TensorRegistry,
    meter: &mut Meter<'_>,
    resolved: &mut BTreeMap<CanonicalTensorName, SourceTensorDescriptor>,
    completed: &mut Option<ResolvedWeightMapping>,
) -> Result<(), Halt> {
    use ConstructionChargeEvent as Event;
    let zero = ChargeAmount::ZERO;
    let d = ChargeAmount::count(registry.len());
    for (index, (canonical, source)) in requested.entries.iter().enumerate() {
        let c = ChargeAmount::count(canonical.as_str().len());
        let s = ChargeAmount::count(source.len());
        meter.charge(
            Event::ResolveLookup,
            index,
            request(
                ChargeAmount::of(1),
                c,
                ChargeAmount::of(2) + ChargeAmount::text_probe(d, s),
                zero,
            ),
        )?;
        let descriptor =
            registry
                .tensor(source)
                .ok_or_else(|| ModelRuntimeRefusal::TensorMappingMismatch {
                    canonical_name: canonical.as_str().to_owned(),
                })?;
        if descriptor.encoding.use_class() == SourceUse::Intermediate {
            return Err(Halt::Refused(ModelRuntimeRefusal::SourceGeometryInvalid(
                "intermediate source is not a canonical weight",
            )));
        }
        let measure = descriptor_measure(descriptor);
        meter.charge(
            Event::ResolveEntry,
            index,
            request(
                measure.objs,
                c + measure.text,
                c + measure.work()
                    + ChargeAmount::text_probe(ChargeAmount::count(resolved.len()), c),
                measure.shape,
            ),
        )?;
        resolved.insert(canonical.clone(), descriptor.clone());
    }
    let e = ChargeAmount::count(requested.entries.len());
    for (index, name) in registry.names().enumerate() {
        let q = ChargeAmount::count(name.len());
        meter.charge(
            Event::ResolveCoverage,
            index,
            request(ChargeAmount::of(1), q, ChargeAmount::scan(e, q), zero),
        )?;
        if !requested.entries.values().any(|source| source == name) {
            return Err(Halt::Refused(ModelRuntimeRefusal::TensorMappingMismatch {
                canonical_name: name.clone(),
            }));
        }
    }
    let f = fmt_text(&registry.format);
    let h = htext(&registry.artifact_hash);
    meter.charge(
        Event::ResolveFinish,
        0,
        request(
            ChargeAmount::of(2),
            f + h,
            ChargeAmount::of(2) + f + h,
            zero,
        ),
    )?;
    *completed = Some(ResolvedWeightMapping {
        format: registry.format.clone(),
        artifact_hash: registry.artifact_hash.clone(),
        entries: std::mem::take(resolved),
    });
    Ok(())
}

// =================================================================================================
// The graph builder contract
// =================================================================================================

/// What a graph builder needs and what it produces.
///
/// The associated types keep this crate out of the graph layer: an architecture builder chooses
/// its own concrete source, its own partial progress, its own graph and its own typed refusal. The
/// common path insists that the builder is reached last, through the same retained construction,
/// and is lent the resolved mapping, the original metadata, the declared component and the state
/// schema, plus the target destinations and the same cumulative lender.
pub trait ModelGraphBuilder {
    /// The concrete source this builder accepts; nothing else can impersonate it.
    type Source: ModelLoadSource;
    /// Progress the builder accumulates before each next effect; the caller initializes it.
    type Partial;
    /// The graph this builder produces.
    type Graph;
    /// The builder's own typed refusal.
    type Refusal;

    fn build(
        &mut self,
        input: ModelGraphBuildInput<'_, Self::Source>,
        target: &mut ModelGraphBuildTarget<'_, Self::Partial, Self::Graph, Self::Refusal>,
    ) -> Result<(), ModelLoadInterrupted>;
}

/// An operation-scoped, read-only lender of the retained source, resolved mapping, original
/// metadata, declared component and state schema. Its references cannot outlive the build call.
pub struct ModelGraphBuildInput<'a, S> {
    source: &'a S,
    resolved: &'a ResolvedWeightMapping,
    metadata: &'a ArtifactMetadata,
    component: &'a ModelComponentRef,
    state_schema: &'a [StateSchemaRef],
}

impl<'a, S> ModelGraphBuildInput<'a, S> {
    pub const fn source(&self) -> &'a S {
        self.source
    }
    pub const fn resolved(&self) -> &'a ResolvedWeightMapping {
        self.resolved
    }
    /// The **original** `ArtifactMetadata` of the retained source, not the registry's clone.
    pub const fn metadata(&self) -> &'a ArtifactMetadata {
        self.metadata
    }
    pub const fn component(&self) -> &'a ModelComponentRef {
        self.component
    }
    pub const fn state_schema(&self) -> &'a [StateSchemaRef] {
        self.state_schema
    }
}

/// The builder's destinations, lent from the retained construction, and the same cumulative
/// lender every nested helper charges.
pub struct ModelGraphBuildTarget<'a, P, G, R> {
    partial: &'a mut P,
    result: &'a mut Option<G>,
    refusal: &'a mut Option<R>,
    charges: &'a mut ModelLoadBudget,
}

#[cfg(test)]
impl<'a, P, G, R> ModelGraphBuildTarget<'a, P, G, R> {
    /// A target over test-owned destinations, for unit tests that drive a builder's operations
    /// directly.
    pub(crate) const fn lent(
        partial: &'a mut P,
        result: &'a mut Option<G>,
        refusal: &'a mut Option<R>,
        charges: &'a mut ModelLoadBudget,
    ) -> Self {
        Self {
            partial,
            result,
            refusal,
            charges,
        }
    }
}

impl<P, G, R> ModelGraphBuildTarget<'_, P, G, R> {
    /// The same cumulative lender, for the builder and every nested graph-crate helper.
    pub fn charges(&mut self) -> &mut dyn ConstructionCharges {
        self.charges
    }

    /// The caller-initialized partial destination.
    pub fn partial(&mut self) -> &mut P {
        self.partial
    }

    /// The partial destination and the lender at once, for a nested helper that writes its
    /// construction into the partial while charging the lender.
    pub fn partial_and_charges(&mut self) -> (&mut P, &mut dyn ConstructionCharges) {
        (self.partial, self.charges)
    }

    /// Deposits the completed graph. A successful build must do this before returning `Ok`.
    pub fn deposit_result(&mut self, graph: G) {
        *self.result = Some(graph);
    }

    /// Deposits the builder's typed refusal, keeping the first one.
    pub fn deposit_refusal(&mut self, refusal: R) {
        if self.refusal.is_none() {
            *self.refusal = Some(refusal);
        }
    }

    /// A target over destinations nested inside this target's partial, lent with the same
    /// cumulative lender: how one builder runs another on its own retained destinations (the S1
    /// schema builder runs the B1 association builder, then its own `Schema` phase). The nested
    /// partial, result and refusal stay inside this target's partial, so a stop retains them.
    pub(crate) fn nested<'b, P2, G2, R2>(
        &'b mut self,
        project: impl FnOnce(&'b mut P) -> (&'b mut P2, &'b mut Option<G2>, &'b mut Option<R2>),
    ) -> ModelGraphBuildTarget<'b, P2, G2, R2> {
        let Self {
            partial, charges, ..
        } = self;
        let (partial, result, refusal) = project(&mut **partial);
        ModelGraphBuildTarget {
            partial,
            result,
            refusal,
            charges,
        }
    }
}

/// The phases a builder and its helpers may charge at (rule R6, n-7); any other phase is reported
/// at `Build`, never at a common phase the builder did not run.
const fn builder_phase(phase: ConstructionPhase) -> ConstructionPhase {
    match phase {
        ConstructionPhase::SourceAssociations
        | ConstructionPhase::Schema
        | ConstructionPhase::Inference
        | ConstructionPhase::GraphArtifact
        | ConstructionPhase::Architecture
        | ConstructionPhase::HighGraph
        | ConstructionPhase::HighValidation
        | ConstructionPhase::CoreLowering
        | ConstructionPhase::CoreValidation => phase,
        ConstructionPhase::Artifact
        | ConstructionPhase::Bind
        | ConstructionPhase::Registry
        | ConstructionPhase::Mapping
        // The host's phase after the build (TF-P02-080 S3): never a builder's.
        | ConstructionPhase::GraphLoad
        | ConstructionPhase::Build => ConstructionPhase::Build,
    }
}

/// A Graph-purpose load: the retained body, the actual builder, its caller-initialized partial,
/// and the builder's completed graph or typed refusal. Neither `Clone` nor `Copy`. Like the body,
/// the whole construction lives in one allocation, so its partial, result and refusal keep their
/// addresses through `into_outcome`.
///
/// # Lifetime controls (corpus W05, W06)
///
/// The construction is not `Clone` (W05):
///
/// ```compile_fail,E0277
/// # use tenta_model_runtime::{GgufWeightSource, ModelGraphBuildInput, ModelGraphBuildTarget,
/// #     ModelGraphBuilder, ModelLoadInterrupted};
/// # #[derive(Clone)]
/// # struct Counting;
/// # impl ModelGraphBuilder for Counting {
/// #     type Source = GgufWeightSource;
/// #     type Partial = ();
/// #     type Graph = usize;
/// #     type Refusal = ();
/// #     fn build(&mut self, input: ModelGraphBuildInput<'_, GgufWeightSource>,
/// #         target: &mut ModelGraphBuildTarget<'_, (), usize, ()>)
/// #         -> Result<(), ModelLoadInterrupted> {
/// #         target.deposit_result(input.resolved().len());
/// #         Ok(())
/// #     }
/// # }
/// fn assert_clone<T: Clone>() {}
/// assert_clone::<tenta_model_runtime::ModelGraphConstruction<Counting>>();
/// ```
///
/// A builder cannot keep a reference from its `ModelGraphBuildInput` in its `Partial`, because
/// the input lends only for the one build call (W06):
///
/// ```compile_fail,E0521
/// use tenta_model_runtime::{ArtifactMetadata, GgufWeightSource, ModelGraphBuildInput,
///     ModelGraphBuildTarget, ModelGraphBuilder, ModelLoadInterrupted};
/// struct Keeping;
/// impl ModelGraphBuilder for Keeping {
///     type Source = GgufWeightSource;
///     type Partial = Option<&'static ArtifactMetadata>;
///     type Graph = ();
///     type Refusal = ();
///     fn build(&mut self, input: ModelGraphBuildInput<'_, GgufWeightSource>,
///         target: &mut ModelGraphBuildTarget<'_, Option<&'static ArtifactMetadata>, (), ()>)
///         -> Result<(), ModelLoadInterrupted> {
///         *target.partial() = Some(input.metadata());
///         target.deposit_result(());
///         Ok(())
///     }
/// }
/// ```
///
/// Keeping a value derived from the input, rather than the reference, compiles:
///
/// ```
/// use tenta_model_runtime::{GgufWeightSource, ModelGraphBuildInput, ModelGraphBuildTarget,
///     ModelGraphBuilder, ModelLoadInterrupted};
/// struct Counting;
/// impl ModelGraphBuilder for Counting {
///     type Source = GgufWeightSource;
///     type Partial = Option<usize>;
///     type Graph = ();
///     type Refusal = ();
///     fn build(&mut self, input: ModelGraphBuildInput<'_, GgufWeightSource>,
///         target: &mut ModelGraphBuildTarget<'_, Option<usize>, (), ()>)
///         -> Result<(), ModelLoadInterrupted> {
///         *target.partial() = Some(input.metadata().len());
///         target.deposit_result(());
///         Ok(())
///     }
/// }
/// fn assert_clone<T: Clone>() {}
/// assert_clone::<GgufWeightSource>();
/// ```
pub struct ModelGraphConstruction<B: ModelGraphBuilder> {
    state: Box<ModelGraphState<B>>,
}

/// The fields of one retained Graph construction.
struct ModelGraphState<B: ModelGraphBuilder> {
    /// The identity of the body `prepare` created. `stage_body` lends the body mutably, so a
    /// caller could replace it; the build stage and `into_outcome` refuse any other body.
    prepared: u64,
    body: ModelLoadBody<B::Source>,
    builder: B,
    partial: B::Partial,
    result: Option<B::Graph>,
    refusal: Option<B::Refusal>,
}

impl<B: ModelGraphBuilder> fmt::Debug for ModelGraphConstruction<B> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelGraphConstruction")
            .field("body", &self.state.body)
            .field("result", &self.state.result.is_some())
            .field("refusal", &self.state.refusal.is_some())
            .finish_non_exhaustive()
    }
}

/// A borrowed view of a Graph construction's first cause.
pub enum ModelGraphCauseView<'a, B: ModelGraphBuilder> {
    /// A cause the body owns, selected by the body.
    Body(ModelLoadCauseView<'a>),
    /// The builder's own typed refusal.
    Builder(&'a B::Refusal),
}

impl<B: ModelGraphBuilder> fmt::Debug for ModelGraphCauseView<'_, B>
where
    B::Refusal: fmt::Debug,
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Body(view) => formatter.debug_tuple("Body").field(view).finish(),
            Self::Builder(refusal) => formatter.debug_tuple("Builder").field(refusal).finish(),
        }
    }
}

impl<B: ModelGraphBuilder> ModelGraphConstruction<B> {
    /// **A charge for a host step that follows the completed build, in the same construction and
    /// the same lender** (TF-P02-080 S3, charge table §2: phase `GraphLoad`). The site is recorded
    /// before the request, as every stage does. Refused with `Protocol` before a build completed,
    /// and refused by the lender — sticky — once it holds a first cause.
    ///
    /// # Errors
    /// `Protocol` without a completed build; `Budget` when the lender refuses or already refused.
    pub fn charge_after_build(
        &mut self,
        site: ConstructionChargeSite,
        request: tenta_graph::ConstructionChargeRequest,
    ) -> Result<(), ConstructionInterrupted> {
        if self.state.result.is_none() || self.state.refusal.is_some() {
            return Err(ConstructionInterrupted::Protocol { phase: site.phase });
        }
        let body = &mut self.state.body.state;
        body.progress = Some(site);
        tenta_graph::ConstructionCharges::charge(&mut body.charges, site, request)
    }

    /// Consumes the exact source, declared component, mapping request, state schema, builder,
    /// caller-initialized partial and lender into private fields, in the construction's one
    /// allocation (and the body's), and records the identity of the body it prepared. Runs no
    /// source callback, clone, IO, comparison or graph construction.
    pub fn prepare(
        source: B::Source,
        component: ModelComponentRef,
        mapping: ModelMappingInput,
        state_schema: Vec<StateSchemaRef>,
        builder: B,
        partial: B::Partial,
        budget: ModelLoadBudget,
    ) -> Self {
        let mut construction = Self {
            state: Box::new(ModelGraphState {
                prepared: 0,
                body: ModelLoadBody::prepare(
                    source,
                    ModelLoadPurpose::Graph {
                        component,
                        mapping,
                        state_schema,
                    },
                    budget,
                ),
                builder,
                partial,
                result: None,
                refusal: None,
            }),
        };
        construction.state.prepared = construction.state.body.state.identity;
        construction
    }

    pub const fn source(&self) -> &B::Source {
        &self.state.body.state.source
    }

    /// The retained body, read-only.
    pub const fn body(&self) -> &ModelLoadBody<B::Source> {
        &self.state.body
    }

    /// An operation-scoped lender of the retained body, for the original stage methods.
    pub fn stage_body(&mut self) -> &mut ModelLoadBody<B::Source> {
        &mut self.state.body
    }

    pub const fn builder(&self) -> &B {
        &self.state.builder
    }

    /// The builder's partial progress, read-only.
    pub const fn partial(&self) -> &B::Partial {
        &self.state.partial
    }

    /// The completed graph, once the build stage returned.
    pub const fn result(&self) -> Option<&B::Graph> {
        self.state.result.as_ref()
    }

    /// The first cause: the builder's refusal when the builder holds it, the body's otherwise.
    pub fn cause(&self) -> Option<ModelGraphCauseView<'_, B>> {
        let first = self.state.body.state.first?;
        if first.owner == FirstCauseOwner::Builder {
            return self
                .state
                .refusal
                .as_ref()
                .map(ModelGraphCauseView::Builder);
        }
        self.state.body.cause().map(ModelGraphCauseView::Body)
    }

    /// Whether the retained body is still the one `prepare` created.
    fn holds_prepared_body(&self) -> bool {
        self.state.body.state.identity == self.state.prepared
    }

    /// Moves the whole construction into its outcome: Complete only when the build stage
    /// returned, its graph is deposited and no cause is held; Interrupted otherwise.
    pub fn into_outcome(self) -> ModelGraphOutcome<B> {
        let complete = self.holds_prepared_body()
            && self.state.body.state.first.is_none()
            && self.state.body.step(ModelLoadStep::Build) == ModelLoadPhaseState::Returned
            && self.state.result.is_some();
        let retained = RetainedModelGraph { construction: self };
        if complete {
            ModelGraphOutcome::Complete(retained)
        } else {
            ModelGraphOutcome::Interrupted(retained)
        }
    }

    /// The build stage (rule R6): fences, the builder call inside the guard, then the check of the
    /// builder's reply against the target destinations and the lender.
    fn build(&mut self) -> Result<(), ModelLoadInterrupted> {
        if !self.holds_prepared_body() {
            // A body swapped in through `stage_body` is not this construction's: no new
            // invocation recovers a failed one, and no second budget completes it.
            return Err(self.state.body.deposit_protocol(
                ConstructionPhase::Build,
                LoadProtocolViolation::StageMismatch,
            ));
        }
        self.state.body.enter(ModelLoadStep::Build)?;
        let phase = ConstructionPhase::Build;
        let reply = {
            let ModelGraphState {
                body,
                builder,
                partial,
                result,
                refusal,
                ..
            } = &mut *self.state;
            let ModelLoadState {
                source,
                purpose,
                charges,
                mapping,
                ..
            } = &mut *body.state;
            // The fences guarantee all four; a missing one is a typed stage mismatch, not a panic.
            let (Some(resolved), Some(declaration), Some(component), Some(state_schema)) = (
                mapping.completed.as_ref(),
                source.declaration(),
                purpose.component(),
                purpose.state_schema(),
            ) else {
                return Err(self
                    .state
                    .body
                    .deposit_protocol(phase, LoadProtocolViolation::StageMismatch));
            };
            let input = ModelGraphBuildInput {
                source,
                resolved,
                metadata: declaration.metadata(),
                component,
                state_schema,
            };
            let mut target = ModelGraphBuildTarget {
                partial,
                result,
                refusal,
                charges,
            };
            catch_unwind(AssertUnwindSafe(|| builder.build(input, &mut target)))
        };
        let marker = match reply {
            Err(payload) => return Err(self.state.body.panic_stop(phase, payload)),
            Ok(Ok(())) => {
                if let Some(cause) = self.state.body.state.charges.cause() {
                    let phase = builder_phase(cause.site().phase);
                    return Err(self.state.body.budget_stop(phase));
                }
                if self.state.result.is_none() {
                    return Err(self
                        .state
                        .body
                        .deposit_protocol(phase, LoadProtocolViolation::BuildWithoutResult));
                }
                self.state
                    .body
                    .set(ModelLoadStep::Build, ModelLoadPhaseState::Returned);
                return Ok(());
            }
            Ok(Err(marker)) => marker,
        };
        Err(match marker {
            ModelLoadInterrupted::Budget { phase: stopped } => {
                if self.state.body.state.charges.cause().is_some() {
                    self.state.body.budget_stop(builder_phase(stopped))
                } else {
                    self.state
                        .body
                        .deposit_protocol(phase, LoadProtocolViolation::LenderContract)
                }
            }
            ModelLoadInterrupted::Builder { phase: stopped } if self.state.refusal.is_some() => {
                self.state.body.record(
                    FirstCauseOwner::Builder,
                    ModelLoadInterrupted::Builder {
                        phase: builder_phase(stopped),
                    },
                )
            }
            ModelLoadInterrupted::Builder { .. }
            | ModelLoadInterrupted::Source
            | ModelLoadInterrupted::Refused { .. }
            | ModelLoadInterrupted::Panic { .. } => self
                .state
                .body
                .deposit_protocol(phase, LoadProtocolViolation::BuilderMarkerWithoutCause),
        })
    }
}

/// The whole Graph construction, retained by an outcome. Exposes it read-only.
#[derive(Debug)]
pub struct RetainedModelGraph<B: ModelGraphBuilder> {
    construction: ModelGraphConstruction<B>,
}

impl<B: ModelGraphBuilder> RetainedModelGraph<B> {
    /// The same construction, read-only: source, body, partial, result and cause projections.
    pub const fn construction(&self) -> &ModelGraphConstruction<B> {
        &self.construction
    }
}

/// The terminal state of a Graph-purpose load. Both branches contain the same whole construction.
#[derive(Debug)]
pub enum ModelGraphOutcome<B: ModelGraphBuilder> {
    Complete(RetainedModelGraph<B>),
    Interrupted(RetainedModelGraph<B>),
}

impl<B: ModelGraphBuilder> ModelGraphOutcome<B> {
    /// The retained construction, whichever branch was selected.
    pub const fn construction(&self) -> &ModelGraphConstruction<B> {
        match self {
            Self::Complete(retained) | Self::Interrupted(retained) => &retained.construction,
        }
    }
}

/// Small helpers for this crate's unit tests: they call the real stages on a real body.
#[cfg(test)]
pub(crate) mod test_support {
    use super::{
        CanonicalTensorMapping, ConstructionBudget, ModelLoadBody, ModelLoadBudget,
        ModelLoadCauseView, ModelLoadPurpose, ModelLoadSource, ModelMappingInput,
        ModelRuntimeRefusal, TensorRegistry,
    };

    /// The ADR default limits.
    pub(crate) const fn default_budget() -> ModelLoadBudget {
        ModelLoadBudget::new(ConstructionBudget::DEFAULT_LIMITS)
    }

    /// A `RegistryOnly` body after its registry stage, whatever the stage answered.
    pub(crate) fn registry_body<S: ModelLoadSource>(source: S) -> ModelLoadBody<S> {
        let mut body =
            ModelLoadBody::prepare(source, ModelLoadPurpose::RegistryOnly, default_budget());
        let _ = TensorRegistry::of(&mut body);
        body
    }

    /// A `MappingOnly` body after its registry, derive (when requested) and resolve stages, up to
    /// the first stop.
    pub(crate) fn mapping_body<S: ModelLoadSource>(
        source: S,
        mapping: ModelMappingInput,
    ) -> ModelLoadBody<S> {
        let derive = matches!(mapping, ModelMappingInput::Derive(_));
        let mut body = ModelLoadBody::prepare(
            source,
            ModelLoadPurpose::MappingOnly(mapping),
            default_budget(),
        );
        let _ = TensorRegistry::of(&mut body)
            .and_then(|()| {
                if derive {
                    CanonicalTensorMapping::derive(&mut body)
                } else {
                    Ok(())
                }
            })
            .and_then(|()| CanonicalTensorMapping::resolve(&mut body));
        body
    }

    /// The typed refusal a body holds as its first cause.
    pub(crate) fn refusal<S: ModelLoadSource>(
        body: &ModelLoadBody<S>,
    ) -> Option<&ModelRuntimeRefusal> {
        match body.cause() {
            Some(ModelLoadCauseView::Refusal(refusal)) => Some(refusal),
            _ => None,
        }
    }
}

#[cfg(test)]
mod charge_tests {
    use tenta_graph::ConstructionChargeCategory;

    use super::{
        ChargeAmount, ConstructionBudget, ConstructionChargeEvent, ConstructionChargeRequest,
        ConstructionChargeSite, ConstructionCharges, ConstructionPhase, DescriptorMeasure,
        ModelLoadBudget, register_tensor_request,
    };

    /// P12b (m-2): a `RegisterTensor` bundle whose TextBytes and Work components both overflow
    /// names TextBytes, the first in the fixed order.
    #[test]
    fn p12b_register_tensor_overflow_names_the_first_overflowing_category() {
        let q = ChargeAmount::of(u64::MAX / 2 + 1);
        let measure = DescriptorMeasure {
            objs: ChargeAmount::of(1),
            text: ChargeAmount::of(1),
            shape: ChargeAmount::of(1),
            validate: ChargeAmount::of(1),
        };
        assert_eq!(
            register_tensor_request(q, measure, ChargeAmount::of(0)),
            ConstructionChargeRequest::CalculationOverflow {
                category: ConstructionChargeCategory::TextBytes
            }
        );
        // The same measure with a small name is computable.
        assert!(matches!(
            register_tensor_request(ChargeAmount::of(1), measure, ChargeAmount::of(0)),
            ConstructionChargeRequest::Units(_)
        ));
    }

    /// The load lender only forwards: usage, limits and the stored cause are the inner
    /// `ConstructionBudget`'s, and the injection lender panics only at its own occurrence.
    #[test]
    fn the_load_lender_forwards_and_injects_only_at_its_site_and_occurrence() {
        let site = ConstructionChargeSite::new(
            ConstructionPhase::Registry,
            ConstructionChargeEvent::RegisterTensor,
            0,
        );
        let other = ConstructionChargeSite::new(
            ConstructionPhase::Registry,
            ConstructionChargeEvent::RegisterTensor,
            1,
        );
        let one =
            ConstructionChargeRequest::Units(tenta_graph::ConstructionCharge::new(1, 0, 0, 0));
        let mut budget =
            ModelLoadBudget::panicking_at(ConstructionBudget::DEFAULT_LIMITS, site, 2, 42);
        assert_eq!(budget.limits(), ConstructionBudget::DEFAULT_LIMITS);
        assert_eq!(budget.charge(site, one), Ok(()));
        assert_eq!(budget.charge(other, one), Ok(()));
        let payload =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| budget.charge(site, one)))
                .expect_err("the second occurrence panics");
        // The unwind carries the very allocation the lender raised.
        assert_eq!(
            budget.raised_payload_address(),
            Some(std::ptr::from_ref(payload.as_ref()).cast::<()>() as usize)
        );
        // The panicking request charged nothing; later requests delegate again.
        assert_eq!(budget.usage().objects, 2);
        assert_eq!(budget.charge(site, one), Ok(()));
        assert_eq!(budget.usage().objects, 3);
        assert_eq!(budget.cause(), None);

        let mut zero = ModelLoadBudget::new(tenta_graph::ConstructionCharge::default());
        assert!(zero.charge(site, one).is_err());
        assert!(zero.cause().is_some());
    }
}
