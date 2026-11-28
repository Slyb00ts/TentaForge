// =============================================================================
// File: backend.rs
// Description: The contract a backend fills to hold physical state, and the one thing it may never
//              do: publish a version or make a logical handle.
// Example: backend.capabilities().require(BackendOperation::Append)?
// =============================================================================

//! Chapter 17.2 gives eight operations and one sentence that matters more than all of them: the
//! global State Runtime is the only owner of logical state. Everything in this file is arranged so
//! that sentence is a property of the types.
//!
//! **No method here returns a published [`tenta_core_types::StateVersion`]** and **no method here
//! constructs a [`crate::handle::LogicalStateHandle`]**. `stage_append` answers with a
//! [`RepresentationUpdateTicket`], which describes what the backend *would make true*; turning that
//! into a version is [`crate::runtime::StateRuntime::publish`], and the constructor a handle needs
//! is `pub(crate)` in a module no backend can be. A structural test reads this file and fails if
//! either becomes untrue.
//!
//! **Appending is two phases, and the split is a correctness rule rather than a convenience.**
//! [`StateRepresentationBackend::stage_append`] moves bytes and runs outside every runtime lock,
//! because a device write is not something a host mutex can hold; it may not make the write part
//! of the state. [`StateRepresentationBackend::commit_append`] does that, and the runtime calls it
//! in the same critical section in which it confirms the writer still owns the state and swaps the
//! version. A writer fenced while its staging was in flight therefore loses at the swap and its
//! staging is dropped by [`StateRepresentationBackend::discard_append`], leaving the source and the
//! position it ends at exactly as they were. A single-phase append could not offer that: the
//! backend had already moved its end when the refusal arrived, and nothing moved it back.
//!
//! **The operations are capabilities, not promises.** A backend declares which of the eight it has;
//! one it did not declare is [`crate::error::StateRefusal::OperationNotDeclared`], not an emulation.
//! And a backend that keeps one opaque checkpoint of the whole context may not declare
//! block-addressable state: chapter 17.2 rules that out by name, because radix caching and
//! continuous batching are built on block addressing and an opaque blob cannot serve them.

use crate::encoding::lineage::NumericalLineageRoot;
use crate::error::{BackendOperation, StateRefusal, StateResult};
use crate::handle::LogicalStateHandle;
use crate::identity::{SafePointId, SecurityScopeId, StateRange};
use crate::lease::StateWriterLease;
use crate::representation::{PhysicalBlockRef, RepresentationDescription, StateLayout};
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::{ContentHash, RequestId, StateVersion, TenantId};
use tenta_device::state::StateEncodingPhase;
use tenta_memory::{RepresentationGeneration, RepresentationId};

/// What a backend is asked to materialise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRepresentationSpec {
    layout: StateLayout,
    encoding_map: ContentHash,
    encoding_phase: StateEncodingPhase,
    numerical_lineage_root: NumericalLineageRoot,
}

impl StateRepresentationSpec {
    #[must_use]
    pub const fn new(
        layout: StateLayout,
        encoding_map: ContentHash,
        encoding_phase: StateEncodingPhase,
        numerical_lineage_root: NumericalLineageRoot,
    ) -> Self {
        Self {
            layout,
            encoding_map,
            encoding_phase,
            numerical_lineage_root,
        }
    }

    #[must_use]
    pub const fn layout(&self) -> StateLayout {
        self.layout
    }

    #[must_use]
    pub const fn encoding_map(&self) -> &ContentHash {
        &self.encoding_map
    }

    #[must_use]
    pub const fn encoding_phase(&self) -> StateEncodingPhase {
        self.encoding_phase
    }

    #[must_use]
    pub const fn numerical_lineage_root(&self) -> &NumericalLineageRoot {
        &self.numerical_lineage_root
    }

    /// The description this spec becomes for one logical state at one version.
    #[must_use]
    pub fn description(
        &self,
        logical: &LogicalStateHandle,
        version: StateVersion,
    ) -> RepresentationDescription {
        RepresentationDescription::new(
            logical.id(),
            version,
            self.layout,
            self.encoding_map.clone(),
            self.encoding_phase,
            self.numerical_lineage_root.clone(),
        )
    }
}

/// A representation as the backend hands it back.
///
/// It carries the identity and the placement, and nothing about versions: the version in the
/// description is the one the runtime asked for, not one the backend chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRepresentationHandle {
    id: RepresentationId,
    description: RepresentationDescription,
    generation: RepresentationGeneration,
    blocks: Vec<PhysicalBlockRef>,
}

impl StateRepresentationHandle {
    #[must_use]
    pub const fn new(
        id: RepresentationId,
        description: RepresentationDescription,
        generation: RepresentationGeneration,
        blocks: Vec<PhysicalBlockRef>,
    ) -> Self {
        Self {
            id,
            description,
            generation,
            blocks,
        }
    }

    #[must_use]
    pub const fn id(&self) -> RepresentationId {
        self.id
    }

    #[must_use]
    pub const fn description(&self) -> &RepresentationDescription {
        &self.description
    }

    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    #[must_use]
    pub fn blocks(&self) -> &[PhysicalBlockRef] {
        &self.blocks
    }
}

/// Who a binding belongs to.
///
/// `TF-P02-017` brings the `RequestSlotLease` chapter 22 describes; until it exists the boundary
/// carries what invariant 18 requires of it — the tenant, the scope and the request — so a binding
/// cannot be made without saying whose it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBindingRequest {
    tenant: TenantId,
    scope: SecurityScopeId,
    request: RequestId,
    /// The access profile the kernel that will read this state declares.
    ///
    /// Chapter 8: `InUse` has to match the kernel's direct access profile or be explicitly
    /// transcoded before the bind. Without the profile the runtime can only insist the phase is
    /// `InUse`; with it, the pattern, the phase and the layout are all compared.
    access: Option<tenta_device::state::StateKernelAccessProfile>,
}

impl StateBindingRequest {
    #[must_use]
    pub const fn new(tenant: TenantId, scope: SecurityScopeId, request: RequestId) -> Self {
        Self {
            tenant,
            scope,
            request,
            access: None,
        }
    }

    /// The same request, declaring the access profile of the kernel that will read the state.
    #[must_use]
    pub fn for_access(mut self, access: tenta_device::state::StateKernelAccessProfile) -> Self {
        self.access = Some(access);
        self
    }

    /// The declared access profile, if the caller named one.
    #[must_use]
    pub const fn access(&self) -> Option<&tenta_device::state::StateKernelAccessProfile> {
        self.access.as_ref()
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn scope(&self) -> SecurityScopeId {
        self.scope
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }
}

/// A binding of one representation to one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateBinding {
    representation: RepresentationId,
    generation: RepresentationGeneration,
    request: RequestId,
}

impl StateBinding {
    #[must_use]
    pub const fn new(
        representation: RepresentationId,
        generation: RepresentationGeneration,
        request: RequestId,
    ) -> Self {
        Self {
            representation,
            generation,
            request,
        }
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }
}

/// What is being appended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateAppend {
    positions: u64,
    payload: Vec<u8>,
}

impl StateAppend {
    /// An append of a number of logical positions, with the bytes that back them.
    pub fn new(positions: u64, payload: Vec<u8>) -> StateResult<Self> {
        if positions == 0 {
            return Err(StateRefusal::OutsideRange { position: 0 });
        }
        Ok(Self { positions, payload })
    }

    #[must_use]
    pub const fn positions(&self) -> u64 {
        self.positions
    }

    #[must_use]
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }
}

/// What a staged append would make true, before anything is published.
///
/// The absence here is the design: no version. A backend that could hand back a version would be a
/// backend that publishes, and step five of chapter 17.2's linearisation says the global runtime
/// does that with a compare-and-swap.
///
/// It is a description of staged work, not a receipt for finished work. Until
/// [`StateRepresentationBackend::commit_append`] runs, the representation still holds what it held
/// and still ends where it ended; the range named here is the one the state *would* gain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepresentationUpdateTicket {
    representation: RepresentationId,
    generation: RepresentationGeneration,
    appended: StateRange,
    content: ContentHash,
}

impl RepresentationUpdateTicket {
    #[must_use]
    pub const fn new(
        representation: RepresentationId,
        generation: RepresentationGeneration,
        appended: StateRange,
        content: ContentHash,
    ) -> Self {
        Self {
            representation,
            generation,
            appended,
            content,
        }
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    /// The range the update added. The runtime checks it against the state's own range.
    #[must_use]
    pub const fn appended(&self) -> StateRange {
        self.appended
    }

    /// What the updated representation now holds, for the verification step of a migration and for
    /// the publication record.
    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }
}

/// Where a checkpoint is taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointPoint {
    safe_point: SafePointId,
    version: StateVersion,
}

impl CheckpointPoint {
    #[must_use]
    pub const fn new(safe_point: SafePointId, version: StateVersion) -> Self {
        Self {
            safe_point,
            version,
        }
    }

    #[must_use]
    pub const fn safe_point(&self) -> SafePointId {
        self.safe_point
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }
}

/// A checkpoint of one representation.
///
/// `block_addressable` is not decoration: chapter 17.2 says an opaque whole-context checkpoint is
/// not equivalent to block-addressable state, so the answer says which it is and
/// [`StateBackendCapabilities::admit`] refuses a backend that claims one while producing the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepresentationCheckpoint {
    representation: RepresentationId,
    version: StateVersion,
    content: ContentHash,
    block_addressable: bool,
}

impl RepresentationCheckpoint {
    #[must_use]
    pub const fn new(
        representation: RepresentationId,
        version: StateVersion,
        content: ContentHash,
        block_addressable: bool,
    ) -> Self {
        Self {
            representation,
            version,
            content,
            block_addressable,
        }
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }

    #[must_use]
    pub const fn block_addressable(&self) -> bool {
        self.block_addressable
    }
}

/// The version of the state ABI an export targets.
///
/// **There is a second one.** `tenta_kernels::StateAbiVersion` (`crates/kernels/src/abi.rs`,
/// generated by `macro_rules! abi_version`) is the same concept — the version of the state binding
/// surface — with a private field, a validating `new`, and a `matches()` that refuses a mismatch by
/// equality rather than by ordering. This one has a public field and no comparison at all, so the
/// two halves of one concept do not even fail the same way. Neither crate depends on the other, so
/// joining them is either a new edge or a hoist into `tenta-core-types`, and that is `TF-P02-030`'s
/// decision rather than a rename anybody can do here.
///
/// The duplicate was invisible to the tree-wide gate until 2026-08-25, because the other half is
/// written `pub struct $name(u32);` inside a macro and `E137` read declarations as text. It is now
/// resolved at the invocation and the pair is a recorded concession on
/// `runtime/tools/task-validator/data/duplicate-type-allowlist.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateAbiVersion(pub u32);

/// An export in flight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateExportTicket {
    representation: RepresentationId,
    target: StateAbiVersion,
    content: ContentHash,
}

impl StateExportTicket {
    #[must_use]
    pub const fn new(
        representation: RepresentationId,
        target: StateAbiVersion,
        content: ContentHash,
    ) -> Self {
        Self {
            representation,
            target,
            content,
        }
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn target(&self) -> StateAbiVersion {
        self.target
    }

    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }
}

/// What is being imported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateImport {
    source_abi: StateAbiVersion,
    content: ContentHash,
    spec: StateRepresentationSpec,
}

impl StateImport {
    #[must_use]
    pub const fn new(
        source_abi: StateAbiVersion,
        content: ContentHash,
        spec: StateRepresentationSpec,
    ) -> Self {
        Self {
            source_abi,
            content,
            spec,
        }
    }

    #[must_use]
    pub const fn source_abi(&self) -> StateAbiVersion {
        self.source_abi
    }

    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }

    #[must_use]
    pub const fn spec(&self) -> &StateRepresentationSpec {
        &self.spec
    }
}

/// A release in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseTicket {
    representation: RepresentationId,
    generation: RepresentationGeneration,
}

impl ReleaseTicket {
    #[must_use]
    pub const fn new(
        representation: RepresentationId,
        generation: RepresentationGeneration,
    ) -> Self {
        Self {
            representation,
            generation,
        }
    }

    #[must_use]
    pub const fn representation(&self) -> RepresentationId {
        self.representation
    }

    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }
}

/// What a backend says it can do.
///
/// Chapter 17.2's list: block granularity, allowed safe points, the cost of a fork, import and
/// export, and alignment. Plus the set of operations it declares — because "the operations are
/// capabilities" is only true if there is a set to compare against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBackendCapabilities {
    operations: BTreeSet<BackendOperation>,
    block_positions: u32,
    block_addressable: bool,
    allowed_safe_points: BTreeSet<u64>,
    fork_cost_per_block: u64,
    alignment_bytes: u32,
    supports_import_export: bool,
}

impl StateBackendCapabilities {
    /// Declares a backend, refusing a declaration that contradicts itself.
    ///
    /// Two contradictions are refused here rather than discovered later: a backend that declares no
    /// block addressing while declaring a block granularity, and one that declares export or import
    /// without saying it supports them. Both would read as capable to a planner.
    pub fn declare(
        operations: BTreeSet<BackendOperation>,
        block_positions: u32,
        block_addressable: bool,
        allowed_safe_points: BTreeSet<u64>,
        fork_cost_per_block: u64,
        alignment_bytes: u32,
        supports_import_export: bool,
    ) -> StateResult<Self> {
        if block_addressable && block_positions == 0 {
            return Err(StateRefusal::OpaqueCheckpointIsNotBlockAddressable);
        }
        if !block_addressable && block_positions != 0 {
            return Err(StateRefusal::OpaqueCheckpointIsNotBlockAddressable);
        }
        let declares_transfer = operations.contains(&BackendOperation::ExportRepresentation)
            || operations.contains(&BackendOperation::ImportInto);
        if declares_transfer && !supports_import_export {
            return Err(StateRefusal::OperationNotDeclared {
                operation: BackendOperation::ExportRepresentation,
            });
        }
        Ok(Self {
            operations,
            block_positions,
            block_addressable,
            allowed_safe_points,
            fork_cost_per_block,
            alignment_bytes,
            supports_import_export,
        })
    }

    /// Whether an operation was declared.
    #[must_use]
    pub fn declares(&self, operation: BackendOperation) -> bool {
        self.operations.contains(&operation)
    }

    /// Refuses an operation the backend did not declare.
    ///
    /// This is where "undeclared is no" happens. The alternative — calling and seeing what happens —
    /// is how an emulated promise gets into a plan.
    pub fn require(&self, operation: BackendOperation) -> StateResult<()> {
        if self.declares(operation) {
            return Ok(());
        }
        Err(StateRefusal::OperationNotDeclared { operation })
    }

    #[must_use]
    pub const fn block_positions(&self) -> u32 {
        self.block_positions
    }

    #[must_use]
    pub const fn block_addressable(&self) -> bool {
        self.block_addressable
    }

    #[must_use]
    pub fn allows_safe_point(&self, safe_point: SafePointId) -> bool {
        self.allowed_safe_points.contains(&safe_point.get())
    }

    #[must_use]
    pub const fn fork_cost_per_block(&self) -> u64 {
        self.fork_cost_per_block
    }

    #[must_use]
    pub const fn alignment_bytes(&self) -> u32 {
        self.alignment_bytes
    }

    #[must_use]
    pub const fn supports_import_export(&self) -> bool {
        self.supports_import_export
    }

    /// Refuses a checkpoint that claims to be something the declaration says it is not.
    pub fn admit_checkpoint(&self, checkpoint: &RepresentationCheckpoint) -> StateResult<()> {
        if checkpoint.block_addressable() && !self.block_addressable {
            return Err(StateRefusal::OpaqueCheckpointIsNotBlockAddressable);
        }
        Ok(())
    }
}

impl fmt::Display for StateBackendCapabilities {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} operations, {} positions per block, block-addressable {}",
            self.operations.len(),
            self.block_positions,
            self.block_addressable
        )
    }
}

/// The contract a backend fills to hold physical state.
///
/// Eight operations, and none of them publishes. Read the return types: the closest thing to a
/// version anywhere here is the one *inside a description the runtime asked for*, and the only
/// thing that turns an update into a published version is the runtime's compare-and-swap.
///
/// `Append` is one operation in three methods — stage, commit, discard — because the runtime has
/// to be able to refuse between moving the bytes and adopting them. The capability set still names
/// it once: a backend declares `Append` or it does not. `discard_representation` is the same
/// arrangement for `Materialize` and `ImportInto`, and for the same reason: the runtime has to be
/// able to refuse an answer without stranding what the backend allocated to produce it.
pub trait StateRepresentationBackend: Send + Sync {
    /// What this backend declares it can do. Everything else here is gated on it.
    fn capabilities(&self) -> &StateBackendCapabilities;

    fn materialize(
        &self,
        logical: &LogicalStateHandle,
        spec: &StateRepresentationSpec,
    ) -> StateResult<StateRepresentationHandle>;

    fn bind(
        &self,
        representation: &StateRepresentationHandle,
        request: &StateBindingRequest,
    ) -> StateResult<StateBinding>;

    fn fork_representation(
        &self,
        source: &StateRepresentationHandle,
        child_logical_at_committed_version: &LogicalStateHandle,
    ) -> StateResult<StateRepresentationHandle>;

    /// Moves the bytes of an append without making them part of the state.
    ///
    /// This is the slow phase and it runs outside every runtime lock. What it may not do is change
    /// what the representation holds or where it ends: those become true in
    /// [`Self::commit_append`], which the runtime calls only once it has confirmed, under its own
    /// lock, that this writer still owns the state and that the version swap won.
    ///
    /// The positions it fills are above the published end, so a staging that is never committed is
    /// space nothing can read rather than a state that moved.
    fn stage_append(
        &self,
        representation: &StateRepresentationHandle,
        expected_version: StateVersion,
        writer_lease: &StateWriterLease,
        append: StateAppend,
    ) -> StateResult<RepresentationUpdateTicket>;

    /// Makes a staged append part of the representation.
    ///
    /// The runtime calls this while holding its own lock, after the writer epoch has been compared
    /// against the live ledger and after the version compare-and-swap has won. It links what
    /// [`Self::stage_append`] reserved, so it must not allocate, must not move bytes and must not
    /// re-enter the state runtime.
    ///
    /// A refusal here is a backend answering about a staging it does not hold: the runtime has
    /// already published the version and reports the refusal rather than hiding it.
    fn commit_append(
        &self,
        representation: &StateRepresentationHandle,
        ticket: &RepresentationUpdateTicket,
    ) -> StateResult<()>;

    /// Drops a staged append the runtime refused to publish.
    ///
    /// It cannot fail, and the signature is what says so. This runs on the error path, where a
    /// second refusal would have to be either swallowed or reported in place of the refusal that
    /// actually stopped the append.
    fn discard_append(
        &self,
        representation: &StateRepresentationHandle,
        ticket: &RepresentationUpdateTicket,
    );

    fn checkpoint_representation(
        &self,
        representation: &StateRepresentationHandle,
        point: CheckpointPoint,
    ) -> StateResult<RepresentationCheckpoint>;

    fn export_representation(
        &self,
        representation: &StateRepresentationHandle,
        target: StateAbiVersion,
    ) -> StateResult<StateExportTicket>;

    fn import_into(
        &self,
        logical: &LogicalStateHandle,
        source: StateImport,
    ) -> StateResult<StateRepresentationHandle>;

    /// Frees a representation the runtime asked for and then refused to adopt.
    ///
    /// It cannot fail, and the signature is what says so — the same reason
    /// [`Self::discard_append`] has none: this runs on the error path, where a second refusal would
    /// have to be either swallowed or reported in place of the refusal that actually stopped the
    /// operation. It is not [`Self::release_representation`] under another name: a release answers
    /// with a ticket, is gated on its own declared capability and is something a caller asks for,
    /// while this is the far half of a materialisation or an import that the runtime is unwinding.
    ///
    /// The runtime reaches it on one path only. Every refusal a registration can produce is decided
    /// *before* the backend allocates, so what is left here is a backend that answered with a
    /// description other than the one it was asked for: a contract violation, whose blocks are
    /// still not the runtime's to leak.
    fn discard_representation(&self, representation: StateRepresentationHandle);

    fn release_representation(
        &self,
        representation: StateRepresentationHandle,
    ) -> StateResult<ReleaseTicket>;
}
