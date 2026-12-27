// =============================================================================
// File: session_model.rs
// Description: Typed model-operation guards over one admitted plugin session.
// Example: let call = model.try_begin_call(ModelOperation::BeginModelLoad)?;
// =============================================================================

use super::{
    ChildState, DeviceFront, GatePermit, SessionInner, malformed, same_session, valid_handle,
};
use crate::plugin::CurrentSourceOperation;
use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::groups::GroupFunction;
use crate::plugin::hosting::SourceModelBeginReply;
use crate::plugin::repr::{
    ContentHashRepr, DeviceHandle, ModelArtifactLoadCapabilityRepr, ModelHandle,
    ModelLoadContextRepr, ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelSnapshotRepr,
    ProfileRefRepr, SecurityEnvelope, WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use crate::plugin::source_parent_gate::{SourceParentRegistrationLease, SourceThreadObservation};
use std::cell::{Cell, RefCell};
use std::fmt;
use std::marker::PhantomData;
use std::rc::Rc;
use tenta_core_types::TenantId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PermitState {
    Prepared,
    Pending,
    Settled,
}

struct SessionPermit<'a> {
    session: Rc<SessionInner>,
    gate: Option<GatePermit>,
    state: Cell<PermitState>,
    _port: PhantomData<&'a ModelPort>,
}

impl<'a> SessionPermit<'a> {
    /// Enters the native model callback with this operation's source origin borrowed, so a
    /// backend callback through the installed endpoint reaches exactly this original loan.
    fn call<T, B>(
        &self,
        source: &CurrentSourceOperation<'_, B>,
        function: GroupFunction,
        callback: impl FnOnce(&mut dyn super::TrustedSessionTransport) -> PluginResult<T>,
    ) -> PluginResult<T> {
        let gate = self.gate.as_ref().ok_or_else(|| super::busy(function))?;
        self.session.call_held(gate, function, |adapter| {
            source.native_entry(function, || callback(adapter))
        })
    }

    fn pending(&self) {
        self.state.set(PermitState::Pending);
    }

    fn settled(&self) {
        self.state.set(PermitState::Settled);
    }
}

impl<'a> Drop for SessionPermit<'a> {
    fn drop(&mut self) {
        if self.state.get() == PermitState::Pending {
            self.session.fence();
        }
    }
}

/// The result of one model callback while its session permit remains held.
pub struct PendingModelResult<'a, T, B> {
    result: Option<PluginResult<T>>,
    permit: Option<SessionPermit<'a>>,
    binding: OwnerBinding<'a, B>,
    original_begin_reply: Option<std::cell::RefMut<'a, Option<SourceModelBeginReply>>>,
    graph_abort_retirement: Option<GraphAbortRetirement>,
}

impl<'a, T, B> PendingModelResult<'a, T, B> {
    fn new(
        result: PluginResult<T>,
        permit: SessionPermit<'a>,
        binding: OwnerBinding<'a, B>,
    ) -> Self {
        Self {
            result: Some(result),
            permit: Some(permit),
            binding,
            original_begin_reply: None,
            graph_abort_retirement: None,
        }
    }

    /// Borrows the original callback destination without extracting its retained owners.
    pub fn original_begin_reply(&self) -> Option<&SourceModelBeginReply> {
        self.original_begin_reply
            .as_deref()
            .and_then(Option::as_ref)
    }

    /// Borrows the retained session panic while its original session owner is still held.
    pub fn retained_session_panic(
        &self,
    ) -> PluginResult<Option<std::cell::Ref<'_, crate::plugin::RetainedPanic>>> {
        self.permit
            .as_ref()
            .ok_or(PluginRefusal::StatePoisoned)?
            .session
            .retained_callback_panic()
    }

    /// Gives the result to the owner and releases the session gate only after it returns.
    pub fn settle_with<R>(mut self, settle: impl FnOnce(PluginResult<T>) -> R) -> R {
        let result = match self.result.take() {
            Some(result) => result,
            None => Err(PluginRefusal::StatePoisoned),
        };
        if let Some(retirement) = self.graph_abort_retirement.take() {
            retirement.settle();
        }
        let settled = settle(result);
        self.binding.settled = true;
        if let Some(permit) = self.permit.take() {
            permit.settled();
            drop(permit);
        }
        settled
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelOwner {
    security: SecurityEnvelope,
    device: DeviceHandle,
    tenant: TenantId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelLifecycle {
    Loading,
    Sealed,
    Aborted,
    Released,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelLoadKind {
    Resident,
    Graph,
}

struct ModelAssociation {
    kind: ModelLoadKind,
}

struct GraphAbortRetirement {
    session: Rc<SessionInner>,
    load_state: Rc<Cell<ChildState>>,
    workspace_state: Rc<Cell<ChildState>>,
    model_state: Rc<RefCell<Option<Rc<Cell<ChildState>>>>>,
    model_handle: Rc<Cell<Option<ModelHandle>>>,
    lifecycle: Rc<Cell<ModelLifecycle>>,
}

impl GraphAbortRetirement {
    fn settle(self) {
        self.lifecycle.set(ModelLifecycle::Aborted);
        retire_provisional_model(&self.session, &self.model_state, &self.model_handle);
        self.session.retire_child(&self.load_state);
        self.session.retire_child(&self.workspace_state);
    }
}

#[derive(Clone)]
struct ModelRecords {
    model_state: Rc<RefCell<Option<Rc<Cell<ChildState>>>>>,
    owner: ModelOwner,
    association: Rc<ModelAssociation>,
    lifecycle: Rc<Cell<ModelLifecycle>>,
    model_handle: Rc<Cell<Option<ModelHandle>>>,
    source: ModelSourceAssociation,
}

impl ModelOwner {
    fn new(security: SecurityEnvelope, device: DeviceHandle) -> PluginResult<Self> {
        let (_, tenant) = security.into_ids()?;
        Ok(Self {
            security,
            device,
            tenant,
        })
    }

    fn view(self) -> RetainedOwnerView {
        RetainedOwnerView {
            actual_tenant_owner: self.tenant,
            security: self.security,
            device_incarnation: self.device.generation(),
        }
    }
}

/// The owner projection retained by a typed model child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetainedOwnerView {
    actual_tenant_owner: TenantId,
    security: SecurityEnvelope,
    device_incarnation: u64,
}

impl RetainedOwnerView {
    pub fn actual_tenant_owner(&self) -> TenantId {
        self.actual_tenant_owner
    }

    pub fn security(&self) -> SecurityEnvelope {
        self.security
    }

    pub fn device_incarnation(&self) -> u64 {
        self.device_incarnation
    }
}

#[derive(Clone)]
struct ModelSourceAssociation {
    registration: SourceParentRegistrationLease,
    row_id: u64,
    row_incarnation: u64,
}

impl ModelSourceAssociation {
    fn from_operation<B>(source: &CurrentSourceOperation<'_, B>) -> Self {
        Self {
            registration: source.registration().clone(),
            row_id: source.context().row_id,
            row_incarnation: source.context().row_incarnation,
        }
    }

    fn matches<B>(&self, source: &CurrentSourceOperation<'_, B>) -> bool {
        self.registration.same_registration(source.registration())
            && self.row_id == source.context().row_id
            && self.row_incarnation == source.context().row_incarnation
    }
}

struct OwnerBinding<'a, B> {
    owner: ModelOwner,
    expected_security: SecurityEnvelope,
    context: Option<ModelLoadContextRepr>,
    source: &'a CurrentSourceOperation<'a, B>,
    preparation_thread: SourceThreadObservation,
    check_thread: SourceThreadObservation,
    dispatch_thread: SourceThreadObservation,
    settled: bool,
}

impl<'a, B> OwnerBinding<'a, B> {
    fn new(
        session: &Rc<SessionInner>,
        owner: ModelOwner,
        expected_security: SecurityEnvelope,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_source: Option<&ModelSourceAssociation>,
        function: GroupFunction,
    ) -> PluginResult<Self> {
        let mut preparation_thread = SourceThreadObservation::prepare();
        source
            .registration()
            .validate_current_operation(
                source.original(),
                source.context(),
                &mut preparation_thread,
            )
            .map_err(|_| malformed(function))?;
        source
            .original()
            .validate_expected_session(session, owner.device, owner.security)
            .map_err(|_| malformed(function))?;
        validate_installed_source(session, source, function)?;
        if expected_source.is_some_and(|expected| !expected.matches(source)) {
            source.registration().fence();
            return Err(malformed(function));
        }
        Ok(Self {
            owner,
            expected_security,
            context: None,
            source,
            preparation_thread,
            check_thread: SourceThreadObservation::prepare(),
            dispatch_thread: SourceThreadObservation::prepare(),
            settled: false,
        })
    }

    fn view(&self) -> RetainedOwnerView {
        self.owner.view()
    }

    fn check(&mut self, function: GroupFunction) -> PluginResult<()> {
        if self.preparation_thread.raw_reply().is_none() {
            return Err(malformed(function));
        }
        self.expected_security.unchanged(self.owner.security)?;
        self.source
            .registration()
            .validate_current_operation(
                self.source.original(),
                self.source.context(),
                &mut self.check_thread,
            )
            .map_err(|_| malformed(function))?;
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: self.owner.security,
            device_incarnation: self.owner.device.generation(),
            source_operation: *self.source.context(),
        };
        context.admit(function)?;
        self.context = Some(context);
        Ok(())
    }

    fn take_context(&mut self, function: GroupFunction) -> Option<ModelLoadContextRepr> {
        if self.context.is_none() {
            self.source.registration().fence();
            return None;
        }
        self.source
            .registration()
            .validate_current_operation(
                self.source.original(),
                self.source.context(),
                &mut self.dispatch_thread,
            )
            .map_err(|_| malformed(function))
            .ok()?;
        self.context
    }
}

impl<B> Drop for OwnerBinding<'_, B> {
    fn drop(&mut self) {
        if !self.settled {
            self.source.registration().fence();
        }
    }
}

macro_rules! model_front {
    ($name:ident, $handle:ty) => {
        pub struct $name {
            session: Rc<SessionInner>,
            handle: $handle,
            state: Rc<Cell<ChildState>>,
            model_state: Rc<RefCell<Option<Rc<Cell<ChildState>>>>>,
            owner: ModelOwner,
            association: Rc<ModelAssociation>,
            lifecycle: Rc<Cell<ModelLifecycle>>,
            model_handle: Rc<Cell<Option<ModelHandle>>>,
            source: ModelSourceAssociation,
        }

        impl $name {
            fn new(
                session: Rc<SessionInner>,
                handle: $handle,
                state: Rc<Cell<ChildState>>,
                records: ModelRecords,
            ) -> PluginResult<Self> {
                Ok(Self {
                    session,
                    handle,
                    state,
                    model_state: records.model_state,
                    owner: records.owner,
                    association: records.association,
                    lifecycle: records.lifecycle,
                    model_handle: records.model_handle,
                    source: records.source,
                })
            }

            fn owner(&self) -> ModelOwner {
                self.owner
            }

            /// The opaque handle this child names, for a caller that has to put it in a
            /// representation the ABI carries.
            ///
            /// ADR-0034 Stage 2's `SeatContextRepr` names a model and a workspace by handle, and
            /// the serving core is the caller that fills it in. The handle is opaque and
            /// descriptive: reading it grants nothing, and every operation that uses it still goes
            /// through the session gate and the transport's own ownership comparison.
            #[must_use]
            pub fn handle(&self) -> $handle {
                self.handle
            }

            /// The owner projection this child retained, for the same caller.
            #[must_use]
            pub fn retained_owner(&self) -> RetainedOwnerView {
                self.owner.view()
            }

            fn lifecycle(&self) -> ModelLifecycle {
                self.lifecycle.get()
            }

            fn has_model_record(&self) -> bool {
                self.model_state.borrow().is_some() && self.model_handle.get().is_some()
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .debug_struct(stringify!($name))
                    .field("handle", &self.handle)
                    .field("generation", &self.session.generation)
                    .field("state", &self.state.get())
                    .finish()
            }
        }
    };
}

model_front!(ModelLoadFront, ModelLoadHandle);
model_front!(WorkspaceFront, WorkspaceHandle);

pub struct ModelFront {
    session: Rc<SessionInner>,
    handle: ModelHandle,
    state: Rc<Cell<ChildState>>,
    load_state: Rc<Cell<ChildState>>,
    model_state: Rc<RefCell<Option<Rc<Cell<ChildState>>>>>,
    owner: ModelOwner,
    association: Rc<ModelAssociation>,
    lifecycle: Rc<Cell<ModelLifecycle>>,
    model_handle: Rc<Cell<Option<ModelHandle>>>,
    source: ModelSourceAssociation,
}

impl ModelFront {
    fn new_with_states(
        session: Rc<SessionInner>,
        handle: ModelHandle,
        state: Rc<Cell<ChildState>>,
        load_state: Rc<Cell<ChildState>>,
        records: ModelRecords,
    ) -> PluginResult<Self> {
        Ok(Self {
            session,
            handle,
            state,
            load_state,
            model_state: records.model_state,
            owner: records.owner,
            association: records.association,
            lifecycle: records.lifecycle,
            model_handle: records.model_handle,
            source: records.source,
        })
    }

    fn owner(&self) -> ModelOwner {
        self.owner
    }

    /// The opaque handle this model names. See [`WorkspaceFront::handle`].
    #[must_use]
    pub fn handle(&self) -> ModelHandle {
        self.handle
    }

    /// The owner projection this model retained.
    #[must_use]
    pub fn retained_owner(&self) -> RetainedOwnerView {
        self.owner.view()
    }

    fn lifecycle(&self) -> ModelLifecycle {
        self.lifecycle.get()
    }
}

impl fmt::Debug for ModelFront {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelFront")
            .field("handle", &self.handle)
            .field("generation", &self.session.generation)
            .field("state", &self.state.get())
            .finish()
    }
}

pub struct ModelLoadWorkspacePairFront {
    load: ModelLoadFront,
    workspace: WorkspaceFront,
}

impl ModelLoadWorkspacePairFront {
    fn from_repr(
        session: Rc<SessionInner>,
        pair: ModelLoadWorkspacePairRepr,
        owner: ModelOwner,
        source: ModelSourceAssociation,
        kind: ModelLoadKind,
    ) -> PluginResult<Self> {
        pair.admit()
            .map_err(|_| malformed(GroupFunction::BeginModelLoad))?;
        let load = valid_handle(
            pair.load,
            pair.load.is_null(),
            session.generation,
            pair.load.generation(),
            GroupFunction::BeginModelLoad,
        )?;
        let workspace = valid_handle(
            pair.workspace,
            pair.workspace.is_null(),
            session.generation,
            pair.workspace.generation(),
            GroupFunction::BeginModelLoad,
        )?;
        let association = Rc::new(ModelAssociation { kind });
        let lifecycle = Rc::new(Cell::new(ModelLifecycle::Loading));
        let model_handle = Rc::new(Cell::new(None));
        let model_state = Rc::new(RefCell::new(None));
        let load_state = session.child_state();
        let workspace_state = session.child_state();
        let records = ModelRecords {
            source,
            model_state,
            owner,
            association,
            lifecycle,
            model_handle,
        };
        Ok(Self {
            load: ModelLoadFront::new(Rc::clone(&session), load, load_state, records.clone())?,
            workspace: WorkspaceFront::new(session, workspace, workspace_state, records)?,
        })
    }

    pub fn split(self) -> (ModelLoadFront, WorkspaceFront) {
        (self.load, self.workspace)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelOperation {
    GetModelLoadCapability,
    BeginModelLoad,
    WriteModelChunk,
    SealModel,
    AbortModelLoad,
    ReleaseModel,
    AttachWorkspace,
    GetWorkspaceCapacity,
    ReleaseWorkspace,
    /// ADR-0040: a load's weight tiers, set before its first write. Group 19's, not group 13's,
    /// and on this port because it names a load and carries the load's context as a write does.
    SetWeightTiers,
    /// ABI 47 (group 19): a load's unit homes, set before its first write. On this port for
    /// `SetWeightTiers`'s reason: it names a load and carries the load's context.
    SetUnitHomes,
    /// ABI 66 (group 46): a load's own disk directory, set before its first write. On this port for `SetWeightTiers`'s
    /// reason: it names a load and carries the load's context.
    SetDiskDirectory,
    /// ABI 21 (group 23): a load's split across several devices, declared before its first write.
    /// On this port for `SetWeightTiers`'s reason: it names a load and carries the load's context.
    SpanModel,
    /// ABI 22 (group 24): a load's compute-precision plan, requested before its first write. On
    /// this port for `SpanModel`'s reason: it names a load and carries the load's context.
    SetPrecisionPlan,
    /// ABI 23 (group 25): a load run as a tensor-parallel group of devices, declared before its
    /// first write. On this port for `SpanModel`'s reason: it names a load and carries its context.
    SpanTensor,
    /// ABI 25 (group 27): a load declared one member of a tensor group composed across plugin
    /// instances, before its first write, in place of `SpanTensor`. On this port for `SpanModel`'s
    /// reason: it names a load and carries its context.
    JoinTensorGroup,
    /// ADR-0045: the word that begins a graph's group-13 load in place of `BeginModelLoad`. It
    /// mints the same load and workspace children, so the graph's writes, seal, abort and releases
    /// are the words above, unchanged.
    BeginGraphLoad,
    /// ADR-0045: one run of a sealed graph on the slot of its workspace a seat names. A seat word,
    /// but on this port rather than the session's thin group-15 seam: a graph's seat is not
    /// reserved, so the seat context is built here from the sealed model and the workspace this
    /// session holds, checked as a release is, and carries the load's own context through the same
    /// owner binding.
    RunGraph,
    /// ABI 39 (group 37): a graph load that has written nothing takes a reference on the weights
    /// span of a sealed graph model of the same device, before its first write. On this port for
    /// `SpanModel`'s reason: it names a load and carries the load's context.
    ShareGraphWeights,
    /// ABI 35 (group 34): what a sealed voice is. A model word, as a release is: it names the sealed
    /// model and carries its context.
    GetVoice,
    /// ABI 35 (group 34): one request of phoneme ids spoken by a sealed voice, complete on return.
    Synthesize,
    /// ABI 43 (group 40): several requests of one sealed voice in one call, complete on return.
    SynthesizeRows,
    /// ABI 87 (group 51): what a sealed speech model is. A model word, as `GetVoice` is.
    GetSpeechPatches,
    /// ABI 87 (group 51): a reference's samples encoded to latent patches by a sealed speech model, complete on return.
    EncodeReference,
}

fn function(operation: ModelOperation) -> GroupFunction {
    match operation {
        ModelOperation::GetModelLoadCapability => GroupFunction::GetModelLoadCapability,
        ModelOperation::BeginModelLoad => GroupFunction::BeginModelLoad,
        ModelOperation::WriteModelChunk => GroupFunction::WriteModelChunk,
        ModelOperation::SealModel => GroupFunction::SealModel,
        ModelOperation::AbortModelLoad => GroupFunction::AbortModelLoad,
        ModelOperation::ReleaseModel => GroupFunction::ReleaseModel,
        ModelOperation::AttachWorkspace => GroupFunction::AttachWorkspace,
        ModelOperation::GetWorkspaceCapacity => GroupFunction::GetWorkspaceCapacity,
        ModelOperation::ReleaseWorkspace => GroupFunction::ReleaseWorkspace,
        ModelOperation::SetWeightTiers => GroupFunction::SetWeightTiers,
        ModelOperation::SetUnitHomes => GroupFunction::SetUnitHomes,
        ModelOperation::SetDiskDirectory => GroupFunction::SetDiskDirectory,
        ModelOperation::SpanModel => GroupFunction::SpanModel,
        ModelOperation::SetPrecisionPlan => GroupFunction::SetPrecisionPlan,
        ModelOperation::SpanTensor => GroupFunction::SpanTensor,
        ModelOperation::JoinTensorGroup => GroupFunction::JoinTensorGroup,
        ModelOperation::BeginGraphLoad => GroupFunction::BeginGraphLoad,
        ModelOperation::RunGraph => GroupFunction::RunGraph,
        ModelOperation::ShareGraphWeights => GroupFunction::ShareGraphWeights,
        ModelOperation::GetVoice => GroupFunction::GetVoice,
        ModelOperation::Synthesize => GroupFunction::Synthesize,
        ModelOperation::SynthesizeRows => GroupFunction::SynthesizeRows,
        ModelOperation::GetSpeechPatches => GroupFunction::GetSpeechPatches,
        ModelOperation::EncodeReference => GroupFunction::EncodeReference,
    }
}

macro_rules! call_guard {
    ($name:ident) => {
        pub struct $name<'a> {
            session: Rc<SessionInner>,
            permit: Option<SessionPermit<'a>>,
        }

        impl<'a> $name<'a> {
            fn take(self) -> (Rc<SessionInner>, SessionPermit<'a>) {
                (
                    self.session,
                    self.permit.expect("a model guard owns its permit"),
                )
            }
        }
    };
}

call_guard!(GetModelLoadCapabilityCall);
call_guard!(BeginModelLoadCall);
call_guard!(WriteModelChunkCall);
call_guard!(SealModelCall);
call_guard!(AbortModelLoadCall);
call_guard!(ReleaseModelCall);
call_guard!(AttachWorkspaceCall);
call_guard!(GetWorkspaceCapacityCall);
call_guard!(ReleaseWorkspaceCall);
call_guard!(SetWeightTiersCall);
call_guard!(SetUnitHomesCall);
call_guard!(SetDiskDirectoryCall);
call_guard!(SpanModelCall);
call_guard!(ShareGraphWeightsCall);
call_guard!(SetPrecisionPlanCall);
call_guard!(SpanTensorCall);
call_guard!(JoinTensorGroupCall);
call_guard!(BeginGraphLoadCall);
call_guard!(RunGraphCall);
call_guard!(GetVoiceCall);
call_guard!(SynthesizeCall);
call_guard!(SynthesizeRowsCall);
call_guard!(GetSpeechPatchesCall);
call_guard!(EncodeReferenceCall);

pub enum ModelCall<'a> {
    GetModelLoadCapability(GetModelLoadCapabilityCall<'a>),
    BeginModelLoad(BeginModelLoadCall<'a>),
    WriteModelChunk(WriteModelChunkCall<'a>),
    SealModel(SealModelCall<'a>),
    AbortModelLoad(AbortModelLoadCall<'a>),
    ReleaseModel(ReleaseModelCall<'a>),
    AttachWorkspace(AttachWorkspaceCall<'a>),
    GetWorkspaceCapacity(GetWorkspaceCapacityCall<'a>),
    ReleaseWorkspace(ReleaseWorkspaceCall<'a>),
    SetWeightTiers(SetWeightTiersCall<'a>),
    SetUnitHomes(SetUnitHomesCall<'a>),
    SetDiskDirectory(SetDiskDirectoryCall<'a>),
    SpanModel(SpanModelCall<'a>),
    ShareGraphWeights(ShareGraphWeightsCall<'a>),
    SetPrecisionPlan(SetPrecisionPlanCall<'a>),
    SpanTensor(SpanTensorCall<'a>),
    JoinTensorGroup(JoinTensorGroupCall<'a>),
    BeginGraphLoad(BeginGraphLoadCall<'a>),
    RunGraph(RunGraphCall<'a>),
    GetVoice(GetVoiceCall<'a>),
    Synthesize(SynthesizeCall<'a>),
    SynthesizeRows(SynthesizeRowsCall<'a>),
    GetSpeechPatches(GetSpeechPatchesCall<'a>),
    EncodeReference(EncodeReferenceCall<'a>),
}

impl<'a> ModelCall<'a> {
    pub fn operation(&self) -> ModelOperation {
        match self {
            Self::GetModelLoadCapability(_) => ModelOperation::GetModelLoadCapability,
            Self::BeginModelLoad(_) => ModelOperation::BeginModelLoad,
            Self::WriteModelChunk(_) => ModelOperation::WriteModelChunk,
            Self::SealModel(_) => ModelOperation::SealModel,
            Self::AbortModelLoad(_) => ModelOperation::AbortModelLoad,
            Self::ReleaseModel(_) => ModelOperation::ReleaseModel,
            Self::AttachWorkspace(_) => ModelOperation::AttachWorkspace,
            Self::GetWorkspaceCapacity(_) => ModelOperation::GetWorkspaceCapacity,
            Self::ReleaseWorkspace(_) => ModelOperation::ReleaseWorkspace,
            Self::SetWeightTiers(_) => ModelOperation::SetWeightTiers,
            Self::SetUnitHomes(_) => ModelOperation::SetUnitHomes,
            Self::SetDiskDirectory(_) => ModelOperation::SetDiskDirectory,
            Self::SpanModel(_) => ModelOperation::SpanModel,
            Self::ShareGraphWeights(_) => ModelOperation::ShareGraphWeights,
            Self::SetPrecisionPlan(_) => ModelOperation::SetPrecisionPlan,
            Self::SpanTensor(_) => ModelOperation::SpanTensor,
            Self::JoinTensorGroup(_) => ModelOperation::JoinTensorGroup,
            Self::BeginGraphLoad(_) => ModelOperation::BeginGraphLoad,
            Self::RunGraph(_) => ModelOperation::RunGraph,
            Self::GetVoice(_) => ModelOperation::GetVoice,
            Self::Synthesize(_) => ModelOperation::Synthesize,
            Self::SynthesizeRows(_) => ModelOperation::SynthesizeRows,
            Self::GetSpeechPatches(_) => ModelOperation::GetSpeechPatches,
            Self::EncodeReference(_) => ModelOperation::EncodeReference,
        }
    }
}

pub struct ModelPort {
    pub(super) session: Rc<SessionInner>,
}

impl ModelPort {
    /// Borrows the original callback panic retained by this same session owner.
    pub fn retained_session_panic(
        &self,
    ) -> PluginResult<Option<std::cell::Ref<'_, crate::plugin::RetainedPanic>>> {
        self.session.retained_callback_panic()
    }

    pub(crate) fn validate_source_device<B>(
        &self,
        source: &CurrentSourceOperation<'_, B>,
        device: DeviceHandle,
        security: SecurityEnvelope,
    ) -> PluginResult<()> {
        source
            .original()
            .validate_expected_session(&self.session, device, security)
            .map_err(|_| malformed(GroupFunction::SetWeightTiers))?;
        validate_installed_source(&self.session, source, GroupFunction::SetWeightTiers)
    }

    pub(crate) fn source_device<B>(
        &self,
        source: &CurrentSourceOperation<'_, B>,
        device: &DeviceFront,
    ) -> PluginResult<(
        crate::plugin::repr::BackendHandle,
        DeviceHandle,
        SecurityEnvelope,
    )> {
        let owner = device_owner(&self.session, device, GroupFunction::SetWeightTiers)?;
        self.validate_source_device(source, owner.device, owner.security)?;
        Ok((device.backend, owner.device, owner.security))
    }

    pub(crate) fn with_source_transport<B, T>(
        &self,
        source: &CurrentSourceOperation<'_, B>,
        callback: impl FnOnce(&mut dyn super::TrustedSessionTransport) -> PluginResult<T>,
    ) -> PluginResult<T> {
        let function = GroupFunction::SetWeightTiers;
        let mut observation = SourceThreadObservation::prepare();
        source
            .registration()
            .validate_current_operation(source.original(), source.context(), &mut observation)
            .map_err(|_| malformed(function))?;
        let gate = self.session.enter(function)?;
        self.session.call_held_reporting(&gate, function, callback)
    }

    pub(crate) fn expected_original_source_session(
        &self,
        device: &super::DeviceFront,
        expected_security: SecurityEnvelope,
    ) -> PluginResult<super::OriginalSourceSessionExpectation> {
        self.session
            .expected_original_source_session(device, expected_security)
    }

    pub(crate) fn original_source_registration(&self) -> super::OriginalSourceRegistrationFrame {
        super::OriginalSourceRegistrationFrame::for_session(Rc::clone(&self.session))
    }

    pub(crate) fn retain_original_source_session(
        &self,
        original: &mut super::OriginalSourceSessionRetentionFrame,
        device: &DeviceFront,
    ) {
        original.retain(&self.session, device);
    }

    /// Fences this port's session, for tests that need a terminal session.
    #[cfg(test)]
    pub(crate) fn fence_session_for_test(&self) {
        self.session.fence();
    }

    pub(crate) fn hosting(&self) -> crate::plugin::hosting::HostingMode {
        self.session.hosting
    }

    pub(crate) fn transport_incarnation(&self) -> u64 {
        self.session.generation
    }

    pub(super) fn from_session(session: Rc<SessionInner>) -> Self {
        Self { session }
    }

    pub fn try_begin_call<'a>(&'a self, operation: ModelOperation) -> PluginResult<ModelCall<'a>> {
        let function = function(operation);
        let gate = self.session.enter(function)?;
        let permit = SessionPermit {
            session: Rc::clone(&self.session),
            gate: Some(gate),
            state: Cell::new(PermitState::Prepared),
            _port: PhantomData,
        };
        let session = Rc::clone(&self.session);
        let call = match operation {
            ModelOperation::GetModelLoadCapability => {
                ModelCall::GetModelLoadCapability(GetModelLoadCapabilityCall {
                    session,
                    permit: Some(permit),
                })
            }
            ModelOperation::BeginModelLoad => ModelCall::BeginModelLoad(BeginModelLoadCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::WriteModelChunk => ModelCall::WriteModelChunk(WriteModelChunkCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::SealModel => ModelCall::SealModel(SealModelCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::AbortModelLoad => ModelCall::AbortModelLoad(AbortModelLoadCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::ReleaseModel => ModelCall::ReleaseModel(ReleaseModelCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::AttachWorkspace => ModelCall::AttachWorkspace(AttachWorkspaceCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::GetWorkspaceCapacity => {
                ModelCall::GetWorkspaceCapacity(GetWorkspaceCapacityCall {
                    session,
                    permit: Some(permit),
                })
            }
            ModelOperation::ReleaseWorkspace => ModelCall::ReleaseWorkspace(ReleaseWorkspaceCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::SetWeightTiers => ModelCall::SetWeightTiers(SetWeightTiersCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::SetUnitHomes => ModelCall::SetUnitHomes(SetUnitHomesCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::SetDiskDirectory => ModelCall::SetDiskDirectory(SetDiskDirectoryCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::SpanModel => ModelCall::SpanModel(SpanModelCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::ShareGraphWeights => {
                ModelCall::ShareGraphWeights(ShareGraphWeightsCall {
                    session,
                    permit: Some(permit),
                })
            }
            ModelOperation::SetPrecisionPlan => ModelCall::SetPrecisionPlan(SetPrecisionPlanCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::SpanTensor => ModelCall::SpanTensor(SpanTensorCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::JoinTensorGroup => ModelCall::JoinTensorGroup(JoinTensorGroupCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::BeginGraphLoad => ModelCall::BeginGraphLoad(BeginGraphLoadCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::RunGraph => ModelCall::RunGraph(RunGraphCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::GetVoice => ModelCall::GetVoice(GetVoiceCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::Synthesize => ModelCall::Synthesize(SynthesizeCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::SynthesizeRows => ModelCall::SynthesizeRows(SynthesizeRowsCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::GetSpeechPatches => ModelCall::GetSpeechPatches(GetSpeechPatchesCall {
                session,
                permit: Some(permit),
            }),
            ModelOperation::EncodeReference => ModelCall::EncodeReference(EncodeReferenceCall {
                session,
                permit: Some(permit),
            }),
        };
        Ok(call)
    }
}

fn check_model_child(
    session: &Rc<SessionInner>,
    child_session: &Rc<SessionInner>,
    function: GroupFunction,
    state: &Cell<ChildState>,
) -> PluginResult<()> {
    same_session(session, child_session, function)?;
    super::check_child(session, state, function)
}

fn validate_installed_source<B>(
    session: &Rc<SessionInner>,
    source: &CurrentSourceOperation<'_, B>,
    function: GroupFunction,
) -> PluginResult<()> {
    let installed = session
        .source_registration
        .try_borrow()
        .map_err(|_| super::busy(function))?;
    if !installed
        .as_ref()
        .is_some_and(|registration| registration.same_registration(source.registration()))
    {
        source.registration().fence();
        return Err(malformed(function));
    }
    Ok(())
}

fn device_owner(
    session: &Rc<SessionInner>,
    device: &DeviceFront,
    function: GroupFunction,
) -> PluginResult<ModelOwner> {
    check_model_child(session, &device.session, function, &device.state)?;
    ModelOwner::new(device.security, device.handle)
}

fn child_owner(
    session: &Rc<SessionInner>,
    child_session: &Rc<SessionInner>,
    state: &Cell<ChildState>,
    owner: ModelOwner,
    function: GroupFunction,
) -> PluginResult<ModelOwner> {
    check_model_child(session, child_session, function, state)?;
    if owner.device.generation() != session.generation {
        return Err(malformed(function));
    }
    Ok(owner)
}

fn aborted_load_owner(
    session: &Rc<SessionInner>,
    load: &ModelLoadFront,
    function: GroupFunction,
) -> PluginResult<ModelOwner> {
    same_session(session, &load.session, function)?;
    if load.lifecycle() == ModelLifecycle::Aborted && load.state.get() == ChildState::Retired {
        if session.terminal.get() {
            return Err(session.terminal_refusal());
        }
        return Ok(load.owner());
    }
    child_owner(session, &load.session, &load.state, load.owner(), function)
}

fn owner_matches(left: ModelOwner, right: ModelOwner, function: GroupFunction) -> PluginResult<()> {
    if left != right {
        return Err(malformed(function));
    }
    Ok(())
}

fn require_phase(
    phase: ModelLifecycle,
    accepted: impl FnOnce(ModelLifecycle) -> bool,
    function: GroupFunction,
) -> PluginResult<()> {
    if accepted(phase) {
        Ok(())
    } else {
        Err(PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::INVALID,
        })
    }
}

fn pending<'a, T, B>(
    permit: SessionPermit<'a>,
    result: PluginResult<T>,
    binding: OwnerBinding<'a, B>,
) -> PendingModelResult<'a, T, B> {
    PendingModelResult::new(result, permit, binding)
}

fn retire_provisional_model(
    session: &SessionInner,
    model_state_record: &RefCell<Option<Rc<Cell<ChildState>>>>,
    model_handle: &Cell<Option<ModelHandle>>,
) {
    if model_handle.get().is_some() {
        return;
    }
    let state = {
        let mut record = model_state_record.borrow_mut();
        if record
            .as_ref()
            .is_some_and(|state| state.get() == ChildState::Live)
        {
            record.take()
        } else {
            None
        }
    };
    if let Some(state) = state {
        session.retire_child(&state);
    }
}

pub struct PreparedGetModelLoadCapability<'a, B> {
    permit: SessionPermit<'a>,
    device: DeviceHandle,
    profile: ProfileRefRepr,
    binding: OwnerBinding<'a, B>,
}

impl<'a> GetModelLoadCapabilityCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        device: &DeviceFront,
        profile: ProfileRefRepr,
    ) -> PluginResult<PreparedGetModelLoadCapability<'a, B>> {
        let (session, permit) = self.take();
        let owner = device_owner(&session, device, GroupFunction::GetModelLoadCapability)?;
        profile.admit()?;
        Ok(PreparedGetModelLoadCapability {
            permit,
            device: device.handle,
            profile,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                None,
                GroupFunction::GetModelLoadCapability,
            )?,
        })
    }
}

impl<'a, B> PreparedGetModelLoadCapability<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::GetModelLoadCapability)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, ModelArtifactLoadCapabilityRepr, B> {
        self.permit.pending();
        let context = self
            .binding
            .take_context(GroupFunction::GetModelLoadCapability);
        let result = match context {
            Some(_) => self.permit.call(
                self.binding.source,
                GroupFunction::GetModelLoadCapability,
                |adapter| {
                    adapter.get_model_load_capability(
                        self.device,
                        self.profile,
                        self.binding.source.context(),
                    )
                },
            ),
            None => Err(malformed(GroupFunction::GetModelLoadCapability)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedBeginModelLoad<'a, 'input, B> {
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    device: DeviceHandle,
    manifest_bytes: &'input [u8],
    artifact_hash: ContentHashRepr,
    snapshot: &'input ModelSnapshotRepr,
    policy: &'input WorkspacePolicyRepr,
    original_reply: std::cell::RefMut<'a, Option<SourceModelBeginReply>>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> BeginModelLoadCall<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'input, B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        device: &'a DeviceFront,
        manifest_bytes: &'input [u8],
        artifact_hash: ContentHashRepr,
        snapshot: &'input ModelSnapshotRepr,
        policy: &'input WorkspacePolicyRepr,
    ) -> PluginResult<PreparedBeginModelLoad<'a, 'input, B>> {
        let (session, permit) = self.take();
        let original_reply = source
            .original()
            .borrow_model_begin_reply()
            .map_err(|_| malformed(GroupFunction::BeginModelLoad))?;
        if original_reply.is_some() {
            return Err(super::busy(GroupFunction::BeginModelLoad));
        }
        let owner = device_owner(&session, device, GroupFunction::BeginModelLoad)?;
        artifact_hash
            .to_hash()
            .map_err(|_| malformed(GroupFunction::BeginModelLoad))?;
        snapshot.admit()?;
        policy.admit()?;
        if manifest_bytes.len() > 64 * 1024 * 1024 {
            return Err(malformed(GroupFunction::BeginModelLoad));
        }
        Ok(PreparedBeginModelLoad {
            original_reply,
            session: Rc::clone(&session),
            permit,
            device: device.handle,
            manifest_bytes,
            artifact_hash,
            snapshot,
            policy,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                None,
                GroupFunction::BeginModelLoad,
            )?,
        })
    }
}

impl<'a, 'input, B> PreparedBeginModelLoad<'a, 'input, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::BeginModelLoad)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, ModelLoadWorkspacePairFront, B> {
        self.permit.pending();
        let session = Rc::clone(&self.session);
        let owner = self.binding.owner;
        let context = self.binding.take_context(GroupFunction::BeginModelLoad);
        let result = match context {
            Some(context) => self
                .permit
                .call(
                    self.binding.source,
                    GroupFunction::BeginModelLoad,
                    |adapter| match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        adapter.begin_model_load(
                            self.device,
                            &context,
                            self.manifest_bytes,
                            self.artifact_hash,
                            self.snapshot,
                            self.policy,
                            &mut self.original_reply,
                        )
                    })) {
                        Ok(result) => result,
                        Err(panic) => {
                            let reply = self
                                .original_reply
                                .get_or_insert_with(SourceModelBeginReply::entered);
                            if reply.transport_panic.is_none() {
                                reply.transport_panic =
                                    Some(crate::plugin::RetainedPanic::new(panic));
                            }
                            Err(PluginRefusal::PluginPanicked {
                                function: GroupFunction::BeginModelLoad,
                            })
                        }
                    },
                )
                .and_then(|pair| {
                    match ModelLoadWorkspacePairFront::from_repr(
                        Rc::clone(&session),
                        pair,
                        owner,
                        ModelSourceAssociation::from_operation(self.binding.source),
                        ModelLoadKind::Resident,
                    ) {
                        Ok(pair) => Ok(pair),
                        Err(error) => {
                            session.fence();
                            Err(error)
                        }
                    }
                }),
            None => Err(malformed(GroupFunction::BeginModelLoad)),
        };
        let mut result = pending(self.permit, result, self.binding);
        result.original_begin_reply = Some(self.original_reply);
        result
    }
}

/// **A graph's load and workspace, as `begin_graph_load` answered them** (ADR-0045): the same two
/// children a decoder's load mints, and the bytes the backend's activation arena takes per seat.
pub struct GraphLoadFront {
    pair: ModelLoadWorkspacePairFront,
    arena_bytes_per_seat: u64,
}

impl GraphLoadFront {
    /// The bytes one seat's activation arena takes, as the backend answered.
    #[must_use]
    pub fn arena_bytes_per_seat(&self) -> u64 {
        self.arena_bytes_per_seat
    }

    pub fn split(self) -> (ModelLoadFront, WorkspaceFront) {
        self.pair.split()
    }
}

pub struct PreparedBeginGraphLoad<'a, 'input, B> {
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    device: DeviceHandle,
    artifact_bytes: &'input [u8],
    artifact_hash: ContentHashRepr,
    load: crate::plugin::graph::GraphLoad<'input>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> BeginGraphLoadCall<'a> {
    /// **A graph load, prepared**: the device this session opened, the artifact (for `onnx-graph`
    /// v1, the head) and the load's ports, refused here before any effect for everything the
    /// host's own load admission refuses.
    pub fn prepare<'input, B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        device: &'a DeviceFront,
        artifact_bytes: &'input [u8],
        artifact_hash: ContentHashRepr,
        load: crate::plugin::graph::GraphLoad<'input>,
    ) -> PluginResult<PreparedBeginGraphLoad<'a, 'input, B>> {
        let function = GroupFunction::BeginGraphLoad;
        let (session, permit) = self.take();
        let owner = device_owner(&session, device, function)?;
        artifact_hash.to_hash().map_err(|_| malformed(function))?;
        crate::plugin::graph::admit_graph_load(&load, function)?;
        if artifact_bytes.is_empty() || artifact_bytes.len() > 64 * 1024 * 1024 {
            return Err(malformed(function));
        }
        Ok(PreparedBeginGraphLoad {
            session: Rc::clone(&session),
            permit,
            device: device.handle,
            artifact_bytes,
            artifact_hash,
            load,
            binding: OwnerBinding::new(&session, owner, expected_security, source, None, function)?,
        })
    }
}

impl<'a, 'input, B> PreparedBeginGraphLoad<'a, 'input, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::BeginGraphLoad)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, GraphLoadFront, B> {
        let function = GroupFunction::BeginGraphLoad;
        self.permit.pending();
        let session = Rc::clone(&self.session);
        let owner = self.binding.owner;
        let context = self.binding.take_context(function);
        let result = match context {
            Some(context) => self
                .permit
                .call(self.binding.source, function, |adapter| {
                    adapter.begin_graph_load(
                        self.device,
                        &context,
                        self.artifact_bytes,
                        self.artifact_hash,
                        &self.load,
                    )
                })
                .and_then(|answer| {
                    let pair = ModelLoadWorkspacePairRepr {
                        struct_size: std::mem::size_of::<ModelLoadWorkspacePairRepr>(),
                        load: answer.load,
                        workspace: answer.workspace,
                    };
                    match ModelLoadWorkspacePairFront::from_repr(
                        Rc::clone(&session),
                        pair,
                        owner,
                        ModelSourceAssociation::from_operation(self.binding.source),
                        ModelLoadKind::Graph,
                    ) {
                        Ok(pair) => Ok(GraphLoadFront {
                            pair,
                            arena_bytes_per_seat: answer.arena_bytes_per_seat,
                        }),
                        Err(error) => {
                            session.fence();
                            Err(error)
                        }
                    }
                }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedRunGraph<'a, B> {
    permit: SessionPermit<'a>,
    seat: crate::plugin::repr::SeatContextRepr,
    binding: OwnerBinding<'a, B>,
}

impl<'a> RunGraphCall<'a> {
    /// **A run of a sealed graph, prepared**: the model and the workspace one graph load of this
    /// session minted, the model sealed, and the slot of the workspace the run uses. The seat
    /// context is built from them; whether the load is a graph's, and every request's shapes and
    /// capacities, are the host's to refuse when the run is dispatched.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
        workspace: &WorkspaceFront,
        slot: u32,
    ) -> PluginResult<PreparedRunGraph<'a, B>> {
        let function = GroupFunction::RunGraph;
        let (session, permit) = self.take();
        let model_owner = child_owner(
            &session,
            &model.session,
            &model.state,
            model.owner(),
            function,
        )?;
        let workspace_owner = child_owner(
            &session,
            &workspace.session,
            &workspace.state,
            workspace.owner(),
            function,
        )?;
        owner_matches(model_owner, workspace_owner, function)?;
        require_phase(
            model.lifecycle(),
            |phase| phase == ModelLifecycle::Sealed,
            function,
        )?;
        if model.model_handle.get() != Some(model.handle)
            || !Rc::ptr_eq(&model.association, &workspace.association)
        {
            return Err(malformed(function));
        }
        let seat = crate::plugin::repr::SeatContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::SeatContextRepr>(),
            security: model_owner.security,
            device_incarnation: model_owner.device.generation(),
            model: model.handle,
            workspace: workspace.handle,
            slot,
            reserved: 0,
        };
        Ok(PreparedRunGraph {
            permit,
            seat,
            binding: OwnerBinding::new(
                &session,
                model_owner,
                expected_security,
                source,
                Some(&model.source),
                function,
            )?,
        })
    }
}

impl<'a, B> PreparedRunGraph<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::RunGraph)
    }

    /// Runs `requests`. Each output's rank, shape and `written` are filled on an `Ok` answer only;
    /// the answer is the number of requests answered.
    pub fn dispatch(
        mut self,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PendingModelResult<'a, u64, B> {
        let function = GroupFunction::RunGraph;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(_) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.run_graph(&self.seat, requests)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }

    /// **Enqueues `requests` under `ticket` on the seats from this run's slot** (ABI 67, group 47): answered before the
    /// device has finished; the outputs are written by [`Self::collect`] of the same ticket.
    pub fn enqueue(
        mut self,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
        ticket: u64,
    ) -> PendingModelResult<'a, (), B> {
        let function = GroupFunction::EnqueueGraph;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(_) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.enqueue_graph(&self.seat, requests, ticket)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }

    /// **Where `ticket` stands** (ABI 67), with no wait.
    pub fn poll(
        mut self,
        ticket: u64,
    ) -> PendingModelResult<'a, crate::plugin::repr::StepStateRepr, B> {
        let function = GroupFunction::PollGraph;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(_) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.poll_graph(&self.seat, ticket)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }

    /// **Waits for `ticket` and writes its outputs into `requests`** (ABI 67), as [`Self::dispatch`] would have; the
    /// requests carry no inputs. The answer is the number of requests answered.
    pub fn collect(
        mut self,
        ticket: u64,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PendingModelResult<'a, u64, B> {
        let function = GroupFunction::CollectGraph;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(_) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.collect_graph(&self.seat, ticket, requests)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedVoiceWord<'a, B> {
    permit: SessionPermit<'a>,
    model: ModelHandle,
    function: GroupFunction,
    binding: OwnerBinding<'a, B>,
}

/// The sealed model a voice word names, checked as a release is.
fn prepare_voice_word<'a, B>(
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    source: &'a CurrentSourceOperation<'a, B>,
    expected_security: SecurityEnvelope,
    model: &ModelFront,
    function: GroupFunction,
) -> PluginResult<PreparedVoiceWord<'a, B>> {
    let owner = child_owner(
        &session,
        &model.session,
        &model.state,
        model.owner(),
        function,
    )?;
    require_phase(
        model.lifecycle(),
        |phase| phase == ModelLifecycle::Sealed,
        function,
    )?;
    if model.model_handle.get() != Some(model.handle) {
        return Err(malformed(function));
    }
    Ok(PreparedVoiceWord {
        permit,
        model: model.handle,
        function,
        binding: OwnerBinding::new(
            &session,
            owner,
            expected_security,
            source,
            Some(&model.source),
            function,
        )?,
    })
}

impl<'a> GetVoiceCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
    ) -> PluginResult<PreparedVoiceWord<'a, B>> {
        let (session, permit) = self.take();
        prepare_voice_word(
            session,
            permit,
            source,
            expected_security,
            model,
            GroupFunction::GetVoice,
        )
    }
}

impl<'a> SynthesizeCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
    ) -> PluginResult<PreparedVoiceWord<'a, B>> {
        let (session, permit) = self.take();
        prepare_voice_word(
            session,
            permit,
            source,
            expected_security,
            model,
            GroupFunction::Synthesize,
        )
    }
}

impl<'a> SynthesizeRowsCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
    ) -> PluginResult<PreparedVoiceWord<'a, B>> {
        let (session, permit) = self.take();
        prepare_voice_word(
            session,
            permit,
            source,
            expected_security,
            model,
            GroupFunction::SynthesizeRows,
        )
    }
}

impl<'a> GetSpeechPatchesCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
    ) -> PluginResult<PreparedVoiceWord<'a, B>> {
        let (session, permit) = self.take();
        prepare_voice_word(
            session,
            permit,
            source,
            expected_security,
            model,
            GroupFunction::GetSpeechPatches,
        )
    }
}

impl<'a> EncodeReferenceCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
    ) -> PluginResult<PreparedVoiceWord<'a, B>> {
        let (session, permit) = self.take();
        prepare_voice_word(
            session,
            permit,
            source,
            expected_security,
            model,
            GroupFunction::EncodeReference,
        )
    }
}

impl<'a, B> PreparedVoiceWord<'a, B> {
    /// Asks what the speech model is (ABI 87).
    pub fn dispatch_get_speech_patches(
        mut self,
    ) -> PendingModelResult<'a, crate::plugin::repr::SpeechPatchesInfoRepr, B> {
        let function = GroupFunction::GetSpeechPatches;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(context) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.get_speech_patches(self.model, &context)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }

    /// Encodes a reference's samples into `latents` (ABI 87), answering the patch count.
    pub fn dispatch_encode_reference(
        mut self,
        samples: &[f32],
        latents: &mut [f32],
    ) -> PendingModelResult<'a, u64, B> {
        let function = GroupFunction::EncodeReference;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(context) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.encode_reference(self.model, &context, samples, latents)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }

    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(self.function)
    }

    /// Asks what the voice is.
    pub fn dispatch_get_voice(
        mut self,
    ) -> PendingModelResult<'a, crate::plugin::repr::VoiceInfoRepr, B> {
        let function = GroupFunction::GetVoice;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(context) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.get_voice(self.model, &context)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }

    /// Speaks `requests` as one call (ABI 43), each into its own destination, answering every row's
    /// samples written and status.
    pub fn dispatch_synthesize_rows(
        mut self,
        requests: &[crate::plugin::repr::SynthesisInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PendingModelResult<'a, Vec<crate::plugin::repr::SynthesisAnswerRepr>, B> {
        let function = GroupFunction::SynthesizeRows;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(context) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.synthesize_rows(self.model, &context, requests, destinations)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }

    /// Speaks `request` into `samples`, answering the count written.
    pub fn dispatch_synthesize(
        mut self,
        request: &crate::plugin::repr::SynthesisInput<'_>,
        samples: &mut [f32],
    ) -> PendingModelResult<'a, u64, B> {
        let function = GroupFunction::Synthesize;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let result = match context {
            Some(context) => self.permit.call(self.binding.source, function, |adapter| {
                adapter.synthesize(self.model, &context, request, samples)
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedWriteModelChunk<'a, 'input, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    bytes: &'input [u8],
    component: u32,
    offset: u64,
    chunk_hash: ContentHashRepr,
    binding: OwnerBinding<'a, B>,
}

impl<'a> WriteModelChunkCall<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare<'input, B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &'input ModelLoadFront,
        component: u32,
        offset: u64,
        bytes: &'input [u8],
        chunk_hash: ContentHashRepr,
    ) -> PluginResult<PreparedWriteModelChunk<'a, 'input, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &load.session,
            &load.state,
            load.owner(),
            GroupFunction::WriteModelChunk,
        )?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            GroupFunction::WriteModelChunk,
        )?;
        chunk_hash
            .to_hash()
            .map_err(|_| malformed(GroupFunction::WriteModelChunk))?;
        if bytes.is_empty()
            || bytes.len() > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES as usize
        {
            return Err(malformed(GroupFunction::WriteModelChunk));
        }
        Ok(PreparedWriteModelChunk {
            permit,
            load: load.handle,
            bytes,
            component,
            offset,
            chunk_hash,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                GroupFunction::WriteModelChunk,
            )?,
        })
    }
}

impl<'a, 'input, B> PreparedWriteModelChunk<'a, 'input, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::WriteModelChunk)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::WriteModelChunk);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::WriteModelChunk,
                |adapter| {
                    adapter.write_model_chunk(
                        self.load,
                        &context,
                        self.component,
                        self.offset,
                        self.bytes,
                        self.chunk_hash,
                    )
                },
            ),
            None => Err(malformed(GroupFunction::WriteModelChunk)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedSetWeightTiers<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    tiers: crate::plugin::repr::WeightTiersRepr,
    binding: OwnerBinding<'a, B>,
}

impl<'a> SetWeightTiersCall<'a> {
    /// **A load's weight tiers, before its first write** (ADR-0040): the load this session holds,
    /// still loading, and tiers that are ones — refused here before any effect otherwise.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        tiers: &crate::plugin::repr::WeightTiersRepr,
    ) -> PluginResult<PreparedSetWeightTiers<'a, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &load.session,
            &load.state,
            load.owner(),
            GroupFunction::SetWeightTiers,
        )?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            GroupFunction::SetWeightTiers,
        )?;
        tiers.admit()?;
        Ok(PreparedSetWeightTiers {
            permit,
            load: load.handle,
            tiers: *tiers,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                GroupFunction::SetWeightTiers,
            )?,
        })
    }
}

impl<'a, B> PreparedSetWeightTiers<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::SetWeightTiers)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::SetWeightTiers);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::SetWeightTiers,
                |adapter| adapter.set_weight_tiers(self.load, &context, &self.tiers),
            ),
            None => Err(malformed(GroupFunction::SetWeightTiers)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedSetDiskDirectory<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    directory: crate::plugin::repr::DiskDirectoryRepr,
    binding: OwnerBinding<'a, B>,
}

impl<'a> SetDiskDirectoryCall<'a> {
    /// **A load's own disk directory, before its first write** (ABI 66, group 46): the load this session holds, still
    /// loading, and a directory that is one, refused here before any effect otherwise.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        directory: &crate::plugin::repr::DiskDirectoryRepr,
    ) -> PluginResult<PreparedSetDiskDirectory<'a, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &load.session,
            &load.state,
            load.owner(),
            GroupFunction::SetDiskDirectory,
        )?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            GroupFunction::SetDiskDirectory,
        )?;
        directory.admit()?;
        Ok(PreparedSetDiskDirectory {
            permit,
            load: load.handle,
            directory: *directory,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                GroupFunction::SetDiskDirectory,
            )?,
        })
    }
}

impl<'a, B> PreparedSetDiskDirectory<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::SetDiskDirectory)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::SetDiskDirectory);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::SetDiskDirectory,
                |adapter| adapter.set_disk_directory(self.load, &context, &self.directory),
            ),
            None => Err(malformed(GroupFunction::SetDiskDirectory)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedSetUnitHomes<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    homes: crate::plugin::repr::UnitHomesRepr,
    binding: OwnerBinding<'a, B>,
}

impl<'a> SetUnitHomesCall<'a> {
    /// **A load's unit homes, before its first write** (ABI 47, ADR-0068): the load this session
    /// holds, still loading, and homes that are ones — refused here before any effect otherwise.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        homes: &crate::plugin::repr::UnitHomesRepr,
    ) -> PluginResult<PreparedSetUnitHomes<'a, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &load.session,
            &load.state,
            load.owner(),
            GroupFunction::SetUnitHomes,
        )?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            GroupFunction::SetUnitHomes,
        )?;
        homes.admit()?;
        Ok(PreparedSetUnitHomes {
            permit,
            load: load.handle,
            homes: *homes,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                GroupFunction::SetUnitHomes,
            )?,
        })
    }
}

impl<'a, B> PreparedSetUnitHomes<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::SetUnitHomes)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::SetUnitHomes);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::SetUnitHomes,
                |adapter| adapter.set_unit_homes(self.load, &context, &self.homes),
            ),
            None => Err(malformed(GroupFunction::SetUnitHomes)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedSpanModel<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    stages: Vec<crate::plugin::repr::DeviceStageRepr>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> SpanModelCall<'a> {
    /// **A load's split across several devices, before its first write** (ABI 21): the load this
    /// session holds, still loading, and `stages` — each a device this session opened and the
    /// layer that ends its range — that are a span ([`crate::plugin::repr::admit_device_span`]).
    /// Refused here before any effect otherwise; stage zero's device being the load's own and the
    /// last layer end being the model's layer count are the backend's to check.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        stages: &[(&DeviceFront, u32)],
    ) -> PluginResult<PreparedSpanModel<'a, B>> {
        let function = GroupFunction::SpanModel;
        let (session, permit) = self.take();
        let owner = child_owner(&session, &load.session, &load.state, load.owner(), function)?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            function,
        )?;
        let mut representations = Vec::new();
        representations
            .try_reserve_exact(stages.len())
            .map_err(|_| malformed(function))?;
        for (device, layer_end) in stages {
            let stage_owner = device_owner(&session, device, function)?;
            if stage_owner.security != owner.security {
                return Err(malformed(function));
            }
            representations.push(crate::plugin::repr::DeviceStageRepr::new(
                stage_owner.device,
                *layer_end,
            ));
        }
        crate::plugin::repr::admit_device_span(&representations)?;
        Ok(PreparedSpanModel {
            permit,
            load: load.handle,
            stages: representations,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                function,
            )?,
        })
    }
}

impl<'a, B> PreparedSpanModel<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::SpanModel)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::SpanModel);
        let result = match context {
            Some(context) => {
                self.permit
                    .call(self.binding.source, GroupFunction::SpanModel, |adapter| {
                        adapter.span_model(self.load, &context, &self.stages)
                    })
            }
            None => Err(malformed(GroupFunction::SpanModel)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedShareGraphWeights<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    from: ModelHandle,
    binding: OwnerBinding<'a, B>,
}

impl<'a> ShareGraphWeightsCall<'a> {
    /// **A graph load's reference on the weights span of a sealed graph model, before its first
    /// write** (ABI 39): the load this session holds, still loading, and the sealed model this
    /// session holds, both the same owner (one device, one envelope). Refused here before any
    /// effect otherwise; that the load is a graph's, that the span root hashes are equal and that
    /// nothing was written are the host adapter's and the backend's to check.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        from: &ModelFront,
    ) -> PluginResult<PreparedShareGraphWeights<'a, B>> {
        let function = GroupFunction::ShareGraphWeights;
        let (session, permit) = self.take();
        let owner = child_owner(&session, &load.session, &load.state, load.owner(), function)?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            function,
        )?;
        let from_owner = child_owner(&session, &from.session, &from.state, from.owner(), function)?;
        require_phase(
            from.lifecycle(),
            |phase| phase == ModelLifecycle::Sealed,
            function,
        )?;
        owner_matches(owner, from_owner, function)?;
        if from.model_handle.get() != Some(from.handle) {
            return Err(malformed(function));
        }
        Ok(PreparedShareGraphWeights {
            permit,
            load: load.handle,
            from: from.handle,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                function,
            )?,
        })
    }
}

impl<'a, B> PreparedShareGraphWeights<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::ShareGraphWeights)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::ShareGraphWeights);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::ShareGraphWeights,
                |adapter| adapter.share_graph_weights(self.load, self.from, &context),
            ),
            None => Err(malformed(GroupFunction::ShareGraphWeights)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedSpanTensor<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    ranks: Vec<crate::plugin::repr::TensorRankRepr>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> SpanTensorCall<'a> {
    /// **A load run as a tensor-parallel group, before its first write** (ABI 23): the load this
    /// session holds, still loading, and `ranks` — each a device this session opened, in rank order
    /// — that are a group ([`crate::plugin::repr::admit_tensor_span`]), each with the byte budget of its own card or zero
    /// under the load's `policy` ([`crate::plugin::repr::admit_rank_pools`]). Refused here before any
    /// effect otherwise; rank zero's device being the load's own and the engines running the group
    /// are the backend's to check.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        ranks: &[(&DeviceFront, u64)],
        policy: &WorkspacePolicyRepr,
    ) -> PluginResult<PreparedSpanTensor<'a, B>> {
        let function = GroupFunction::SpanTensor;
        let (session, permit) = self.take();
        let owner = child_owner(&session, &load.session, &load.state, load.owner(), function)?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            function,
        )?;
        let mut representations = Vec::new();
        representations
            .try_reserve_exact(ranks.len())
            .map_err(|_| malformed(function))?;
        for &(device, pool_bytes) in ranks {
            let rank_owner = device_owner(&session, device, function)?;
            if rank_owner.security != owner.security {
                return Err(malformed(function));
            }
            representations.push(crate::plugin::repr::TensorRankRepr::with_pool(
                rank_owner.device,
                pool_bytes,
            ));
        }
        crate::plugin::repr::admit_tensor_span(&representations)?;
        crate::plugin::repr::admit_rank_pools(&representations, policy)?;
        Ok(PreparedSpanTensor {
            permit,
            load: load.handle,
            ranks: representations,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                function,
            )?,
        })
    }
}

impl<'a, B> PreparedSpanTensor<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::SpanTensor)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::SpanTensor);
        let result = match context {
            Some(context) => {
                self.permit
                    .call(self.binding.source, GroupFunction::SpanTensor, |adapter| {
                        adapter.span_tensor(self.load, &context, &self.ranks)
                    })
            }
            None => Err(malformed(GroupFunction::SpanTensor)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedJoinTensorGroup<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    member: crate::plugin::repr::TensorMemberRepr,
    ranks: Vec<crate::plugin::repr::TensorRankRepr>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> JoinTensorGroupCall<'a> {
    /// **A load declared one member of a tensor group composed across plugin instances, before its
    /// first write** (ABI 25): the load this session holds, still loading, `member` and `ranks` —
    /// each a device this session opened, running ranks `member.first_rank ..` in list order —
    /// that [`crate::plugin::repr::admit_tensor_member`] admits. Refused here before any effect
    /// otherwise; the first device being the load's own and the engines running the group are the
    /// backend's to check.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        member: &crate::plugin::repr::TensorMemberRepr,
        ranks: &[&DeviceFront],
    ) -> PluginResult<PreparedJoinTensorGroup<'a, B>> {
        let function = GroupFunction::JoinTensorGroup;
        let (session, permit) = self.take();
        let owner = child_owner(&session, &load.session, &load.state, load.owner(), function)?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            function,
        )?;
        let mut representations = Vec::new();
        representations
            .try_reserve_exact(ranks.len())
            .map_err(|_| malformed(function))?;
        for device in ranks {
            let rank_owner = device_owner(&session, device, function)?;
            if rank_owner.security != owner.security {
                return Err(malformed(function));
            }
            representations.push(crate::plugin::repr::TensorRankRepr::new(rank_owner.device));
        }
        crate::plugin::repr::admit_tensor_member(member, &representations)?;
        Ok(PreparedJoinTensorGroup {
            permit,
            load: load.handle,
            member: *member,
            ranks: representations,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                function,
            )?,
        })
    }
}

impl<'a, B> PreparedJoinTensorGroup<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::JoinTensorGroup)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let context = self.binding.take_context(GroupFunction::JoinTensorGroup);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::JoinTensorGroup,
                |adapter| adapter.join_tensor_group(self.load, &context, &self.member, &self.ranks),
            ),
            None => Err(malformed(GroupFunction::JoinTensorGroup)),
        };
        pending(self.permit, result, self.binding)
    }
}

/// **The backend's answer to a load's compute-precision plan** (ABI 22; the arena since ABI 69, ADR-0013 amendment of
/// 2026-12-02 on the graph arena after the plan).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrecisionPlanAnswer {
    /// One entry per request, what the backend will compute.
    pub roles: Vec<crate::plugin::repr::PrecisionRoleRepr>,
    /// A graph load's arena a seat as the plan placed it (`begin_graph_load`'s figure where the plan changed nothing);
    /// zero for any other load.
    pub arena_bytes_per_seat: u64,
}

pub struct PreparedSetPrecisionPlan<'a, B> {
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    plan: Vec<crate::plugin::repr::PrecisionRoleRepr>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> SetPrecisionPlanCall<'a> {
    /// **A load's compute-precision plan, before its first write** (ABI 22): the load this session
    /// holds, still loading, and a plan [`crate::plugin::repr::admit_precision_plan`] admits.
    /// Refused here before any effect otherwise; which formats the backend computes is its own to
    /// answer.
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<PreparedSetPrecisionPlan<'a, B>> {
        let function = GroupFunction::SetPrecisionPlan;
        let (session, permit) = self.take();
        let owner = child_owner(&session, &load.session, &load.state, load.owner(), function)?;
        require_phase(
            load.lifecycle(),
            |phase| phase == ModelLifecycle::Loading,
            function,
        )?;
        crate::plugin::repr::admit_precision_plan(plan, function)?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(plan.len())
            .map_err(|_| malformed(function))?;
        owned.extend_from_slice(plan);
        Ok(PreparedSetPrecisionPlan {
            permit,
            load: load.handle,
            plan: owned,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&load.source),
                function,
            )?,
        })
    }
}

impl<'a, B> PreparedSetPrecisionPlan<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::SetPrecisionPlan)
    }

    /// Crosses, and answers the backend's answer: one entry per request, what it will compute, and a graph load's arena
    /// a seat under the plan.
    pub fn dispatch(mut self) -> PendingModelResult<'a, PrecisionPlanAnswer, B> {
        let function = GroupFunction::SetPrecisionPlan;
        self.permit.pending();
        let context = self.binding.take_context(function);
        let plan = std::mem::take(&mut self.plan);
        let result = match context {
            Some(context) => self.permit.call(self.binding.source, function, |adapter| {
                let mut answer =
                    vec![crate::plugin::repr::PrecisionRoleRepr::UNWRITTEN; plan.len()];
                adapter
                    .set_precision_plan(self.load, &context, &plan, &mut answer)
                    .map(|arena_bytes_per_seat| PrecisionPlanAnswer {
                        roles: answer,
                        arena_bytes_per_seat,
                    })
            }),
            None => Err(malformed(function)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedSealModel<'a, B> {
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    association: Rc<ModelAssociation>,
    load_state: Rc<Cell<ChildState>>,
    model_state: Rc<RefCell<Option<Rc<Cell<ChildState>>>>>,
    lifecycle: Rc<Cell<ModelLifecycle>>,
    model_handle: Rc<Cell<Option<ModelHandle>>>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> SealModelCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        workspace: &WorkspaceFront,
    ) -> PluginResult<PreparedSealModel<'a, B>> {
        let (session, permit) = self.take();
        let load_owner = child_owner(
            &session,
            &load.session,
            &load.state,
            load.owner(),
            GroupFunction::SealModel,
        )?;
        let workspace_owner = child_owner(
            &session,
            &workspace.session,
            &workspace.state,
            workspace.owner(),
            GroupFunction::SealModel,
        )?;
        owner_matches(load_owner, workspace_owner, GroupFunction::SealModel)?;
        require_phase(
            load.lifecycle(),
            |phase| matches!(phase, ModelLifecycle::Loading | ModelLifecycle::Sealed),
            GroupFunction::SealModel,
        )?;
        if load.lifecycle() == ModelLifecycle::Sealed && !load.has_model_record() {
            return Err(malformed(GroupFunction::SealModel));
        }
        if !Rc::ptr_eq(&load.association, &workspace.association) {
            return Err(malformed(GroupFunction::SealModel));
        }
        Ok(PreparedSealModel {
            session: Rc::clone(&session),
            permit,
            load: load.handle,
            workspace: workspace.handle,
            association: Rc::clone(&load.association),
            load_state: Rc::clone(&load.state),
            model_state: Rc::clone(&load.model_state),
            lifecycle: Rc::clone(&load.lifecycle),
            model_handle: Rc::clone(&load.model_handle),
            binding: OwnerBinding::new(
                &session,
                load_owner,
                expected_security,
                source,
                Some(&load.source),
                GroupFunction::SealModel,
            )?,
        })
    }
}

impl<'a, B> PreparedSealModel<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::SealModel)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, ModelFront, B> {
        self.permit.pending();
        let session = Rc::clone(&self.session);
        let owner = self.binding.owner;
        let association = self.association;
        let load_state = Rc::clone(&self.load_state);
        let model_state_record = Rc::clone(&self.model_state);
        let lifecycle = Rc::clone(&self.lifecycle);
        let model_handle = Rc::clone(&self.model_handle);
        let (model_state, reserved_model_state) = {
            let mut record = model_state_record.borrow_mut();
            match record.as_ref() {
                Some(state) => (Rc::clone(state), false),
                None => {
                    let state = session.child_state();
                    *record = Some(Rc::clone(&state));
                    (state, true)
                }
            }
        };
        let records = ModelRecords {
            source: ModelSourceAssociation::from_operation(self.binding.source),
            model_state: Rc::clone(&model_state_record),
            owner,
            association: Rc::clone(&association),
            lifecycle: Rc::clone(&lifecycle),
            model_handle: Rc::clone(&model_handle),
        };
        let context = self.binding.take_context(GroupFunction::SealModel);
        let result =
            match context {
                Some(context) => match self.permit.call(
                    self.binding.source,
                    GroupFunction::SealModel,
                    |adapter| adapter.seal_model(self.load, self.workspace, &context),
                ) {
                    Err(error) => Err(error),
                    Ok(model) => {
                        let model = match valid_handle(
                            model,
                            model.is_null(),
                            session.generation,
                            model.generation(),
                            GroupFunction::SealModel,
                        ) {
                            Ok(model) => model,
                            Err(error) => {
                                session.fence();
                                return pending(self.permit, Err(error), self.binding);
                            }
                        };
                        if lifecycle.get() == ModelLifecycle::Sealed
                            && model_handle.get() != Some(model)
                        {
                            session.fence();
                            return pending(
                                self.permit,
                                Err(malformed(GroupFunction::SealModel)),
                                self.binding,
                            );
                        }
                        model_handle.set(Some(model));
                        lifecycle.set(ModelLifecycle::Sealed);
                        ModelFront::new_with_states(
                            Rc::clone(&session),
                            model,
                            Rc::clone(&model_state),
                            load_state,
                            records,
                        )
                    }
                },
                None => {
                    if reserved_model_state {
                        retire_provisional_model(&session, &model_state_record, &model_handle);
                    }
                    Err(malformed(GroupFunction::SealModel))
                }
            };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedAbortModelLoad<'a, B> {
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    load_state: Rc<Cell<ChildState>>,
    workspace_state: Rc<Cell<ChildState>>,
    association: Rc<ModelAssociation>,
    model_state: Rc<RefCell<Option<Rc<Cell<ChildState>>>>>,
    model_handle: Rc<Cell<Option<ModelHandle>>>,
    lifecycle: Rc<Cell<ModelLifecycle>>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> AbortModelLoadCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        load: &ModelLoadFront,
        workspace: &WorkspaceFront,
    ) -> PluginResult<PreparedAbortModelLoad<'a, B>> {
        let (session, permit) = self.take();
        let load_owner = aborted_load_owner(&session, load, GroupFunction::AbortModelLoad)?;
        let workspace_owner = if load.association.kind == ModelLoadKind::Graph
            && load.lifecycle() == ModelLifecycle::Aborted
            && workspace.state.get() == ChildState::Retired
        {
            same_session(&session, &workspace.session, GroupFunction::AbortModelLoad)?;
            workspace.owner()
        } else {
            child_owner(
                &session,
                &workspace.session,
                &workspace.state,
                workspace.owner(),
                GroupFunction::AbortModelLoad,
            )?
        };
        owner_matches(load_owner, workspace_owner, GroupFunction::AbortModelLoad)?;
        require_phase(
            load.lifecycle(),
            |phase| matches!(phase, ModelLifecycle::Loading | ModelLifecycle::Aborted),
            GroupFunction::AbortModelLoad,
        )?;
        if !Rc::ptr_eq(&load.association, &workspace.association) {
            return Err(malformed(GroupFunction::AbortModelLoad));
        }
        Ok(PreparedAbortModelLoad {
            session: Rc::clone(&session),
            permit,
            load: load.handle,
            workspace: workspace.handle,
            load_state: Rc::clone(&load.state),
            workspace_state: Rc::clone(&workspace.state),
            association: Rc::clone(&load.association),
            model_state: Rc::clone(&load.model_state),
            model_handle: Rc::clone(&load.model_handle),
            lifecycle: Rc::clone(&load.lifecycle),
            binding: OwnerBinding::new(
                &session,
                load_owner,
                expected_security,
                source,
                Some(&load.source),
                GroupFunction::AbortModelLoad,
            )?,
        })
    }
}

impl<'a, B> PreparedAbortModelLoad<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::AbortModelLoad)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let lifecycle = Rc::clone(&self.lifecycle);
        let load_state = Rc::clone(&self.load_state);
        let model_state = Rc::clone(&self.model_state);
        let model_handle = Rc::clone(&self.model_handle);
        let replay = lifecycle.get() == ModelLifecycle::Aborted;
        let context = self.binding.take_context(GroupFunction::AbortModelLoad);
        let result = match context {
            Some(_) if replay => Ok(()),
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::AbortModelLoad,
                |adapter| adapter.abort_model_load(self.load, self.workspace, &context),
            ),
            None => Err(malformed(GroupFunction::AbortModelLoad)),
        };
        if result.is_ok() && self.association.kind == ModelLoadKind::Graph {
            let mut pending = pending(self.permit, result, self.binding);
            pending.graph_abort_retirement = Some(GraphAbortRetirement {
                session: self.session,
                load_state,
                workspace_state: self.workspace_state,
                model_state,
                model_handle,
                lifecycle,
            });
            return pending;
        }
        if result.is_ok() {
            lifecycle.set(ModelLifecycle::Aborted);
            retire_provisional_model(&self.session, &model_state, &model_handle);
        }
        if !replay {
            super::finish_child(&self.session, &load_state, &result);
        }
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedReleaseModel<'a, B> {
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    model: ModelHandle,
    state: Rc<Cell<ChildState>>,
    load_state: Rc<Cell<ChildState>>,
    lifecycle: Rc<Cell<ModelLifecycle>>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> ReleaseModelCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
    ) -> PluginResult<PreparedReleaseModel<'a, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &model.session,
            &model.state,
            model.owner(),
            GroupFunction::ReleaseModel,
        )?;
        require_phase(
            model.lifecycle(),
            |phase| phase == ModelLifecycle::Sealed,
            GroupFunction::ReleaseModel,
        )?;
        if model.model_handle.get() != Some(model.handle) {
            return Err(malformed(GroupFunction::ReleaseModel));
        }
        Ok(PreparedReleaseModel {
            session: Rc::clone(&session),
            permit,
            model: model.handle,
            state: Rc::clone(&model.state),
            load_state: Rc::clone(&model.load_state),
            lifecycle: Rc::clone(&model.lifecycle),
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&model.source),
                GroupFunction::ReleaseModel,
            )?,
        })
    }
}

impl<'a, B> PreparedReleaseModel<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::ReleaseModel)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let session = Rc::clone(&self.session);
        let state = Rc::clone(&self.state);
        let lifecycle = Rc::clone(&self.lifecycle);
        let load_state = Rc::clone(&self.load_state);
        let context = self.binding.take_context(GroupFunction::ReleaseModel);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::ReleaseModel,
                |adapter| adapter.release_model(self.model, &context),
            ),
            None => Err(malformed(GroupFunction::ReleaseModel)),
        };
        super::finish_child(&session, &state, &result);
        super::finish_child(&session, &load_state, &result);
        if result.is_ok() {
            lifecycle.set(ModelLifecycle::Released);
        }
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedAttachWorkspace<'a, 'input, B> {
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    model: ModelHandle,
    model_association: Rc<ModelAssociation>,
    lifecycle: Rc<Cell<ModelLifecycle>>,
    model_handle: Rc<Cell<Option<ModelHandle>>>,
    model_state: Rc<RefCell<Option<Rc<Cell<ChildState>>>>>,
    policy: &'input WorkspacePolicyRepr,
    binding: OwnerBinding<'a, B>,
}

impl<'a> AttachWorkspaceCall<'a> {
    pub fn prepare<'input, B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        model: &ModelFront,
        policy: &'input WorkspacePolicyRepr,
    ) -> PluginResult<PreparedAttachWorkspace<'a, 'input, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &model.session,
            &model.state,
            model.owner(),
            GroupFunction::AttachWorkspace,
        )?;
        require_phase(
            model.lifecycle(),
            |phase| phase == ModelLifecycle::Sealed,
            GroupFunction::AttachWorkspace,
        )?;
        if model.model_handle.get() != Some(model.handle) {
            return Err(malformed(GroupFunction::AttachWorkspace));
        }
        policy.admit_for(GroupFunction::AttachWorkspace)?;
        Ok(PreparedAttachWorkspace {
            session: Rc::clone(&session),
            permit,
            model: model.handle,
            model_association: Rc::clone(&model.association),
            lifecycle: Rc::clone(&model.lifecycle),
            model_handle: Rc::clone(&model.model_handle),
            model_state: Rc::clone(&model.model_state),
            policy,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&model.source),
                GroupFunction::AttachWorkspace,
            )?,
        })
    }
}

impl<'a, 'input, B> PreparedAttachWorkspace<'a, 'input, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::AttachWorkspace)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, WorkspaceFront, B> {
        self.permit.pending();
        let session = Rc::clone(&self.session);
        let owner = self.binding.owner;
        let association = self.model_association;
        let lifecycle = Rc::clone(&self.lifecycle);
        let model_handle = Rc::clone(&self.model_handle);
        let model_state = Rc::clone(&self.model_state);
        let context = self.binding.take_context(GroupFunction::AttachWorkspace);
        let result = match context {
            Some(context) => self
                .permit
                .call(
                    self.binding.source,
                    GroupFunction::AttachWorkspace,
                    |adapter| adapter.attach_workspace(self.model, &context, self.policy),
                )
                .and_then(|workspace| {
                    let workspace = match valid_handle(
                        workspace,
                        workspace.is_null(),
                        session.generation,
                        workspace.generation(),
                        GroupFunction::AttachWorkspace,
                    ) {
                        Ok(workspace) => workspace,
                        Err(error) => {
                            session.fence();
                            return Err(error);
                        }
                    };
                    let workspace_state = session.child_state();
                    let records = ModelRecords {
                        source: ModelSourceAssociation::from_operation(self.binding.source),
                        model_state: Rc::clone(&model_state),
                        owner,
                        association,
                        lifecycle,
                        model_handle,
                    };
                    WorkspaceFront::new(Rc::clone(&session), workspace, workspace_state, records)
                }),
            None => Err(malformed(GroupFunction::AttachWorkspace)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedGetWorkspaceCapacity<'a, B> {
    permit: SessionPermit<'a>,
    workspace: WorkspaceHandle,
    binding: OwnerBinding<'a, B>,
}

impl<'a> GetWorkspaceCapacityCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        workspace: &WorkspaceFront,
    ) -> PluginResult<PreparedGetWorkspaceCapacity<'a, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &workspace.session,
            &workspace.state,
            workspace.owner(),
            GroupFunction::GetWorkspaceCapacity,
        )?;
        require_phase(
            workspace.lifecycle(),
            |phase| phase == ModelLifecycle::Sealed,
            GroupFunction::GetWorkspaceCapacity,
        )?;
        if !workspace.has_model_record() {
            return Err(malformed(GroupFunction::GetWorkspaceCapacity));
        }
        Ok(PreparedGetWorkspaceCapacity {
            permit,
            workspace: workspace.handle,
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&workspace.source),
                GroupFunction::GetWorkspaceCapacity,
            )?,
        })
    }
}

impl<'a, B> PreparedGetWorkspaceCapacity<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::GetWorkspaceCapacity)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, WorkspaceCapacityRepr, B> {
        self.permit.pending();
        let context = self
            .binding
            .take_context(GroupFunction::GetWorkspaceCapacity);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::GetWorkspaceCapacity,
                |adapter| adapter.get_workspace_capacity(self.workspace, &context),
            ),
            None => Err(malformed(GroupFunction::GetWorkspaceCapacity)),
        };
        pending(self.permit, result, self.binding)
    }
}

pub struct PreparedReleaseWorkspace<'a, B> {
    session: Rc<SessionInner>,
    permit: SessionPermit<'a>,
    workspace: WorkspaceHandle,
    state: Rc<Cell<ChildState>>,
    binding: OwnerBinding<'a, B>,
}

impl<'a> ReleaseWorkspaceCall<'a> {
    pub fn prepare<B>(
        self,
        source: &'a CurrentSourceOperation<'a, B>,
        expected_security: SecurityEnvelope,
        workspace: &WorkspaceFront,
    ) -> PluginResult<PreparedReleaseWorkspace<'a, B>> {
        let (session, permit) = self.take();
        let owner = child_owner(
            &session,
            &workspace.session,
            &workspace.state,
            workspace.owner(),
            GroupFunction::ReleaseWorkspace,
        )?;
        require_phase(
            workspace.lifecycle(),
            |phase| matches!(phase, ModelLifecycle::Sealed | ModelLifecycle::Aborted),
            GroupFunction::ReleaseWorkspace,
        )?;
        if workspace.lifecycle() == ModelLifecycle::Sealed && !workspace.has_model_record() {
            return Err(malformed(GroupFunction::ReleaseWorkspace));
        }
        Ok(PreparedReleaseWorkspace {
            session: Rc::clone(&session),
            permit,
            workspace: workspace.handle,
            state: Rc::clone(&workspace.state),
            binding: OwnerBinding::new(
                &session,
                owner,
                expected_security,
                source,
                Some(&workspace.source),
                GroupFunction::ReleaseWorkspace,
            )?,
        })
    }
}

impl<'a, B> PreparedReleaseWorkspace<'a, B> {
    pub fn owner(&self) -> RetainedOwnerView {
        self.binding.view()
    }

    pub fn check_authenticated_owner(&mut self) -> PluginResult<()> {
        self.binding.check(GroupFunction::ReleaseWorkspace)
    }

    pub fn dispatch(mut self) -> PendingModelResult<'a, (), B> {
        self.permit.pending();
        let session = Rc::clone(&self.session);
        let state = Rc::clone(&self.state);
        let context = self.binding.take_context(GroupFunction::ReleaseWorkspace);
        let result = match context {
            Some(context) => self.permit.call(
                self.binding.source,
                GroupFunction::ReleaseWorkspace,
                |adapter| adapter.release_workspace(self.workspace, &context),
            ),
            None => Err(malformed(GroupFunction::ReleaseWorkspace)),
        };
        super::finish_child(&session, &state, &result);
        pending(self.permit, result, self.binding)
    }
}

#[cfg(all(test, feature = "fixture"))]
#[path = "session_model_tests.rs"]
mod tests;

#[cfg(test)]
mod permit_abandonment_tests {
    use super::*;
    use crate::plugin::hosting::InProcessAdapter;
    use std::num::NonZeroUsize;

    fn original_permit() -> (Rc<SessionInner>, SessionPermit<'static>) {
        let adapter = InProcessAdapter::new(crate::plugin::fixture::conforming_tables(), 1)
            .expect("original fixture tables");
        let policy = super::super::EventRetentionPolicy::new(
            NonZeroUsize::new(128).expect("positive retained event bound"),
        );
        let session = SessionInner::new(Box::new(adapter), 1, policy);
        let gate = session
            .enter(GroupFunction::BeginModelLoad)
            .expect("session entered");
        let permit = SessionPermit {
            session: Rc::clone(&session),
            gate: Some(gate),
            state: Cell::new(PermitState::Prepared),
            _port: PhantomData,
        };
        (session, permit)
    }

    #[test]
    fn undispatched_permit_drop_releases_gate_without_session_fence() {
        let (session, permit) = original_permit();
        drop(permit);
        assert!(!session.terminal.get());
        assert!(session.enter(GroupFunction::BeginModelLoad).is_ok());
    }

    #[test]
    fn foreign_session_device_is_refused_before_model_owner_entry() {
        let _lock = crate::plugin::fixture::behaviour_lock();
        crate::plugin::fixture::configure(crate::plugin::fixture::Behaviour::conforming());
        let (original, permit) = original_permit();
        drop(permit);
        let execution = super::super::ExecutionFront {
            session: Rc::clone(&original),
        };
        let world = crate::plugin::conformance::ConformanceWorld::fixed();
        let backend = execution
            .create(world.create_info(1))
            .expect("original backend created");
        let device = execution
            .open_device(&backend, world.physical_device, world.security)
            .expect("original device opened");
        let (foreign, foreign_permit) = original_permit();
        drop(foreign_permit);
        assert!(device_owner(&original, &device, GroupFunction::SetWeightTiers).is_ok());
        assert!(device_owner(&foreign, &device, GroupFunction::SetWeightTiers).is_err());
        execution
            .close_device(&device)
            .expect("original device retired");
        execution
            .destroy(&backend)
            .expect("original backend retired");
    }

    #[test]
    fn unsettled_pending_permit_drop_fences_original_session() {
        let (session, permit) = original_permit();
        permit.pending();
        drop(permit);
        assert!(session.terminal.get());
        assert!(session.enter(GroupFunction::BeginModelLoad).is_err());
    }
}
