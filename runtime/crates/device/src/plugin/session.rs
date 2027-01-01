// =============================================================================
// File: session.rs
// Description: Session-bound typed plugin values and ordered execution ownership.
// Example: let (execution, model) = host.split();
// =============================================================================

use crate::plugin::api::{
    BackendCreateInfo, BindInfoRepr, BlockRangeRepr, CapabilityBlobRepr, HealthRepr,
};
use crate::plugin::binding::ExecuteRequest;
use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::event_registry::{
    DedupeIdentity, EventAllocationKey, EventParent, IdentitySnapshot,
};
use crate::plugin::groups::GroupFunction;
use crate::plugin::hosting::{ExecutionBuffers, HostingMode, InProcessAdapter, WorkerTransport};
use crate::plugin::lifecycle::LifecyclePhase;
use crate::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle,
    DurabilityProofRepr, EventHandle, ExecutableHandle, ExecutionBufferRepr, QueueHandle,
    StateHandle, StateRepresentationRequirementRepr, StoreHandle,
};
use crate::plugin::source_parent_gate::{SourceGateRefusal, SourceParentRegistrationLease};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
pub(crate) use std::rc::Rc;

#[cfg(test)]
pub(crate) use crate::plugin::{api, ffi, repr};

mod gate {
    use super::{Cell, GroupFunction, PluginRefusal, PluginResult, Rc, SessionInner};

    pub(super) struct Permit {
        session: Rc<SessionInner>,
        dispatched: Cell<bool>,
        released: Cell<bool>,
    }

    impl Permit {
        pub(super) fn acquire(
            session: Rc<SessionInner>,
            function: GroupFunction,
        ) -> PluginResult<Self> {
            if session.terminal.get() {
                return Err(session.terminal_refusal());
            }
            if session.gate.replace(true) {
                return Err(PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::BUSY,
                });
            }
            Ok(Self {
                session,
                dispatched: Cell::new(false),
                released: Cell::new(false),
            })
        }

        pub(super) fn claim(&self, session: &SessionInner) -> bool {
            std::ptr::eq(session, self.session.as_ref()) && !self.dispatched.replace(true)
        }
    }

    impl Drop for Permit {
        fn drop(&mut self) {
            if !self.released.replace(true) {
                self.session.leave();
            }
        }
    }
}

use gate::Permit as GatePermit;

pub trait TrustedSessionTransport: WorkerTransport {
    fn shutdown(&mut self) -> PluginResult<()>;

    /// **A step word, admitted and made ready to cross into the plugin with nothing of this
    /// transport borrowed** (TF-P02-117): the session makes the C call with the transport free
    /// and its host baton put down ([`crate::plugin::overlap`]), then hands the answer back to
    /// [`Self::settle_step`]. A transport that does not cross answers the word here, through its
    /// ordinary method, exactly as it always has; only the in-process adapter crosses.
    fn begin_step<'a>(
        &mut self,
        word: crate::plugin::overlap::StepWord<'a, '_>,
    ) -> PluginResult<crate::plugin::overlap::StepCrossing<'a>> {
        Ok(crate::plugin::overlap::StepCrossing::answered(
            word.answer_on(self),
        ))
    }

    /// **Settles a crossed step word's answer**: its fencing and its rule, as the word's ordinary
    /// method settles them. Reached only for a word [`Self::begin_step`] prepared.
    fn settle_step(
        &mut self,
        crossed: crate::plugin::overlap::CrossedStep<'_>,
    ) -> PluginResult<u64> {
        crossed.into_answered().unwrap_or_else(|crossed| {
            Err(PluginRefusal::MalformedBuffer {
                function: crossed.function().unwrap_or(GroupFunction::StepRows),
            })
        })
    }

    /// The records the transport's own event registry holds (ADR-0036 witnesses).
    #[cfg(any(test, feature = "fixture"))]
    fn event_record_counts(&self) -> EventRecordCounts;
}

#[cfg(any(test, feature = "fixture"))]
pub use crate::plugin::event_registry::EventRecordCounts;

/// Every per-event record one typed session retains, in the session and in its transport
/// (ADR-0036 witnesses). A worker's own registry is on the other side of the socket and is read
/// from the worker's retained adapter.
#[cfg(any(test, feature = "fixture"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionRecordCounts {
    /// The session's typed event records.
    pub session_events: usize,
    /// The transport's registry: the in-process adapter's, or the bridge client's.
    pub transport: EventRecordCounts,
}

/// Bounds the number of retained typed event records in one local session.
pub struct EventRetentionPolicy(NonZeroUsize);

impl EventRetentionPolicy {
    #[must_use]
    pub const fn new(max_retained_records: NonZeroUsize) -> Self {
        Self(max_retained_records)
    }

    #[must_use]
    pub const fn max_retained_records(&self) -> usize {
        self.0.get()
    }
}

struct EventRecord {
    state: Rc<Cell<ChildState>>,
    parent: EventParent,
    parent_token: Rc<Cell<ChildState>>,
    allocations: Vec<EventAllocationKey>,
    allocation_tokens: Vec<Rc<Cell<ChildState>>>,
    dedupe: Option<DedupeIdentity>,
}

struct EventMetadata {
    parent: EventParent,
    parent_token: Rc<Cell<ChildState>>,
    allocations: Vec<EventAllocationKey>,
    allocation_tokens: Vec<Rc<Cell<ChildState>>>,
    dedupe: Option<DedupeIdentity>,
}

impl TrustedSessionTransport for InProcessAdapter {
    fn shutdown(&mut self) -> PluginResult<()> {
        Ok(())
    }

    fn begin_step<'a>(
        &mut self,
        word: crate::plugin::overlap::StepWord<'a, '_>,
    ) -> PluginResult<crate::plugin::overlap::StepCrossing<'a>> {
        self.prepare_step(word)
    }

    fn settle_step(
        &mut self,
        crossed: crate::plugin::overlap::CrossedStep<'_>,
    ) -> PluginResult<u64> {
        self.settle_crossed(crossed)
    }

    #[cfg(any(test, feature = "fixture"))]
    fn event_record_counts(&self) -> EventRecordCounts {
        InProcessAdapter::event_record_counts(self)
    }
}

/// What [`ExecutionFront::on_first_fence`] installs (an alias of the crate's own: a host passes a
/// boxed closure and names no type).
pub(crate) type FenceObserver = Box<dyn Fn(GroupFunction, Option<&PluginRefusal>)>;

/// **What a prompt chunk run wrote** (ABI 72, group 48, [`ExecutionFront::prefill_chunk_run`]): the chunks written
/// whole, and the refusal that stopped the run short of its end, `None` where every chunk was written.
#[derive(Debug)]
pub struct ChunkRunAnswer {
    pub completed: u64,
    pub stopped: Option<PluginRefusal>,
}

pub(crate) struct SessionInner {
    adapter: RefCell<Box<dyn TrustedSessionTransport>>,
    generation: u64,
    hosting: HostingMode,
    gate: Cell<bool>,
    terminal: Cell<bool>,
    /// **Who is told the call that fenced this session, once** ([`ExecutionFront::on_first_fence`]):
    /// the word, and the refusal that made the outcome uncertain (none where the adapter fenced
    /// itself behind an answer it gave).
    fence_observer: RefCell<Option<FenceObserver>>,
    callback_panic: RefCell<Option<crate::plugin::RetainedPanic>>,
    live_children: Cell<usize>,
    active_source_rows: Cell<usize>,
    source_registration: RefCell<Option<SourceParentRegistrationLease>>,
    retention_policy: EventRetentionPolicy,
    events: RefCell<HashMap<EventHandle, EventRecord>>,
    allocation_states: RefCell<HashMap<EventAllocationKey, Rc<Cell<ChildState>>>>,
    bound_allocations: RefCell<HashMap<EventAllocationKey, usize>>,
}

pub(crate) struct OriginalSourceSessionExpectation {
    session: Rc<SessionInner>,
    device_state: Rc<Cell<ChildState>>,
    device: DeviceHandle,
    backend: BackendHandle,
    security: crate::plugin::repr::SecurityEnvelope,
    registration: SourceParentRegistrationLease,
}

impl OriginalSourceSessionExpectation {
    pub(crate) fn matches_registration(&self, original: &SourceParentRegistrationLease) -> bool {
        self.registration.same_registration(original)
    }

    pub(crate) fn matches_session(
        &self,
        session: &Rc<SessionInner>,
        device: DeviceHandle,
        security: crate::plugin::repr::SecurityEnvelope,
    ) -> bool {
        Rc::ptr_eq(&self.session, session)
            && self.device == device
            && self.security == security
            && check_child(session, &self.device_state, GroupFunction::BeginModelLoad).is_ok()
    }
}

pub(crate) struct OriginalSourceRegistrationFrame {
    session: Rc<SessionInner>,
    registration: Option<SourceParentRegistrationLease>,
    entered: bool,
    returned: bool,
    installed: bool,
    first_cause: Option<PluginRefusal>,
    first_gate_cause: Option<SourceGateRefusal>,
    installation_context: Option<crate::plugin::repr::SourceOperationContext>,
    native_endpoint: Option<crate::plugin::repr::SourceParentEndpoint>,
    native_device: Option<DeviceHandle>,
    native_device_state: Option<Rc<Cell<ChildState>>>,
    native_entered: bool,
    native_returned: bool,
    native_reply: Option<crate::plugin::hosting::SourceParentInstallReply>,
    native_panic: Option<Box<dyn std::any::Any + Send>>,
    native_transport_refusal: Option<PluginRefusal>,
}

impl OriginalSourceRegistrationFrame {
    pub(crate) fn for_session(session: Rc<SessionInner>) -> Self {
        Self {
            session,
            registration: None,
            entered: false,
            returned: false,
            installed: false,
            first_cause: None,
            first_gate_cause: None,
            installation_context: None,
            native_endpoint: None,
            native_device: None,
            native_device_state: None,
            native_entered: false,
            native_returned: false,
            native_reply: None,
            native_panic: None,
            native_transport_refusal: None,
        }
    }

    /// Joins a further device installation to a session whose original registration slot already
    /// holds this exact registration. It writes no session slot: one session has one association.
    pub(crate) fn attach_associated(&mut self, registration: &SourceParentRegistrationLease) {
        if self.entered {
            if self.first_cause.is_none() {
                self.first_cause = Some(busy(GroupFunction::InstallSourceParent));
            }
            return;
        }
        self.registration = Some(registration.clone());
        self.entered = true;
        if let Some(cause) = registration.first_cause() {
            self.first_gate_cause = Some(cause);
            self.first_cause = Some(malformed(GroupFunction::InstallSourceParent));
            self.returned = true;
            return;
        }
        match registration.installation_context() {
            Ok(context) => self.installation_context = Some(context),
            Err(cause) => {
                self.first_gate_cause = Some(cause);
                self.first_cause = Some(malformed(GroupFunction::InstallSourceParent));
                self.returned = true;
                return;
            }
        }
        let associated = self
            .session
            .source_registration
            .try_borrow()
            .map_err(|_| busy(GroupFunction::InstallSourceParent))
            .and_then(|original| {
                if original
                    .as_ref()
                    .is_some_and(|original| original.same_registration(registration))
                {
                    Ok(())
                } else {
                    Err(malformed(GroupFunction::InstallSourceParent))
                }
            });
        if let Err(cause) = associated {
            self.first_cause = Some(cause);
        }
        self.returned = true;
    }

    pub(crate) fn associate(&mut self, registration: &SourceParentRegistrationLease) {
        if self.entered {
            if self.first_cause.is_none() {
                self.first_cause = Some(busy(GroupFunction::BeginModelLoad));
            }
            return;
        }
        self.registration = Some(registration.clone());
        self.entered = true;
        if let Some(cause) = registration.first_cause() {
            self.first_gate_cause = Some(cause);
            self.first_cause = Some(malformed(GroupFunction::BeginModelLoad));
            self.returned = true;
            return;
        }
        match registration.installation_context() {
            Ok(context) => self.installation_context = Some(context),
            Err(cause) => {
                self.first_gate_cause = Some(cause);
                self.first_cause = Some(malformed(GroupFunction::InstallSourceParent));
                self.returned = true;
                return;
            }
        }
        let result = (|| {
            if self.session.terminal.get()
                || self.session.gate.get()
                || self.session.active_source_rows.get() != 0
            {
                return Err(busy(GroupFunction::BeginModelLoad));
            }
            let original = self
                .session
                .source_registration
                .try_borrow_mut()
                .map_err(|_| busy(GroupFunction::BeginModelLoad))?;
            if original.is_some() {
                return Err(busy(GroupFunction::BeginModelLoad));
            }
            Ok(original)
        })();
        match result {
            Ok(mut original) => {
                self.returned = true;
                *original = self.registration.clone();
            }
            Err(cause) => {
                self.first_cause = Some(cause);
                self.returned = true;
            }
        }
    }

    pub(crate) fn associated(&self) -> bool {
        self.entered
            && self.returned
            && self.registration.is_some()
            && self.installation_context.is_some()
            && self.first_cause.is_none()
            && self.first_gate_cause.is_none()
            && self
                .registration
                .as_ref()
                .is_some_and(|registration| registration.first_cause().is_none())
    }

    pub(crate) fn install(
        &mut self,
        device: &DeviceFront,
        endpoint: crate::plugin::repr::SourceParentEndpoint,
    ) {
        let function = GroupFunction::InstallSourceParent;
        if self.first_gate_cause.is_none() {
            self.first_gate_cause = self
                .registration
                .as_ref()
                .and_then(|registration| registration.first_cause());
        }
        if self.cause().is_some() || self.first_gate_cause.is_some() {
            return;
        }
        if self.native_entered || !self.associated() {
            self.first_cause = Some(busy(function));
            return;
        }
        // The worker side of an installation is not built (no worker registration producer), and
        // a refused install opcode would retire the worker channel. A worker-hosted session is
        // refused here, before anything is sent.
        if self.session.hosting == HostingMode::WorkerProcess {
            self.first_cause = Some(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::UNSUPPORTED,
            });
            return;
        }
        self.native_endpoint = Some(endpoint);
        self.native_device = Some(device.handle);
        self.native_device_state = Some(Rc::clone(&device.state));
        let preflight = (|| {
            same_session(&self.session, &device.session, function)?;
            check_child(&self.session, &device.state, function)?;
            let registration = self
                .registration
                .as_ref()
                .ok_or_else(|| malformed(function))?;
            let context = self
                .installation_context
                .as_ref()
                .ok_or_else(|| malformed(function))?;
            endpoint.admit_for_installation(context, function)?;
            if !registration.matches_endpoint(&endpoint) {
                return Err(malformed(function));
            }
            Ok(())
        })();
        if let Err(cause) = preflight {
            self.first_cause = Some(cause);
            return;
        }
        let permit = match self.session.enter(function) {
            Ok(permit) => permit,
            Err(cause) => {
                self.first_cause = Some(cause);
                return;
            }
        };
        if !permit.claim(&self.session) {
            self.first_cause = Some(busy(function));
            return;
        }
        self.native_entered = true;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let context = self
                .installation_context
                .as_ref()
                .ok_or_else(|| malformed(function))?;
            let endpoint = self
                .native_endpoint
                .as_ref()
                .ok_or_else(|| malformed(function))?;
            let mut adapter = self
                .session
                .adapter
                .try_borrow_mut()
                .map_err(|_| busy(function))?;
            adapter.install_source_parent(device.handle, endpoint, context, &mut self.native_reply)
        }));
        self.native_returned = true;
        match outcome {
            Ok(Ok(())) => match self.native_reply.as_ref() {
                Some(crate::plugin::hosting::SourceParentInstallReply::Returned(status)) => {
                    match status.into_result(function) {
                        Ok(()) => self.installed = true,
                        Err(cause) => self.first_cause = Some(cause),
                    }
                }
                Some(crate::plugin::hosting::SourceParentInstallReply::Panic(_)) => {
                    self.first_cause = Some(PluginRefusal::PluginPanicked { function });
                }
                None => self.first_cause = Some(malformed(function)),
            },
            Ok(Err(cause)) => {
                self.native_transport_refusal = Some(cause);
                self.retain_native_reply_refusal(function);
            }
            Err(panic) => {
                self.native_panic = Some(panic);
                self.retain_native_reply_refusal(function);
                if self.first_cause.is_none() {
                    self.first_cause = Some(PluginRefusal::PluginPanicked { function });
                }
            }
        }
        if self.first_gate_cause.is_none() {
            self.first_gate_cause = self
                .registration
                .as_ref()
                .and_then(|registration| registration.first_cause());
        }
        if self.cause().is_some() || self.first_gate_cause.is_some() {
            self.installed = false;
            // A definite native status refusal leaves the session usable (its devices can still be
            // closed); an uncertain outcome — a panic or a transport refusal — fences it.
            let uncertain = self.native_panic.is_some()
                || self.native_transport_refusal.is_some()
                || matches!(
                    self.native_reply,
                    Some(crate::plugin::hosting::SourceParentInstallReply::Panic(_))
                );
            if uncertain {
                self.session.fence();
            }
            if let Some(registration) = self.registration.as_ref() {
                registration.fence();
            }
        }
    }

    fn retain_native_reply_refusal(&mut self, function: GroupFunction) {
        match self.native_reply.as_ref() {
            Some(crate::plugin::hosting::SourceParentInstallReply::Returned(status)) => {
                if let Err(cause) = status.into_result(function) {
                    self.first_cause = Some(cause);
                }
            }
            Some(crate::plugin::hosting::SourceParentInstallReply::Panic(_)) => {
                self.first_cause = Some(PluginRefusal::PluginPanicked { function });
            }
            None => {}
        }
    }

    /// Whether this frame completed the installation on exactly `device`.
    pub(crate) fn installed_on(&self, device: &DeviceFront) -> bool {
        self.completed()
            && self.native_device == Some(device.handle)
            && self
                .native_device_state
                .as_ref()
                .is_some_and(|state| Rc::ptr_eq(state, &device.state))
    }

    pub(crate) fn completed(&self) -> bool {
        self.associated()
            && self.native_entered
            && self.native_returned
            && self.installed
            && self.cause().is_none()
    }

    pub(crate) fn cause(&self) -> Option<&PluginRefusal> {
        self.first_cause
            .as_ref()
            .or(self.native_transport_refusal.as_ref())
    }
}

impl Drop for OriginalSourceRegistrationFrame {
    /// **A native borrow that may outlive this frame keeps its gate alive** (ADR-0032 style: what
    /// is in an uncertain state stays charged). The backend retains a nonowning pointer to the
    /// gate from the moment the installation was entered until its device closes; when this frame
    /// is dropped while that device is not closed, one registration lease is deliberately leaked,
    /// so the pointer stays valid for the life of the process. A closed device costs nothing.
    fn drop(&mut self) {
        if !self.native_entered {
            return;
        }
        let device_closed = self
            .native_device_state
            .as_ref()
            .is_some_and(|state| state.get() == ChildState::Retired);
        if device_closed {
            return;
        }
        if let Some(registration) = self.registration.as_ref() {
            std::mem::forget(registration.clone());
        }
    }
}

pub(crate) struct OriginalSourceSessionRetention {
    session: Rc<SessionInner>,
    device_state: Rc<Cell<ChildState>>,
    device: DeviceHandle,
    backend: BackendHandle,
    security: crate::plugin::repr::SecurityEnvelope,
}

pub(crate) struct OriginalSourceSessionRetentionFrame {
    original: Option<OriginalSourceSessionRetention>,
    first_cause: Option<PluginRefusal>,
    entered: bool,
    returned: bool,
}

impl OriginalSourceSessionRetentionFrame {
    pub(crate) const fn prepare() -> Self {
        Self {
            original: None,
            first_cause: None,
            entered: false,
            returned: false,
        }
    }

    pub(crate) fn retain(&mut self, session: &Rc<SessionInner>, device: &DeviceFront) {
        if self.entered {
            if self.first_cause.is_none() {
                self.first_cause = Some(busy(GroupFunction::BeginModelLoad));
            }
            return;
        }
        self.entered = true;
        match session.retain_original_source_session(device) {
            Ok(original) => self.original = Some(original),
            Err(cause) => self.first_cause = Some(cause),
        }
        self.returned = true;
    }

    pub(crate) fn check_expected(&mut self, expected: &OriginalSourceSessionExpectation) -> bool {
        if self.first_cause.is_some() {
            return false;
        }
        let result = match self.original.as_ref() {
            Some(original) => original.check_original_session(expected),
            None => Err(malformed(GroupFunction::BeginModelLoad)),
        };
        if let Err(cause) = result {
            self.first_cause = Some(cause);
            return false;
        }
        true
    }

    pub(crate) fn cause(&self) -> Option<&PluginRefusal> {
        self.first_cause.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn original(&self) -> Option<&OriginalSourceSessionRetention> {
        self.original.as_ref()
    }

    pub(crate) fn completed(&self) -> bool {
        self.entered && self.returned && self.first_cause.is_none() && self.original.is_some()
    }

    /// Gives back this row's retained session and device source count after the caller's actual
    /// model and workspace release. A refused release keeps the original retention in place.
    pub(crate) fn release(&mut self) -> bool {
        if !self.completed() {
            return false;
        }
        let Some(original) = self.original.as_ref() else {
            return false;
        };
        match original.release_counts() {
            Ok(()) => {
                self.original = None;
                true
            }
            Err(cause) => {
                self.first_cause = Some(cause);
                false
            }
        }
    }
}

impl OriginalSourceSessionRetention {
    fn release_counts(&self) -> PluginResult<()> {
        let function = GroupFunction::ReleaseModel;
        if self.session.terminal.get() {
            return Err(self.session.terminal_refusal());
        }
        let session_rows = self
            .session
            .active_source_rows
            .get()
            .checked_sub(1)
            .ok_or_else(|| malformed(function))?;
        let device_state = match self.device_state.get() {
            ChildState::LiveWithSourceRows(1) => ChildState::Live,
            ChildState::LiveWithSourceRows(count) if count > 1 => {
                ChildState::LiveWithSourceRows(count - 1)
            }
            _ => return Err(malformed(function)),
        };
        self.session.active_source_rows.set(session_rows);
        self.device_state.set(device_state);
        Ok(())
    }

    pub(crate) fn check_original_session(
        &self,
        expected: &OriginalSourceSessionExpectation,
    ) -> PluginResult<()> {
        same_session(
            &self.session,
            &expected.session,
            GroupFunction::BeginModelLoad,
        )?;
        if !Rc::ptr_eq(&self.device_state, &expected.device_state)
            || self.device != expected.device
            || self.backend != expected.backend
            || self.security != expected.security
        {
            return Err(malformed(GroupFunction::BeginModelLoad));
        }
        let registered = self
            .session
            .source_registration
            .try_borrow()
            .map_err(|_| busy(GroupFunction::BeginModelLoad))?;
        if !registered
            .as_ref()
            .is_some_and(|registered| registered.same_registration(&expected.registration))
        {
            return Err(malformed(GroupFunction::BeginModelLoad));
        }
        check_child(
            &self.session,
            &self.device_state,
            GroupFunction::BeginModelLoad,
        )
    }
}

impl SessionInner {
    fn new(
        adapter: Box<dyn TrustedSessionTransport>,
        generation: u64,
        retention_policy: EventRetentionPolicy,
    ) -> Rc<Self> {
        let hosting = adapter.hosting();
        let terminal = adapter.terminally_fenced();
        Rc::new(Self {
            adapter: RefCell::new(adapter),
            generation,
            hosting,
            gate: Cell::new(false),
            terminal: Cell::new(terminal),
            fence_observer: RefCell::new(None),
            callback_panic: RefCell::new(None),
            live_children: Cell::new(0),
            active_source_rows: Cell::new(0),
            source_registration: RefCell::new(None),
            retention_policy,
            events: RefCell::new(HashMap::new()),
            allocation_states: RefCell::new(HashMap::new()),
            bound_allocations: RefCell::new(HashMap::new()),
        })
    }

    pub(crate) fn expected_original_source_session(
        self: &Rc<Self>,
        device: &DeviceFront,
        expected_security: crate::plugin::repr::SecurityEnvelope,
    ) -> PluginResult<OriginalSourceSessionExpectation> {
        same_session(self, &device.session, GroupFunction::BeginModelLoad)?;
        expected_security.unchanged(device.security)?;
        device.check(GroupFunction::BeginModelLoad)?;
        let registered = self
            .source_registration
            .try_borrow()
            .map_err(|_| busy(GroupFunction::BeginModelLoad))?;
        let registration = registered
            .as_ref()
            .ok_or_else(|| malformed(GroupFunction::BeginModelLoad))?
            .clone();
        Ok(OriginalSourceSessionExpectation {
            session: Rc::clone(self),
            device_state: Rc::clone(&device.state),
            device: device.handle,
            backend: device.backend,
            security: device.security,
            registration,
        })
    }

    pub(crate) fn retain_original_source_session(
        self: &Rc<Self>,
        device: &DeviceFront,
    ) -> PluginResult<OriginalSourceSessionRetention> {
        same_session(self, &device.session, GroupFunction::BeginModelLoad)?;
        device.check(GroupFunction::BeginModelLoad)?;
        let retained = self
            .active_source_rows
            .get()
            .checked_add(1)
            .ok_or_else(|| malformed(GroupFunction::BeginModelLoad))?;
        let device_rows = match device.state.get() {
            ChildState::Live => 1,
            ChildState::LiveWithSourceRows(count) => count
                .checked_add(1)
                .ok_or_else(|| malformed(GroupFunction::BeginModelLoad))?,
            _ => return Err(malformed(GroupFunction::BeginModelLoad)),
        };
        self.active_source_rows.set(retained);
        device
            .state
            .set(ChildState::LiveWithSourceRows(device_rows));
        Ok(OriginalSourceSessionRetention {
            session: Rc::clone(self),
            device_state: Rc::clone(&device.state),
            device: device.handle,
            backend: device.backend,
            security: device.security,
        })
    }

    fn terminal_refusal(&self) -> PluginRefusal {
        match self.hosting {
            HostingMode::InProcess => PluginRefusal::StatePoisoned,
            HostingMode::WorkerProcess => PluginRefusal::WorkerLost {
                incarnation: self.generation,
            },
        }
    }

    fn enter(self: &Rc<Self>, function: GroupFunction) -> PluginResult<GatePermit> {
        GatePermit::acquire(Rc::clone(self), function)
    }

    fn leave(&self) {
        self.gate.set(false);
    }

    fn fence(&self) {
        self.terminal.set(true);
    }

    /// **Fences the session for a call's outcome and tells the observer, the first time only**
    /// (the 3090's start of 2026-11-24: an effective plan the host's own admission refused fenced
    /// the session, a caller dropped that refusal, and the one line printed was a later word's
    /// "the backend lifecycle is poisoned"). Every later refusal of a fenced session is the
    /// terminal one, which names no cause; the first is the only one that can.
    fn fence_by(&self, function: GroupFunction, refusal: Option<&PluginRefusal>) {
        if self.terminal.replace(true) {
            return;
        }
        if let Ok(observer) = self.fence_observer.try_borrow()
            && let Some(observer) = observer.as_ref()
        {
            observer(function, refusal);
        }
    }

    fn child_state(&self) -> Rc<Cell<ChildState>> {
        self.live_children
            .set(self.live_children.get().saturating_add(1));
        Rc::new(Cell::new(ChildState::Live))
    }

    fn retire_child(&self, state: &Cell<ChildState>) {
        if matches!(state.get(), ChildState::LiveWithSourceRows(_)) {
            self.fence();
            return;
        }
        if state.replace(ChildState::Retired) != ChildState::Retired {
            self.live_children
                .set(self.live_children.get().saturating_sub(1));
        }
    }

    fn prune_retired_events(&self, parent_token: &Cell<ChildState>) {
        self.events.borrow_mut().retain(|_, record| {
            if record.state.get() != ChildState::Retired {
                return true;
            }
            let belongs_to_parent = std::ptr::eq(record.parent_token.as_ref(), parent_token);
            !belongs_to_parent
        });
    }

    /// Drops the record of an event whose front a successful wait just retired (ADR-0036).
    ///
    /// Only that exact record: a record under the same raw handle with another lifecycle token is
    /// another event and stays.
    fn forget_retired_event(&self, event: &EventFront) {
        let mut events = self.events.borrow_mut();
        if event.state.get() == ChildState::Retired
            && events
                .get(&event.handle)
                .is_some_and(|record| Rc::ptr_eq(&record.state, &event.state))
        {
            events.remove(&event.handle);
        }
    }

    fn reserve_event(&self, function: GroupFunction) -> PluginResult<()> {
        let mut events = self.events.borrow_mut();
        if events.len() >= self.retention_policy.max_retained_records() {
            return Err(malformed(function));
        }
        events.try_reserve(1).map_err(|_| malformed(function))
    }

    fn reserve_allocation(&self, function: GroupFunction) -> PluginResult<()> {
        self.allocation_states
            .borrow_mut()
            .try_reserve(1)
            .map_err(|_| malformed(function))
    }

    fn allocation_is_live(&self, key: EventAllocationKey) -> bool {
        self.allocation_states.borrow().contains_key(&key)
    }

    fn register_allocation(&self, key: EventAllocationKey, state: Rc<Cell<ChildState>>) {
        let previous = self.allocation_states.borrow_mut().insert(key, state);
        debug_assert!(previous.is_none());
    }

    fn materialize_allocation_front(
        self: &Rc<Self>,
        device: DeviceHandle,
        allocation: u64,
        bytes: u64,
    ) -> PluginResult<AllocationFront> {
        if allocation == 0 {
            return Err(malformed(GroupFunction::Alloc));
        }
        let key = EventAllocationKey { device, allocation };
        if self.allocation_is_live(key) {
            return Err(malformed(GroupFunction::Alloc));
        }
        let front = AllocationFront::new(Rc::clone(self), device, allocation, bytes);
        self.register_allocation(key, Rc::clone(&front.state));
        Ok(front)
    }

    fn retire_allocation(&self, key: EventAllocationKey, state: &Rc<Cell<ChildState>>) {
        let mut allocations = self.allocation_states.borrow_mut();
        if allocations
            .get(&key)
            .is_some_and(|registered| Rc::ptr_eq(registered, state))
        {
            allocations.remove(&key);
        }
    }

    fn event_state(
        &self,
        handle: EventHandle,
        metadata: EventMetadata,
    ) -> (Rc<Cell<ChildState>>, bool) {
        let EventMetadata {
            parent,
            parent_token,
            allocations,
            allocation_tokens,
            dedupe,
        } = metadata;
        let existing = self.events.borrow().get(&handle).map(|record| {
            (
                Rc::clone(&record.state),
                record.parent,
                Rc::clone(&record.parent_token),
                record.allocations.clone(),
                record
                    .allocation_tokens
                    .iter()
                    .map(Rc::clone)
                    .collect::<Vec<_>>(),
                record.dedupe.clone(),
            )
        });
        if let Some((
            state,
            old_parent,
            old_parent_token,
            old_allocations,
            old_tokens,
            old_dedupe,
        )) = existing
        {
            let same_lifetime = Rc::ptr_eq(&old_parent_token, &parent_token);
            if state.get() == ChildState::Retired
                && !same_lifetime
                && old_parent_token.get() == ChildState::Retired
            {
                self.events.borrow_mut().remove(&handle);
            } else {
                let associated = state.get() == ChildState::Live
                    && same_lifetime
                    && old_parent == parent
                    && old_allocations == allocations
                    && old_tokens.len() == allocation_tokens.len()
                    && old_tokens
                        .iter()
                        .zip(&allocation_tokens)
                        .all(|(left, right)| Rc::ptr_eq(left, right))
                    && old_dedupe.as_ref() == dedupe.as_ref();
                return (state, associated);
            }
        }
        let state = self.child_state();
        self.events.borrow_mut().insert(
            handle,
            EventRecord {
                state: Rc::clone(&state),
                parent,
                parent_token,
                allocations,
                allocation_tokens,
                dedupe,
            },
        );
        (state, true)
    }

    fn pending_event_fronts_for(
        self: &Rc<Self>,
        executable: ExecutableHandle,
        executable_token: &Rc<Cell<ChildState>>,
        allocations: &[(EventAllocationKey, Rc<Cell<ChildState>>)],
    ) -> Vec<EventFront> {
        self.events
            .borrow()
            .iter()
            .filter(|(_, record)| {
                record.state.get() != ChildState::Retired
                    && (record.parent == EventParent::Executable(executable)
                        && Rc::ptr_eq(&record.parent_token, executable_token)
                        || allocations.iter().any(|(allocation, token)| {
                            (record.parent == EventParent::Allocation(*allocation)
                                && Rc::ptr_eq(&record.parent_token, token))
                                || record
                                    .allocations
                                    .iter()
                                    .zip(&record.allocation_tokens)
                                    .any(|(key, record_token)| {
                                        key == allocation && Rc::ptr_eq(record_token, token)
                                    })
                        }))
            })
            .map(|(handle, record)| EventFront {
                session: Rc::clone(self),
                handle: *handle,
                state: Rc::clone(&record.state),
                associated: true,
            })
            .collect()
    }

    fn allocation_has_pending_event(
        &self,
        allocation: EventAllocationKey,
        token: &Rc<Cell<ChildState>>,
    ) -> bool {
        self.events.borrow().values().any(|record| {
            record.state.get() != ChildState::Retired
                && ((record.parent == EventParent::Allocation(allocation)
                    && Rc::ptr_eq(&record.parent_token, token))
                    || record
                        .allocations
                        .iter()
                        .zip(&record.allocation_tokens)
                        .any(|(key, record_token)| {
                            *key == allocation && Rc::ptr_eq(record_token, token)
                        }))
        })
    }

    fn parent_has_pending_event(&self, parent: EventParent, token: &Rc<Cell<ChildState>>) -> bool {
        self.events.borrow().values().any(|record| {
            record.state.get() != ChildState::Retired
                && record.parent == parent
                && Rc::ptr_eq(&record.parent_token, token)
        })
    }

    fn call<T>(
        self: &Rc<Self>,
        function: GroupFunction,
        callback: impl FnOnce(&mut dyn TrustedSessionTransport) -> PluginResult<T>,
    ) -> PluginResult<T> {
        let permit = self.enter(function)?;
        self.call_held(&permit, function, callback)
    }

    /// **A step word that crosses** (TF-P02-117): admitted and prepared in one call of the
    /// session, its C call made with the session's transport free and this thread's overlap baton
    /// put down, and its answer settled in a second call. A transport that answered the word while
    /// preparing it ([`TrustedSessionTransport::begin_step`]'s default) is not called again, so
    /// such a word is the one call it always was.
    fn call_crossing(
        self: &Rc<Self>,
        word: crate::plugin::overlap::StepWord<'_, '_>,
    ) -> PluginResult<u64> {
        let function = word.function();
        crate::hot_gap::begins(function);
        let answer = self
            .call(function, |adapter| adapter.begin_step(word))
            .and_then(|crossing| match crossing.cross().into_answered() {
                Ok(answer) => answer,
                Err(crossed) => self.call(function, |adapter| adapter.settle_step(crossed)),
            });
        crate::hot_gap::ended(function, answer.is_ok());
        answer
    }

    pub(crate) fn retained_callback_panic(
        &self,
    ) -> Result<Option<std::cell::Ref<'_, crate::plugin::RetainedPanic>>, PluginRefusal> {
        let retained = self
            .callback_panic
            .try_borrow()
            .map_err(|_| busy(GroupFunction::BeginModelLoad))?;
        Ok(std::cell::Ref::filter_map(retained, Option::as_ref).ok())
    }

    fn call_held<T>(
        &self,
        permit: &GatePermit,
        function: GroupFunction,
        callback: impl FnOnce(&mut dyn TrustedSessionTransport) -> PluginResult<T>,
    ) -> PluginResult<T> {
        self.call_held_answering(permit, function, false, callback)
    }

    /// [`Self::call_held`] for an observer whose answer is a report about the transport itself
    /// (the conformance suite): a transport that fenced while answering still fences the session,
    /// but the complete report it returned is the caller's, not replaced by a terminal refusal.
    fn call_held_reporting<T>(
        &self,
        permit: &GatePermit,
        function: GroupFunction,
        callback: impl FnOnce(&mut dyn TrustedSessionTransport) -> PluginResult<T>,
    ) -> PluginResult<T> {
        self.call_held_answering(permit, function, true, callback)
    }

    fn call_held_answering<T>(
        &self,
        permit: &GatePermit,
        function: GroupFunction,
        report_after_fence: bool,
        callback: impl FnOnce(&mut dyn TrustedSessionTransport) -> PluginResult<T>,
    ) -> PluginResult<T> {
        if self.terminal.get() {
            return Err(self.terminal_refusal());
        }
        if !permit.claim(self) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        crate::hot_gap::begins(function);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.adapter
                .try_borrow_mut()
                .map_err(|_| PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::BUSY,
                })
                .map(|mut adapter| {
                    let result = callback(adapter.as_mut());
                    let terminal = adapter.terminally_fenced();
                    (result, terminal)
                })
        }));
        let answered = matches!(&outcome, Ok(Ok((Ok(_), _))));
        crate::hot_gap::ended(function, answered);
        match outcome {
            Ok(Ok((result, lower_terminal))) => {
                if lower_terminal || result.as_ref().is_err_and(is_uncertain) {
                    self.fence_by(function, result.as_ref().err());
                }
                if lower_terminal && result.is_ok() && !report_after_fence {
                    Err(self.terminal_refusal())
                } else {
                    result
                }
            }
            Ok(Err(error)) => Err(error),
            Err(payload) => {
                let mut retained = self.callback_panic.borrow_mut();
                if retained.is_none() {
                    *retained = Some(crate::plugin::RetainedPanic::new(payload));
                }
                drop(retained);
                let panicked = PluginRefusal::PluginPanicked { function };
                self.fence_by(function, Some(&panicked));
                Err(panicked)
            }
        }
    }

    fn call_validate<T, U>(
        self: &Rc<Self>,
        function: GroupFunction,
        callback: impl FnOnce(&mut dyn TrustedSessionTransport) -> PluginResult<T>,
        validate: impl FnOnce(T) -> PluginResult<U>,
    ) -> PluginResult<U> {
        let permit = self.enter(function)?;
        let result = self.call_held(&permit, function, callback);
        let (outcome, validation_failed) = match result {
            Err(error) => (Err(error), false),
            Ok(value) => match catch_unwind(AssertUnwindSafe(|| validate(value))) {
                Ok(result) => (result, true),
                Err(_) => (Err(PluginRefusal::PluginPanicked { function }), true),
            },
        };
        if validation_failed && let Err(refusal) = &outcome {
            self.fence_by(function, Some(refusal));
        }
        outcome
    }
}

/// **Whether a refusal leaves the session's outcome uncertain, which fences the whole session.**
///
/// [`PluginRefusal::DeviceFenced`] is deliberately not one (TF-P02-121): the in-process adapter
/// answers it only after proving, from its own records, that a step word's `DEVICE_LOST` came from
/// a model that runs whole on one device while another device still serves, and from then on it
/// answers it for every word naming that device before the backend is reached. The uncertain state
/// is that device's alone and nothing reaches it again, so the session — its gate, its other
/// devices' children and their words — goes on. Every refusal below still fences everything: a
/// plain `DEVICE_LOST` (no proven device, a spanned or grouped model, the last device), a lost
/// worker, a corrupt bridge, a panic, an unknown status, a missing output.
fn is_uncertain(error: &PluginRefusal) -> bool {
    matches!(
        error,
        PluginRefusal::PluginPanicked { .. }
            | PluginRefusal::MissingOutput { .. }
            | PluginRefusal::UnknownStatus { .. }
            | PluginRefusal::BridgeProtocol { .. }
            | PluginRefusal::WorkerLost { .. }
            | PluginRefusal::StatePoisoned
            | PluginRefusal::PluginRefused {
                status: crate::plugin::status::Status::PANIC
                    | crate::plugin::status::Status::DEVICE_LOST,
                ..
            }
    )
}

fn malformed(function: GroupFunction) -> PluginRefusal {
    PluginRefusal::MalformedBuffer { function }
}

fn busy(function: GroupFunction) -> PluginRefusal {
    PluginRefusal::PluginRefused {
        function,
        status: crate::plugin::status::Status::BUSY,
    }
}

fn valid_handle<T>(
    handle: T,
    is_null: bool,
    generation: u64,
    handle_generation: u64,
    function: GroupFunction,
) -> PluginResult<T> {
    if is_null || handle_generation != generation {
        return Err(malformed(function));
    }
    Ok(handle)
}

fn same_session(
    left: &Rc<SessionInner>,
    right: &Rc<SessionInner>,
    function: GroupFunction,
) -> PluginResult<()> {
    if Rc::ptr_eq(left, right) {
        Ok(())
    } else {
        Err(malformed(function))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChildState {
    Live,
    LiveWithSourceRows(usize),
    CleanupPending,
    Retired,
}

fn check_child(
    session: &SessionInner,
    state: &Cell<ChildState>,
    function: GroupFunction,
) -> PluginResult<()> {
    if session.terminal.get() {
        return Err(session.terminal_refusal());
    }
    match state.get() {
        ChildState::Live => Ok(()),
        ChildState::LiveWithSourceRows(_) => {
            if function == GroupFunction::CloseDevice {
                Err(busy(function))
            } else {
                Ok(())
            }
        }
        ChildState::CleanupPending => Err(PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::BUSY,
        }),
        ChildState::Retired => Err(PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::ALREADY_RELEASED,
        }),
    }
}

fn finish_child(session: &SessionInner, state: &Cell<ChildState>, result: &PluginResult<()>) {
    match result {
        Ok(()) => session.retire_child(state),
        Err(error) if session.terminal.get() || is_uncertain(error) => {
            if !matches!(state.get(), ChildState::LiveWithSourceRows(_)) {
                state.set(ChildState::CleanupPending);
            }
            session.fence();
        }
        Err(_) => {}
    }
}

macro_rules! child_front {
    ($name:ident, $handle:ty) => {
        pub struct $name {
            session: Rc<SessionInner>,
            handle: $handle,
            state: Rc<Cell<ChildState>>,
            parent_device: Option<DeviceHandle>,
            security: Option<crate::plugin::repr::SecurityEnvelope>,
        }

        impl $name {
            pub(crate) fn new_with_parent(
                session: Rc<SessionInner>,
                handle: $handle,
                parent_device: Option<DeviceHandle>,
                security: Option<crate::plugin::repr::SecurityEnvelope>,
            ) -> Self {
                let state = session.child_state();
                Self {
                    session,
                    handle,
                    state,
                    parent_device,
                    security,
                }
            }

            pub(crate) fn check(&self, function: GroupFunction) -> PluginResult<()> {
                check_child(&self.session, &self.state, function)
            }

            pub(crate) fn finish(&self, result: &PluginResult<()>) {
                finish_child(&self.session, &self.state, result);
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .debug_struct(stringify!($name))
                    .field("handle", &self.handle)
                    .field("generation", &self.session.generation)
                    .field("state", &self.state.get())
                    .field("parent_device", &self.parent_device)
                    .field("security", &self.security)
                    .finish()
            }
        }
    };
}

child_front!(BackendFront, BackendHandle);
child_front!(QueueFront, QueueHandle);
child_front!(StateFront, StateHandle);
child_front!(StoreFront, StoreHandle);

pub struct EventFront {
    session: Rc<SessionInner>,
    handle: EventHandle,
    state: Rc<Cell<ChildState>>,
    associated: bool,
}

impl EventFront {
    fn new(
        session: Rc<SessionInner>,
        handle: EventHandle,
        metadata: EventMetadata,
        function: GroupFunction,
    ) -> PluginResult<Self> {
        let (state, associated) = session.event_state(handle, metadata);
        if !associated {
            return Err(malformed(function));
        }
        Ok(Self {
            session,
            handle,
            state,
            associated,
        })
    }

    pub(crate) fn check(&self, function: GroupFunction) -> PluginResult<()> {
        if !self.associated {
            return Err(malformed(function));
        }
        check_child(&self.session, &self.state, function)
    }

    pub(crate) fn finish(&self, result: &PluginResult<()>) {
        finish_child(&self.session, &self.state, result);
    }
}

impl fmt::Debug for EventFront {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EventFront")
            .field("handle", &self.handle)
            .field("generation", &self.session.generation)
            .field("state", &self.state.get())
            .finish()
    }
}

#[path = "session_model.rs"]
mod model;
pub use model::{
    AbortModelLoadCall, AttachWorkspaceCall, BeginGraphLoadCall, BeginModelLoadCall,
    EncodeReferenceCall, GetModelLoadCapabilityCall, GetSpeechPatchesCall, GetVoiceCall,
    GetWorkspaceCapacityCall, GraphLoadFront, ModelCall, ModelFront, ModelLoadFront,
    ModelLoadWorkspacePairFront, ModelOperation, ModelPort, PendingModelResult,
    PrecisionPlanAnswer, PreparedAbortModelLoad, PreparedAttachWorkspace, PreparedBeginGraphLoad,
    PreparedBeginModelLoad, PreparedGetModelLoadCapability, PreparedGetWorkspaceCapacity,
    PreparedReleaseModel, PreparedReleaseWorkspace, PreparedRunGraph, PreparedSealModel,
    PreparedVoiceWord, PreparedWriteModelChunk, ReleaseModelCall, ReleaseWorkspaceCall,
    RetainedOwnerView, RunGraphCall, SealModelCall, SynthesizeCall, WorkspaceFront,
    WriteModelChunkCall,
};

pub struct DeviceFront {
    session: Rc<SessionInner>,
    handle: DeviceHandle,
    backend: BackendHandle,
    physical_device: u64,
    security: crate::plugin::repr::SecurityEnvelope,
    state: Rc<Cell<ChildState>>,
}

impl DeviceFront {
    fn new(
        session: Rc<SessionInner>,
        handle: DeviceHandle,
        backend: BackendHandle,
        physical_device: u64,
        security: crate::plugin::repr::SecurityEnvelope,
    ) -> Self {
        let state = session.child_state();
        Self {
            session,
            handle,
            backend,
            physical_device,
            security,
            state,
        }
    }

    /// **The card this device was opened on**, as the host named it to [`ExecutionFront::open_device`]. The host's own record:
    /// the plugin is not asked.
    #[must_use]
    pub const fn physical_device(&self) -> u64 {
        self.physical_device
    }

    fn check(&self, function: GroupFunction) -> PluginResult<()> {
        check_child(&self.session, &self.state, function)
    }

    fn finish(&self, result: &PluginResult<()>) {
        finish_child(&self.session, &self.state, result);
    }

    /// The raw device handle, for tests that look the device up in the fixture's records.
    #[cfg(test)]
    pub(crate) fn handle_for_test(&self) -> DeviceHandle {
        self.handle
    }

    /// **Why the host itself would refuse this device's close, without calling the plugin** ([`check_child`], the
    /// same cells it reads): a fenced session, source rows live on the device (ADR-0035: `rows=<n>`), a cleanup
    /// pending, or a device already retired; `None` where the close reaches the plugin. Descriptive, read before the
    /// close: a caller that prints why a close was refused tells the host's own refusal from the plugin's by it.
    #[must_use]
    pub fn host_refuses_close(&self) -> Option<String> {
        if self.session.terminal.get() {
            return Some("session=fenced".to_owned());
        }
        match self.state.get() {
            ChildState::Live => None,
            ChildState::LiveWithSourceRows(rows) => Some(format!("rows={rows}")),
            ChildState::CleanupPending => Some("state=cleanup-pending".to_owned()),
            ChildState::Retired => Some("state=retired".to_owned()),
        }
    }

    pub fn security(&self) -> crate::plugin::repr::SecurityEnvelope {
        self.security
    }
}

impl fmt::Debug for DeviceFront {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeviceFront")
            .field("handle", &self.handle)
            .finish()
    }
}

pub struct ExecutableFront {
    session: Rc<SessionInner>,
    handle: ExecutableHandle,
    device: DeviceHandle,
    security: crate::plugin::repr::SecurityEnvelope,
    dependencies: RefCell<Option<ExecutableDependencies>>,
    owner_claim: RefCell<Option<ExecutableOwnerClaim>>,
    state: Rc<Cell<ChildState>>,
    /// The last submission intent handed out for this executable (ADR-0036 rule 1).
    ///
    /// It lives here, with the executable, and not with whoever submits: an event registry keeps
    /// one execute watermark per executable and attempt domain, so an executor rebuilt over the
    /// same front must continue above what its predecessor used. A counter per executor restarted
    /// at zero and every later step was a terminal duplicate.
    submission_intent: Cell<u64>,
}

#[derive(Clone)]
struct ExecutableAllocationDependency {
    key: EventAllocationKey,
    state: Rc<Cell<ChildState>>,
    repr: ExecutionBufferRepr,
}

struct ExecutableDependencies {
    security: crate::plugin::repr::SecurityEnvelope,
    allocations: Vec<ExecutableAllocationDependency>,
}

#[derive(Clone)]
struct ExecutableOwnerClaim {
    allocations: Vec<ExecutableAllocationDependency>,
}

fn binding_allows(
    bound: &ExecutableAllocationDependency,
    device: DeviceHandle,
    requested: ExecutionBufferRepr,
) -> bool {
    bound.key
        == (EventAllocationKey {
            device,
            allocation: requested.allocation,
        })
        && requested.slot == bound.repr.slot
        && requested.offset >= bound.repr.offset
        && requested
            .end()
            .is_ok_and(|end| bound.repr.end().is_ok_and(|bound_end| end <= bound_end))
        && (!requested.is_readable() || bound.repr.is_readable())
        && (!requested.is_writable() || bound.repr.is_writable())
}

impl ExecutableFront {
    fn new(
        session: Rc<SessionInner>,
        handle: ExecutableHandle,
        device: DeviceHandle,
        security: crate::plugin::repr::SecurityEnvelope,
    ) -> Self {
        let state = session.child_state();
        Self {
            session,
            handle,
            device,
            security,
            dependencies: RefCell::new(None),
            owner_claim: RefCell::new(None),
            state,
            submission_intent: Cell::new(0),
        }
    }

    /// Hands out the next submission intent for an execute of this executable.
    ///
    /// Monotonic for the executable's whole lifetime, across every executor built over it, which is
    /// what the execute watermark of ADR-0036 rule 1 requires of one attempt domain.
    pub fn next_submission_intent(&self) -> u64 {
        let next = self.submission_intent.get().wrapping_add(1);
        self.submission_intent.set(next);
        next
    }

    fn check(&self, function: GroupFunction) -> PluginResult<()> {
        check_child(&self.session, &self.state, function)
    }

    fn finish(&self, result: &PluginResult<()>) {
        finish_child(&self.session, &self.state, result);
        if result.is_ok() {
            self.session.prune_retired_events(&self.state);
        }
    }

    fn binding_matches_claim(&self, dependencies: &[ExecutableAllocationDependency]) -> bool {
        self.owner_claim.borrow().as_ref().is_none_or(|claim| {
            claim.allocations.len() == dependencies.len()
                && claim
                    .allocations
                    .iter()
                    .zip(dependencies)
                    .all(|(claim, current)| {
                        claim.key == current.key && Rc::ptr_eq(&claim.state, &current.state)
                    })
        })
    }

    fn dependency_is_claimed(&self, dependency: &ExecutableAllocationDependency) -> bool {
        self.owner_claim.borrow().as_ref().is_none_or(|claim| {
            claim.allocations.iter().any(|claimed| {
                claimed.key == dependency.key && Rc::ptr_eq(&claimed.state, &dependency.state)
            })
        })
    }
}

impl fmt::Debug for ExecutableFront {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExecutableFront")
            .field("handle", &self.handle)
            .finish()
    }
}

pub struct AllocationFront {
    session: Rc<SessionInner>,
    device: DeviceHandle,
    allocation: u64,
    bytes: u64,
    state: Rc<Cell<ChildState>>,
}

impl AllocationFront {
    fn new(session: Rc<SessionInner>, device: DeviceHandle, allocation: u64, bytes: u64) -> Self {
        let state = session.child_state();
        Self {
            session,
            device,
            allocation,
            bytes,
            state,
        }
    }

    fn check(&self, function: GroupFunction) -> PluginResult<()> {
        check_child(&self.session, &self.state, function)
    }

    fn finish(&self, result: &PluginResult<()>) {
        finish_child(&self.session, &self.state, result);
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl fmt::Debug for AllocationFront {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AllocationFront")
            .field("device", &self.device)
            .field("bytes", &self.bytes)
            .finish()
    }
}

pub struct ExecutionBufferBinding<'a> {
    allocation: &'a AllocationFront,
    repr: ExecutionBufferRepr,
}

impl<'a> ExecutionBufferBinding<'a> {
    pub fn new(
        allocation: &'a AllocationFront,
        offset: u64,
        length: u64,
        slot: u32,
        access: u32,
    ) -> PluginResult<Self> {
        let end = offset
            .checked_add(length)
            .ok_or_else(|| malformed(GroupFunction::Execute))?;
        if end > allocation.bytes || allocation.allocation == 0 {
            return Err(malformed(GroupFunction::Execute));
        }
        if !matches!(
            access,
            ExecutionBufferRepr::ACCESS_READ
                | ExecutionBufferRepr::ACCESS_WRITE
                | ExecutionBufferRepr::ACCESS_READ_WRITE
        ) {
            return Err(malformed(GroupFunction::Execute));
        }
        Ok(Self {
            allocation,
            repr: ExecutionBufferRepr::new(allocation.allocation, offset, length, slot, access),
        })
    }
}

pub struct ExecutionBuffersFront<'a> {
    inputs: &'a [ExecutionBufferBinding<'a>],
    outputs: &'a [ExecutionBufferBinding<'a>],
}

pub struct AsyncStateOutcomeFront {
    event: EventFront,
    block_replica_leases: Vec<u64>,
    representation_generation_lease: u64,
}

impl AsyncStateOutcomeFront {
    pub fn event(&self) -> &EventFront {
        &self.event
    }

    pub fn block_replica_leases(&self) -> &[u64] {
        &self.block_replica_leases
    }

    pub fn representation_generation_lease(&self) -> u64 {
        self.representation_generation_lease
    }
}

impl<'a> ExecutionBuffersFront<'a> {
    pub fn new(
        inputs: &'a [ExecutionBufferBinding<'a>],
        outputs: &'a [ExecutionBufferBinding<'a>],
    ) -> PluginResult<Self> {
        Ok(Self { inputs, outputs })
    }
}

pub struct ExecuteResultFront {
    event: EventFront,
    observed_submission_intent: u64,
    observed_precondition_digest: ContentHashRepr,
    observed_security: crate::plugin::repr::SecurityEnvelope,
    output_bytes_written: u64,
}

impl ExecuteResultFront {
    pub fn event(&self) -> &EventFront {
        &self.event
    }

    pub fn observed_submission_intent(&self) -> u64 {
        self.observed_submission_intent
    }

    pub fn observed_precondition_digest(&self) -> ContentHashRepr {
        self.observed_precondition_digest
    }

    pub fn observed_security(&self) -> crate::plugin::repr::SecurityEnvelope {
        self.observed_security
    }

    pub fn output_bytes_written(&self) -> u64 {
        self.output_bytes_written
    }
}

pub struct ExecutionFront {
    session: Rc<SessionInner>,
}

impl Clone for ExecutionFront {
    fn clone(&self) -> Self {
        Self {
            session: Rc::clone(&self.session),
        }
    }
}

impl ExecutionFront {
    pub fn hosting(&self) -> HostingMode {
        self.session.hosting
    }

    pub fn generation(&self) -> u64 {
        self.session.generation
    }

    /// Every per-event record this session and its transport retain (ADR-0036 witnesses).
    ///
    /// # Panics
    ///
    /// When called from inside a transport callback, which holds the adapter.
    #[cfg(any(test, feature = "fixture"))]
    #[must_use]
    pub fn retained_record_counts(&self) -> SessionRecordCounts {
        SessionRecordCounts {
            session_events: self.session.events.borrow().len(),
            transport: self.session.adapter.borrow().event_record_counts(),
        }
    }

    pub fn terminally_fenced(&self) -> bool {
        self.session.terminal.get()
    }

    /// **Installs who is told the call that fences this session**: called once, at the first
    /// fence a call's outcome causes, with the word and its refusal, before that call answers.
    /// A host prints it; without it a fenced session only ever answers the terminal refusal,
    /// which names no cause. A later install replaces the earlier one.
    pub fn on_first_fence(&self, observer: FenceObserver) {
        if let Ok(mut installed) = self.session.fence_observer.try_borrow_mut() {
            *installed = Some(observer);
        }
    }

    pub fn set_lifecycle_phase(
        &self,
        backend: &BackendFront,
        phase: LifecyclePhase,
    ) -> PluginResult<()> {
        same_session(
            &self.session,
            &backend.session,
            GroupFunction::SetLifecyclePhase,
        )?;
        backend.check(GroupFunction::SetLifecyclePhase)?;
        self.session
            .call(GroupFunction::SetLifecyclePhase, |adapter| {
                adapter.set_lifecycle_phase(backend.handle, phase)
            })
    }

    pub fn create(&self, info: BackendCreateInfo) -> PluginResult<BackendFront> {
        let session = Rc::clone(&self.session);
        let handle = self.session.call_validate(
            GroupFunction::Create,
            |adapter| adapter.create(info),
            |handle| {
                valid_handle(
                    handle,
                    handle.is_null(),
                    session.generation,
                    handle.generation(),
                    GroupFunction::Create,
                )
            },
        )?;
        Ok(BackendFront::new_with_parent(
            Rc::clone(&self.session),
            handle,
            None,
            Some(info.security),
        ))
    }

    pub fn destroy(&self, backend: &BackendFront) -> PluginResult<()> {
        same_session(&self.session, &backend.session, GroupFunction::Destroy)?;
        backend.check(GroupFunction::Destroy)?;
        let result = self.session.call(GroupFunction::Destroy, |adapter| {
            adapter.destroy(backend.handle)
        });
        backend.finish(&result);
        result
    }

    pub fn open_device(
        &self,
        backend: &BackendFront,
        physical_device: u64,
        security: crate::plugin::repr::SecurityEnvelope,
    ) -> PluginResult<DeviceFront> {
        same_session(&self.session, &backend.session, GroupFunction::OpenDevice)?;
        backend.check(GroupFunction::OpenDevice)?;
        let session = Rc::clone(&self.session);
        let handle = self.session.call_validate(
            GroupFunction::OpenDevice,
            |adapter| adapter.open_device(backend.handle, physical_device, security),
            |handle| {
                valid_handle(
                    handle,
                    handle.is_null(),
                    session.generation,
                    handle.generation(),
                    GroupFunction::OpenDevice,
                )
            },
        )?;
        Ok(DeviceFront::new(
            Rc::clone(&self.session),
            handle,
            backend.handle,
            physical_device,
            security,
        ))
    }

    pub fn close_device(&self, device: &DeviceFront) -> PluginResult<()> {
        same_session(&self.session, &device.session, GroupFunction::CloseDevice)?;
        device.check(GroupFunction::CloseDevice)?;
        let result = self.session.call(GroupFunction::CloseDevice, |adapter| {
            adapter.close_device(device.handle)
        });
        device.finish(&result);
        result
    }

    pub fn capabilities(&self, device: &DeviceFront) -> PluginResult<CapabilityBlobRepr> {
        same_session(
            &self.session,
            &device.session,
            GroupFunction::GetCapabilities,
        )?;
        device.check(GroupFunction::GetCapabilities)?;
        self.session
            .call(GroupFunction::GetCapabilities, |adapter| {
                adapter.capabilities(device.handle)
            })
    }

    pub fn health(&self, device: &DeviceFront) -> PluginResult<HealthRepr> {
        same_session(&self.session, &device.session, GroupFunction::Health)?;
        device.check(GroupFunction::Health)?;
        self.session.call(GroupFunction::Health, |adapter| {
            adapter.health(device.handle)
        })
    }

    // ---- placement capabilities (ADR-0039, group 18) ---------------------------------------------
    //
    // Three descriptive reads of a device this session opened, answerable before anything is loaded
    // on it. The session gate, the device front's own check, and the adapter's admission of the
    // report; nothing here is minted, reserved or authorized.

    /// **What the device was told to do to its own answers** — the declaration and the probes it
    /// admitted, read through the backend that serves it (ADR-0039 amendment of 2026-10-06), so a
    /// host prints the declaration of the backend it runs on rather than one backend's constant.
    pub fn wrong_answer_declaration(
        &self,
        device: &DeviceFront,
    ) -> PluginResult<crate::plugin::hosting::WrongAnswerDeclaration> {
        let function = GroupFunction::WrongAnswerProbes;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.wrong_answer_declaration(device.handle)
        })
    }

    /// **What the device is, for placement**: its tiers, its allocation granule, its alignment, its
    /// driver headroom and a pool block's positions — an admitted report, or the refusal.
    pub fn placement_capabilities(
        &self,
        device: &DeviceFront,
    ) -> PluginResult<crate::plugin::repr::PlacementCapabilitiesRepr> {
        let function = GroupFunction::GetPlacementCapabilities;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.placement_capabilities(device.handle)
        })
    }

    /// **Why the last load, open or execution on the device was refused** (ABI 42 group 39): the
    /// closed code and the detail text, an admitted record, or the host's refusal when the plugin
    /// does not declare `refusal-reason`. Advisory: the refused word's status stays authoritative.
    pub fn refusal_reason(
        &self,
        device: &DeviceFront,
    ) -> PluginResult<crate::plugin::repr::RefusalReasonRepr> {
        let function = GroupFunction::GetRefusalReason;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session
            .call(function, |adapter| adapter.refusal_reason(device.handle))
    }

    /// **Which key and value cache pairs the device computes** (ABI 19): an admitted row, or the
    /// refusal.
    pub fn cache_encodings(
        &self,
        device: &DeviceFront,
    ) -> PluginResult<crate::plugin::repr::CacheEncodingRowRepr> {
        let function = GroupFunction::GetCacheEncodings;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session
            .call(function, |adapter| adapter.cache_encodings(device.handle))
    }

    /// **What one block of a key and value pool costs on the device** in the encoding pair the two
    /// tags name, for `shape`.
    pub fn kv_block_bytes(
        &self,
        device: &DeviceFront,
        shape: &crate::plugin::repr::ModelShapeRepr,
        key_encoding: u32,
        value_encoding: u32,
    ) -> PluginResult<crate::plugin::repr::KvBlockBytesRepr> {
        let function = GroupFunction::GetKvBlockBytes;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.kv_block_bytes(device.handle, shape, key_encoding, value_encoding)
        })
    }

    /// **The working set the engine that runs `shape` opens on the device** for `seats` seats over
    /// `positions` positions, in prefill chunks of `chunk_tokens` — before anything is loaded.
    pub fn working_set(
        &self,
        device: &DeviceFront,
        shape: &crate::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> PluginResult<crate::plugin::repr::WorkingSetRepr> {
        let function = GroupFunction::WorkingSetBytes;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.working_set(device.handle, shape, seats, positions, chunk_tokens)
        })
    }

    // ---- the compute-precision plan (ABI 22, group 24) -------------------------------------------

    /// **Which numeric format the device computes per compute-precision role** (ADR-0050): the
    /// admitted capability rows, or the refusal.
    pub fn precision_capabilities(
        &self,
        device: &DeviceFront,
    ) -> PluginResult<Vec<crate::plugin::repr::PrecisionCapabilityRepr>> {
        let function = GroupFunction::GetPrecisionCapabilities;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.precision_capabilities(device.handle)
        })
    }

    /// **The working set the engine that runs `shape` opens on the device under `plan`**, for
    /// `seats` seats over `positions` positions — before anything is loaded (ADR-0050). `manifest` is the model's
    /// encoded manifest and its content address (ABI 57), or `None` to price from the shape alone; `metadata` is the
    /// model's encoded resident metadata under the address the manifest's resident-metadata section names (ABI 58), or
    /// `None`, and only beside a manifest.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_working_set(
        &self,
        device: &DeviceFront,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: Option<(&[u8], crate::plugin::repr::ContentHashRepr)>,
        metadata: Option<(&[u8], crate::plugin::repr::ContentHashRepr)>,
        seats: u64,
        positions: u64,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<crate::plugin::repr::WorkingSetRepr> {
        let function = GroupFunction::PlanWorkingSetBytes;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.plan_working_set(
                device.handle,
                shape,
                manifest,
                metadata,
                seats,
                positions,
                plan,
            )
        })
    }

    /// **Each stage's working set of a span by layers** (ABI 56, `stage-working-set`), before anything is loaded: one
    /// a stage of `stages` (each stage's device and its layer end, stage zero `device`), in stage order, under `plan`;
    /// `manifest` and `metadata` as [`Self::plan_working_set`]'s (ABI 57 and 58).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_stage_working_set(
        &self,
        device: &DeviceFront,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: Option<(&[u8], crate::plugin::repr::ContentHashRepr)>,
        metadata: Option<(&[u8], crate::plugin::repr::ContentHashRepr)>,
        (seats, positions): (u64, u64),
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
        stages: &[(&DeviceFront, u32)],
    ) -> PluginResult<Vec<crate::plugin::repr::WorkingSetRepr>> {
        let function = GroupFunction::PlanStageWorkingSet;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        let mut span = Vec::with_capacity(stages.len());
        for (stage, layer_end) in stages {
            same_session(&self.session, &stage.session, function)?;
            stage.check(function)?;
            span.push(crate::plugin::repr::DeviceStageRepr::new(
                stage.handle,
                *layer_end,
            ));
        }
        self.session.call(function, |adapter| {
            adapter.plan_stage_working_set(
                device.handle,
                shape,
                manifest,
                metadata,
                seats,
                positions,
                plan,
                &span,
            )
        })
    }

    // ---- the tensor-parallel span (ABI 23, group 25) ---------------------------------------------

    /// **What every rank of a tensor group of `query.ranks` devices holds of a model of `shape`**
    /// whose manifest `manifest` names, before anything is loaded: the admitted rank answers, in
    /// rank order, or the refusal, beside the resident metadata the manifest's section names (ABI 83,
    /// `None` for none). The working set is ABI 14's at the query's pass beside an empty
    /// `plan`, ABI 22's under a nonempty one.
    #[allow(clippy::too_many_arguments)]
    pub fn tensor_placement(
        &self,
        device: &DeviceFront,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: crate::plugin::repr::ContentHashRepr,
        metadata: Option<(&[u8], crate::plugin::repr::ContentHashRepr)>,
        query: &crate::plugin::repr::TensorPlacementQueryRepr,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<Vec<crate::plugin::repr::TensorPlacementRepr>> {
        let function = GroupFunction::GetTensorPlacement;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.tensor_placement(
                device.handle,
                shape,
                manifest,
                manifest_hash,
                metadata,
                query,
                plan,
            )
        })
    }

    // ---- weight streaming (ADR-0040, group 19) ---------------------------------------------------

    /// **What a window of `slots` staging slots costs on the device** for a model of `shape`, how
    /// many of its layers can stream, and how many bytes of the arena `manifest` describes never
    /// stream — an admitted report, or the refusal. `manifest` is the encoded manifest the load
    /// will begin with, and `manifest_hash` its content address.
    pub fn streaming_window(
        &self,
        device: &DeviceFront,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: crate::plugin::repr::ContentHashRepr,
        slots: u64,
    ) -> PluginResult<crate::plugin::repr::StreamingWindowRepr> {
        let function = GroupFunction::StreamingWindowBytes;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.streaming_window(device.handle, shape, manifest, manifest_hash, slots)
        })
    }

    /// **What a model of `shape` places by unit on `device`** (ABI 47, group 19, ADR-0068), before
    /// any load, under the routing `profile` (one count an expert unit, empty for none).
    pub fn plan_unit_tiers(
        &self,
        device: &DeviceFront,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: crate::plugin::repr::ContentHashRepr,
        profile: &[u32],
    ) -> PluginResult<crate::plugin::repr::UnitTierPlanRepr> {
        let function = GroupFunction::PlanUnitTiers;
        same_session(&self.session, &device.session, function)?;
        device.check(function)?;
        self.session.call(function, |adapter| {
            adapter.plan_unit_tiers(device.handle, shape, manifest, manifest_hash, profile)
        })
    }

    pub fn alloc(&self, device: &DeviceFront, bytes: u64) -> PluginResult<AllocationFront> {
        same_session(&self.session, &device.session, GroupFunction::Alloc)?;
        device.check(GroupFunction::Alloc)?;
        self.session.reserve_allocation(GroupFunction::Alloc)?;
        let session = Rc::clone(&self.session);
        let allocation = self.session.call_validate(
            GroupFunction::Alloc,
            |adapter| adapter.alloc(device.handle, bytes),
            |allocation| session.materialize_allocation_front(device.handle, allocation, bytes),
        )?;
        Ok(allocation)
    }

    pub fn free(&self, allocation: &AllocationFront) -> PluginResult<()> {
        same_session(&self.session, &allocation.session, GroupFunction::Free)?;
        allocation.check(GroupFunction::Free)?;
        if self
            .session
            .bound_allocations
            .borrow()
            .contains_key(&EventAllocationKey {
                device: allocation.device,
                allocation: allocation.allocation,
            })
        {
            return Err(busy(GroupFunction::Free));
        }
        if self.session.allocation_has_pending_event(
            EventAllocationKey {
                device: allocation.device,
                allocation: allocation.allocation,
            },
            &allocation.state,
        ) {
            return Err(busy(GroupFunction::Free));
        }
        let result = self.session.call(GroupFunction::Free, |adapter| {
            adapter.free(allocation.device, allocation.allocation)
        });
        allocation.finish(&result);
        if result.is_ok() {
            self.session.retire_allocation(
                EventAllocationKey {
                    device: allocation.device,
                    allocation: allocation.allocation,
                },
                &allocation.state,
            );
            self.session.prune_retired_events(&allocation.state);
        }
        result
    }

    pub fn create_queue(&self, device: &DeviceFront, kind: u32) -> PluginResult<QueueFront> {
        same_session(&self.session, &device.session, GroupFunction::CreateQueue)?;
        device.check(GroupFunction::CreateQueue)?;
        let session = Rc::clone(&self.session);
        let handle = self.session.call_validate(
            GroupFunction::CreateQueue,
            |adapter| adapter.create_queue(device.handle, kind),
            |handle| {
                valid_handle(
                    handle,
                    handle.is_null(),
                    session.generation,
                    handle.generation(),
                    GroupFunction::CreateQueue,
                )
            },
        )?;
        Ok(QueueFront::new_with_parent(
            Rc::clone(&self.session),
            handle,
            Some(device.handle),
            Some(device.security),
        ))
    }

    pub fn destroy_queue(&self, queue: &QueueFront) -> PluginResult<()> {
        same_session(&self.session, &queue.session, GroupFunction::DestroyQueue)?;
        queue.check(GroupFunction::DestroyQueue)?;
        if self
            .session
            .parent_has_pending_event(EventParent::Queue(queue.handle), &queue.state)
        {
            return Err(busy(GroupFunction::DestroyQueue));
        }
        let result = self.session.call(GroupFunction::DestroyQueue, |adapter| {
            adapter.destroy_queue(queue.handle)
        });
        queue.finish(&result);
        if result.is_ok() {
            self.session.prune_retired_events(&queue.state);
        }
        result
    }

    pub fn submit(
        &self,
        queue: &QueueFront,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> PluginResult<EventFront> {
        same_session(&self.session, &queue.session, GroupFunction::Submit)?;
        queue.check(GroupFunction::Submit)?;
        if queue.parent_device.is_none() || queue.security != Some(identity.security) {
            return Err(malformed(GroupFunction::Submit));
        }
        let dedupe = DedupeIdentity::Submit(IdentitySnapshot::new(
            identity,
            state_read_leases,
            GroupFunction::Submit,
        )?);
        let session = Rc::clone(&self.session);
        self.session.call_validate(
            GroupFunction::Submit,
            |adapter| {
                session.reserve_event(GroupFunction::Submit)?;
                adapter.submit(queue.handle, identity, state_read_leases)
            },
            |event| {
                let event = valid_handle(
                    event,
                    event.is_null(),
                    session.generation,
                    event.generation(),
                    GroupFunction::Submit,
                )?;
                EventFront::new(
                    Rc::clone(&session),
                    event,
                    EventMetadata {
                        parent: EventParent::Queue(queue.handle),
                        parent_token: Rc::clone(&queue.state),
                        allocations: Vec::new(),
                        allocation_tokens: Vec::new(),
                        dedupe: Some(dedupe),
                    },
                    GroupFunction::Submit,
                )
            },
        )
    }

    pub fn compile_region(
        &self,
        device: &DeviceFront,
        artifact: &ArtifactRepr,
    ) -> PluginResult<ExecutableFront> {
        same_session(&self.session, &device.session, GroupFunction::CompileRegion)?;
        device.check(GroupFunction::CompileRegion)?;
        let session = Rc::clone(&self.session);
        let handle = self.session.call_validate(
            GroupFunction::CompileRegion,
            |adapter| adapter.compile_region(device.handle, artifact),
            |handle| {
                valid_handle(
                    handle,
                    handle.is_null(),
                    session.generation,
                    handle.generation(),
                    GroupFunction::CompileRegion,
                )
            },
        )?;
        Ok(ExecutableFront::new(
            Rc::clone(&self.session),
            handle,
            device.handle,
            device.security,
        ))
    }

    pub fn bind(
        &self,
        executable: &ExecutableFront,
        info: &BindInfoRepr,
        allocations: &[ExecutionBufferBinding<'_>],
    ) -> PluginResult<()> {
        same_session(&self.session, &executable.session, GroupFunction::Bind)?;
        executable.check(GroupFunction::Bind)?;
        executable.security.unchanged(info.security)?;
        let mut reprs = Vec::with_capacity(allocations.len());
        let mut dependencies = Vec::with_capacity(allocations.len());
        for binding in allocations {
            same_session(
                &self.session,
                &binding.allocation.session,
                GroupFunction::Bind,
            )?;
            binding.allocation.check(GroupFunction::Bind)?;
            if binding.allocation.device != executable.device {
                return Err(malformed(GroupFunction::Bind));
            }
            reprs.push(binding.repr);
            dependencies.push(ExecutableAllocationDependency {
                key: EventAllocationKey {
                    device: binding.allocation.device,
                    allocation: binding.allocation.allocation,
                },
                state: Rc::clone(&binding.allocation.state),
                repr: binding.repr,
            });
        }
        if !executable.binding_matches_claim(&dependencies) {
            return Err(busy(GroupFunction::Bind));
        }
        self.session
            .bound_allocations
            .borrow_mut()
            .try_reserve(dependencies.len())
            .map_err(|_| malformed(GroupFunction::Bind))?;
        let session = Rc::clone(&self.session);
        self.session.call_validate(
            GroupFunction::Bind,
            |adapter| adapter.bind(executable.handle, info, &reprs),
            |_| {
                let previous = executable
                    .dependencies
                    .replace(Some(ExecutableDependencies {
                        security: info.security,
                        allocations: dependencies,
                    }));
                let mut bound = session.bound_allocations.borrow_mut();
                if let Some(previous) = previous {
                    for dependency in previous.allocations {
                        if let Some(count) = bound.get_mut(&dependency.key) {
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                bound.remove(&dependency.key);
                            }
                        }
                    }
                }
                if let Some(current) = executable.dependencies.borrow().as_ref() {
                    for dependency in &current.allocations {
                        *bound.entry(dependency.key).or_insert(0) += 1;
                    }
                }
                Ok(())
            },
        )
    }

    pub fn copy_from_host(
        &self,
        allocation: &AllocationFront,
        offset: u64,
        source: &[u8],
    ) -> PluginResult<EventFront> {
        same_session(
            &self.session,
            &allocation.session,
            GroupFunction::CopyFromHost,
        )?;
        allocation.check(GroupFunction::CopyFromHost)?;
        let end = offset
            .checked_add(source.len() as u64)
            .ok_or_else(|| malformed(GroupFunction::CopyFromHost))?;
        if end > allocation.bytes {
            return Err(malformed(GroupFunction::CopyFromHost));
        }
        let session = Rc::clone(&self.session);
        self.session.call_validate(
            GroupFunction::CopyFromHost,
            |adapter| {
                let span = crate::hot_trace::Span::inner();
                session.reserve_event(GroupFunction::CopyFromHost)?;
                let answer = adapter.copy_from_host(
                    allocation.device,
                    allocation.allocation,
                    offset,
                    source,
                );
                span.stop(crate::hot_trace::Point::AdapterCopyFromHost);
                answer
            },
            |event| {
                let event = valid_handle(
                    event,
                    event.is_null(),
                    session.generation,
                    event.generation(),
                    GroupFunction::CopyFromHost,
                )?;
                EventFront::new(
                    Rc::clone(&session),
                    event,
                    EventMetadata {
                        parent: EventParent::Allocation(EventAllocationKey {
                            device: allocation.device,
                            allocation: allocation.allocation,
                        }),
                        parent_token: Rc::clone(&allocation.state),
                        allocations: vec![EventAllocationKey {
                            device: allocation.device,
                            allocation: allocation.allocation,
                        }],
                        allocation_tokens: vec![Rc::clone(&allocation.state)],
                        dedupe: None,
                    },
                    GroupFunction::CopyFromHost,
                )
            },
        )
    }

    pub fn copy_to_host(
        &self,
        allocation: &AllocationFront,
        offset: u64,
        destination: &mut [u8],
    ) -> PluginResult<EventFront> {
        same_session(
            &self.session,
            &allocation.session,
            GroupFunction::CopyToHost,
        )?;
        allocation.check(GroupFunction::CopyToHost)?;
        let end = offset
            .checked_add(destination.len() as u64)
            .ok_or_else(|| malformed(GroupFunction::CopyToHost))?;
        if end > allocation.bytes {
            return Err(malformed(GroupFunction::CopyToHost));
        }
        let session = Rc::clone(&self.session);
        self.session.call_validate(
            GroupFunction::CopyToHost,
            |adapter| {
                let span = crate::hot_trace::Span::inner();
                session.reserve_event(GroupFunction::CopyToHost)?;
                let answer = adapter.copy_to_host(
                    allocation.device,
                    allocation.allocation,
                    offset,
                    destination,
                );
                span.stop_leg(
                    crate::hot_trace::Point::AdapterCopyToHost,
                    crate::hot_trace::Point::BatchedAdapterCopyToHost,
                );
                answer
            },
            |event| {
                let event = valid_handle(
                    event,
                    event.is_null(),
                    session.generation,
                    event.generation(),
                    GroupFunction::CopyToHost,
                )?;
                EventFront::new(
                    Rc::clone(&session),
                    event,
                    EventMetadata {
                        parent: EventParent::Allocation(EventAllocationKey {
                            device: allocation.device,
                            allocation: allocation.allocation,
                        }),
                        parent_token: Rc::clone(&allocation.state),
                        allocations: vec![EventAllocationKey {
                            device: allocation.device,
                            allocation: allocation.allocation,
                        }],
                        allocation_tokens: vec![Rc::clone(&allocation.state)],
                        dedupe: None,
                    },
                    GroupFunction::CopyToHost,
                )
            },
        )
    }

    /// **[`Self::copy_to_host`] into `f32` words**: the bytes land in `destination`'s own storage,
    /// with no byte buffer between and no conversion pass after.
    ///
    /// The words hold the little-endian bytes the ABI moves, so on a big-endian host a caller
    /// reorders them after the event completes; this host and the ABI are both little-endian. The
    /// range, the event and its ownership are exactly [`Self::copy_to_host`]'s.
    pub fn copy_to_host_f32(
        &self,
        allocation: &AllocationFront,
        offset: u64,
        destination: &mut [f32],
    ) -> PluginResult<EventFront> {
        self.copy_to_host(
            allocation,
            offset,
            crate::plugin::ffi::f32_words_as_bytes_mut(destination),
        )
    }

    // ---- model execution state (ADR-0034 Stage 2, group 15) ------------------------------------
    //
    // A thin typed seam and deliberately not a second `ModelPort`: these thirteen carry no linear
    // admission, mint no handle the session must then retire, and their whole ownership check is
    // the one the transport already makes against its retained workspace record. What this layer
    // adds is the session gate and the same-session comparison, which is what every other front
    // method here adds and nothing more.

    /// Associates an executable with the `(model, workspace)` pair the seat names.
    pub fn bind_model(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<()> {
        same_session(&self.session, &executable.session, GroupFunction::BindModel)?;
        executable.check(GroupFunction::BindModel)?;
        self.session.call(GroupFunction::BindModel, |adapter| {
            adapter.bind_model(executable.handle, seat)
        })
    }

    /// **Promises a seat room for `positions`** (group 15): granted, or the blocks wanted and the room the pool shows,
    /// nothing promised.
    ///
    /// **A short answer may write its own group 39 record**, read by the host only where it differs from the one read
    /// before the word or repeats the one the model's last short reservation kept with the same answer. Exactly these, never a prefix:
    ///
    /// - `MEMORY`: `records-short bytes=<N> need=ring`, `N >= 1`: the rings the prompt streams through are short by
    ///   `N` bytes of the pool's room; the host's room road gives cached prefixes for them (NVIDIA).
    /// - `MEMORY`: `records-short bytes=<N> need=room`, `N >= 1` (ADR-0013 amendment of 2026-12-05): the budget and the
    ///   account's cap hold the promise, and the device's live room does not (`tenta_cache`'s `ShortOf::Room` under
    ///   `RoomRule::BeforeMap`, or a pool limit that room cut): memory held outside this server, by another process
    ///   of a unified device. The host waits for it at the head of the model's queue up to the drain's bound, then
    ///   answers `503`; it never reads it as never fitting. Written by the Apple GPU and the CPU, the backends whose
    ///   ledgers read the live room; AMD and NVIDIA (`RoomRule::Observed`, the driver refuses a map it cannot give)
    ///   write none.
    ///
    /// A short answer with no record, or another one, is a short of the pool's or the budget's own arithmetic.
    pub fn reserve_seat(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        positions: u64,
    ) -> PluginResult<crate::plugin::repr::SeatReservationRepr> {
        self.session.call(GroupFunction::ReserveSeat, |adapter| {
            adapter.reserve_seat(seat, positions)
        })
    }

    pub fn truncate_seat(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        positions: u64,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::TruncateSeat, |adapter| {
            adapter.truncate_seat(seat, positions)
        })
    }

    pub fn get_seat_capacity(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<(
        crate::plugin::repr::SeatCapacityRepr,
        crate::plugin::repr::PlacementReportRepr,
    )> {
        self.session
            .call(GroupFunction::GetSeatCapacity, |adapter| {
                adapter.get_seat_capacity(seat)
            })
    }

    pub fn park_prefix(
        &self,
        prefix: &crate::plugin::repr::PrefixContextRepr,
    ) -> PluginResult<u32> {
        self.session.call(GroupFunction::ParkPrefix, |adapter| {
            adapter.park_prefix(prefix)
        })
    }

    pub fn unpark_prefix(
        &self,
        prefix: &crate::plugin::repr::PrefixContextRepr,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::UnparkPrefix, |adapter| {
            adapter.unpark_prefix(prefix)
        })
    }

    pub fn drop_parked_prefix(
        &self,
        prefix: &crate::plugin::repr::PrefixContextRepr,
    ) -> PluginResult<u32> {
        self.session
            .call(GroupFunction::DropParkedPrefix, |adapter| {
                adapter.drop_parked_prefix(prefix)
            })
    }

    pub fn read_parked_prefix(
        &self,
        prefix: &crate::plugin::repr::PrefixContextRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        self.session
            .call(GroupFunction::ReadParkedPrefix, |adapter| {
                adapter.read_parked_prefix(prefix, destination)
            })
    }

    pub fn admit_parked_prefix(
        &self,
        prefix: &crate::plugin::repr::PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        self.session
            .call(GroupFunction::AdmitParkedPrefix, |adapter| {
                adapter.admit_parked_prefix(prefix, bytes)
            })
    }

    pub fn restore_prefix_bytes(
        &self,
        prefix: &crate::plugin::repr::PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        self.session
            .call(GroupFunction::RestorePrefixBytes, |adapter| {
                adapter.restore_prefix_bytes(prefix, bytes)
            })
    }

    pub fn graft_prefix_bytes(
        &self,
        prefix: &crate::plugin::repr::PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        self.session
            .call(GroupFunction::GraftPrefixBytes, |adapter| {
                adapter.graft_prefix_bytes(prefix, bytes)
            })
    }

    pub fn decode_batched(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        steps: &[crate::plugin::repr::BatchedStepRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::DecodeBatched,
        )?;
        executable.check(GroupFunction::DecodeBatched)?;
        self.session.call(GroupFunction::DecodeBatched, |adapter| {
            let span = crate::hot_trace::Span::inner();
            let answer = adapter.decode_batched(executable.handle, seat, steps, presence);
            span.stop(crate::hot_trace::Point::AdapterDecodeBatched);
            answer
        })
    }

    /// **One decode step per named seat, each row written into its own destination (ADR-0038).**
    ///
    /// The thin seam group 15's `decode_batched` has, and one word less than the road it replaces:
    /// the rows land in the caller's own storage and the call is complete on return, so there is no
    /// event, no wait and no copy back.
    pub fn step_rows(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        steps: &[crate::plugin::repr::BatchedStepRepr],
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        same_session(&self.session, &executable.session, GroupFunction::StepRows)?;
        executable.check(GroupFunction::StepRows)?;
        let span = crate::hot_trace::Span::inner();
        let answer = self
            .session
            .call_crossing(crate::plugin::overlap::StepWord::StepRows {
                executable: executable.handle,
                seat,
                steps,
                rows,
                presence,
            });
        span.stop(crate::hot_trace::Point::AdapterStepRows);
        answer
    }

    /// **Accepts one `step_rows` under `ticket` and returns at once (ABI 36 group 35, ADR-0064).**
    ///
    /// The seam [`Self::step_rows`] has, split in two with [`Self::collect_step`]: the steps are
    /// copied, no destination is named and nothing is written until the collect. A backend without
    /// the group answers `CAPABILITY_WITHOUT_GROUP`, as for any absent word.
    pub fn enqueue_step_rows(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        steps: &[crate::plugin::repr::BatchedStepRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::EnqueueStepRows,
        )?;
        executable.check(GroupFunction::EnqueueStepRows)?;
        self.session
            .call(GroupFunction::EnqueueStepRows, |adapter| {
                adapter.enqueue_step_rows(executable.handle, seat, steps, ticket)
            })
    }

    /// **Accepts greedy steps under `ticket` and returns at once (ABI 44 group 41).** A step may
    /// take its input token from the pick the same seat's previous chained step wrote on the
    /// device, so a seat may hold two live tickets of this word. A backend without the group
    /// answers `CAPABILITY_WITHOUT_GROUP`.
    pub fn enqueue_step_greedy(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        steps: &[crate::plugin::repr::ChainedStepRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::EnqueueStepGreedy,
        )?;
        executable.check(GroupFunction::EnqueueStepGreedy)?;
        self.session
            .call(GroupFunction::EnqueueStepGreedy, |adapter| {
                adapter.enqueue_step_greedy(executable.handle, seat, steps, ticket)
            })
    }

    /// **Waits for a chained ticket and writes one pick per step, then retires it (ABI 44).**
    pub fn collect_step_greedy(
        &self,
        executable: &ExecutableFront,
        ticket: u64,
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::CollectStepGreedy,
        )?;
        executable.check(GroupFunction::CollectStepGreedy)?;
        self.session
            .call(GroupFunction::CollectStepGreedy, |adapter| {
                adapter.collect_step_greedy(executable.handle, ticket, answers)
            })
    }

    /// **Accepts greedy and sampled steps under `ticket` and returns at once (ABI 70 group 41).** `kinds[i]` is `1`
    /// for a greedy pick and `2` for a sampled pick under `params[i]`; a step may read the pick its seat's previous
    /// chained step wrote, of either kind. A backend that does not declare `chained-sampled` answers
    /// `CAPABILITY_WITHOUT_FUNCTION`.
    pub fn enqueue_step_picks(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        steps: &[crate::plugin::repr::ChainedStepRepr],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::EnqueueStepPicks,
        )?;
        executable.check(GroupFunction::EnqueueStepPicks)?;
        self.session
            .call(GroupFunction::EnqueueStepPicks, |adapter| {
                adapter.enqueue_step_picks(executable.handle, seat, steps, kinds, params, ticket)
            })
    }

    /// **Waits for a ticket of `enqueue_step_picks` and writes its greedy and sampled picks, then retires it (ABI 70).**
    pub fn collect_step_picks(
        &self,
        executable: &ExecutableFront,
        ticket: u64,
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::CollectStepPicks,
        )?;
        executable.check(GroupFunction::CollectStepPicks)?;
        self.session
            .call(GroupFunction::CollectStepPicks, |adapter| {
                adapter.collect_step_picks(executable.handle, ticket, greedy, sampled)
            })
    }

    /// **Where a ticket stands (ABI 36 group 35).** Never retires the ticket.
    pub fn poll_step(
        &self,
        executable: &ExecutableFront,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::StepStateRepr> {
        same_session(&self.session, &executable.session, GroupFunction::PollStep)?;
        executable.check(GroupFunction::PollStep)?;
        self.session.call(GroupFunction::PollStep, |adapter| {
            adapter.poll_step(executable.handle, ticket)
        })
    }

    /// **Waits for a ticket and writes its rows as [`Self::step_rows`] would, then retires it
    /// (ABI 36 group 35).** The wait crosses with the overlap baton put down, as `step_rows` does.
    pub fn collect_step(
        &self,
        executable: &ExecutableFront,
        ticket: u64,
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::CollectStep,
        )?;
        executable.check(GroupFunction::CollectStep)?;
        // **A crossing, as `step_rows` is** (TF-P02-117): the card computes inside the wait, so
        // the session's transport is free and this thread's overlap baton is put down across it.
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::CollectStep {
                executable: executable.handle,
                ticket,
                rows,
                presence,
            })
    }

    /// **A non-generating forward per input, each answer written into its own destination
    /// (ADR-0043).**
    ///
    /// The same thin seam as [`Self::step_rows`]: the session gate, the executable's own session,
    /// and the adapter. The seat is scratch and holds no positions before or after; the call is
    /// complete on return.
    pub fn encode(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        inputs: &[crate::plugin::repr::EncodeInput<'_>],
        outputs: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        same_session(&self.session, &executable.session, GroupFunction::Encode)?;
        executable.check(GroupFunction::Encode)?;
        self.session.call(GroupFunction::Encode, |adapter| {
            adapter.encode(executable.handle, seat, inputs, outputs)
        })
    }

    /// **The logits rows of several seats' proposed tokens in one call, leaving each named seat
    /// verify-pending (ABI 20, group 22).**
    ///
    /// Batched as [`Self::step_rows`] is: each run names its own slot, at most once, and its rows
    /// follow in run order then token order. Every row is, bit for bit, the row a single
    /// [`Self::step_rows`] of that token at that position answers after the earlier ones, whatever
    /// the other runs are. Each seat must hold exactly its run's `first_position` positions. Until
    /// [`Self::commit_verified`] ends a seat's verify, every word naming that seat but that one and
    /// [`Self::release_seat`] is refused `BUSY`.
    pub fn verify_rows(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::VerifyRows,
        )?;
        executable.check(GroupFunction::VerifyRows)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::VerifyRows {
                executable: executable.handle,
                seat,
                runs,
                rows,
            })
    }

    /// **One prompt chunk on each of several seats in one call (ABI 30, group 31, ADR-0058).**
    ///
    /// Batched as [`Self::verify_rows`] is: each chunk names its own slot, at most once. Every chunk
    /// is, bit for bit and whatever the others are, the ordinary prefill of that chunk on that seat
    /// — an `execute` with the seat step payload of the same tokens at the same first position —
    /// and every deciding chunk's row goes to the next destination of `rows`, in chunk order.
    /// Answers how many rows were written.
    pub fn prefill_rows(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::PrefillRows,
        )?;
        executable.check(GroupFunction::PrefillRows)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::PrefillRows {
                executable: executable.handle,
                seat,
                chunks,
                rows,
                cut_ms: 0,
            })
    }

    /// **[`Self::prefill_rows`] carrying a cut budget of `cut_ms` milliseconds** (ABI 80, ADR-0013 amendment of
    /// 2026-12-10 on a prompt pass cut by its layers): the backend may stop the call's pass at a layer's end after about
    /// that long, answering the ordinary `BUSY` recorded [`crate::plugin::repr::PROMPT_PASS_CUT`] with nothing committed;
    /// the same call, made again, goes on with the pass where it stopped, every row bit for bit the uncut pass's. A
    /// backend may run the pass whole and answer as [`Self::prefill_rows`] does. Zero is [`Self::prefill_rows`].
    pub fn prefill_rows_cut(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::PrefillRows,
        )?;
        executable.check(GroupFunction::PrefillRows)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::PrefillRows {
                executable: executable.handle,
                seat,
                chunks,
                rows,
                cut_ms,
            })
    }

    /// **One seat's consecutive prompt chunks in one word (ABI 72, group 48, the ADR-0013 amendment of 2026-12-04 on the
    /// prompt chunk run).**
    ///
    /// Each chunk is, bit for bit, the [`Self::prefill_rows`] call of that one chunk after the ones before it; the last
    /// chunk's row, where it decides, goes to `rows`. `Err` is a refusal that wrote no chunk: a refusal before any
    /// effect, or one at the first chunk (`PARTIAL` among them, which leaves the seat where nothing can say). Otherwise
    /// the answer says how many chunks were written whole and, where the run stopped short, the refusal that stopped it:
    /// an ordinary code leaves the seat exactly at the end of the chunks written, `PARTIAL` where nothing can say.
    pub fn prefill_chunk_run(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<ChunkRunAnswer> {
        self.prefill_chunk_run_cut(executable, seat, chunks, rows, 0)
    }

    /// **[`Self::prefill_chunk_run`] carrying a cut budget of `cut_ms` milliseconds** (ABI 93, ADR-0013 amendment of
    /// 2026-12-25 on a run held between its layers): the backend may stop the run after about that long, answering the
    /// ordinary `BUSY` recorded [`crate::plugin::repr::PROMPT_PASS_CUT`] with no chunk counted and its seat standing where
    /// the run began. The same run, made again, goes on where it stopped, every row bit for bit the whole run's; a word
    /// that does not name its seat may cross in between. Zero is [`Self::prefill_chunk_run`].
    pub fn prefill_chunk_run_cut(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> PluginResult<ChunkRunAnswer> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::PrefillChunkRun,
        )?;
        executable.check(GroupFunction::PrefillChunkRun)?;
        let mut completed = 0_u64;
        let answer =
            self.session
                .call_crossing(crate::plugin::overlap::StepWord::PrefillChunkRun {
                    executable: executable.handle,
                    seat,
                    chunks,
                    rows,
                    completed: &mut completed,
                    cut_ms,
                });
        match answer {
            Ok(written) => Ok(ChunkRunAnswer {
                completed: written,
                stopped: None,
            }),
            // a fenced or malformed answer, or one before admission, commits nothing: only the plugin's own refusal past
            // admission carries a count (the transport zeroes every other)
            Err(refusal)
                if completed == 0
                    || !matches!(
                        refusal,
                        PluginRefusal::PluginRefused {
                            function: GroupFunction::PrefillChunkRun,
                            ..
                        }
                    )
                    || completed >= chunks.len() as u64 =>
            {
                Err(refusal)
            }
            Err(refusal) => Ok(ChunkRunAnswer {
                completed,
                stopped: Some(refusal),
            }),
        }
    }

    /// **[`Self::step_rows`] with a flag a step (ABI 32, group 33, ADR-0063).**
    ///
    /// A step flagged `1` in `picks` answers its greedy pick into the next record of `answers` in
    /// place of its row; every other step's row goes to the next destination of `rows`, both in
    /// step order. Every seat moves and every row is, bit for bit, what [`Self::step_rows`] of the
    /// same steps moves and answers; every pick is the scan of the row it stands for.
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    pub fn step_greedy(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        steps: &[crate::plugin::repr::BatchedStepRepr],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::StepGreedy,
        )?;
        executable.check(GroupFunction::StepGreedy)?;
        let span = crate::hot_trace::Span::inner();
        let answer = self
            .session
            .call_crossing(crate::plugin::overlap::StepWord::StepGreedy {
                executable: executable.handle,
                seat,
                steps,
                picks,
                rows,
                answers,
                presence,
            });
        span.stop(crate::hot_trace::Point::AdapterStepRows);
        answer
    }

    /// **[`Self::prefill_rows`] with a flag a chunk (ABI 32, group 33, ADR-0063).**
    ///
    /// A deciding chunk flagged `1` in `picks` answers its greedy pick into the next record of
    /// `answers` in place of its row; every other deciding chunk's row goes to the next destination
    /// of `rows`, both in chunk order. Answers the number of deciding chunks. Every seat, row and
    /// chunk is bit for bit what [`Self::prefill_rows`] of the same chunks leaves and answers.
    pub fn prefill_greedy(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::PrefillGreedy,
        )?;
        executable.check(GroupFunction::PrefillGreedy)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::PrefillGreedy {
                executable: executable.handle,
                seat,
                chunks,
                picks,
                rows,
                answers,
            })
    }

    /// **[`Self::verify_rows`] with a flag a run (ABI 33, group 33).**
    ///
    /// A run flagged `1` in `picks` answers the greedy pick of each of its rows into the next
    /// records of `answers` in place of the rows; every other run's rows go to the next
    /// destinations of `rows`, both in run order then token order, in one pass. Answers the number
    /// of rows answered, rows and picks together. Every seat moves exactly as [`Self::verify_rows`]
    /// of the same runs moves it (verify-pending; [`Self::commit_verified`] is unchanged), every
    /// row is bit for bit the row [`Self::verify_rows`] answers and every pick is the scan of the
    /// row it stands for.
    pub fn verify_greedy(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::VerifyGreedy,
        )?;
        executable.check(GroupFunction::VerifyGreedy)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::VerifyGreedy {
                executable: executable.handle,
                seat,
                runs,
                picks,
                rows,
                answers,
            })
    }

    /// **[`Self::step_rows`] with a kind a step (ABI 45, group 42).**
    ///
    /// A step of kind `0` in `kinds` answers its row into the next destination of `rows`, one of
    /// kind `1` its greedy pick into the next record of `greedy` and one of kind `2` its sampled
    /// pick under `params` (one record a step, all zero beside kinds `0` and `1`) into the next
    /// record of `sampled`, each in step order. Every seat moves and every row is, bit for bit,
    /// what [`Self::step_rows`] of the same steps moves and answers; every pick is the one
    /// definition applied to the row it stands for.
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    pub fn step_sampled(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        steps: &[crate::plugin::repr::BatchedStepRepr],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::StepSampled,
        )?;
        executable.check(GroupFunction::StepSampled)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::StepSampled {
                executable: executable.handle,
                seat,
                steps,
                kinds,
                params,
                rows,
                greedy,
                sampled,
                presence,
            })
    }

    /// **[`Self::verify_rows`] with a kind a run (ABI 45, group 42).**
    ///
    /// A run of kind `0` answers its rows into the next destinations of `rows`, one of kind `1`
    /// the greedy pick of each of its rows into the next records of `greedy` and one of kind `2`
    /// the sampled pick of each (row `r` drawn under `params[i].at_row(r)`) into the next records
    /// of `sampled`, each in run order then token order, in one pass. Answers the number of rows
    /// answered, of every kind together. Every seat moves exactly as [`Self::verify_rows`] of the
    /// same runs moves it (verify-pending; [`Self::commit_verified`] is unchanged).
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    pub fn verify_sampled(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::VerifySampled,
        )?;
        executable.check(GroupFunction::VerifySampled)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::VerifySampled {
                executable: executable.handle,
                seat,
                runs,
                kinds,
                params,
                rows,
                greedy,
                sampled,
            })
    }

    /// **[`Self::verify_sampled`] with speculative runs (ABI 46, group 42).**
    ///
    /// A run of kind `3` hands one proposal record for each of its tokens after the first, in run
    /// order, and answers one speculative record a row into `speculative`: row `r` before the last
    /// judges the run's token `r + 1` against its row by rejection sampling
    /// ([`crate::plugin::repr::SpeculativePickRepr::of_row`] under `params[i].at_row(r)`), the last
    /// row is the plain draw. Kinds `0` to `2` answer as [`Self::verify_sampled`]'s.
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    pub fn verify_speculative(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        proposals: &[crate::plugin::repr::DraftProposalRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        speculative: &mut [crate::plugin::repr::SpeculativePickRepr],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::VerifySpeculative,
        )?;
        executable.check(GroupFunction::VerifySpeculative)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::VerifySpeculative {
                executable: executable.handle,
                seat,
                runs,
                kinds,
                params,
                proposals,
                rows,
                greedy,
                sampled,
                speculative,
            })
    }

    /// **[`Self::draft`] with a draw (ABI 46, group 42)**: at most `proposals.len()` proposal
    /// records for the seat after `last_token`, record `i` drawn from its candidates under
    /// `params` moved to row `i` ([`crate::plugin::repr::DraftProposalRepr::drawn`]).
    pub fn draft_sampled(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        last_token: u32,
        params: &crate::plugin::repr::SamplingParamsRepr,
        proposals: &mut [crate::plugin::repr::DraftProposalRepr],
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::DraftSampled,
        )?;
        executable.check(GroupFunction::DraftSampled)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::DraftSampled {
                executable: executable.handle,
                seat,
                last_token,
                params,
                proposals,
            })
    }

    /// **Encodes one speech feature window into the seat's cross region (ABI 31, group 32,
    /// ADR-0060)** and answers the cross positions written. The seat holds no region and no
    /// positions; the host calls [`Self::drop_cross`] between windows.
    pub fn encode_features(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        window: &crate::plugin::repr::FeatureWindowInput<'_>,
    ) -> PluginResult<u64> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::EncodeFeatures,
        )?;
        executable.check(GroupFunction::EncodeFeatures)?;
        self.session.call(GroupFunction::EncodeFeatures, |adapter| {
            adapter.encode_features(executable.handle, seat, window)
        })
    }

    /// **What a seat of the model must hold for an encoder product (ABI 31)**: whether it needs
    /// one, the cross positions, the bytes and the feature shape.
    pub fn get_cross_region(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::CrossRegionRepr> {
        self.session.call(GroupFunction::GetCrossRegion, |adapter| {
            adapter.get_cross_region(seat)
        })
    }

    /// **Releases the seat's cross region (ABI 31).** A seat holding none is untouched.
    pub fn drop_cross(&self, seat: &crate::plugin::repr::SeatContextRepr) -> PluginResult<()> {
        self.session
            .call(GroupFunction::DropCross, |adapter| adapter.drop_cross(seat))
    }

    /// **Ends the pending verify of every named seat (ABI 20)**, each keeping its first `kept`
    /// tokens, and answers how many seats were committed. The one word that ends a verify on every
    /// model.
    pub fn commit_verified(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        commits: &[crate::plugin::repr::CommitVerifiedRepr],
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::CommitVerified, |adapter| {
            adapter.commit_verified(seat, commits)
        })
    }

    /// **Associates a drafter model with a target model (ABI 20, `speculative-draft`)**, slot for
    /// slot of their workspaces; a drafter context with a null model detaches.
    pub fn attach_drafter(
        &self,
        target: &crate::plugin::repr::SeatContextRepr,
        drafter: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<()> {
        self.session.call(GroupFunction::AttachDrafter, |adapter| {
            adapter.attach_drafter(target, drafter)
        })
    }

    /// **The rows one verify call of the model `workspace` names takes (ABI 84, group 22)**: see
    /// [`crate::plugin::hosting::TrustedModelTransport::verify_call_rows`].
    pub fn verify_call_rows(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::VerifyCallRows, |adapter| {
            adapter.verify_call_rows(workspace)
        })
    }

    /// **The host's gate let the request on `seat` go (ABI 86, group 22)**: see
    /// [`crate::plugin::hosting::TrustedModelTransport::let_go_drafting`].
    pub fn let_go_drafting(&self, seat: &crate::plugin::repr::SeatContextRepr) -> PluginResult<()> {
        self.session.call(GroupFunction::LetGoDrafting, |adapter| {
            adapter.let_go_drafting(seat)
        })
    }

    /// **Takes a live seat's verify records for a waiting request, or gives them again (ABI 92, group 22)**: see
    /// [`crate::plugin::hosting::TrustedModelTransport::hold_drafting`].
    pub fn hold_drafting(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        held: bool,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::HoldDrafting, |adapter| {
            adapter.hold_drafting(seat, held)
        })
    }

    /// **Runs each named speech seat's prompt (ABI 88, group 51)**: see
    /// [`crate::plugin::hosting::TrustedModelTransport::prefill_speech`].
    pub fn prefill_speech(
        &self,
        executable: &ExecutableFront,
        workspace: &crate::plugin::repr::SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechPrefillRowInput<'_>],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechPrefillAnswerRepr>> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::PrefillSpeech,
        )?;
        executable.check(GroupFunction::PrefillSpeech)?;
        self.session.call(GroupFunction::PrefillSpeech, |adapter| {
            adapter.prefill_speech(executable.handle, workspace, rows)
        })
    }

    /// **Makes each named speech seat's next patch (ABI 87, group 51)**: see
    /// [`crate::plugin::hosting::TrustedModelTransport::step_speech_rows`].
    pub fn step_speech_rows(
        &self,
        executable: &ExecutableFront,
        workspace: &crate::plugin::repr::SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechStepAnswerRepr>> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::StepSpeechRows,
        )?;
        executable.check(GroupFunction::StepSpeechRows)?;
        // the round crosses (TF-P02-117): a replica's card computes while another's host turn runs (ADR-0071)
        let mut answers = Vec::new();
        answers
            .try_reserve_exact(rows.len())
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::StepSpeechRows,
            })?;
        answers.resize(
            rows.len(),
            crate::plugin::repr::SpeechStepAnswerRepr::UNWRITTEN,
        );
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::StepSpeechRows {
                executable: executable.handle,
                seat: workspace,
                rows,
                destinations,
                answers: &mut answers,
            })?;
        Ok(answers)
    }

    /// **Pairs a vision tower model with a text model (ABI 38, `tower-attachment`)**, slot for
    /// slot of their workspaces: text seat `s` reads the image rows `encode_features` left in tower
    /// seat `s`. A tower context with a null model detaches.
    pub fn attach_tower(
        &self,
        text: &crate::plugin::repr::SeatContextRepr,
        tower: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<()> {
        self.session.call(GroupFunction::AttachTower, |adapter| {
            adapter.attach_tower(text, tower)
        })
    }

    /// **Proposes up to `out.len()` tokens following `last_token` (ABI 20, `speculative-draft`)**,
    /// answering how many were written. The target seat does not change.
    pub fn draft(
        &self,
        executable: &ExecutableFront,
        seat: &crate::plugin::repr::SeatContextRepr,
        last_token: u32,
        out: &mut [u32],
    ) -> PluginResult<u64> {
        same_session(&self.session, &executable.session, GroupFunction::Draft)?;
        executable.check(GroupFunction::Draft)?;
        self.session
            .call_crossing(crate::plugin::overlap::StepWord::Draft {
                executable: executable.handle,
                seat,
                last_token,
                out,
            })
    }

    pub fn release_seat(&self, seat: &crate::plugin::repr::SeatContextRepr) -> PluginResult<()> {
        self.session.call(GroupFunction::ReleaseSeat, |adapter| {
            adapter.release_seat(seat)
        })
    }

    // ---- serving support (ADR-0037, group 16) --------------------------------------------------
    //
    // The same thin seam as group 15's: the session gate and nothing more. Descriptive or
    // configuration only; nothing here is minted and nothing is authorized.

    /// Sets the host bytes the seat's workspace's prefix store may hold. Zero switches it off.
    pub fn set_prefix_store_budget(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        bytes: u64,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::SetPrefixStoreBudget, |adapter| {
                adapter.set_prefix_store_budget(seat, bytes)
            })
    }

    /// The figures of the operator's placement line for the seat's workspace.
    pub fn get_placement_ledger(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::PlacementLedgerRepr> {
        self.session
            .call(GroupFunction::GetPlacementLedger, |adapter| {
                adapter.get_placement_ledger(seat)
            })
    }

    /// The disk share of the seat's model weights (ADR-0040, group 19), as the backend reports it.
    pub fn get_weights_on_disk(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::WeightsOnDiskRepr> {
        self.session
            .call(GroupFunction::GetWeightsOnDisk, |adapter| {
                adapter.get_weights_on_disk(seat)
            })
    }

    /// The unit tiers of the seat's model (ABI 47, group 19), as the backend reports them.
    pub fn get_unit_tiers(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::UnitTierLedgerRepr> {
        self.session.call(GroupFunction::GetUnitTiers, |adapter| {
            adapter.get_unit_tiers(seat)
        })
    }

    /// **One stage's placement ledger of the seat's model (ABI 21, group 23)**: stage `stage` of a
    /// spanned model, or stage zero — the whole ledger — of one loaded without a span.
    pub fn get_stage_ledger(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        stage: u32,
    ) -> PluginResult<crate::plugin::repr::PlacementLedgerRepr> {
        self.session.call(GroupFunction::GetStageLedger, |adapter| {
            adapter.get_stage_ledger(seat, stage)
        })
    }

    /// **The effective compute-precision plan of the seat's model (ABI 22, group 24)**: one entry
    /// per role the backend computes, as everything since the load decided it.
    pub fn get_precision_plan(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<Vec<crate::plugin::repr::PrecisionRoleRepr>> {
        use crate::plugin::repr::{PRECISION_PLAN_MAX_ROLES, PrecisionRoleRepr};
        self.session
            .call(GroupFunction::GetPrecisionPlan, |adapter| {
                let mut out = vec![PrecisionRoleRepr::UNWRITTEN; PRECISION_PLAN_MAX_ROLES];
                let written = adapter.get_precision_plan(seat, &mut out)?;
                out.truncate(usize::try_from(written).unwrap_or(0));
                Ok(out)
            })
    }

    /// **The links between the ranks of the seat's tensor group (ABI 23, group 25)**, as the
    /// backend measured them at load: one a pair of ranks, or none for a model that is no group.
    pub fn get_tensor_links(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<Vec<crate::plugin::repr::TensorLinkRepr>> {
        use crate::plugin::repr::{TENSOR_LINKS_MAX, TensorLinkRepr};
        self.session.call(GroupFunction::GetTensorLinks, |adapter| {
            let mut out = vec![TensorLinkRepr::UNWRITTEN; TENSOR_LINKS_MAX];
            let written = adapter.get_tensor_links(seat, &mut out)?;
            out.truncate(usize::try_from(written).unwrap_or(0));
            Ok(out)
        })
    }

    /// **What the seat's sealed model is composed as (ABI 24, group 26)**: its tensor group's size
    /// (one for a model that is no group), attention layout, sum rule, canonical depth, exchange
    /// algorithms and exchange precision, admitted.
    pub fn get_tensor_composition(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TensorCompositionRepr> {
        self.session
            .call(GroupFunction::GetTensorComposition, |adapter| {
                adapter.get_tensor_composition(seat)
            })
    }

    /// **Freezes the seat's first positions as a prefix handle** (ABI 26 group 28, ADR-0052):
    /// 1 published, 0 not shared (a miss with no effect).
    pub fn publish_prefix(
        &self,
        share: &crate::plugin::repr::PrefixShareRepr,
    ) -> PluginResult<u32> {
        self.session.call(GroupFunction::PublishPrefix, |adapter| {
            adapter.publish_prefix(share)
        })
    }

    /// **Maps a prefix handle's first positions into an empty seat** (ABI 26 group 28), answering
    /// the positions attached or 0.
    pub fn attach_prefix(&self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u64> {
        self.session.call(GroupFunction::AttachPrefix, |adapter| {
            adapter.attach_prefix(share)
        })
    }

    /// **Gives a prefix handle's reference back** (ABI 26 group 28), answering 1 when it was held.
    pub fn drop_prefix(&self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u32> {
        self.session.call(GroupFunction::DropPrefix, |adapter| {
            adapter.drop_prefix(share)
        })
    }

    /// **How many blocks the share's handle and seat are each the last holder of** (ABI 26 group
    /// 28): what a drop and a cut to nothing would free, admitted.
    pub fn get_prefix_holding(
        &self,
        share: &crate::plugin::repr::PrefixShareRepr,
    ) -> PluginResult<crate::plugin::repr::PrefixHoldingRepr> {
        self.session
            .call(GroupFunction::GetPrefixHolding, |adapter| {
                adapter.get_prefix_holding(share)
            })
    }

    /// **Asks up to `blocks` of a cached prefix's unmapped blocks into its model's host store** (ABI 59 group 28,
    /// `prefix-spill`), answering the blocks planned; they leave the card when a later word settles the move. A backend
    /// without the predicate is never asked.
    pub fn spill_prefix(
        &self,
        share: &crate::plugin::repr::PrefixShareRepr,
        blocks: u64,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::SpillPrefix, |adapter| {
            adapter.spill_prefix(share, blocks)
        })
    }

    /// **Sets the host bytes the seat's workspace's recurrent snapshot store may hold** (ABI 27
    /// group 29, ADR-0053). Zero switches it off; a backend refuses it `BUSY` while any snapshot is
    /// held.
    pub fn set_snapshot_budget(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        bytes: u64,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::SetSnapshotBudget, |adapter| {
                adapter.set_snapshot_budget(seat, bytes)
            })
    }

    /// **The shape of the seat's workspace's recurrent snapshot store** (ABI 27 group 29): page
    /// bytes, pages, pages held, the snapshot grid and the residence, admitted.
    pub fn get_snapshot_store(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SnapshotStoreRepr> {
        self.session
            .call(GroupFunction::GetSnapshotStore, |adapter| {
                adapter.get_snapshot_store(seat)
            })
    }

    /// **Takes a seat from the workspace's pools** (ABI 41 group 38, ADR-0067): the id, or the
    /// pool that could not give with nothing taken. The context's `slot` is zero.
    ///
    /// **An acquire that answers an exhausted pool writes its own group 39 record** (the contract settled between
    /// the backends on 2026-11-20; a host that reads the device's last record otherwise reads another word's, and
    /// another model's). Exactly these, never a prefix of them:
    ///
    /// - `MEMORY`: `records-short bytes=<N> need=state`, `N >= 1`: a shortage of bytes alone; the host's give rule runs.
    ///   A pool dry by count (every slot held by an acquired seat) is never this record: it is the `state-pages` wait
    ///   below, which no give frees (the coordinator's ruling of 2026-11-21).
    /// - `OTHER`: `a step is in flight: a-verify-waits-for-its-commit`, `a step is in flight: a-step-in-flight`,
    ///   `a step is in flight: a-chained-round-in-flight`, `a step is in flight: a-transfer-in-flight` (a compaction
    ///   held back because a transfer is in flight on that seat or block range): a wait; the room exists and waits for
    ///   that step or transfer, so the host gives nothing and asks again (and, past `ROOM_MOVE_PATIENCE` a ticket, reads
    ///   it as a shortage).
    /// - `OTHER`: `seat-ids: every id of the range is acquired`: a wait; no give cures a full id range.
    /// - `OTHER`: `state-pages: every slot of the pool is held by an acquired seat`: a wait; a moving seat's
    ///   retire or a request's end frees the slot.
    /// - `OTHER`: `staged-request: the staged request holds the room`: a wait; the pool's one request served from
    ///   the tier below (decisions 8 and 9 of ADR-0069's amendment of 2026-11-23) holds what this seat's records
    ///   need, nothing idle is left to give, and its end frees the room. A backend writes it only then: with an
    ///   idle seat, page, ring or prefix-only block to give it is the `MEMORY` record above. A step's admission
    ///   (`BUSY`, nothing done) and a step's body may write the same sentence for the same wait.
    ///
    /// An acquire never answers a ring's shortage. Any other record standing after an exhausted acquire is not this
    /// acquire's; a host reads no record at all (a backend that cleared its record and wrote none) as a wait.
    /// `get_seat_supply` is advisory, writes no record and leaves the previous one: no reader takes a record after
    /// it for the supply's.
    pub fn acquire_seat(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatAcquireRepr> {
        self.session.call(GroupFunction::AcquireSeat, |adapter| {
            adapter.acquire_seat(workspace)
        })
    }

    /// **Gives a seat and everything it held back** (ABI 41 group 38, ADR-0067).
    pub fn retire_seat(&self, seat: &crate::plugin::repr::SeatContextRepr) -> PluginResult<()> {
        self.session.call(GroupFunction::RetireSeat, |adapter| {
            adapter.retire_seat(seat)
        })
    }

    /// **How many more seats can be taken now, the id range's bound and a seat's cost** (ABI 41
    /// group 38, ADR-0067): advisory. The context's `slot` is zero.
    pub fn get_seat_supply(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatSupplyRepr> {
        self.session.call(GroupFunction::GetSeatSupply, |adapter| {
            adapter.get_seat_supply(workspace)
        })
    }

    /// **Spills up to `blocks` of a seat's blocks into its model's host store** (ABI 56, `seat-spill`), answering the
    /// blocks moved; a backend without the predicate is never asked.
    pub fn spill_seat(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        blocks: u64,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::SpillSeat, |adapter| {
            adapter.spill_seat(seat, blocks)
        })
    }

    /// **Pins a seat (1) or lifts its pin (0)** (ABI 53, `seat-pin`): a pinned seat's blocks move only when nothing
    /// unpinned can. Advisory; a backend without the predicate is never asked.
    pub fn pin_seat(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
        pinned: u32,
    ) -> PluginResult<()> {
        self.session.call(GroupFunction::PinSeat, |adapter| {
            adapter.pin_seat(seat, pinned)
        })
    }

    /// **One `export_prefix` word** (ABI 28 group 30, ADR-0054): with `transfer.image_bytes == 0`
    /// and an empty destination, stages the handle's whole transfer image and answers its length
    /// (0 a miss); with `image_bytes` the image's length, copies the window at `transfer.offset`
    /// into `destination` and answers `image_bytes` (0 when the staging is gone). One call, one
    /// window: the caller does the windowing, in [`crate::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES`].
    pub fn export_prefix(
        &self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::ExportPrefix, |adapter| {
            adapter.export_prefix(transfer, destination)
        })
    }

    /// **One `import_prefix` word** (ABI 28 group 30, ADR-0054): writes the window `source` at
    /// `transfer.offset` of an image of `transfer.image_bytes` bytes for seat `transfer.share.slot`;
    /// answers 0 on every window but the completing one, which answers `share.positions` (the seat
    /// stands there) or 0 (a miss). One call, one window: the caller does the windowing.
    pub fn import_prefix(
        &self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        source: &[u8],
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::ImportPrefix, |adapter| {
            adapter.import_prefix(transfer, source)
        })
    }

    /// **One `export_seat` word** (ABI 49 group 43): with `image.image_bytes == 0` and an empty
    /// destination, answers the length of the image of the seat's positions
    /// `[image.start, image.start + image.len)` (0 a miss), staging nothing; with `image_bytes` the
    /// image's length, reads the window at `image.offset` straight from the seat into
    /// `destination` and answers `image_bytes` (0 when the seat no longer holds that range at that
    /// length). The seat is left as it was. One call, one window: the caller does the windowing,
    /// in [`crate::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES`].
    pub fn export_seat(
        &self,
        image: &crate::plugin::repr::SeatImageRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::ExportSeat, |adapter| {
            adapter.export_seat(image, destination)
        })
    }

    /// **One `import_seat` word** (ABI 49 group 43): writes the window `source` at `image.offset`
    /// of an image of `image.image_bytes` bytes into the acquired seat `image.seat.slot`; every
    /// window but the completing one answers nothing, and the completing one the seat standing at
    /// `image.start + image.len`, a miss, or the pool that could not give, nothing taken.
    pub fn import_seat(
        &self,
        image: &crate::plugin::repr::SeatImageRepr,
        source: &[u8],
    ) -> PluginResult<crate::plugin::repr::SeatImageAnswerRepr> {
        self.session.call(GroupFunction::ImportSeat, |adapter| {
            adapter.import_seat(image, source)
        })
    }

    /// **Registers `region`, host memory the host made, for asynchronous transfers** (ABI 54 group 44) and answers its id;
    /// the adapter owns the memory from then on, reached through [`Self::with_transfer_region`].
    pub fn register_region(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        region: crate::plugin::ffi::TransferRegion,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::RegisterRegion, |adapter| {
            adapter.register_region(workspace, region)
        })
    }

    /// **Gives a region up** (ABI 54): `BUSY` while a move names it.
    pub fn unregister_region(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        region: u64,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::UnregisterRegion, |adapter| {
                adapter.unregister_region(workspace, region)
            })
    }

    /// **A region of the backend's own memory** (ABI 76, group 49): `bytes` the backend allocates where the system's
    /// reclaim never takes them, answered as a group 44 region's id; [`Self::unregister_region`] gives it back once
    /// nothing else holds it.
    pub fn lend_region(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        bytes: u64,
    ) -> PluginResult<u64> {
        self.session.call(GroupFunction::LendRegion, |adapter| {
            adapter.lend_region(workspace, bytes)
        })
    }

    /// **Stages the host's side rows of the next row-carrying step word on the workspace** (ABI 78, group 50): see
    /// [`crate::plugin::hosting::TrustedModelTransport::stage_side_rows`].
    pub fn stage_side_rows(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()> {
        self.session.call(GroupFunction::StageSideRows, |adapter| {
            adapter.stage_side_rows(workspace, rows)
        })
    }

    /// **Stages the side rows of the chained call `ticket` in flight on the workspace** (ABI 79, group 50): see
    /// [`crate::plugin::hosting::TrustedModelTransport::stage_side_rows_behind`].
    pub fn stage_side_rows_behind(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        ticket: u64,
        rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::StageSideRowsBehind, |adapter| {
                adapter.stage_side_rows_behind(workspace, ticket, rows)
            })
    }

    /// **Runs `use_bytes` over a region's bytes** (ABI 54): `BUSY` while a move in flight names the region.
    pub fn with_transfer_region<T>(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        region: u64,
        use_bytes: impl FnOnce(&mut [u8]) -> T,
    ) -> PluginResult<T> {
        self.session.call(GroupFunction::PollTransfer, |adapter| {
            adapter.transfer_region(workspace, region).map(use_bytes)
        })
    }

    /// **Lends a registered region to one writer** (ABI 54): `BUSY` while a move names it or a reader holds it.
    pub fn region_writer(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        region: u64,
    ) -> PluginResult<crate::plugin::ffi::RegionWriter> {
        self.session.call(GroupFunction::PollTransfer, |adapter| {
            adapter.region_writer(workspace, region)
        })
    }

    /// **A reader's handle to `length` bytes of a region from `offset`** (ABI 54): `BUSY` while an export into that range is
    /// in flight; while the handle lives no export is enqueued into the range.
    pub fn share_transfer_region(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        region: u64,
        range: (u64, u64),
    ) -> PluginResult<std::sync::Arc<crate::plugin::ffi::RegionPart>> {
        self.session.call(GroupFunction::PollTransfer, |adapter| {
            adapter.share_transfer_region(workspace, region, range)
        })
    }

    /// **Enqueues a handle's whole transfer image into `segments` under `ticket`** (ABI 54).
    pub fn enqueue_export_prefix(
        &self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::EnqueueExportPrefix, |adapter| {
                adapter.enqueue_export_prefix(transfer, segments, ticket)
            })
    }

    /// **Enqueues a handle's whole image from `segments` into an empty seat** (ABI 54).
    pub fn enqueue_import_prefix(
        &self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::EnqueueImportPrefix, |adapter| {
                adapter.enqueue_import_prefix(transfer, segments, ticket)
            })
    }

    /// **Enqueues a seat range's whole image into `segments`** (ABI 54, `seat-image`).
    pub fn enqueue_export_seat(
        &self,
        image: &crate::plugin::repr::SeatImageRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::EnqueueExportSeat, |adapter| {
                adapter.enqueue_export_seat(image, segments, ticket)
            })
    }

    /// **Enqueues a seat range's whole image from `segments` into an acquired seat** (ABI 54, `seat-image`).
    pub fn enqueue_import_seat(
        &self,
        image: &crate::plugin::repr::SeatImageRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        self.session
            .call(GroupFunction::EnqueueImportSeat, |adapter| {
                adapter.enqueue_import_seat(image, segments, ticket)
            })
    }

    /// **Where a move stands** (ABI 54); a poll may advance it.
    pub fn poll_transfer(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferStateRepr> {
        self.session.call(GroupFunction::PollTransfer, |adapter| {
            adapter.poll_transfer(workspace, ticket)
        })
    }

    /// **Stops feeding a move** (ABI 54); it completes `FAILED`.
    pub fn cancel_transfer(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<()> {
        self.session.call(GroupFunction::CancelTransfer, |adapter| {
            adapter.cancel_transfer(workspace, ticket)
        })
    }

    /// **Retires a finished move and answers what it did** (ABI 54).
    pub fn collect_transfer(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferAnswerRepr> {
        self.session
            .call(GroupFunction::CollectTransfer, |adapter| {
                adapter.collect_transfer(workspace, ticket)
            })
    }

    /// **What a model's asynchronous moves may be** (ABI 54).
    pub fn get_transfer_async_limits(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TransferAsyncLimitsRepr> {
        self.session
            .call(GroupFunction::GetTransferAsyncLimits, |adapter| {
                adapter.get_transfer_async_limits(workspace)
            })
    }

    /// **What a seat image of this model can be** (ABI 49 group 43): the window, whether a seat
    /// moves by range, whether a drafter section rides, whether a window is read without a
    /// device-wide wait, whether a host tier frees device memory, and the largest image. The
    /// context's `slot` is zero.
    pub fn get_seat_image_limits(
        &self,
        workspace: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatImageLimitsRepr> {
        self.session
            .call(GroupFunction::GetSeatImageLimits, |adapter| {
                adapter.get_seat_image_limits(workspace)
            })
    }

    /// The seat's last step's device time in nanoseconds, or `u64::MAX` for unknown.
    pub fn last_step_occupancy(
        &self,
        seat: &crate::plugin::repr::SeatContextRepr,
    ) -> PluginResult<u64> {
        self.session
            .call(GroupFunction::LastStepOccupancy, |adapter| {
                adapter.last_step_occupancy(seat)
            })
    }

    /// Waits for an event and, on success, retires its typed front with it (ADR-0036).
    ///
    /// The front is `Retired` by a successful wait, and every alias of it answers every later use
    /// itself (`ALREADY_RELEASED`), so neither the session nor the adapter keeps a record of the
    /// event afterwards: the lower wait is the retiring one, and the session's own record goes in
    /// the same step. An execute still leaves its watermark and a submit its terminal identity in
    /// the adapter, so a repeated identity is refused exactly as before. A failed wait changes
    /// nothing here, and an uncertain one keeps the record `CleanupPending`.
    pub fn wait_event(&self, event: &EventFront, timeout_nanoseconds: u64) -> PluginResult<()> {
        same_session(&self.session, &event.session, GroupFunction::WaitEvent)?;
        event.check(GroupFunction::WaitEvent)?;
        let result = self.session.call(GroupFunction::WaitEvent, |adapter| {
            let span = crate::hot_trace::Span::inner();
            let answer = adapter.wait_event_retiring_front(event.handle, timeout_nanoseconds);
            span.stop_leg(
                crate::hot_trace::Point::AdapterWaitEvent,
                crate::hot_trace::Point::BatchedAdapterWaitEvent,
            );
            answer
        });
        let retire = crate::hot_trace::Span::inner();
        event.finish(&result);
        if result.is_ok() {
            self.session.forget_retired_event(event);
        }
        retire.stop(crate::hot_trace::Point::SessionWaitRetire);
        result
    }

    pub fn query_event(&self, event: &EventFront) -> PluginResult<u32> {
        same_session(&self.session, &event.session, GroupFunction::QueryEvent)?;
        event.check(GroupFunction::QueryEvent)?;
        self.session.call(GroupFunction::QueryEvent, |adapter| {
            adapter.query_event(event.handle)
        })
    }

    pub fn cancel_event(&self, event: &EventFront) -> PluginResult<()> {
        same_session(&self.session, &event.session, GroupFunction::CancelEvent)?;
        event.check(GroupFunction::CancelEvent)?;
        self.session.call(GroupFunction::CancelEvent, |adapter| {
            adapter.cancel_event(event.handle)
        })
    }

    pub fn unload_region(&self, executable: &ExecutableFront) -> PluginResult<()> {
        same_session(
            &self.session,
            &executable.session,
            GroupFunction::UnloadRegion,
        )?;
        executable.check(GroupFunction::UnloadRegion)?;
        if self.session.parent_has_pending_event(
            EventParent::Executable(executable.handle),
            &executable.state,
        ) {
            return Err(busy(GroupFunction::UnloadRegion));
        }
        let session = Rc::clone(&self.session);
        let result = self.session.call_validate(
            GroupFunction::UnloadRegion,
            |adapter| adapter.unload_region(executable.handle),
            |_| {
                let dependencies = executable.dependencies.borrow_mut().take();
                executable.owner_claim.borrow_mut().take();
                if let Some(dependencies) = dependencies {
                    let mut bound = session.bound_allocations.borrow_mut();
                    for dependency in dependencies.allocations {
                        if let Some(count) = bound.get_mut(&dependency.key) {
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                bound.remove(&dependency.key);
                            }
                        }
                    }
                }
                Ok(())
            },
        );
        executable.finish(&result);
        result
    }

    pub fn release_state(&self, state: &StateFront) -> PluginResult<()> {
        same_session(&self.session, &state.session, GroupFunction::ReleaseState)?;
        state.check(GroupFunction::ReleaseState)?;
        if state.parent_device.is_none() || state.security.is_none() {
            return Err(malformed(GroupFunction::ReleaseState));
        }
        if self
            .session
            .parent_has_pending_event(EventParent::State(state.handle), &state.state)
        {
            return Err(busy(GroupFunction::ReleaseState));
        }
        let result = self.session.call(GroupFunction::ReleaseState, |adapter| {
            adapter.release_state(state.handle)
        });
        state.finish(&result);
        if result.is_ok() {
            self.session.prune_retired_events(&state.state);
        }
        result
    }

    pub fn close_store(&self, store: &StoreFront) -> PluginResult<()> {
        same_session(&self.session, &store.session, GroupFunction::CloseStore)?;
        store.check(GroupFunction::CloseStore)?;
        if store.parent_device.is_none() || store.security.is_none() {
            return Err(malformed(GroupFunction::CloseStore));
        }
        let result = self.session.call(GroupFunction::CloseStore, |adapter| {
            adapter.close_store(store.handle)
        });
        store.finish(&result);
        result
    }

    pub fn prefetch_blocks(
        &self,
        state: &StateFront,
        range: BlockRangeRepr,
    ) -> PluginResult<AsyncStateOutcomeFront> {
        same_session(&self.session, &state.session, GroupFunction::PrefetchBlocks)?;
        state.check(GroupFunction::PrefetchBlocks)?;
        if state.parent_device.is_none() || state.security.is_none() {
            return Err(malformed(GroupFunction::PrefetchBlocks));
        }
        let session = Rc::clone(&self.session);
        self.session.call_validate(
            GroupFunction::PrefetchBlocks,
            |adapter| {
                session.reserve_event(GroupFunction::PrefetchBlocks)?;
                adapter.prefetch_blocks(state.handle, range)
            },
            |outcome| {
                let outcome = outcome
                    .admit()
                    .map_err(|_| malformed(GroupFunction::PrefetchBlocks))?;
                let event = valid_handle(
                    outcome.event,
                    outcome.event.is_null(),
                    session.generation,
                    outcome.event.generation(),
                    GroupFunction::PrefetchBlocks,
                )?;
                Ok(AsyncStateOutcomeFront {
                    event: EventFront::new(
                        Rc::clone(&session),
                        event,
                        EventMetadata {
                            parent: EventParent::State(state.handle),
                            parent_token: Rc::clone(&state.state),
                            allocations: Vec::new(),
                            allocation_tokens: Vec::new(),
                            dedupe: None,
                        },
                        GroupFunction::PrefetchBlocks,
                    )?,
                    block_replica_leases: outcome.block_replica_leases,
                    representation_generation_lease: outcome.representation_generation_lease,
                })
            },
        )
    }

    pub fn durability_proof(
        &self,
        store: &StoreFront,
        manifest: ContentHashRepr,
    ) -> PluginResult<DurabilityProofRepr> {
        same_session(
            &self.session,
            &store.session,
            GroupFunction::DurabilityProof,
        )?;
        store.check(GroupFunction::DurabilityProof)?;
        if store.parent_device.is_none() || store.security.is_none() {
            return Err(malformed(GroupFunction::DurabilityProof));
        }
        self.session
            .call(GroupFunction::DurabilityProof, |adapter| {
                adapter.durability_proof(store.handle, manifest)
            })
    }

    pub fn materialize_state(
        &self,
        device: &DeviceFront,
        requirement: StateRepresentationRequirementRepr,
    ) -> PluginResult<StateFront> {
        same_session(
            &self.session,
            &device.session,
            GroupFunction::MaterializeState,
        )?;
        device.check(GroupFunction::MaterializeState)?;
        let session = Rc::clone(&self.session);
        let handle = self.session.call_validate(
            GroupFunction::MaterializeState,
            |adapter| adapter.materialize_state(device.handle, requirement),
            |handle| {
                valid_handle(
                    handle,
                    handle.is_null(),
                    session.generation,
                    handle.generation(),
                    GroupFunction::MaterializeState,
                )
            },
        )?;
        Ok(StateFront::new_with_parent(
            Rc::clone(&self.session),
            handle,
            Some(device.handle),
            Some(device.security),
        ))
    }

    pub fn open_store(&self, device: &DeviceFront, store: u64) -> PluginResult<StoreFront> {
        same_session(&self.session, &device.session, GroupFunction::OpenStore)?;
        device.check(GroupFunction::OpenStore)?;
        let session = Rc::clone(&self.session);
        let handle = self.session.call_validate(
            GroupFunction::OpenStore,
            |adapter| adapter.open_store(device.handle, store),
            |handle| {
                valid_handle(
                    handle,
                    handle.is_null(),
                    session.generation,
                    handle.generation(),
                    GroupFunction::OpenStore,
                )
            },
        )?;
        Ok(StoreFront::new_with_parent(
            Rc::clone(&self.session),
            handle,
            Some(device.handle),
            Some(device.security),
        ))
    }

    pub fn execute(
        &self,
        executable: &ExecutableFront,
        info: &crate::plugin::api::ExecuteInfoRepr,
        preconditions: &[StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        state_read_leases: &[u64],
        buffers: &ExecutionBuffersFront<'_>,
    ) -> PluginResult<ExecuteResultFront> {
        let mut admit = crate::hot_trace::Span::inner();
        same_session(&self.session, &executable.session, GroupFunction::Execute)?;
        executable.check(GroupFunction::Execute)?;
        if info.struct_size != std::mem::size_of::<crate::plugin::api::ExecuteInfoRepr>()
            || info.identity.struct_size != std::mem::size_of::<BackendSubmitIdentity>()
            || info.identity.state_read_lease_ids.len != state_read_leases.len()
        {
            return Err(malformed(GroupFunction::Execute));
        }
        let mut inputs = Vec::with_capacity(buffers.inputs.len());
        for binding in buffers.inputs {
            same_session(
                &self.session,
                &binding.allocation.session,
                GroupFunction::Execute,
            )?;
            binding.allocation.check(GroupFunction::Execute)?;
            if binding.allocation.device != executable.device {
                return Err(malformed(GroupFunction::Execute));
            }
            inputs.push(binding.repr);
        }
        let mut outputs = Vec::with_capacity(buffers.outputs.len());
        for binding in buffers.outputs {
            same_session(
                &self.session,
                &binding.allocation.session,
                GroupFunction::Execute,
            )?;
            binding.allocation.check(GroupFunction::Execute)?;
            if binding.allocation.device != executable.device {
                return Err(malformed(GroupFunction::Execute));
            }
            outputs.push(binding.repr);
        }
        let dependencies = executable.dependencies.borrow();
        let binding_is_valid = buffers.inputs.iter().chain(buffers.outputs).all(|binding| {
            dependencies.as_ref().is_some_and(|dependencies| {
                dependencies.allocations.iter().any(|bound| {
                    binding_allows(bound, executable.device, binding.repr)
                        && Rc::ptr_eq(&bound.state, &binding.allocation.state)
                        && executable.dependency_is_claimed(bound)
                })
            })
        });
        if !binding_is_valid {
            return Err(malformed(GroupFunction::Execute));
        }
        let offered = outputs
            .iter()
            .try_fold(0_u64, |total, buffer| total.checked_add(buffer.length))
            .ok_or_else(|| malformed(GroupFunction::Execute))?;
        let mut materialized_identity = info.identity;
        materialized_identity.state_read_lease_ids =
            crate::plugin::repr::SliceRepr::of(state_read_leases);
        let materialized_info = crate::plugin::api::ExecuteInfoRepr {
            struct_size: info.struct_size,
            identity: materialized_identity,
            exact_preconditions: crate::plugin::repr::SliceRepr::of(preconditions),
            publication_contracts: crate::plugin::repr::SliceRepr::of(publication_contracts),
            inputs: crate::plugin::repr::SliceRepr::of(&inputs),
            outputs: crate::plugin::repr::SliceRepr::of(&outputs),
        };
        let request = ExecuteRequest::admit(&materialized_info)?;
        executable
            .security
            .unchanged(materialized_info.identity.security)?;
        let expected_digest = crate::plugin::conformance::precondition_digest(preconditions);
        let dedupe = DedupeIdentity::execute(
            &materialized_info,
            state_read_leases,
            preconditions,
            publication_contracts,
            &inputs,
            &outputs,
        )?;
        let event_allocations = inputs
            .iter()
            .chain(outputs.iter())
            .map(|buffer| EventAllocationKey {
                device: executable.device,
                allocation: buffer.allocation,
            })
            .collect::<Vec<_>>();
        let session = Rc::clone(&self.session);
        let _ = admit.lap(crate::hot_trace::Point::SessionExecuteAdmit);
        self.session.call_validate(
            GroupFunction::Execute,
            |adapter| {
                let span = crate::hot_trace::Span::inner();
                session.reserve_event(GroupFunction::Execute)?;
                let answer = adapter.execute(
                    executable.handle,
                    &materialized_info,
                    preconditions,
                    publication_contracts,
                    state_read_leases,
                    ExecutionBuffers::new(&inputs, &outputs),
                );
                span.stop(crate::hot_trace::Point::AdapterExecute);
                answer
            },
            |result| {
                let validate = crate::hot_trace::Span::inner();
                if result.struct_size
                    != std::mem::size_of::<crate::plugin::api::ExecuteResultRepr>()
                    || result.event.is_null()
                    || result.event.generation() != session.generation
                {
                    return Err(malformed(GroupFunction::Execute));
                }
                request.confirm(&result, &expected_digest)?;
                executable.security.unchanged(result.observed_security)?;
                request.confirm_outputs(&result, offered)?;
                let front = ExecuteResultFront {
                    event: EventFront::new(
                        Rc::clone(&session),
                        result.event,
                        EventMetadata {
                            parent: EventParent::Executable(executable.handle),
                            parent_token: Rc::clone(&executable.state),
                            allocations: event_allocations,
                            allocation_tokens: buffers
                                .inputs
                                .iter()
                                .chain(buffers.outputs.iter())
                                .map(|binding| Rc::clone(&binding.allocation.state))
                                .collect(),
                            dedupe: Some(dedupe),
                        },
                        GroupFunction::Execute,
                    )?,
                    observed_submission_intent: result.observed_submission_intent,
                    observed_precondition_digest: result.observed_precondition_digest,
                    observed_security: result.observed_security,
                    output_bytes_written: result.output_bytes_written,
                };
                validate.stop(crate::hot_trace::Point::SessionExecuteValidate);
                Ok(front)
            },
        )
    }
}

pub struct RegisteredHost {
    session: Rc<SessionInner>,
}

impl RegisteredHost {
    pub(crate) fn original_source_registration(&self) -> OriginalSourceRegistrationFrame {
        OriginalSourceRegistrationFrame::for_session(Rc::clone(&self.session))
    }

    pub(crate) fn from_adapter<T: TrustedSessionTransport + 'static>(
        adapter: T,
        generation: u64,
        retention_policy: EventRetentionPolicy,
    ) -> Self {
        Self {
            session: SessionInner::new(Box::new(adapter), generation, retention_policy),
        }
    }

    pub fn split(self) -> (ExecutionFront, ModelPort) {
        (
            ExecutionFront {
                session: Rc::clone(&self.session),
            },
            ModelPort::from_session(self.session),
        )
    }
}

pub struct TrustedExecutionHost {
    session: Rc<SessionInner>,
}

impl TrustedExecutionHost {
    pub fn from_owned(
        adapter: Box<dyn TrustedSessionTransport>,
        generation: u64,
        retention_policy: EventRetentionPolicy,
    ) -> PluginResult<Self> {
        if generation == 0 {
            return Err(malformed(GroupFunction::CloseDevice));
        }
        if adapter.generation() != generation {
            return Err(PluginRefusal::StaleGeneration {
                expected: generation,
                observed: adapter.generation(),
            });
        }
        Ok(Self {
            session: SessionInner::new(adapter, generation, retention_policy),
        })
    }

    pub fn execution(&self) -> ExecutionFront {
        ExecutionFront {
            session: Rc::clone(&self.session),
        }
    }

    /// The typed model port of the same session.
    ///
    /// `RegisteredHost::split` hands a registered plugin's owner both fronts; a trusted host is
    /// the same pair over the same session, and a trusted consumer that can execute but cannot
    /// load a model would have to reach for a second session to do it.
    pub fn model_port(&self) -> ModelPort {
        ModelPort::from_session(Rc::clone(&self.session))
    }

    pub fn shutdown(&self) -> PluginResult<()> {
        let _permit = self.session.enter(GroupFunction::CloseDevice)?;
        if self.session.live_children.get() != 0 || self.session.active_source_rows.get() != 0 {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CloseDevice,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        self.session.fence();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.session
                .adapter
                .try_borrow_mut()
                .map_err(|_| PluginRefusal::PluginRefused {
                    function: GroupFunction::CloseDevice,
                    status: crate::plugin::status::Status::BUSY,
                })
                .and_then(|mut adapter| adapter.shutdown())
        }));
        match outcome {
            Ok(result) => result,
            Err(_) => Err(PluginRefusal::PluginPanicked {
                function: GroupFunction::CloseDevice,
            }),
        }
    }
}

impl<S: std::io::Read + std::io::Write> TrustedSessionTransport
    for crate::plugin::bridge::BridgeClient<S>
{
    fn shutdown(&mut self) -> PluginResult<()> {
        crate::plugin::bridge::BridgeClient::shutdown(self)
    }

    #[cfg(any(test, feature = "fixture"))]
    fn event_record_counts(&self) -> EventRecordCounts {
        crate::plugin::bridge::BridgeClient::event_record_counts(self)
    }
}

pub struct ExecutionResourceOwner {
    execution: ExecutionFront,
    backend: BackendFront,
    device: DeviceFront,
    executable: ExecutableFront,
    input_allocation: AllocationFront,
    output_allocation: AllocationFront,
    progress: CleanupProgress,
}

#[derive(Default)]
struct CleanupProgress {
    executable_unloaded: bool,
    input_freed: bool,
    output_freed: bool,
    device_closed: bool,
    backend_destroyed: bool,
}

struct ExecutionResourceParts {
    execution: ExecutionFront,
    backend: BackendFront,
    device: DeviceFront,
    executable: ExecutableFront,
    input_allocation: AllocationFront,
    output_allocation: AllocationFront,
}

pub struct ResourceOwnerConstructionError {
    refusal: PluginRefusal,
    parts: Box<ExecutionResourceParts>,
}

impl fmt::Debug for ResourceOwnerConstructionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResourceOwnerConstructionError")
            .field("refusal", &self.refusal)
            .finish()
    }
}

impl ResourceOwnerConstructionError {
    pub fn refusal(&self) -> &PluginRefusal {
        &self.refusal
    }

    pub fn into_parts(
        self,
    ) -> (
        ExecutionFront,
        BackendFront,
        DeviceFront,
        ExecutableFront,
        AllocationFront,
        AllocationFront,
    ) {
        let parts = *self.parts;
        (
            parts.execution,
            parts.backend,
            parts.device,
            parts.executable,
            parts.input_allocation,
            parts.output_allocation,
        )
    }
}

pub struct RetainedExecutionOwner {
    refusal: PluginRefusal,
    owner: Box<ExecutionResourceOwner>,
    retryable: bool,
}

impl fmt::Debug for RetainedExecutionOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RetainedExecutionOwner")
            .field("refusal", &self.refusal)
            .field("retryable", &self.retryable)
            .finish()
    }
}

impl RetainedExecutionOwner {
    pub fn refusal(&self) -> &PluginRefusal {
        &self.refusal
    }

    pub fn into_owner(self) -> Result<ExecutionResourceOwner, Self> {
        if self.retryable {
            Ok(*self.owner)
        } else {
            Err(self)
        }
    }

    pub fn retry_close(self) -> Result<(), Self> {
        if !self.retryable {
            return Err(self);
        }
        (*self.owner).close()
    }
}

impl ExecutionResourceOwner {
    pub fn new(
        execution: ExecutionFront,
        backend: BackendFront,
        device: DeviceFront,
        executable: ExecutableFront,
        input_allocation: AllocationFront,
        output_allocation: AllocationFront,
    ) -> Result<Self, ResourceOwnerConstructionError> {
        let admission = execution.session.enter(GroupFunction::Execute);
        let mut refusal = admission.as_ref().err().cloned();
        let invalid = admission.is_err()
            || same_session(&execution.session, &backend.session, GroupFunction::Execute).is_err()
            || same_session(&execution.session, &device.session, GroupFunction::Execute).is_err()
            || same_session(
                &execution.session,
                &executable.session,
                GroupFunction::Execute,
            )
            .is_err()
            || same_session(
                &execution.session,
                &input_allocation.session,
                GroupFunction::Execute,
            )
            .is_err()
            || same_session(
                &execution.session,
                &output_allocation.session,
                GroupFunction::Execute,
            )
            .is_err()
            || backend.handle.is_null()
            || device.handle.is_null()
            || executable.handle.is_null()
            || input_allocation.allocation == 0
            || output_allocation.allocation == 0
            || input_allocation.device != device.handle
            || output_allocation.device != device.handle
            || device.backend != backend.handle
            || backend.security != Some(device.security)
            || executable.device != device.handle
            || executable.security != device.security
            || check_child(&execution.session, &backend.state, GroupFunction::Execute).is_err()
            || check_child(&execution.session, &device.state, GroupFunction::Execute).is_err()
            || check_child(
                &execution.session,
                &executable.state,
                GroupFunction::Execute,
            )
            .is_err()
            || check_child(
                &execution.session,
                &input_allocation.state,
                GroupFunction::Execute,
            )
            .is_err()
            || check_child(
                &execution.session,
                &output_allocation.state,
                GroupFunction::Execute,
            )
            .is_err()
            || executable
                .dependencies
                .borrow()
                .as_ref()
                .is_none_or(|dependencies| {
                    if dependencies.security != executable.security
                        || dependencies.allocations.len() != 2
                    {
                        return true;
                    }
                    match (
                        dependencies.allocations.first(),
                        dependencies.allocations.get(1),
                    ) {
                        (Some(input), Some(output)) => {
                            input.key
                                != EventAllocationKey {
                                    device: input_allocation.device,
                                    allocation: input_allocation.allocation,
                                }
                                || !Rc::ptr_eq(&input.state, &input_allocation.state)
                                || output.key
                                    != EventAllocationKey {
                                        device: output_allocation.device,
                                        allocation: output_allocation.allocation,
                                    }
                                || !Rc::ptr_eq(&output.state, &output_allocation.state)
                                || input.state.get() != ChildState::Live
                                || output.state.get() != ChildState::Live
                        }
                        _ => true,
                    }
                });
        if invalid {
            drop(admission);
            if refusal.is_none() {
                refusal = Some(malformed(GroupFunction::Execute));
            }
            return Err(ResourceOwnerConstructionError {
                refusal: refusal.unwrap_or_else(|| malformed(GroupFunction::Execute)),
                parts: Box::new(ExecutionResourceParts {
                    execution,
                    backend,
                    device,
                    executable,
                    input_allocation,
                    output_allocation,
                }),
            });
        }
        let claim = executable
            .dependencies
            .borrow()
            .as_ref()
            .map(|dependencies| ExecutableOwnerClaim {
                allocations: dependencies.allocations.clone(),
            });
        *executable.owner_claim.borrow_mut() = claim;
        drop(admission);
        Ok(Self {
            execution,
            backend,
            device,
            executable,
            input_allocation,
            output_allocation,
            progress: CleanupProgress::default(),
        })
    }

    pub fn execution(&self) -> &ExecutionFront {
        &self.execution
    }

    pub fn backend(&self) -> &BackendFront {
        &self.backend
    }

    pub fn device(&self) -> &DeviceFront {
        &self.device
    }

    pub fn executable(&self) -> &ExecutableFront {
        &self.executable
    }

    pub fn input_allocation(&self) -> &AllocationFront {
        &self.input_allocation
    }

    pub fn output_allocation(&self) -> &AllocationFront {
        &self.output_allocation
    }

    pub fn close(mut self) -> Result<(), RetainedExecutionOwner> {
        let attempt = |owner: &mut Self| -> PluginResult<()> {
            let allocations = [
                (
                    EventAllocationKey {
                        device: owner.input_allocation.device,
                        allocation: owner.input_allocation.allocation,
                    },
                    Rc::clone(&owner.input_allocation.state),
                ),
                (
                    EventAllocationKey {
                        device: owner.output_allocation.device,
                        allocation: owner.output_allocation.allocation,
                    },
                    Rc::clone(&owner.output_allocation.state),
                ),
            ];
            let events = owner.execution.session.pending_event_fronts_for(
                owner.executable.handle,
                &owner.executable.state,
                &allocations,
            );
            for event in &events {
                if event.state.get() == ChildState::Live {
                    owner.execution.wait_event(event, 0)?;
                }
            }
            if !owner.progress.executable_unloaded {
                owner.execution.unload_region(&owner.executable)?;
                owner.progress.executable_unloaded = true;
            }
            if !owner.progress.input_freed {
                owner.execution.free(&owner.input_allocation)?;
                owner.progress.input_freed = true;
            }
            if !owner.progress.output_freed {
                owner.execution.free(&owner.output_allocation)?;
                owner.progress.output_freed = true;
            }
            if !owner.progress.device_closed {
                owner.execution.close_device(&owner.device)?;
                owner.progress.device_closed = true;
            }
            if !owner.progress.backend_destroyed {
                owner.execution.destroy(&owner.backend)?;
                owner.progress.backend_destroyed = true;
            }
            Ok(())
        };
        match attempt(&mut self) {
            Ok(()) => Ok(()),
            Err(refusal) => Err(RetainedExecutionOwner {
                retryable: !self.execution.session.terminal.get() && !is_uncertain(&refusal),
                refusal,
                owner: Box::new(self),
            }),
        }
    }
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod session_tests;
