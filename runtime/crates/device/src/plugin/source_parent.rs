// =============================================================================
// File: source_parent.rs
// Description: Keeps finite original source rows and their unique synchronous operation loans in one command-owned financial state.
// Example: a source loan reserves its retained site, then a later loan completes native demand on that same row.
// =============================================================================

use super::repr::SourceOperationContext;
use super::session::{
    OriginalSourceRegistrationFrame, OriginalSourceSessionExpectation,
    OriginalSourceSessionRetentionFrame,
};
use super::source_parent_gate::SourceParentRegistrationLease;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

pub(super) mod startup;
pub use startup::{
    OriginalDirectoryCensusCause, OriginalDirectoryCensusObservation, ProcessEntryChannelCause,
    ProcessEntryChannelOutcome, StartupAcquisitionCause, StartupConstruction,
    observe_original_launch_directory, open_original_launch_child,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowPhase {
    Vacant,
    UpperPreparing,
    #[expect(
        dead_code,
        reason = "ADR-0035 native preparation phases (TF-P02-068): the native N-plan/kind6/kind9 producer is not built; these keep the closed wire phase codes 2..6"
    )]
    SourceReady,
    #[expect(
        dead_code,
        reason = "ADR-0035 native preparation phases (TF-P02-068): the native N-plan/kind6/kind9 producer is not built; these keep the closed wire phase codes 2..6"
    )]
    NativePreparing,
    #[expect(
        dead_code,
        reason = "ADR-0035 native preparation phases (TF-P02-068): the native N-plan/kind6/kind9 producer is not built; these keep the closed wire phase codes 2..6"
    )]
    NativePrepared,
    #[expect(
        dead_code,
        reason = "ADR-0035 native preparation phases (TF-P02-068): the native N-plan/kind6/kind9 producer is not built; these keep the closed wire phase codes 2..6"
    )]
    Loading,
    #[expect(
        dead_code,
        reason = "ADR-0035 native preparation phases (TF-P02-068): the native N-plan/kind6/kind9 producer is not built; these keep the closed wire phase codes 2..6"
    )]
    Published,
    Retiring,
    Refused,
}

/// The first typed cause an original source row retained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowCause {
    Reentrant,
    StaleLoan,
    WrongPhase,
    Replay,
    Overflow,
    Policy,
    UnknownDisposal,
    AbandonedOperation,
    Registration,
    Allocation,
    Capacity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Affiliation {
    parent_incarnation: u64,
    row_incarnation: u64,
    source_nonce: u64,
}

struct OriginalSourceRow<B> {
    phase: RowPhase,
    affiliation: Option<Affiliation>,
    active_nonce: Option<u64>,
    next_sequence: u64,
    body: Option<B>,
    session_retention: Option<OriginalSourceSessionRetentionFrame>,
    expected_session: Option<OriginalSourceSessionExpectation>,
    model_begin_reply: Option<Rc<RefCell<Option<super::hosting::SourceModelBeginReply>>>>,
    first_cause: Option<RowCause>,
}

impl<B> OriginalSourceRow<B> {
    const fn initialized() -> Self {
        Self {
            phase: RowPhase::Vacant,
            affiliation: None,
            active_nonce: None,
            next_sequence: 1,
            body: None,
            session_retention: None,
            expected_session: None,
            model_begin_reply: None,
            first_cause: None,
        }
    }

    fn refuse(&mut self, cause: RowCause) -> RowCause {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
        self.phase = RowPhase::Refused;
        self.first_cause.unwrap_or(cause)
    }
}

/// Which financial authority a published parent carries.
///
/// `Unenforced` is the local profile of the proposed 2026-10-03 ADR-0035 amendment: the image
/// carries no launch profile, so no enforced limit E or complete initial S exists. The parent
/// still authenticates every operation's registration, thread, row, nonce, session, device and
/// security, but it admits no funding: every site reservation is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FinancialDomain {
    Unenforced,
}

struct OriginalFinancialState<B> {
    /// The whole original startup construction, retained once by the parent it completed.
    _startup: StartupConstruction,
    domain: FinancialDomain,
    parent_incarnation: u64,
    next_nonce: u64,
    next_row_incarnation: u64,
    rows: Vec<OriginalSourceRow<B>>,
    /// The original body vector's backing, retained whole after its bodies moved into rows.
    _source_body_backing: Option<std::vec::IntoIter<B>>,
}

struct OriginalSharedControlPlan<B> {
    row_count: usize,
    held_body_backing: std::alloc::Layout,
    rows: std::alloc::Layout,
    core: std::alloc::Layout,
    endpoint_cause: std::alloc::Layout,
    registration: std::alloc::Layout,
    model_begin_reply: std::alloc::Layout,
    requested_bytes: u64,
    body: std::marker::PhantomData<fn() -> B>,
}

impl<B> OriginalSharedControlPlan<B> {
    fn for_original_bodies(
        bodies: &[B],
        held_body_backing: std::alloc::Layout,
    ) -> Result<Self, RowCause> {
        if bodies.is_empty() {
            return Err(RowCause::WrongPhase);
        }
        let requests = OriginalSourceControlRequests::requested_geometry::<B>(bodies.len())
            .map_err(|_| RowCause::Overflow)?;
        Ok(Self {
            row_count: requests.row_count,
            held_body_backing,
            rows: requests.rows,
            core: requests.core,
            endpoint_cause: requests.endpoint_cause,
            registration: requests.registration,
            model_begin_reply: requests.model_begin_reply,
            requested_bytes: requests.requested_bytes,
            body: std::marker::PhantomData,
        })
    }
}

struct OriginalParentRowsConstruction<B> {
    original_bodies: Option<Vec<B>>,
    original_body_capacity: Option<usize>,
    original_body_backing: Option<std::alloc::Layout>,
    original_sessions: Option<Vec<OriginalSourceRegistrationFrame>>,
    session_backing_layout: Option<std::alloc::Layout>,
    construction_registration: Option<SourceParentRegistrationLease>,
    sessions_entered: bool,
    sessions_returned: bool,
    body_iterator: Option<std::vec::IntoIter<B>>,
    rows: Vec<OriginalSourceRow<B>>,
    plan: Option<OriginalSharedControlPlan<B>>,
    entered: bool,
    returned: bool,
    actual_capacity: Option<usize>,
    allocator_cause: Option<std::collections::TryReserveError>,
    first_cause: Option<RowCause>,
    initializing: bool,
    completed: bool,
    originating_actor: std::marker::PhantomData<Rc<()>>,
}

impl<B> OriginalParentRowsConstruction<B> {
    fn holding(original_bodies: Vec<B>) -> Self {
        let mut original = Self {
            original_bodies: Some(original_bodies),
            original_body_capacity: None,
            original_body_backing: None,
            original_sessions: None,
            session_backing_layout: None,
            construction_registration: None,
            sessions_entered: false,
            sessions_returned: false,
            body_iterator: None,
            rows: Vec::new(),
            plan: None,
            entered: false,
            returned: false,
            actual_capacity: None,
            allocator_cause: None,
            first_cause: None,
            initializing: false,
            completed: false,
            originating_actor: std::marker::PhantomData,
        };
        let Some(bodies) = original.original_bodies.as_ref() else {
            original.first_cause = Some(RowCause::StaleLoan);
            return original;
        };
        original.original_body_capacity = Some(bodies.capacity());
        match std::alloc::Layout::array::<B>(bodies.capacity()) {
            Ok(layout) => original.original_body_backing = Some(layout),
            Err(_) => original.first_cause = Some(RowCause::Overflow),
        }
        original
    }

    fn retain_original_sessions(
        &mut self,
        original: &mut Option<Vec<OriginalSourceRegistrationFrame>>,
    ) {
        if self.original_sessions.is_some() || self.sessions_entered || self.first_cause.is_some() {
            if self.first_cause.is_none() {
                self.first_cause = Some(RowCause::Replay);
            }
            return;
        }
        self.original_sessions = original.take();
        let Some(sessions) = self.original_sessions.as_ref() else {
            self.first_cause = Some(RowCause::StaleLoan);
            return;
        };
        match std::alloc::Layout::array::<OriginalSourceRegistrationFrame>(sessions.capacity()) {
            Ok(layout) => self.session_backing_layout = Some(layout),
            Err(_) => self.first_cause = Some(RowCause::Overflow),
        }
    }

    fn install_original_sessions(&mut self, registration: &SourceParentRegistrationLease) {
        if self.first_cause.is_some() {
            return;
        }
        if self.sessions_entered {
            self.first_cause = Some(RowCause::Replay);
            return;
        }
        let Some(sessions) = self.original_sessions.as_mut() else {
            self.first_cause = Some(RowCause::WrongPhase);
            return;
        };
        self.construction_registration = Some(registration.clone());
        self.sessions_entered = true;
        for original in sessions {
            original.associate(registration);
            if !original.associated() {
                self.first_cause = Some(RowCause::Registration);
                self.sessions_returned = true;
                return;
            }
        }
        self.sessions_returned = true;
    }

    fn plan_original(&mut self) {
        if self.plan.is_some() || self.first_cause.is_some() || self.entered {
            return;
        }
        let Some(bodies) = self.original_bodies.as_ref() else {
            self.first_cause = Some(RowCause::StaleLoan);
            return;
        };
        let Some(backing) = self.original_body_backing else {
            self.first_cause = Some(RowCause::WrongPhase);
            return;
        };
        if self.original_body_capacity != Some(bodies.capacity()) {
            self.first_cause = Some(RowCause::Capacity);
            return;
        }
        match OriginalSharedControlPlan::for_original_bodies(bodies, backing) {
            Ok(plan) => self.plan = Some(plan),
            Err(cause) => self.first_cause = Some(cause),
        }
    }

    fn reserve_original_rows(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        if self.entered || !self.rows.is_empty() {
            self.first_cause = Some(RowCause::Replay);
            return;
        }
        let Some(plan) = self.plan.as_ref() else {
            self.first_cause = Some(RowCause::WrongPhase);
            return;
        };
        self.entered = true;
        match self.rows.try_reserve_exact(plan.row_count) {
            Ok(()) => self.actual_capacity = Some(self.rows.capacity()),
            Err(cause) => self.allocator_cause = Some(cause),
        }
        self.returned = true;
        if self.allocator_cause.is_some() {
            self.first_cause = Some(RowCause::Allocation);
            return;
        }
        if self.actual_capacity != Some(plan.row_count) {
            self.first_cause = Some(RowCause::Capacity);
        }
    }

    fn initialize_original_rows(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        if self.initializing
            || !self.returned
            || self.allocator_cause.is_some()
            || !self.rows.is_empty()
            || self.body_iterator.is_some()
        {
            self.first_cause = Some(RowCause::WrongPhase);
            return;
        }
        let Some(plan) = self.plan.as_ref() else {
            self.first_cause = Some(RowCause::WrongPhase);
            return;
        };
        let Some(bodies) = self.original_bodies.as_ref() else {
            self.first_cause = Some(RowCause::StaleLoan);
            return;
        };
        if bodies.len() != plan.row_count
            || self.rows.capacity() != plan.row_count
            || self.original_body_capacity != Some(bodies.capacity())
            || self.original_body_backing != Some(plan.held_body_backing)
        {
            self.first_cause = Some(RowCause::Capacity);
            return;
        }
        self.initializing = true;
        for _ in 0..plan.row_count {
            self.rows.push(OriginalSourceRow::initialized());
            let Some(row) = self.rows.last_mut() else {
                self.first_cause = Some(RowCause::Capacity);
                return;
            };
            row.model_begin_reply = Some(Rc::new(RefCell::new(None)));
        }
        let Some(bodies) = self.original_bodies.take() else {
            self.first_cause = Some(RowCause::StaleLoan);
            return;
        };
        self.body_iterator = Some(bodies.into_iter());
        for row in &mut self.rows {
            let Some(body) = self.body_iterator.as_mut().and_then(Iterator::next) else {
                self.first_cause = Some(RowCause::Capacity);
                return;
            };
            row.body = Some(body);
        }
        self.completed = self.rows.len() == plan.row_count;
        if !self.completed {
            self.first_cause = Some(RowCause::Capacity);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalSourceControlRequestRefusal {
    EmptyInvocation,
    Overflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalSourceControlRequestClass {
    PlannedCapacity,
    AlreadyHeldBodies,
}

#[derive(Clone, Copy, Debug)]
pub struct OriginalSourceControlRequests {
    row_count: usize,
    held_body_backing: Option<std::alloc::Layout>,
    classification: OriginalSourceControlRequestClass,
    rows: std::alloc::Layout,
    core: std::alloc::Layout,
    endpoint_cause: std::alloc::Layout,
    registration: std::alloc::Layout,
    model_begin_reply: std::alloc::Layout,
    requested_bytes: u64,
}

impl OriginalSourceControlRequests {
    pub fn for_original_invocation<B>(
        argv: &[std::ffi::OsString],
    ) -> Result<Self, OriginalSourceControlRequestRefusal> {
        if argv.is_empty() {
            return Err(OriginalSourceControlRequestRefusal::EmptyInvocation);
        }
        Self::requested_geometry::<B>(argv.len())
    }

    fn requested_geometry<B>(
        row_count: usize,
    ) -> Result<Self, OriginalSourceControlRequestRefusal> {
        let rows = std::alloc::Layout::array::<OriginalSourceRow<B>>(row_count)
            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?;
        let header = std::alloc::Layout::array::<Cell<usize>>(2)
            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?;
        let header = std::alloc::Layout::from_size_align(header.size(), header.align().max(2))
            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?;
        let (core, _) = header
            .extend(std::alloc::Layout::new::<RefCell<OriginalFinancialState<B>>>())
            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?;
        let core = core.pad_to_align();
        let (endpoint_cause, _) = header
            .extend(std::alloc::Layout::new::<Cell<Option<RowCause>>>())
            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?;
        let endpoint_cause = endpoint_cause.pad_to_align();
        let (model_begin_reply, _) = header
            .extend(std::alloc::Layout::new::<
                RefCell<Option<super::hosting::SourceModelBeginReply>>,
            >())
            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?;
        let model_begin_reply = model_begin_reply.pad_to_align();
        let registration = SourceParentRegistrationLease::requested_allocation_layout()
            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?;
        let mut requested_bytes = 0_u64;
        for layout in [rows, core, endpoint_cause, registration] {
            requested_bytes = requested_bytes
                .checked_add(
                    u64::try_from(layout.size())
                        .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?,
                )
                .ok_or(OriginalSourceControlRequestRefusal::Overflow)?;
        }
        requested_bytes = requested_bytes
            .checked_add(
                u64::try_from(model_begin_reply.size())
                    .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?
                    .checked_mul(
                        u64::try_from(row_count)
                            .map_err(|_| OriginalSourceControlRequestRefusal::Overflow)?,
                    )
                    .ok_or(OriginalSourceControlRequestRefusal::Overflow)?,
            )
            .ok_or(OriginalSourceControlRequestRefusal::Overflow)?;
        Ok(Self {
            row_count,
            held_body_backing: None,
            classification: OriginalSourceControlRequestClass::PlannedCapacity,
            rows,
            core,
            endpoint_cause,
            registration,
            model_begin_reply,
            requested_bytes,
        })
    }

    pub fn classification(&self) -> OriginalSourceControlRequestClass {
        self.classification
    }

    pub fn requested_bytes(&self) -> u64 {
        self.requested_bytes
    }

    pub fn held_body_backing(&self) -> Option<std::alloc::Layout> {
        self.held_body_backing
    }

    pub fn row_count(&self) -> usize {
        self.row_count
    }

    pub fn rows_layout(&self) -> std::alloc::Layout {
        self.rows
    }

    pub fn core_layout(&self) -> std::alloc::Layout {
        self.core
    }

    pub fn endpoint_cause_layout(&self) -> std::alloc::Layout {
        self.endpoint_cause
    }

    pub fn registration_layout(&self) -> std::alloc::Layout {
        self.registration
    }

    pub fn model_begin_reply_layout(&self) -> std::alloc::Layout {
        self.model_begin_reply
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OriginalParentConstructionCause {
    Startup,
    Rows,
    /// The start presented a launch profile, but no enforced issuer exists to complete it.
    EnforcedIssuerAbsent,
    Thread,
    Incarnation,
    Registration,
    Session,
}

pub struct OriginalSourceParentConstruction<B> {
    startup: StartupConstruction,
    rows: OriginalParentRowsConstruction<B>,
    parent: Option<OriginalSourceParent<B>>,
    first_cause: Option<OriginalParentConstructionCause>,
    first_gate_cause: Option<super::source_parent_gate::SourceGateRefusal>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl<B> OriginalSourceParentConstruction<B> {
    pub fn holding(startup: StartupConstruction, original_bodies: Vec<B>) -> Self {
        let rows = OriginalParentRowsConstruction::holding(original_bodies);
        let first_cause =
            if startup.acquisition_cause().is_some() && !startup.launch_profile_absent() {
                Some(OriginalParentConstructionCause::Startup)
            } else {
                rows.first_cause
                    .map(|_| OriginalParentConstructionCause::Rows)
            };
        Self {
            startup,
            rows,
            parent: None,
            first_cause,
            first_gate_cause: None,
            panic: None,
        }
    }

    pub fn startup(&self) -> &StartupConstruction {
        &self.startup
    }

    pub fn cause(&self) -> Option<OriginalParentConstructionCause> {
        self.first_cause
    }

    pub fn gate_cause(&self) -> Option<super::source_parent_gate::SourceGateRefusal> {
        self.first_gate_cause
    }

    pub fn row_cause(&self) -> Option<RowCause> {
        self.rows.first_cause
    }

    pub fn panic(&self) -> Option<crate::plugin::RetainedPanicView<'_>> {
        self.panic
            .as_deref()
            .map(crate::plugin::RetainedPanicView::new)
    }

    pub fn plan_original_controls(&mut self) {
        if self.first_cause.is_some() {
            return;
        }
        if self.parent.is_some() {
            self.first_cause = Some(OriginalParentConstructionCause::Rows);
            if self.rows.first_cause.is_none() {
                self.rows.first_cause = Some(RowCause::Replay);
            }
            return;
        }
        self.rows.plan_original();
        if self.rows.first_cause.is_some() {
            self.first_cause = Some(OriginalParentConstructionCause::Rows);
        }
    }

    pub fn original_control_requests(&self) -> Option<OriginalSourceControlRequests> {
        if self.first_cause.is_some() {
            return None;
        }
        let plan = self.rows.plan.as_ref()?;
        Some(OriginalSourceControlRequests {
            row_count: plan.row_count,
            held_body_backing: Some(plan.held_body_backing),
            classification: OriginalSourceControlRequestClass::AlreadyHeldBodies,
            rows: plan.rows,
            core: plan.core,
            endpoint_cause: plan.endpoint_cause,
            registration: plan.registration,
            model_begin_reply: plan.model_begin_reply,
            requested_bytes: plan.requested_bytes,
        })
    }

    /// Completes the unenforced local parent over `port`'s session (proposed 2026-10-03
    /// amendment): plans and initializes the finite rows, observes the controller thread, retains
    /// an unpublished registration and associates the session with it. The parent is not yet
    /// published; [`OriginalSourceParent::publish`] does that LAST.
    ///
    /// On refusal the whole construction comes back with its first cause, including every row,
    /// body, registration and session frame it had already retained.
    pub fn complete_unenforced(
        mut self,
        port: &super::session::ModelPort,
    ) -> Result<OriginalSourceParent<B>, Box<Self>> {
        let completed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.complete_original(port)
        }));
        match completed {
            Ok(Ok(registration)) => self.into_parent(registration),
            Ok(Err(())) => Err(Box::new(self)),
            Err(payload) => {
                self.panic = Some(payload);
                if self.first_cause.is_none() {
                    self.first_cause = Some(OriginalParentConstructionCause::Rows);
                }
                Err(Box::new(self))
            }
        }
    }

    fn refuse(&mut self, cause: OriginalParentConstructionCause) {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
    }

    fn complete_original(
        &mut self,
        port: &super::session::ModelPort,
    ) -> Result<SourceParentRegistrationLease, ()> {
        if self.first_cause.is_some() {
            return Err(());
        }
        if !self.startup.launch_profile_absent() {
            self.refuse(OriginalParentConstructionCause::EnforcedIssuerAbsent);
            return Err(());
        }
        if self.parent.is_some() || self.rows.entered {
            self.refuse(OriginalParentConstructionCause::Rows);
            return Err(());
        }
        if self.rows.plan.is_none() {
            self.rows.plan_original();
        }
        self.rows.reserve_original_rows();
        self.rows.initialize_original_rows();
        if self.rows.first_cause.is_some() || !self.rows.completed {
            self.refuse(OriginalParentConstructionCause::Rows);
            return Err(());
        }
        let mut thread = super::source_parent_gate::SourceThreadObservation::prepare();
        if let Err(cause) = thread.observe() {
            self.first_gate_cause = Some(cause);
            self.refuse(OriginalParentConstructionCause::Thread);
            return Err(());
        }
        let Some(incarnation) = next_parent_incarnation() else {
            self.refuse(OriginalParentConstructionCause::Incarnation);
            return Err(());
        };
        let registration = match SourceParentRegistrationLease::retain_unpublished(
            incarnation,
            incarnation,
            port.transport_incarnation(),
            &thread,
        ) {
            Ok(registration) => registration,
            Err(cause) => {
                self.first_gate_cause = Some(cause);
                self.refuse(OriginalParentConstructionCause::Registration);
                return Err(());
            }
        };
        let mut sessions = Vec::new();
        if sessions.try_reserve_exact(1).is_err() {
            self.rows.first_cause = Some(RowCause::Allocation);
            self.refuse(OriginalParentConstructionCause::Rows);
            return Err(());
        }
        sessions.push(port.original_source_registration());
        self.rows.retain_original_sessions(&mut Some(sessions));
        self.rows.install_original_sessions(&registration);
        if self.rows.first_cause.is_some() || !self.rows.sessions_returned {
            self.first_gate_cause = registration.first_cause();
            self.refuse(OriginalParentConstructionCause::Session);
            return Err(());
        }
        Ok(registration)
    }

    fn into_parent(
        mut self,
        registration: SourceParentRegistrationLease,
    ) -> Result<OriginalSourceParent<B>, Box<Self>> {
        let incarnation = registration
            .installation_context()
            .map(|context| context.parent_incarnation);
        let (Ok(parent_incarnation), Some(sessions)) =
            (incarnation, self.rows.original_sessions.take())
        else {
            self.refuse(OriginalParentConstructionCause::Registration);
            return Err(Box::new(self));
        };
        let rows = std::mem::take(&mut self.rows.rows);
        let state = OriginalFinancialState {
            _startup: self.startup,
            domain: FinancialDomain::Unenforced,
            parent_incarnation,
            next_nonce: 1,
            next_row_incarnation: 1,
            rows,
            _source_body_backing: self.rows.body_iterator.take(),
        };
        Ok(OriginalSourceParent {
            registration,
            core: Rc::new(RefCell::new(state)),
            endpoint_first_cause: Rc::new(Cell::new(None)),
            sessions: RefCell::new(sessions),
        })
    }
}

fn next_parent_incarnation() -> Option<u64> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
        (current != 0 && current != u64::MAX).then(|| current + 1)
    })
    .ok()
}

/// Why an original source operation, installation or row transition was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceOperationRefusal {
    Gate(super::source_parent_gate::SourceGateRefusal),
    Row(RowCause),
    /// The session association, expected session or row retention was refused.
    Session,
    /// A native endpoint installation did not complete.
    Installation,
}

impl std::fmt::Display for SourceOperationRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gate(cause) => write!(formatter, "the source-parent gate refused: {cause:?}"),
            Self::Row(cause) => write!(formatter, "the original source row refused: {cause:?}"),
            Self::Session => formatter.write_str("the original source session was refused"),
            Self::Installation => {
                formatter.write_str("the native source-parent installation did not complete")
            }
        }
    }
}

impl std::error::Error for SourceOperationRefusal {}

/// The command-owned source parent: one finite bank of original rows, one registration gate and
/// the session frames that associate and install it.
pub struct OriginalSourceParent<B> {
    registration: SourceParentRegistrationLease,
    core: Rc<RefCell<OriginalFinancialState<B>>>,
    endpoint_first_cause: Rc<Cell<Option<RowCause>>>,
    sessions: RefCell<Vec<OriginalSourceRegistrationFrame>>,
}

/// Retains one original row, registration and operation nonce until its actual operation ends.
pub struct SourceOperationLoan<B> {
    registration: SourceParentRegistrationLease,
    core: Rc<RefCell<OriginalFinancialState<B>>>,
    endpoint_first_cause: Rc<Cell<Option<RowCause>>>,
    row: usize,
    row_id: u64,
    model_begin_reply: Rc<RefCell<Option<super::hosting::SourceModelBeginReply>>>,
    affiliation: Affiliation,
    operation_nonce: u64,
    callback: RefCell<super::source_parent_gate::OriginalSourceCallback>,
    finished: bool,
}

fn retain_endpoint_cause(
    registration: &SourceParentRegistrationLease,
    retained: &Cell<Option<RowCause>>,
    cause: RowCause,
) -> RowCause {
    registration.fence();
    if let Some(original) = retained.get() {
        return original;
    }
    retained.set(Some(cause));
    cause
}

impl<B> OriginalSourceParent<B> {
    /// Lends this original parent's installation context for test worker bootstrap.
    #[cfg(feature = "fixture")]
    pub fn fixture_installation_context(
        &self,
    ) -> Result<super::repr::SourceOperationContext, super::source_parent_gate::SourceGateRefusal>
    {
        self.registration.installation_context()
    }

    /// Installs this parent's endpoint on one device of the associated session, BEFORE
    /// publication. The frame that entered the native installation stays retained by the parent
    /// whatever the native answer was.
    pub fn install_device(
        &self,
        port: &super::session::ModelPort,
        device: &super::session::DeviceFront,
    ) -> Result<(), SourceOperationRefusal> {
        if let Some(cause) = self.endpoint_first_cause.get() {
            self.registration.fence();
            return Err(SourceOperationRefusal::Row(cause));
        }
        let mut sessions = self.sessions.try_borrow_mut().map_err(|_| {
            SourceOperationRefusal::Row(retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Reentrant,
            ))
        })?;
        if sessions.try_reserve(1).is_err() {
            return Err(SourceOperationRefusal::Row(retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Allocation,
            )));
        }
        sessions.push(port.original_source_registration());
        let original = sessions
            .last_mut()
            .ok_or(SourceOperationRefusal::Row(RowCause::Capacity))?;
        original.attach_associated(&self.registration);
        let endpoint = match self.registration.installer_endpoint() {
            Ok(endpoint) => endpoint,
            Err(cause) => {
                self.registration.fence();
                return Err(SourceOperationRefusal::Gate(cause));
            }
        };
        original.install(device, endpoint);
        if !original.completed() {
            self.registration.fence();
            return Err(SourceOperationRefusal::Installation);
        }
        Ok(())
    }

    /// Publishes the registration LAST: only after the session association and every entered
    /// native installation completed, with no operation active, and — for an in-process session —
    /// only when every device in `devices` (each device the caller opened for this parent) holds a
    /// completed installation of this parent's endpoint. A worker-hosted session publishes without
    /// installations: its worker side is not built, and its installation is refused before it is
    /// sent (the stated exception of the unenforced local profile).
    pub fn publish(
        &self,
        port: &super::session::ModelPort,
        devices: &[&super::session::DeviceFront],
    ) -> Result<(), SourceOperationRefusal> {
        if let Some(cause) = self.endpoint_first_cause.get() {
            self.registration.fence();
            return Err(SourceOperationRefusal::Row(cause));
        }
        let complete = {
            let sessions = self.sessions.try_borrow().map_err(|_| {
                SourceOperationRefusal::Row(retain_endpoint_cause(
                    &self.registration,
                    &self.endpoint_first_cause,
                    RowCause::Reentrant,
                ))
            })?;
            let mut frames = sessions.iter();
            let associated = frames
                .next()
                .is_some_and(|association| association.associated());
            let installations: Vec<_> = frames.collect();
            associated
                && installations
                    .iter()
                    .all(|installation| installation.completed())
                && (port.hosting() != super::hosting::HostingMode::InProcess
                    || devices.iter().all(|device| {
                        installations
                            .iter()
                            .any(|installation| installation.installed_on(device))
                    }))
        };
        if !complete {
            self.registration.fence();
            return Err(SourceOperationRefusal::Session);
        }
        self.registration
            .publish()
            .map_err(SourceOperationRefusal::Gate)
    }

    /// Admits a vacant row for one model on `device`: the row takes its incarnation and enters
    /// `UpperPreparing`, then a first loan retains the exact expected session/device/security and
    /// the session's source-row count for that device.
    pub fn admit_row(
        &self,
        row: usize,
        port: &super::session::ModelPort,
        device: &super::session::DeviceFront,
        security: super::repr::SecurityEnvelope,
    ) -> Result<(), SourceOperationRefusal> {
        self.registration
            .check_issuance()
            .map_err(SourceOperationRefusal::Gate)?;
        if port.hosting() == super::hosting::HostingMode::InProcess {
            let installed = self
                .sessions
                .try_borrow()
                .map_err(|_| SourceOperationRefusal::Row(RowCause::Reentrant))?
                .iter()
                .skip(1)
                .any(|installation| installation.installed_on(device));
            if !installed {
                return Err(SourceOperationRefusal::Installation);
            }
        }
        {
            let mut bank = self.core.try_borrow_mut().map_err(|_| {
                SourceOperationRefusal::Row(retain_endpoint_cause(
                    &self.registration,
                    &self.endpoint_first_cause,
                    RowCause::Reentrant,
                ))
            })?;
            let parent_incarnation = bank.parent_incarnation;
            let row_incarnation = bank.next_row_incarnation;
            let next_row_incarnation = row_incarnation
                .checked_add(1)
                .filter(|_| row_incarnation != 0)
                .ok_or(SourceOperationRefusal::Row(RowCause::Overflow))?;
            let original = bank
                .rows
                .get_mut(row)
                .ok_or(SourceOperationRefusal::Row(RowCause::StaleLoan))?;
            if original.phase != RowPhase::Vacant
                || original.affiliation.is_some()
                || original.body.is_none()
            {
                return Err(SourceOperationRefusal::Row(
                    original.refuse(RowCause::WrongPhase),
                ));
            }
            original.affiliation = Some(Affiliation {
                parent_incarnation,
                row_incarnation,
                source_nonce: 0,
            });
            original.phase = RowPhase::UpperPreparing;
            bank.next_row_incarnation = next_row_incarnation;
        }
        let loan = self
            .issue_existing_row(row)
            .map_err(SourceOperationRefusal::Row)?;
        let mut expected = Some(
            port.expected_original_source_session(device, security)
                .map_err(|_| SourceOperationRefusal::Session)?,
        );
        loan.retain_expected_session(1, &mut expected)
            .map_err(SourceOperationRefusal::Row)?;
        let mut retention = super::session::OriginalSourceSessionRetentionFrame::prepare();
        port.retain_original_source_session(&mut retention, device);
        if retention.cause().is_some() {
            drop(loan);
            return Err(SourceOperationRefusal::Session);
        }
        loan.bind_original_session(2, &mut Some(retention))
            .map_err(SourceOperationRefusal::Row)?;
        loan.finish(3)
            .map_err(|_| SourceOperationRefusal::Row(RowCause::UnknownDisposal))
    }

    /// Issues a fresh, unique operation loan on an admitted row.
    pub fn issue(&self, row: usize) -> Result<SourceOperationLoan<B>, SourceOperationRefusal> {
        self.issue_existing_row(row)
            .map_err(SourceOperationRefusal::Row)
    }

    /// Runs one synchronous operation under a fresh loan on `row` and settles the loan after it.
    ///
    /// The outer refusal means nothing ran. The inner one is the loan's settlement: an operation
    /// that left a first cause on its row cannot settle, and its abandoned loan fences the gate.
    pub fn with_operation<R>(
        &self,
        row: usize,
        operation: impl FnOnce(&super::source_parent_gate::CurrentSourceOperation<'_, B>) -> R,
    ) -> Result<(R, Result<(), SourceOperationRefusal>), SourceOperationRefusal> {
        let loan = self.issue(row)?;
        let answer = {
            let current = loan.current().map_err(SourceOperationRefusal::Gate)?;
            operation(&current)
        };
        let settled = loan
            .settle()
            .map_err(|_| SourceOperationRefusal::Row(RowCause::UnknownDisposal));
        Ok((answer, settled))
    }

    /// Retires an admitted row after the caller's actual model and workspace release: the row
    /// must hold no pending or held occupancy, and it gives back its session and device
    /// source-row count, so the device can close. The row is never admitted again.
    pub fn retire_row(&self, row: usize) -> Result<(), SourceOperationRefusal> {
        let loan = self.issue(row)?;
        loan.with_original(1, |bank, index| {
            let original = bank.rows.get_mut(index).ok_or(RowCause::StaleLoan)?;
            if original.phase != RowPhase::UpperPreparing {
                return Err(original.refuse(RowCause::WrongPhase));
            }
            let released = original
                .session_retention
                .as_mut()
                .is_some_and(OriginalSourceSessionRetentionFrame::release);
            if !released {
                return Err(original.refuse(RowCause::UnknownDisposal));
            }
            original.session_retention = None;
            original.expected_session = None;
            original.phase = RowPhase::Retiring;
            Ok(())
        })
        .map_err(SourceOperationRefusal::Row)?;
        loan.finish(2)
            .map_err(|_| SourceOperationRefusal::Row(RowCause::UnknownDisposal))
    }

    fn issue_existing_row(&self, row: usize) -> Result<SourceOperationLoan<B>, RowCause> {
        if let Some(cause) = self.endpoint_first_cause.get() {
            self.registration.fence();
            return Err(cause);
        }
        if self.registration.check_issuance().is_err() {
            return Err(retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Registration,
            ));
        }
        let mut bank = self.core.try_borrow_mut().map_err(|_| {
            retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Reentrant,
            )
        })?;
        let nonce = bank.next_nonce;
        if nonce == 0 || nonce == u64::MAX || bank.parent_incarnation == 0 {
            return Err(RowCause::Overflow);
        }
        let row_id = u64::try_from(row)
            .ok()
            .and_then(|index| index.checked_add(1))
            .ok_or(RowCause::Overflow)?;
        let next_nonce = nonce.checked_add(1).ok_or(RowCause::Overflow)?;
        let parent_incarnation = bank.parent_incarnation;
        let original = bank.rows.get_mut(row).ok_or(RowCause::StaleLoan)?;
        let affiliation = original.affiliation.ok_or(RowCause::StaleLoan)?;
        if original.active_nonce.is_some()
            || affiliation.parent_incarnation != parent_incarnation
            || original.phase == RowPhase::Refused
        {
            return Err(original.refuse(RowCause::StaleLoan));
        }
        let model_begin_reply = original
            .model_begin_reply
            .as_ref()
            .map(Rc::clone)
            .ok_or_else(|| original.refuse(RowCause::WrongPhase))?;
        original.active_nonce = Some(nonce);
        original.next_sequence = 1;
        bank.next_nonce = next_nonce;
        drop(bank);
        let registration = self.registration.clone();
        if registration
            .set_active_original(row_id, affiliation.row_incarnation, nonce)
            .is_err()
        {
            registration.fence();
            if let Ok(mut bank) = self.core.try_borrow_mut() {
                if let Some(original) = bank.rows.get_mut(row) {
                    original.refuse(RowCause::Registration);
                }
            } else if self.endpoint_first_cause.get().is_none() {
                self.endpoint_first_cause.set(Some(RowCause::Registration));
            }
            return Err(RowCause::Registration);
        }
        Ok(SourceOperationLoan {
            registration,
            core: Rc::clone(&self.core),
            endpoint_first_cause: Rc::clone(&self.endpoint_first_cause),
            row,
            row_id,
            model_begin_reply,
            affiliation,
            operation_nonce: nonce,
            callback: RefCell::new(super::source_parent_gate::OriginalSourceCallback::holding()),
            finished: false,
        })
    }
}

impl<B> SourceOperationLoan<B> {
    /// Validates this loan against its registration on the current thread and lends it to one
    /// prepared model operation.
    pub fn current(
        &self,
    ) -> Result<
        super::source_parent_gate::CurrentSourceOperation<'_, B>,
        super::source_parent_gate::SourceGateRefusal,
    > {
        let mut observation = super::source_parent_gate::SourceThreadObservation::prepare();
        self.registration
            .validate_current_operation(self, &self.context(), &mut observation)
    }

    /// Ends this loan's operation at its row's current sequence. A row with a first cause or a
    /// pending site cannot settle: the loan comes back, and dropping it fences the gate.
    pub fn settle(self) -> Result<(), Box<Self>> {
        let sequence = match self.core.try_borrow() {
            Ok(bank) => bank.rows.get(self.row).map(|row| row.next_sequence),
            Err(_) => None,
        };
        match sequence {
            Some(sequence) => self.finish(sequence),
            None => Err(Box::new(self)),
        }
    }

    pub(super) fn validate_registered_context(
        &self,
        registration: &SourceParentRegistrationLease,
        context: &SourceOperationContext,
    ) -> Result<(), super::source_parent_gate::SourceGateRefusal> {
        use super::source_parent_gate::SourceGateRefusal;
        if let Some(cause) = self.endpoint_first_cause.get() {
            retain_endpoint_cause(&self.registration, &self.endpoint_first_cause, cause);
            return Err(SourceGateRefusal::RetainingFirstCause);
        }
        if !self.registration.same_registration(registration) || self.context() != *context {
            return Err(SourceGateRefusal::WrongRegistration);
        }
        let mut bank = self.core.try_borrow_mut().map_err(|_| {
            retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Reentrant,
            );
            SourceGateRefusal::Reentrant
        })?;
        let row = bank
            .rows
            .get_mut(self.row)
            .ok_or(SourceGateRefusal::StaleLoan)?;
        if self.finished
            || row.affiliation != Some(self.affiliation)
            || row.active_nonce != Some(self.operation_nonce)
            || row.body.is_none()
        {
            row.refuse(RowCause::StaleLoan);
            self.registration.fence();
            return Err(SourceGateRefusal::StaleLoan);
        }
        if row.first_cause.is_some() {
            self.registration.fence();
            return Err(SourceGateRefusal::RetainingFirstCause);
        }
        Ok(())
    }

    pub(crate) fn borrow_model_begin_reply(
        &self,
    ) -> Result<
        std::cell::RefMut<'_, Option<super::hosting::SourceModelBeginReply>>,
        super::source_parent_gate::SourceGateRefusal,
    > {
        use super::source_parent_gate::SourceGateRefusal;
        self.validate_registered_context(&self.registration, &self.context())?;
        let retained = self.model_begin_reply.try_borrow_mut().map_err(|_| {
            retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Reentrant,
            );
            SourceGateRefusal::Reentrant
        })?;
        if retained.is_some() {
            retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Replay,
            );
            return Err(SourceGateRefusal::RetainingFirstCause);
        }
        Ok(retained)
    }

    pub(crate) fn validate_expected_session(
        &self,
        session: &Rc<super::session::SessionInner>,
        device: super::repr::DeviceHandle,
        security: super::repr::SecurityEnvelope,
    ) -> Result<(), super::source_parent_gate::SourceGateRefusal> {
        use super::source_parent_gate::SourceGateRefusal;
        self.validate_registered_context(&self.registration, &self.context())?;
        let mut bank = self.core.try_borrow_mut().map_err(|_| {
            retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Reentrant,
            );
            SourceGateRefusal::Reentrant
        })?;
        let row = bank
            .rows
            .get_mut(self.row)
            .ok_or(SourceGateRefusal::StaleLoan)?;
        let matches = row.expected_session.as_ref().is_some_and(|expected| {
            expected.matches_registration(&self.registration)
                && expected.matches_session(session, device, security)
        }) && row
            .session_retention
            .as_ref()
            .is_some_and(|retained| retained.completed());
        if !matches {
            row.refuse(RowCause::Registration);
            self.registration.fence();
            return Err(SourceGateRefusal::WrongRegistration);
        }
        Ok(())
    }

    fn context(&self) -> SourceOperationContext {
        self.registration.context_for_active_original(
            self.row_id,
            self.affiliation.row_incarnation,
            self.operation_nonce,
        )
    }

    fn with_original<R>(
        &self,
        sequence: u64,
        operation: impl FnOnce(&mut OriginalFinancialState<B>, usize) -> Result<R, RowCause>,
    ) -> Result<R, RowCause> {
        if let Some(cause) = self.endpoint_first_cause.get() {
            self.registration.fence();
            return Err(cause);
        }
        if self.registration.check_issuance().is_err() {
            return Err(retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Registration,
            ));
        }
        let mut bank = self.core.try_borrow_mut().map_err(|_| {
            retain_endpoint_cause(
                &self.registration,
                &self.endpoint_first_cause,
                RowCause::Reentrant,
            )
        })?;
        let row = bank.rows.get_mut(self.row).ok_or(RowCause::StaleLoan)?;
        if self.finished
            || row.affiliation != Some(self.affiliation)
            || row.active_nonce != Some(self.operation_nonce)
        {
            return Err(row.refuse(RowCause::StaleLoan));
        }
        if let Some(cause) = row.first_cause {
            self.registration.fence();
            return Err(cause);
        }
        if sequence != row.next_sequence {
            return Err(row.refuse(RowCause::Replay));
        }
        let next = sequence
            .checked_add(1)
            .ok_or_else(|| row.refuse(RowCause::Overflow))?;
        row.next_sequence = next;
        operation(&mut bank, self.row)
    }

    fn retain_expected_session(
        &self,
        sequence: u64,
        expected: &mut Option<OriginalSourceSessionExpectation>,
    ) -> Result<(), RowCause> {
        self.with_original(sequence, |bank, index| {
            let row = bank.rows.get_mut(index).ok_or(RowCause::StaleLoan)?;
            if row.phase != RowPhase::UpperPreparing || row.body.is_none() {
                return Err(row.refuse(RowCause::WrongPhase));
            }
            if row.expected_session.is_some() || expected.is_none() {
                return Err(row.refuse(RowCause::Replay));
            }
            row.expected_session = expected.take();
            if !row
                .expected_session
                .as_ref()
                .is_some_and(|original| original.matches_registration(&self.registration))
            {
                self.registration.fence();
                return Err(row.refuse(RowCause::Registration));
            }
            Ok(())
        })
    }

    fn bind_original_session(
        &self,
        sequence: u64,
        original: &mut Option<OriginalSourceSessionRetentionFrame>,
    ) -> Result<(), RowCause> {
        self.with_original(sequence, |bank, index| {
            let row = bank.rows.get_mut(index).ok_or(RowCause::StaleLoan)?;
            if row.phase != RowPhase::UpperPreparing || row.body.is_none() {
                return Err(row.refuse(RowCause::WrongPhase));
            }
            if row.session_retention.is_some() || original.is_none() {
                return Err(row.refuse(RowCause::Replay));
            }
            row.session_retention = original.take();
            let affiliated = match (
                row.session_retention.as_mut(),
                row.expected_session.as_ref(),
            ) {
                (Some(original), Some(expected)) => {
                    expected.matches_registration(&self.registration)
                        && original.check_expected(expected)
                        && original.completed()
                }
                _ => false,
            };
            if !affiliated {
                self.registration.fence();
                return Err(row.refuse(RowCause::Registration));
            }
            Ok(())
        })
    }

    fn finish(mut self, sequence: u64) -> Result<(), Box<Self>> {
        if self
            .callback
            .try_borrow()
            .map_or(true, |callback| callback.retains_cause())
        {
            return Err(Box::new(self));
        }
        let result = self.with_original(sequence, |bank, index| {
            let row = bank.rows.get_mut(index).ok_or(RowCause::StaleLoan)?;
            if row.first_cause.is_some() {
                return Err(RowCause::UnknownDisposal);
            }
            if self
                .registration
                .clear_active_original(self.operation_nonce)
                .is_err()
            {
                self.registration.fence();
                if self.endpoint_first_cause.get().is_none() {
                    self.endpoint_first_cause.set(Some(RowCause::Registration));
                }
                return Err(row.refuse(RowCause::Registration));
            }
            row.active_nonce = None;
            Ok(())
        });
        if result.is_err() {
            return Err(Box::new(self));
        }
        self.finished = true;
        Ok(())
    }
}

impl<B> Drop for SourceOperationLoan<B> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.registration.fence();
        match self.core.try_borrow_mut() {
            Ok(mut bank) => {
                if let Some(row) = bank.rows.get_mut(self.row)
                    && row.affiliation == Some(self.affiliation)
                    && row.active_nonce == Some(self.operation_nonce)
                {
                    row.refuse(RowCause::AbandonedOperation);
                }
            }
            Err(_) => {
                if self.endpoint_first_cause.get().is_none() {
                    self.endpoint_first_cause.set(Some(RowCause::Reentrant));
                }
            }
        }
    }
}

/// The parent's local actor for one active loan: what the installed endpoint reaches while a
/// native model entry runs under that loan on the originating thread.
pub(super) struct OriginalLoanActor<'a, B> {
    loan: &'a SourceOperationLoan<B>,
    context: SourceOperationContext,
}

impl<B> SourceOperationLoan<B> {
    pub(super) fn local_actor(&self) -> OriginalLoanActor<'_, B> {
        OriginalLoanActor {
            loan: self,
            context: self.context(),
        }
    }

    pub(super) fn callback(&self) -> &RefCell<super::source_parent_gate::OriginalSourceCallback> {
        &self.callback
    }

    fn phase_code(&self) -> u32 {
        let phase = self
            .core
            .try_borrow()
            .ok()
            .and_then(|bank| bank.rows.get(self.row).map(|row| row.phase));
        match phase {
            Some(RowPhase::Vacant) => 0,
            Some(RowPhase::UpperPreparing) => 1,
            Some(RowPhase::SourceReady) => 2,
            Some(RowPhase::NativePreparing) => 3,
            Some(RowPhase::NativePrepared) => 4,
            Some(RowPhase::Loading) => 5,
            Some(RowPhase::Published) => 6,
            Some(RowPhase::Retiring) => 7,
            Some(RowPhase::Refused) | None => 8,
        }
    }
}

impl<B> super::source_parent_gate::OriginalSourceOperationActor for OriginalLoanActor<'_, B> {
    fn context(&self) -> &SourceOperationContext {
        &self.context
    }

    fn validate_original(&self) -> Result<(), super::source_parent_gate::SourceGateRefusal> {
        self.loan
            .validate_registered_context(&self.loan.registration, &self.context)
    }

    /// The unenforced parent retains no site plan, native observation, native plan or receipt
    /// for any closed operation kind, so no request can name a retained owner: each admitted
    /// request consumes its exact sequence and is refused with `Policy` as its row's first cause.
    /// A sequence other than the row's next one is refused as a replay.
    fn transact(
        &self,
        request: &super::repr::SourceParentRequest,
        reply: &mut super::repr::SourceParentReply,
    ) -> super::status::Status {
        let _ = self.loan.with_original(request.sequence, |bank, index| {
            let cause = match bank.domain {
                FinancialDomain::Unenforced => RowCause::Policy,
            };
            let row = bank.rows.get_mut(index).ok_or(RowCause::StaleLoan)?;
            Err::<(), RowCause>(row.refuse(cause))
        });
        self.loan.registration.fence();
        *reply = super::repr::SourceParentReply {
            struct_size: std::mem::size_of::<super::repr::SourceParentReply>() as u64,
            revision: 1,
            status: super::status::Status::INVALID.0,
            operation: request.operation,
            sequence: request.sequence,
            phase: self.loan.phase_code(),
            outcome: 0,
            receipt: 0,
            reserved: 0,
        };
        super::status::Status::INVALID
    }
}

#[cfg(test)]
#[path = "source_parent/parent_tests.rs"]
mod parent_tests;

#[cfg(test)]
mod rows_construction_tests {
    use super::{
        OriginalParentConstructionCause, OriginalSourceParentConstruction, StartupAcquisitionCause,
        StartupConstruction,
    };
    use super::{OriginalParentRowsConstruction, RowCause, RowPhase};
    use std::cell::Cell;
    use std::rc::Rc;

    struct OriginalBody {
        dropped: Rc<Cell<usize>>,
    }

    impl Drop for OriginalBody {
        fn drop(&mut self) {
            self.dropped.set(self.dropped.get() + 1);
        }
    }

    #[test]
    fn initialized_rows_keep_whole_bodies_and_original_input_backing() {
        let dropped = Rc::new(Cell::new(0));
        let bodies = vec![
            OriginalBody {
                dropped: Rc::clone(&dropped),
            },
            OriginalBody {
                dropped: Rc::clone(&dropped),
            },
        ];
        let mut original = OriginalParentRowsConstruction::holding(bodies);
        original.plan_original();
        original.reserve_original_rows();
        original.initialize_original_rows();
        assert!(original.completed);
        assert!(original.first_cause.is_none());
        assert!(original.original_bodies.is_none());
        assert!(
            original
                .body_iterator
                .as_ref()
                .is_some_and(|input| input.len() == 0)
        );
        assert_eq!(original.rows.len(), 2);
        assert!(original.rows.iter().all(|row| {
            row.body.is_some() && row.phase == RowPhase::Vacant && row.affiliation.is_none()
        }));
        assert_eq!(dropped.get(), 0);
        drop(original);
        assert_eq!(dropped.get(), 2);
    }

    #[test]
    fn row_layout_overflow_preserves_the_original_body_vector_before_entry() {
        let bodies = vec![(); usize::MAX];
        let mut original = OriginalParentRowsConstruction::holding(bodies);
        original.plan_original();
        assert_eq!(original.first_cause, Some(RowCause::Overflow));
        assert!(
            original
                .original_bodies
                .as_ref()
                .is_some_and(|bodies| bodies.len() == usize::MAX)
        );
        assert!(!original.entered);
        assert!(original.rows.is_empty());
        assert!(original.allocator_cause.is_none());
    }

    #[test]
    fn repeated_row_reservation_preserves_original_bodies_and_backing() {
        let dropped = Rc::new(Cell::new(0));
        let mut original = OriginalParentRowsConstruction::holding(vec![OriginalBody {
            dropped: Rc::clone(&dropped),
        }]);
        original.plan_original();
        original.reserve_original_rows();
        original.initialize_original_rows();
        let backing = original.rows.as_ptr();
        original.reserve_original_rows();
        assert_eq!(original.first_cause, Some(RowCause::Replay));
        assert_eq!(original.rows.as_ptr(), backing);
        assert_eq!(original.rows.len(), 1);
        assert_eq!(dropped.get(), 0);
    }

    #[test]
    fn premature_row_initialization_retains_original_body_and_first_cause() {
        let dropped = Rc::new(Cell::new(0));
        let mut original = OriginalParentRowsConstruction::holding(vec![OriginalBody {
            dropped: Rc::clone(&dropped),
        }]);
        original.initialize_original_rows();
        original.plan_original();
        original.reserve_original_rows();
        assert_eq!(original.first_cause, Some(RowCause::WrongPhase));
        assert!(original.original_bodies.is_some());
        assert!(original.rows.is_empty());
        assert!(!original.entered);
        assert_eq!(dropped.get(), 0);
    }

    #[test]
    fn spare_body_capacity_stays_held_through_original_row_initialization() {
        let dropped = Rc::new(Cell::new(0));
        let mut bodies = Vec::with_capacity(8);
        bodies.push(OriginalBody {
            dropped: Rc::clone(&dropped),
        });
        let capacity = bodies.capacity();
        let mut original = OriginalParentRowsConstruction::holding(bodies);
        assert_eq!(original.original_body_capacity, Some(capacity));
        let held = original
            .original_body_backing
            .expect("actual original body layout");
        assert_eq!(held.size(), capacity * std::mem::size_of::<OriginalBody>());
        original.plan_original();
        let plan = original.plan.as_ref().expect("original construction plan");
        assert_eq!(plan.row_count, 1);
        assert_eq!(plan.held_body_backing, held);
        let requested = [
            plan.rows,
            plan.core,
            plan.endpoint_cause,
            plan.registration,
            plan.model_begin_reply,
        ]
        .into_iter()
        .map(|layout| u64::try_from(layout.size()).expect("layout size"))
        .sum::<u64>();
        assert_eq!(plan.requested_bytes, requested);
        original.reserve_original_rows();
        original.initialize_original_rows();
        assert_eq!(original.first_cause, None);
        assert_eq!(original.rows.len(), 1);
        assert!(original.original_bodies.is_none());
        let iterator = original
            .body_iterator
            .as_ref()
            .expect("retained original backing");
        assert!(iterator.as_slice().is_empty());
        assert_eq!(original.original_body_capacity, Some(capacity));
        assert_eq!(original.original_body_backing, Some(held));
        assert_eq!(dropped.get(), 0);
    }

    #[test]
    fn changed_body_capacity_refuses_before_any_new_row_reservation() {
        let dropped = Rc::new(Cell::new(0));
        let mut bodies = Vec::with_capacity(8);
        bodies.push(OriginalBody {
            dropped: Rc::clone(&dropped),
        });
        let pointer = bodies.as_ptr();
        let capacity = bodies.capacity();
        let mut original = OriginalParentRowsConstruction::holding(bodies);
        original.original_body_capacity = capacity.checked_add(1);
        original.plan_original();
        original.reserve_original_rows();
        original.initialize_original_rows();
        assert_eq!(original.first_cause, Some(RowCause::Capacity));
        assert!(original.plan.is_none());
        assert!(!original.entered);
        assert!(original.rows.is_empty());
        assert_eq!(
            original
                .original_bodies
                .as_ref()
                .expect("original bodies")
                .as_ptr(),
            pointer
        );
        assert_eq!(dropped.get(), 0);
        original.plan_original();
        assert_eq!(original.first_cause, Some(RowCause::Capacity));
    }

    #[test]
    fn altered_held_layout_preserves_allocated_rows_and_source_before_take() {
        let dropped = Rc::new(Cell::new(0));
        let bodies = vec![OriginalBody {
            dropped: Rc::clone(&dropped),
        }];
        let source_pointer = bodies.as_ptr();
        let mut original = OriginalParentRowsConstruction::holding(bodies);
        original.plan_original();
        original.reserve_original_rows();
        let rows_pointer = original.rows.as_ptr();
        original.original_body_backing = Some(std::alloc::Layout::new::<u8>());
        original.initialize_original_rows();
        assert_eq!(original.first_cause, Some(RowCause::Capacity));
        assert_eq!(original.rows.as_ptr(), rows_pointer);
        assert!(original.rows.is_empty());
        assert!(original.body_iterator.is_none());
        assert!(!original.initializing);
        assert_eq!(
            original
                .original_bodies
                .as_ref()
                .expect("original bodies")
                .as_ptr(),
            source_pointer
        );
        assert_eq!(dropped.get(), 0);
    }

    #[test]
    fn original_row_reply_guard_does_not_borrow_financial_row_storage() {
        let dropped = Rc::new(Cell::new(0));
        let mut original = OriginalParentRowsConstruction::holding(vec![
            OriginalBody {
                dropped: Rc::clone(&dropped),
            },
            OriginalBody {
                dropped: Rc::clone(&dropped),
            },
        ]);
        original.plan_original();
        original.reserve_original_rows();
        original.initialize_original_rows();
        assert_eq!(original.first_cause, None);
        let first = Rc::clone(
            original
                .rows
                .first()
                .expect("first original row")
                .model_begin_reply
                .as_ref()
                .expect("preinitialized original reply"),
        );
        let second = Rc::clone(
            original
                .rows
                .get(1)
                .expect("second original row")
                .model_begin_reply
                .as_ref()
                .expect("second preinitialized reply"),
        );
        assert!(!Rc::ptr_eq(&first, &second));
        let first_guard = first.try_borrow_mut().expect("independent reply guard");
        assert!(
            original
                .rows
                .first_mut()
                .expect("same row while reply guard is held")
                .body
                .is_some()
        );
        assert!(second.try_borrow_mut().is_ok());
        assert_eq!(dropped.get(), 0);
        drop(first_guard);
        assert!(
            original
                .rows
                .first()
                .expect("original row still owns destination")
                .model_begin_reply
                .as_ref()
                .is_some_and(|retained| Rc::ptr_eq(retained, &first))
        );
        assert_eq!(dropped.get(), 0);
    }

    #[test]
    fn original_startup_refusal_stops_planning_and_keeps_whole_input_bodies() {
        let dropped = Rc::new(Cell::new(0));
        let bodies = vec![OriginalBody {
            dropped: Rc::clone(&dropped),
        }];
        let pointer = bodies.as_ptr();
        let mut startup = StartupConstruction::holding();
        let mut missing = None;
        startup.retain_original_channel(&mut missing);
        let mut original = OriginalSourceParentConstruction::holding(startup, bodies);
        assert!(matches!(
            original.first_cause,
            Some(OriginalParentConstructionCause::Startup)
        ));
        original.plan_original_controls();
        assert!(original.original_control_requests().is_none());
        assert!(original.rows.plan.is_none());
        assert!(!original.rows.entered);
        assert!(original.rows.rows.is_empty());
        assert_eq!(
            original.startup().acquisition_cause(),
            Some(StartupAcquisitionCause::MissingChannel)
        );
        assert_eq!(
            original
                .rows
                .original_bodies
                .as_ref()
                .expect("same original input")
                .as_ptr(),
            pointer
        );
        assert_eq!(dropped.get(), 0);
        original.plan_original_controls();
        assert!(original.rows.plan.is_none());
        assert_eq!(dropped.get(), 0);
        drop(original);
        assert_eq!(dropped.get(), 1);
    }

    #[test]
    fn original_parent_control_requests_keep_held_capacity_separate_without_initialization() {
        let dropped = Rc::new(Cell::new(0));
        let mut bodies = Vec::with_capacity(7);
        bodies.push(OriginalBody {
            dropped: Rc::clone(&dropped),
        });
        let capacity = bodies.capacity();
        let pointer = bodies.as_ptr();
        let startup = StartupConstruction::holding();
        let mut original = OriginalSourceParentConstruction::holding(startup, bodies);
        original.plan_original_controls();
        let requests = original
            .original_control_requests()
            .expect("actual original request layouts");
        assert_eq!(requests.row_count, 1);
        assert_eq!(
            requests
                .held_body_backing()
                .expect("original held backing")
                .size(),
            capacity * std::mem::size_of::<OriginalBody>()
        );
        assert_eq!(
            requests.rows,
            std::alloc::Layout::array::<super::OriginalSourceRow<OriginalBody>>(1)
                .expect("one original row")
        );
        assert!(requests.requested_bytes() > 0);
        assert!(original.parent.is_none());
        assert!(original.rows.rows.is_empty());
        assert!(!original.rows.entered);
        assert!(!original.rows.initializing);
        assert!(original.rows.body_iterator.is_none());
        assert_eq!(
            original
                .rows
                .original_bodies
                .as_ref()
                .expect("retained original input")
                .as_ptr(),
            pointer
        );
        assert_eq!(dropped.get(), 0);
        drop(original);
        assert_eq!(dropped.get(), 1);
    }
}

#[cfg(test)]
mod original_invocation_request_tests {
    use super::{
        OriginalSharedControlPlan, OriginalSourceControlRequestClass,
        OriginalSourceControlRequestRefusal, OriginalSourceControlRequests,
    };
    use std::ffi::OsString;

    #[test]
    fn original_full_invocation_requests_keep_missing_bodies_distinct() {
        let argv = [
            OsString::from("tenta"),
            OsString::from("run"),
            OsString::from("--model"),
            OsString::from("actual.gguf"),
        ];
        let addresses: Vec<_> = argv
            .iter()
            .map(|word| word.as_encoded_bytes().as_ptr())
            .collect();
        let request = OriginalSourceControlRequests::for_original_invocation::<u64>(&argv)
            .expect("original invocation geometry");
        assert_eq!(request.row_count(), 4);
        assert_eq!(
            request.classification(),
            OriginalSourceControlRequestClass::PlannedCapacity
        );
        assert_eq!(request.held_body_backing(), None);
        assert_eq!(
            argv.iter()
                .map(|word| word.as_encoded_bytes().as_ptr())
                .collect::<Vec<_>>(),
            addresses
        );
        let bodies = [1_u64, 2, 3, 4];
        let held = std::alloc::Layout::array::<u64>(bodies.len()).unwrap();
        let plan = OriginalSharedControlPlan::for_original_bodies(&bodies, held).unwrap();
        assert_eq!(request.rows_layout(), plan.rows);
        assert_eq!(request.core_layout(), plan.core);
        assert_eq!(request.model_begin_reply_layout(), plan.model_begin_reply);
        assert_eq!(request.requested_bytes(), plan.requested_bytes);
        assert_eq!(plan.held_body_backing, held);
    }

    #[test]
    fn original_request_empty_and_typed_geometry_overflow_refuse_without_bodies() {
        assert!(matches!(
            OriginalSourceControlRequests::for_original_invocation::<u64>(&[]),
            Err(OriginalSourceControlRequestRefusal::EmptyInvocation)
        ));
        let executable = [OsString::from("tenta")];
        assert_eq!(
            OriginalSourceControlRequests::for_original_invocation::<u64>(&executable)
                .unwrap()
                .row_count(),
            1
        );
        assert!(matches!(
            OriginalSourceControlRequests::requested_geometry::<u64>(usize::MAX),
            Err(OriginalSourceControlRequestRefusal::Overflow)
        ));
        assert!(matches!(
            OriginalSharedControlPlan::<u64>::for_original_bodies(
                &[],
                std::alloc::Layout::new::<u64>()
            ),
            Err(super::RowCause::WrongPhase)
        ));
    }
}

pub use startup::{
    OriginalExecutableLoadCause, OriginalExecutableLoadObservation, OriginalExecutableLoadSpan,
    OriginalExecutableRead, observe_original_executable_loads,
};
