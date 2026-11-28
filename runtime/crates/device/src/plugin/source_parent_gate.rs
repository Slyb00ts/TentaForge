// =============================================================================
// File: source_parent_gate.rs
// Description: Defines the retained source-parent registration gate and validates current lookup witnesses against its actual originating operation.
// Example: a registered native caller borrows validate_current_operation before requesting a financial transition.
// =============================================================================

use super::ffi;
use super::repr::SourceOperationContext;
use std::sync::Arc;
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceGateRefusal {
    UnsupportedPlatform,
    ThreadObservation(i64),
    WrongThread,
    Unpublished,
    InvalidHeader,
    WrongRegistration,
    NoActiveLoan,
    StaleLoan,
    Reentrant,
    RetainingFirstCause,
}

pub(crate) struct SourceParentGate {
    live: AtomicBool,
    published: AtomicBool,
    controller_thread: AtomicI64,
    first_cause: AtomicU32,
    first_raw_cause: AtomicI64,
    endpoint_id: u64,
    parent_incarnation: u64,
    transport_incarnation: u64,
    active_row: AtomicU64,
    active_row_incarnation: AtomicU64,
    active_nonce: AtomicU64,
    active_origin: AtomicPtr<core::ffi::c_void>,
    endpoint_callback: std::sync::OnceLock<
        extern "C" fn(
            *mut core::ffi::c_void,
            *const super::repr::SourceParentRequest,
            *mut super::repr::SourceParentReply,
        ) -> super::status::Status,
    >,
}

#[derive(Clone)]
pub struct SourceParentRegistrationLease {
    gate: Arc<SourceParentGate>,
}

/// Borrows the same original loan after its registration and originating thread were validated.
pub struct CurrentSourceOperation<'a, B> {
    registration: &'a SourceParentRegistrationLease,
    context: SourceOperationContext,
    original: &'a super::source_parent::SourceOperationLoan<B>,
}

pub(super) trait OriginalSourceOperationActor {
    fn context(&self) -> &SourceOperationContext;
    fn validate_original(&self) -> Result<(), SourceGateRefusal>;
    fn transact(
        &self,
        request: &super::repr::SourceParentRequest,
        reply: &mut super::repr::SourceParentReply,
    ) -> super::status::Status;
}

pub(super) struct SourceOriginBorrow<'a> {
    registration: &'a SourceParentRegistrationLease,
    actor: &'a dyn OriginalSourceOperationActor,
    callback: &'a std::cell::RefCell<OriginalSourceCallback>,
}

pub(super) struct OriginalSourceCallback {
    entered: bool,
    request: Option<super::repr::SourceParentRequest>,
    reply: Option<super::repr::SourceParentReply>,
    returned: Option<super::status::Status>,
    panic: Option<Box<dyn std::any::Any + Send>>,
    native_panic: Option<Box<dyn std::any::Any + Send>>,
    first_cause: Option<SourceGateRefusal>,
}

impl OriginalSourceCallback {
    /// Whether an entered callback retained a refusal or a panic that its operation cannot settle.
    pub(super) fn retains_cause(&self) -> bool {
        self.first_cause.is_some() || self.panic.is_some() || self.native_panic.is_some()
    }

    pub(super) fn holding() -> Self {
        Self {
            entered: false,
            request: None,
            reply: None,
            returned: None,
            panic: None,
            native_panic: None,
            first_cause: None,
        }
    }
}

impl<'a> SourceOriginBorrow<'a> {
    pub(super) fn holding(
        registration: &'a SourceParentRegistrationLease,
        actor: &'a dyn OriginalSourceOperationActor,
        callback: &'a std::cell::RefCell<OriginalSourceCallback>,
    ) -> Self {
        Self {
            registration,
            actor,
            callback,
        }
    }

    pub(super) fn transact(
        &self,
        gate: &SourceParentGate,
        request: &super::repr::SourceParentRequest,
        reply: &mut super::repr::SourceParentReply,
    ) -> super::status::Status {
        use super::status::Status;
        if !std::ptr::eq(gate, self.registration.gate.as_ref()) {
            gate.deposit_cause(SourceGateRefusal::WrongRegistration);
            return Status::INVALID;
        }
        let Ok(mut original) = self.callback.try_borrow_mut() else {
            gate.deposit_cause(SourceGateRefusal::Reentrant);
            return Status::BUSY;
        };
        if original.panic.is_some() || original.first_cause.is_some() {
            return Status::INVALID;
        }
        if let Some(cause) = gate.first_cause() {
            original.first_cause = Some(cause);
            return Status::INVALID;
        }
        original.entered = true;
        original.request = Some(*request);
        original.reply = Some(*reply);
        let answer = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if request.operation != *self.actor.context() {
                return Err(SourceGateRefusal::WrongRegistration);
            }
            self.actor.validate_original()?;
            Ok(self.actor.transact(request, reply))
        }));
        original.reply = Some(*reply);
        match answer {
            Ok(Ok(status)) => {
                original.returned = Some(status);
                if let Some(cause) = gate.first_cause() {
                    original.first_cause = Some(cause);
                    return Status::INVALID;
                }
                status
            }
            Ok(Err(cause)) => {
                original.first_cause = Some(gate.deposit_cause(cause));
                Status::INVALID
            }
            Err(payload) => {
                original.panic = Some(payload);
                self.registration.fence();
                Status::PANIC
            }
        }
    }
}

struct SourceCallbackOriginGuard<'a> {
    registration: &'a SourceParentRegistrationLease,
    original: &'a SourceOriginBorrow<'a>,
}

impl Drop for SourceCallbackOriginGuard<'_> {
    fn drop(&mut self) {
        let address = std::ptr::from_ref(self.original).cast_mut().cast();
        if self
            .registration
            .gate
            .active_origin
            .compare_exchange(
                address,
                std::ptr::null_mut(),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            self.registration
                .deposit_cause(SourceGateRefusal::StaleLoan);
        }
    }
}

impl SourceParentRegistrationLease {
    /// A weak reference to the gate, for tests that observe whether it is still alive.
    #[cfg(test)]
    pub(crate) fn gate_for_test(&self) -> std::sync::Weak<SourceParentGate> {
        Arc::downgrade(&self.gate)
    }

    pub(crate) fn same_registration(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.gate, &other.gate)
    }

    pub(crate) fn requested_allocation_layout() -> Result<std::alloc::Layout, SourceGateRefusal> {
        let header = std::alloc::Layout::array::<std::sync::atomic::AtomicUsize>(2)
            .map_err(|_| SourceGateRefusal::InvalidHeader)?;
        let header = std::alloc::Layout::from_size_align(header.size(), header.align().max(2))
            .map_err(|_| SourceGateRefusal::InvalidHeader)?;
        let (allocation, _) = header
            .extend(std::alloc::Layout::new::<SourceParentGate>())
            .map_err(|_| SourceGateRefusal::InvalidHeader)?;
        Ok(allocation.pad_to_align())
    }

    pub(crate) fn retain_unpublished(
        endpoint_id: u64,
        parent_incarnation: u64,
        transport_incarnation: u64,
        observation: &SourceThreadObservation,
    ) -> Result<Self, SourceGateRefusal> {
        if !observation.completed || !observation.supported {
            return Err(SourceGateRefusal::UnsupportedPlatform);
        }
        if observation.raw <= 0 {
            return Err(SourceGateRefusal::ThreadObservation(observation.raw));
        }
        Ok(Self {
            gate: Arc::new(SourceParentGate {
                live: AtomicBool::new(false),
                published: AtomicBool::new(false),
                controller_thread: AtomicI64::new(observation.raw),
                first_cause: AtomicU32::new(0),
                first_raw_cause: AtomicI64::new(0),
                endpoint_id,
                parent_incarnation,
                transport_incarnation,
                active_row: AtomicU64::new(0),
                active_row_incarnation: AtomicU64::new(0),
                active_nonce: AtomicU64::new(0),
                active_origin: AtomicPtr::new(std::ptr::null_mut()),
                endpoint_callback: std::sync::OnceLock::new(),
            }),
        })
    }

    fn deposit_cause(&self, cause: SourceGateRefusal) -> SourceGateRefusal {
        self.gate.deposit_cause(cause)
    }

    pub fn first_cause(&self) -> Option<SourceGateRefusal> {
        self.gate.first_cause()
    }

    pub fn validate_current_operation<'a, B>(
        &'a self,
        original: &'a super::source_parent::SourceOperationLoan<B>,
        context: &SourceOperationContext,
        observation: &mut SourceThreadObservation,
    ) -> Result<CurrentSourceOperation<'a, B>, SourceGateRefusal> {
        self.validate_callback_context(context, observation)?;
        original
            .validate_registered_context(self, context)
            .map_err(|cause| self.deposit_cause(cause))?;
        Ok(CurrentSourceOperation {
            registration: self,
            context: *context,
            original,
        })
    }

    pub(super) fn borrow_callback_origin<'a, R>(
        &'a self,
        original: &'a SourceOriginBorrow<'a>,
        observation: &mut SourceThreadObservation,
        native: impl FnOnce() -> R,
    ) -> Result<R, SourceGateRefusal> {
        if !self.same_registration(original.registration) {
            return Err(self.deposit_cause(SourceGateRefusal::WrongRegistration));
        }
        let mut retained = original
            .callback
            .try_borrow_mut()
            .map_err(|_| self.deposit_cause(SourceGateRefusal::Reentrant))?;
        if retained.panic.is_some()
            || retained.native_panic.is_some()
            || retained.first_cause.is_some()
        {
            return Err(self.deposit_cause(SourceGateRefusal::RetainingFirstCause));
        }
        let preparation = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.validate_callback_context(original.actor.context(), observation)?;
            original.actor.validate_original()
        }));
        match preparation {
            Ok(Ok(())) => {}
            Ok(Err(cause)) => {
                let cause = self.deposit_cause(cause);
                retained.first_cause = Some(cause);
                return Err(cause);
            }
            Err(payload) => {
                retained.panic = Some(payload);
                return Err(self.deposit_cause(SourceGateRefusal::RetainingFirstCause));
            }
        }
        drop(retained);
        let address = std::ptr::from_ref(original).cast_mut().cast();
        self.gate
            .active_origin
            .compare_exchange(
                std::ptr::null_mut(),
                address,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map_err(|_| self.deposit_cause(SourceGateRefusal::Reentrant))?;
        let guard = SourceCallbackOriginGuard {
            registration: self,
            original,
        };
        let returned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(native));
        let result = match returned {
            Ok(returned) => Ok(returned),
            Err(payload) => {
                original.callback.borrow_mut().native_panic = Some(payload);
                Err(self.deposit_cause(SourceGateRefusal::RetainingFirstCause))
            }
        };
        drop(guard);
        result
    }

    fn validate_callback_context(
        &self,
        context: &SourceOperationContext,
        observation: &mut SourceThreadObservation,
    ) -> Result<(), SourceGateRefusal> {
        self.gate.validate_callback_context(context, observation)
    }

    pub(super) fn installer_endpoint(
        &self,
    ) -> Result<super::repr::SourceParentEndpoint, SourceGateRefusal> {
        self.installation_context()?;
        let callback: extern "C" fn(
            *mut core::ffi::c_void,
            *const super::repr::SourceParentRequest,
            *mut super::repr::SourceParentReply,
        ) -> super::status::Status = ffi::source_parent_callback;
        if let Some(selected) = self.gate.endpoint_callback.get() {
            if !std::ptr::fn_addr_eq(*selected, callback) {
                return Err(self.deposit_cause(SourceGateRefusal::WrongRegistration));
            }
        } else if self.gate.endpoint_callback.set(callback).is_err() {
            return Err(self.deposit_cause(SourceGateRefusal::Reentrant));
        }
        Ok(super::repr::SourceParentEndpoint {
            struct_size: std::mem::size_of::<super::repr::SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: Arc::as_ptr(&self.gate).cast_mut().cast(),
            callback: Some(callback),
        })
    }

    #[cfg(test)]
    pub(crate) fn test_installer_endpoint(
        &self,
        callback: extern "C" fn(
            *mut core::ffi::c_void,
            *const super::repr::SourceParentRequest,
            *mut super::repr::SourceParentReply,
        ) -> super::status::Status,
    ) -> Result<super::repr::SourceParentEndpoint, SourceGateRefusal> {
        self.installation_context()?;
        if self.gate.endpoint_callback.set(callback).is_err() {
            return Err(self.deposit_cause(SourceGateRefusal::WrongRegistration));
        }
        Ok(super::repr::SourceParentEndpoint {
            struct_size: std::mem::size_of::<super::repr::SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: Arc::as_ptr(&self.gate).cast_mut().cast(),
            callback: Some(callback),
        })
    }

    pub(crate) fn matches_endpoint(&self, endpoint: &super::repr::SourceParentEndpoint) -> bool {
        endpoint.context == Arc::as_ptr(&self.gate).cast_mut().cast()
            && match (self.gate.endpoint_callback.get(), endpoint.callback) {
                (Some(original), Some(supplied)) => std::ptr::fn_addr_eq(*original, supplied),
                _ => false,
            }
    }

    pub(crate) fn installation_context(&self) -> Result<SourceOperationContext, SourceGateRefusal> {
        if let Some(cause) = self.first_cause() {
            return Err(cause);
        }
        if self.gate.live.load(Ordering::Acquire)
            || self.gate.active_nonce.load(Ordering::Acquire) != 0
        {
            return Err(self.deposit_cause(SourceGateRefusal::Reentrant));
        }
        let context = self.context_for_active_original(0, 0, 0);
        context
            .admit_installation(super::groups::GroupFunction::InstallSourceParent)
            .map_err(|_| self.deposit_cause(SourceGateRefusal::InvalidHeader))?;
        Ok(context)
    }

    pub(crate) fn check_issuance(&self) -> Result<(), SourceGateRefusal> {
        if let Some(cause) = self.first_cause() {
            return Err(cause);
        }
        if !self.gate.live.load(Ordering::Acquire) {
            return Err(self.deposit_cause(SourceGateRefusal::Unpublished));
        }
        Ok(())
    }

    /// Publishes the registration LAST, exactly once, after its parent validated every retained
    /// session association and native installation. A fenced or refused gate never republishes.
    pub(crate) fn publish(&self) -> Result<(), SourceGateRefusal> {
        if let Some(cause) = self.first_cause() {
            return Err(cause);
        }
        if self.gate.active_nonce.load(Ordering::Acquire) != 0 {
            return Err(self.deposit_cause(SourceGateRefusal::Reentrant));
        }
        if self
            .gate
            .published
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(self.deposit_cause(SourceGateRefusal::Reentrant));
        }
        self.gate.live.store(true, Ordering::Release);
        Ok(())
    }

    pub(crate) fn set_active_original(
        &self,
        row: u64,
        row_incarnation: u64,
        operation_nonce: u64,
    ) -> Result<(), SourceGateRefusal> {
        self.check_issuance()?;
        if operation_nonce == 0 || operation_nonce == u64::MAX {
            return Err(self.deposit_cause(SourceGateRefusal::StaleLoan));
        }
        self.gate
            .active_nonce
            .compare_exchange(0, u64::MAX, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| self.deposit_cause(SourceGateRefusal::Reentrant))?;
        self.gate.active_row.store(row, Ordering::Relaxed);
        self.gate
            .active_row_incarnation
            .store(row_incarnation, Ordering::Relaxed);
        self.gate
            .active_nonce
            .store(operation_nonce, Ordering::Release);
        Ok(())
    }

    pub(crate) fn context_for_active_original(
        &self,
        row: u64,
        row_incarnation: u64,
        operation_nonce: u64,
    ) -> SourceOperationContext {
        SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: self.gate.endpoint_id,
            parent_incarnation: self.gate.parent_incarnation,
            row_id: row,
            row_incarnation,
            transport_incarnation: self.gate.transport_incarnation,
            operation_nonce,
        }
    }

    pub(crate) fn clear_active_original(
        &self,
        operation_nonce: u64,
    ) -> Result<(), SourceGateRefusal> {
        if !self.gate.active_origin.load(Ordering::Acquire).is_null() {
            return Err(self.deposit_cause(SourceGateRefusal::Reentrant));
        }
        self.gate
            .active_nonce
            .compare_exchange(operation_nonce, 0, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| self.deposit_cause(SourceGateRefusal::StaleLoan))?;
        Ok(())
    }

    /// Fences the gate. Before publication the fence also consumes the one-shot publication, so a
    /// gate fenced while unpublished can never be made live by a later `publish`.
    pub(crate) fn fence(&self) {
        self.gate.published.store(true, Ordering::Release);
        self.gate.live.store(false, Ordering::Release);
    }
}

impl SourceParentGate {
    pub(super) fn deposit_cause(&self, cause: SourceGateRefusal) -> SourceGateRefusal {
        self.live.store(false, Ordering::Release);
        let code = match cause {
            SourceGateRefusal::UnsupportedPlatform => 1,
            SourceGateRefusal::ThreadObservation(_) => 2,
            SourceGateRefusal::WrongThread => 3,
            SourceGateRefusal::Unpublished => 4,
            SourceGateRefusal::InvalidHeader => 5,
            SourceGateRefusal::WrongRegistration => 6,
            SourceGateRefusal::NoActiveLoan => 7,
            SourceGateRefusal::StaleLoan => 8,
            SourceGateRefusal::Reentrant => 9,
            SourceGateRefusal::RetainingFirstCause => 10,
        };
        if self
            .first_cause
            .compare_exchange(0, u32::MAX, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            if let SourceGateRefusal::ThreadObservation(raw) = cause {
                self.first_raw_cause.store(raw, Ordering::Relaxed);
            }
            self.first_cause.store(code, Ordering::Release);
        }
        self.first_cause().unwrap_or(cause)
    }

    pub fn first_cause(&self) -> Option<SourceGateRefusal> {
        match self.first_cause.load(Ordering::Acquire) {
            1 => Some(SourceGateRefusal::UnsupportedPlatform),
            2 => Some(SourceGateRefusal::ThreadObservation(
                self.first_raw_cause.load(Ordering::Relaxed),
            )),
            3 => Some(SourceGateRefusal::WrongThread),
            4 => Some(SourceGateRefusal::Unpublished),
            5 => Some(SourceGateRefusal::InvalidHeader),
            6 => Some(SourceGateRefusal::WrongRegistration),
            7 => Some(SourceGateRefusal::NoActiveLoan),
            8 => Some(SourceGateRefusal::StaleLoan),
            9 => Some(SourceGateRefusal::Reentrant),
            u32::MAX => Some(SourceGateRefusal::RetainingFirstCause),
            10 => Some(SourceGateRefusal::RetainingFirstCause),
            _ => None,
        }
    }

    fn check_issuance(&self) -> Result<(), SourceGateRefusal> {
        if let Some(cause) = self.first_cause() {
            return Err(cause);
        }
        if !self.live.load(Ordering::Acquire) {
            return Err(self.deposit_cause(SourceGateRefusal::Unpublished));
        }
        Ok(())
    }

    fn validate_callback_context(
        &self,
        context: &SourceOperationContext,
        observation: &mut SourceThreadObservation,
    ) -> Result<(), SourceGateRefusal> {
        self.check_issuance()?;
        if context.struct_size != std::mem::size_of::<SourceOperationContext>() as u64
            || context.revision != 1
            || context.reserved != 0
        {
            return Err(self.deposit_cause(SourceGateRefusal::InvalidHeader));
        }
        if context.endpoint_id != self.endpoint_id
            || context.parent_incarnation != self.parent_incarnation
            || context.transport_incarnation != self.transport_incarnation
        {
            return Err(self.deposit_cause(SourceGateRefusal::WrongRegistration));
        }
        observation
            .observe()
            .map_err(|cause| self.deposit_cause(cause))?;
        if observation.raw != self.controller_thread.load(Ordering::Acquire) {
            return Err(self.deposit_cause(SourceGateRefusal::WrongThread));
        }
        let nonce = self.active_nonce.load(Ordering::Acquire);
        if nonce == 0 {
            return Err(self.deposit_cause(SourceGateRefusal::NoActiveLoan));
        }
        if nonce != context.operation_nonce
            || self.active_row.load(Ordering::Acquire) != context.row_id
            || self.active_row_incarnation.load(Ordering::Acquire) != context.row_incarnation
        {
            return Err(self.deposit_cause(SourceGateRefusal::StaleLoan));
        }
        self.check_issuance()
    }

    pub(super) fn callback_origin(
        &self,
        request: &super::repr::SourceParentRequest,
        observation: &mut SourceThreadObservation,
    ) -> Result<*mut core::ffi::c_void, SourceGateRefusal> {
        self.validate_callback_context(&request.operation, observation)?;
        request
            .admit_fields(super::groups::GroupFunction::InstallSourceParent)
            .map_err(|_| self.deposit_cause(SourceGateRefusal::InvalidHeader))?;
        let origin = self.active_origin.load(Ordering::Acquire);
        if origin.is_null() {
            return Err(self.deposit_cause(SourceGateRefusal::NoActiveLoan));
        }
        Ok(origin)
    }
}

impl<B> CurrentSourceOperation<'_, B> {
    /// Runs one native entry with this operation's origin borrowed through the registration gate.
    ///
    /// A native panic is carried out of the origin scope unchanged and resumed only after the
    /// guard cleared the active origin, so the caller's existing panic custody receives it.
    pub(super) fn native_entry<T>(
        &self,
        function: super::groups::GroupFunction,
        native: impl FnOnce() -> super::error::PluginResult<T>,
    ) -> super::error::PluginResult<T> {
        let actor = self.original.local_actor();
        let origin =
            SourceOriginBorrow::holding(self.registration, &actor, self.original.callback());
        let mut observation = SourceThreadObservation::prepare();
        let returned = self
            .registration
            .borrow_callback_origin(&origin, &mut observation, || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(native))
            });
        match returned {
            Ok(Ok(result)) => result,
            Ok(Err(payload)) => std::panic::resume_unwind(payload),
            Err(_) => Err(super::error::PluginRefusal::MalformedBuffer { function }),
        }
    }

    pub fn context(&self) -> &SourceOperationContext {
        &self.context
    }
    pub fn registration(&self) -> &SourceParentRegistrationLease {
        self.registration
    }
    pub(super) fn original(&self) -> &super::source_parent::SourceOperationLoan<B> {
        self.original
    }
}

/// Owns one actual thread query and deposits its raw result before interpreting it.
pub struct SourceThreadObservation {
    entered: bool,
    completed: bool,
    raw: i64,
    supported: bool,
}

impl SourceThreadObservation {
    pub const fn prepare() -> Self {
        Self {
            entered: false,
            completed: false,
            raw: 0,
            supported: false,
        }
    }

    pub fn observe(&mut self) -> Result<(), SourceGateRefusal> {
        if self.entered {
            return Err(SourceGateRefusal::Reentrant);
        }
        self.entered = true;
        ffi::observe_source_parent_thread(self);
        self.completed = true;
        if !self.supported {
            return Err(SourceGateRefusal::UnsupportedPlatform);
        }
        if self.raw <= 0 {
            return Err(SourceGateRefusal::ThreadObservation(self.raw));
        }
        Ok(())
    }

    pub(crate) fn deposit_raw(&mut self, raw: i64, supported: bool) {
        self.raw = raw;
        self.supported = supported;
    }

    pub fn raw_reply(&self) -> Option<i64> {
        (self.completed && self.supported).then_some(self.raw)
    }
}

#[cfg(test)]
mod callback_origin_tests {
    use super::super::repr::{SourceParentReply, SourceParentRequest};
    use super::super::status::Status;
    use super::*;
    use std::cell::Cell;

    struct ActualBorrowedActor {
        context: SourceOperationContext,
        entries: Cell<usize>,
        panic_after_reply: bool,
        panic_at_context: Cell<bool>,
        panic_at_validation: Cell<bool>,
    }

    impl OriginalSourceOperationActor for ActualBorrowedActor {
        fn context(&self) -> &SourceOperationContext {
            if self.panic_at_context.get() {
                std::panic::panic_any(61_u64);
            }
            &self.context
        }

        fn validate_original(&self) -> Result<(), SourceGateRefusal> {
            if self.panic_at_validation.get() {
                std::panic::panic_any(67_u64);
            }
            Ok(())
        }

        fn transact(&self, request: &SourceParentRequest, reply: &mut SourceParentReply) -> Status {
            self.entries.set(self.entries.get() + 1);
            reply.sequence = request.sequence;
            reply.receipt = 47;
            if self.panic_after_reply {
                std::panic::panic_any(53_u64);
            }
            Status::OK
        }
    }

    fn registration() -> SourceParentRegistrationLease {
        let mut thread = SourceThreadObservation::prepare();
        thread.observe().expect("actual originating thread");
        SourceParentRegistrationLease::retain_unpublished(23, 29, 31, &thread)
            .expect("retained fixture registration")
    }

    fn request(context: SourceOperationContext) -> SourceParentRequest {
        SourceParentRequest {
            struct_size: std::mem::size_of::<SourceParentRequest>() as u64,
            revision: 1,
            kind: 2,
            operation: context,
            sequence: 1,
            site: 7,
            allocation_nonce: 0,
            owner_observation: 0,
            native_plan: 0,
            receipt: 0,
        }
    }

    fn reply(context: SourceOperationContext) -> SourceParentReply {
        SourceParentReply {
            struct_size: std::mem::size_of::<SourceParentReply>() as u64,
            revision: 1,
            status: Status::INVALID.0,
            operation: context,
            sequence: 0,
            phase: 0,
            outcome: 0,
            receipt: 0,
            reserved: 0,
        }
    }

    #[test]
    fn universal_callback_retains_reply_and_raw_panic_on_the_origin_thread() {
        let registration = registration();
        let endpoint = registration
            .installer_endpoint()
            .expect("internal callback factory");
        registration.gate.live.store(true, Ordering::Release);
        registration
            .set_active_original(1, 3, 5)
            .expect("fixture active operation");
        let context = registration.context_for_active_original(1, 3, 5);
        let actor = ActualBorrowedActor {
            context,
            entries: Cell::new(0),
            panic_after_reply: true,
            panic_at_context: Cell::new(false),
            panic_at_validation: Cell::new(false),
        };
        let callback = std::cell::RefCell::new(OriginalSourceCallback::holding());
        let origin = SourceOriginBorrow::holding(&registration, &actor, &callback);
        let mut observation = SourceThreadObservation::prepare();
        registration
            .borrow_callback_origin(&origin, &mut observation, || {
                let request = request(context);
                let mut reply = reply(context);
                let callback = endpoint.callback.expect("actual internal callback");
                assert_eq!(
                    callback(endpoint.context, &request, &mut reply),
                    Status::PANIC
                );
                assert_eq!(actor.entries.get(), 1);
                assert_eq!(reply.receipt, 47);
                let retained = origin.callback.borrow();
                assert_eq!(retained.request, Some(request));
                assert_eq!(retained.reply, Some(reply));
                assert!(retained.returned.is_none());
                assert_eq!(
                    retained
                        .panic
                        .as_ref()
                        .and_then(|cause| cause.downcast_ref::<u64>()),
                    Some(&53)
                );
                let panic =
                    std::ptr::from_ref(retained.panic.as_ref().expect("raw panic").as_ref());
                drop(retained);
                assert_eq!(
                    callback(endpoint.context, &request, &mut reply),
                    Status::INVALID
                );
                assert_eq!(actor.entries.get(), 1);
                assert!(std::ptr::eq(
                    panic,
                    origin.callback.borrow().panic.as_ref().unwrap().as_ref()
                ));
            })
            .expect("scoped original callback");
        assert!(
            registration
                .gate
                .active_origin
                .load(Ordering::Acquire)
                .is_null()
        );
        assert_eq!(registration.gate.active_nonce.load(Ordering::Acquire), 5);
    }

    #[test]
    fn universal_callback_rejects_wrong_thread_before_non_send_actor_access() {
        let registration = registration();
        registration
            .installer_endpoint()
            .expect("internal callback factory");
        registration.gate.live.store(true, Ordering::Release);
        registration
            .set_active_original(1, 3, 5)
            .expect("fixture active operation");
        let context = registration.context_for_active_original(1, 3, 5);
        let actor = ActualBorrowedActor {
            context,
            entries: Cell::new(0),
            panic_after_reply: false,
            panic_at_context: Cell::new(false),
            panic_at_validation: Cell::new(false),
        };
        let callback = std::cell::RefCell::new(OriginalSourceCallback::holding());
        let origin = SourceOriginBorrow::holding(&registration, &actor, &callback);
        let mut observation = SourceThreadObservation::prepare();
        registration
            .borrow_callback_origin(&origin, &mut observation, || {
                let threaded = registration.clone();
                let returned = std::thread::spawn(move || {
                    let request = request(context);
                    let mut reply = reply(context);
                    ffi::source_parent_callback(
                        Arc::as_ptr(&threaded.gate).cast_mut().cast(),
                        &request,
                        &mut reply,
                    )
                })
                .join()
                .expect("actual callback thread");
                assert_eq!(returned, Status::INVALID);
                assert_eq!(
                    registration.first_cause(),
                    Some(SourceGateRefusal::WrongThread)
                );
                assert_eq!(actor.entries.get(), 0);
                assert!(origin.callback.borrow().request.is_none());
                assert!(origin.callback.borrow().panic.is_none());
            })
            .expect("scoped original callback");
        assert!(
            registration
                .gate
                .active_origin
                .load(Ordering::Acquire)
                .is_null()
        );
        assert_eq!(registration.gate.active_nonce.load(Ordering::Acquire), 5);
    }
    #[test]
    fn universal_callback_retains_context_and_validation_panics_before_dispatch() {
        for (context_panic, expected) in [(true, 61_u64), (false, 67_u64)] {
            let registration = registration();
            let endpoint = registration
                .installer_endpoint()
                .expect("internal callback factory");
            registration.gate.live.store(true, Ordering::Release);
            registration
                .set_active_original(1, 3, 5)
                .expect("fixture active operation");
            let context = registration.context_for_active_original(1, 3, 5);
            let actor = ActualBorrowedActor {
                context,
                entries: Cell::new(0),
                panic_after_reply: false,
                panic_at_context: Cell::new(false),
                panic_at_validation: Cell::new(false),
            };
            let callback = std::cell::RefCell::new(OriginalSourceCallback::holding());
            let origin = SourceOriginBorrow::holding(&registration, &actor, &callback);
            let mut observation = SourceThreadObservation::prepare();
            registration
                .borrow_callback_origin(&origin, &mut observation, || {
                    actor.panic_at_context.set(context_panic);
                    actor.panic_at_validation.set(!context_panic);
                    let request = request(context);
                    let mut reply = reply(context);
                    let untouched = reply;
                    let callback = endpoint.callback.expect("internal callback");
                    assert_eq!(
                        callback(endpoint.context, &request, &mut reply),
                        Status::PANIC
                    );
                    assert_eq!(reply, untouched);
                    assert_eq!(actor.entries.get(), 0);
                    let retained = origin.callback.borrow();
                    assert_eq!(retained.request, Some(request));
                    assert_eq!(retained.reply, Some(untouched));
                    assert_eq!(
                        retained
                            .panic
                            .as_ref()
                            .and_then(|cause| cause.downcast_ref::<u64>()),
                        Some(&expected)
                    );
                    let cause = std::ptr::from_ref(retained.panic.as_ref().unwrap().as_ref());
                    drop(retained);
                    assert_eq!(
                        callback(endpoint.context, &request, &mut reply),
                        Status::INVALID
                    );
                    assert!(std::ptr::eq(
                        cause,
                        origin.callback.borrow().panic.as_ref().unwrap().as_ref()
                    ));
                    assert_eq!(actor.entries.get(), 0);
                })
                .expect("scoped original callback");
            assert!(
                registration
                    .gate
                    .active_origin
                    .load(Ordering::Acquire)
                    .is_null()
            );
            assert_eq!(registration.gate.active_nonce.load(Ordering::Acquire), 5);
        }
    }

    #[test]
    fn scoped_native_panic_clears_origin_and_retains_outer_payload_without_retiring_row() {
        let registration = registration();
        registration
            .installer_endpoint()
            .expect("internal callback factory");
        registration.gate.live.store(true, Ordering::Release);
        registration
            .set_active_original(1, 3, 5)
            .expect("fixture active operation");
        let context = registration.context_for_active_original(1, 3, 5);
        let actor = ActualBorrowedActor {
            context,
            entries: Cell::new(0),
            panic_after_reply: false,
            panic_at_context: Cell::new(false),
            panic_at_validation: Cell::new(false),
        };
        let callback = std::cell::RefCell::new(OriginalSourceCallback::holding());
        let origin = SourceOriginBorrow::holding(&registration, &actor, &callback);
        let mut observation = SourceThreadObservation::prepare();
        let result: Result<(), SourceGateRefusal> =
            registration.borrow_callback_origin(&origin, &mut observation, || {
                assert!(
                    !registration
                        .gate
                        .active_origin
                        .load(Ordering::Acquire)
                        .is_null()
                );
                std::panic::panic_any(73_u64);
            });
        assert!(matches!(
            result,
            Err(SourceGateRefusal::RetainingFirstCause)
        ));
        assert!(
            registration
                .gate
                .active_origin
                .load(Ordering::Acquire)
                .is_null()
        );
        assert_eq!(registration.gate.active_nonce.load(Ordering::Acquire), 5);
        assert_eq!(actor.entries.get(), 0);
        let retained = origin.callback.borrow();
        assert!(retained.panic.is_none());
        assert_eq!(
            retained
                .native_panic
                .as_ref()
                .and_then(|cause| cause.downcast_ref::<u64>()),
            Some(&73)
        );
        let raw = std::ptr::from_ref(retained.native_panic.as_ref().unwrap().as_ref());
        drop(retained);
        let mut retry = SourceThreadObservation::prepare();
        let mut native_entries = 0;
        assert!(
            registration
                .borrow_callback_origin(&origin, &mut retry, || {
                    native_entries += 1;
                })
                .is_err()
        );
        assert_eq!(native_entries, 0);
        assert!(std::ptr::eq(
            raw,
            origin
                .callback
                .borrow()
                .native_panic
                .as_ref()
                .unwrap()
                .as_ref()
        ));
        let retained = callback.borrow();
        assert!(std::ptr::eq(
            raw,
            retained.native_panic.as_ref().unwrap().as_ref()
        ));
        assert_eq!(
            retained
                .native_panic
                .as_ref()
                .unwrap()
                .downcast_ref::<u64>(),
            Some(&73)
        );
    }
    struct PrepublicationActor<'a> {
        context: SourceOperationContext,
        gate: &'a SourceParentGate,
        context_panic: bool,
        observed_active_origin: Cell<bool>,
    }

    impl OriginalSourceOperationActor for PrepublicationActor<'_> {
        fn context(&self) -> &SourceOperationContext {
            if self.context_panic {
                self.observed_active_origin
                    .set(!self.gate.active_origin.load(Ordering::Acquire).is_null());
                std::panic::panic_any(79_u64);
            }
            &self.context
        }

        fn validate_original(&self) -> Result<(), SourceGateRefusal> {
            self.observed_active_origin
                .set(!self.gate.active_origin.load(Ordering::Acquire).is_null());
            std::panic::panic_any(83_u64);
        }

        fn transact(&self, _: &SourceParentRequest, _: &mut SourceParentReply) -> Status {
            panic!("prepublication refusal must never dispatch");
        }
    }

    #[test]
    fn preparation_panic_retains_actual_payload_before_origin_publication_or_native_entry() {
        for (context_panic, expected) in [(true, 79_u64), (false, 83_u64)] {
            let registration = registration();
            registration
                .installer_endpoint()
                .expect("internal callback factory");
            registration.gate.live.store(true, Ordering::Release);
            registration
                .set_active_original(1, 3, 5)
                .expect("fixture active operation");
            let actor = PrepublicationActor {
                context: registration.context_for_active_original(1, 3, 5),
                gate: registration.gate.as_ref(),
                context_panic,
                observed_active_origin: Cell::new(false),
            };
            let callback = std::cell::RefCell::new(OriginalSourceCallback::holding());
            let origin = SourceOriginBorrow::holding(&registration, &actor, &callback);
            let mut native_entries = 0;
            let mut observation = SourceThreadObservation::prepare();
            let result = registration.borrow_callback_origin(&origin, &mut observation, || {
                native_entries += 1;
            });
            assert!(matches!(
                result,
                Err(SourceGateRefusal::RetainingFirstCause)
            ));
            assert_eq!(native_entries, 0);
            assert!(!actor.observed_active_origin.get());
            assert!(
                registration
                    .gate
                    .active_origin
                    .load(Ordering::Acquire)
                    .is_null()
            );
            assert_eq!(registration.gate.active_nonce.load(Ordering::Acquire), 5);
            let retained = origin.callback.borrow();
            assert!(retained.request.is_none());
            assert!(retained.reply.is_none());
            assert!(retained.native_panic.is_none());
            assert_eq!(
                retained
                    .panic
                    .as_ref()
                    .and_then(|cause| cause.downcast_ref::<u64>()),
                Some(&expected)
            );
            let raw = std::ptr::from_ref(retained.panic.as_ref().unwrap().as_ref());
            drop(retained);
            let mut retry = SourceThreadObservation::prepare();
            assert!(
                registration
                    .borrow_callback_origin(&origin, &mut retry, || {
                        native_entries += 1;
                    })
                    .is_err()
            );
            assert_eq!(native_entries, 0);
            assert!(std::ptr::eq(
                raw,
                origin.callback.borrow().panic.as_ref().unwrap().as_ref()
            ));
            assert_eq!(registration.gate.active_nonce.load(Ordering::Acquire), 5);
        }
    }
}
