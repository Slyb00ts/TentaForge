// =============================================================================
// File: retained_panic.rs
// Description: A caught panic payload, retained whole by the body that caught it and lent out
//              only through an opaque view.
// Example: let address = body.panic().map(RetainedPanicView::address);
// =============================================================================

//! A panic payload is the first cause of whatever it interrupted (ADR-0035), so the body that
//! caught it keeps it: it is never dropped, cloned or replaced while that body stands. It is not
//! handed out as `&(dyn Any + Send)` or `Box<dyn Any + Send>`, though. A public type-erased
//! position is one a `MeasuredPathToken` could inhabit and be recovered from by `downcast`
//! (TF-P02-042), so this crate lends the payload out opaquely: a caller can tell that a payload is
//! held and which allocation it is, and nothing else.

use std::any::Any;
use std::fmt;

/// An owned caught panic payload whose erased type is never published.
pub struct RetainedPanic {
    payload: Box<dyn Any + Send>,
}

impl RetainedPanic {
    /// Takes ownership of the actual caught payload, unchanged.
    #[must_use]
    pub(crate) fn new(payload: Box<dyn Any + Send>) -> Self {
        Self { payload }
    }

    /// Lends the retained payload out without moving it.
    #[must_use]
    pub fn view(&self) -> RetainedPanicView<'_> {
        RetainedPanicView::new(&*self.payload)
    }
}

impl fmt::Debug for RetainedPanic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RetainedPanic")
    }
}

/// A borrowed caught panic payload, lent out opaquely by the body that retains it.
///
/// It is not handed out as `&(dyn Any + Send)`: a public erased position is one a
/// `MeasuredPathToken` could inhabit and be recovered from by `downcast` (TF-P02-042).
#[derive(Clone, Copy)]
pub struct RetainedPanicView<'a> {
    payload: &'a (dyn Any + Send),
}

impl<'a> RetainedPanicView<'a> {
    pub(crate) const fn new(payload: &'a (dyn Any + Send)) -> Self {
        Self { payload }
    }

    /// The address of the retained payload's allocation, which identifies it and grants nothing.
    #[must_use]
    pub fn address(self) -> *const () {
        std::ptr::from_ref(self.payload).cast::<()>()
    }

    /// Whether both views lend out the same retained payload.
    #[must_use]
    pub fn is_same(self, other: RetainedPanicView<'_>) -> bool {
        self.address() == other.address()
    }

    #[cfg(test)]
    pub(crate) fn downcast_ref<T: Any>(self) -> Option<&'a T> {
        self.payload.downcast_ref::<T>()
    }
}

impl fmt::Debug for RetainedPanicView<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("RetainedPanicView")
    }
}
