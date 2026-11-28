// =============================================================================
// File: held/drafter.rs
// Description: The buffers a DFlash drafter's attach allocates on its card, counted by `held`'s rule: a buffer of a granule
//              or more its own allocation, a smaller one a range of the drafter's own reservation.
// Example: let work = held::drafter_alloc(card, bytes)?;
// =============================================================================

use std::sync::Arc;

use super::{GRANULE, HeldKind, SMALL_RESERVATION, counted};
use crate::driver::{Card, DeviceBuffer, GrowableBuffer};

/// **A buffer of `bytes` of the drafter on `card`** (its contents unset), counted where an attach on this thread counts the
/// drafter's.
///
/// # Errors
/// A driver refusal.
pub(crate) fn drafter_alloc(card: &Arc<Card>, bytes: usize) -> super::super::R<DeviceBuffer> {
    match counted(card, HeldKind::Drafter, bytes.max(16), reserve_small)? {
        Some(range) => Ok(range),
        None => card.alloc(bytes.max(16)).map_err(super::super::fail),
    }
}

/// **`bytes` uploaded as a buffer of the drafter on `card`** (its rotary tables), counted as [`drafter_alloc`].
///
/// # Errors
/// A driver refusal.
pub(crate) fn drafter_upload(card: &Arc<Card>, bytes: &[u8]) -> super::super::R<DeviceBuffer> {
    let buffer = drafter_alloc(card, bytes.len())?;
    buffer.write(bytes).map_err(super::super::fail)?;
    Ok(buffer)
}

/// The reservation the drafter's small buffers lie in.
fn reserve_small(card: &Arc<Card>) -> Result<GrowableBuffer, crate::driver::DriverError> {
    card.reserve_growable(SMALL_RESERVATION, GRANULE as usize)
}
