// =============================================================================
// File: held/steps.rs
// Description: The step buffers a hybrid engine's build allocates, counted by `held`'s rule: a buffer of a granule or more
//              its own allocation, a smaller one a range of the step buffers' own reservation.
// Example: let x = held::step_zeros(card, bytes)?;
// =============================================================================

use std::sync::Arc;

use super::{GRANULE, HeldKind, SMALL_RESERVATION, counted};
use crate::driver::{Card, DeviceBuffer, GrowableBuffer};

/// **`bytes` of zeros as a step buffer on `card`**, counted where a build on this thread counts its step buffers.
///
/// # Errors
/// A driver refusal.
pub(crate) fn step_zeros(card: &Arc<Card>, bytes: usize) -> super::super::R<DeviceBuffer> {
    match counted(card, HeldKind::Steps, bytes.max(16), reserve_small)? {
        Some(range) => Ok(range),
        None => super::super::zeros(card, bytes),
    }
}

/// **`bytes` uploaded as a step buffer on `card`** (the rotary tables), counted as [`step_zeros`].
///
/// # Errors
/// A driver refusal.
pub(crate) fn step_upload(card: &Arc<Card>, bytes: &[u8]) -> super::super::R<DeviceBuffer> {
    match counted(card, HeldKind::Steps, bytes.len().max(16), reserve_small)? {
        Some(range) => {
            range.write(bytes).map_err(super::super::fail)?;
            Ok(range)
        }
        None => super::super::upload(card, bytes),
    }
}

/// The reservation the step buffers' small ones lie in.
fn reserve_small(card: &Arc<Card>) -> Result<GrowableBuffer, crate::driver::DriverError> {
    card.reserve_growable(SMALL_RESERVATION, GRANULE as usize)
}
