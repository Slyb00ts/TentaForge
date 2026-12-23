// =============================================================================
// File: nano_handoff.rs
// Description: The router's rows on their way to the host, copied beside the shared branch that the card goes on with.
// Example: handoff.send(&scores)?; shared.submit()?; let bytes = handoff.take(scores.len())?;
// =============================================================================

use super::{LATENT_ROW, ROUTER_ROWS};
use crate::driver::{Card, DeviceView, Event, PinnedBuffer, Stream, StreamKind};
use crate::engine::EngineError;
use std::sync::{Arc, Mutex, PoisonError};

/// Page-locked host bytes for the router's scores and latent rows of `rows` tokens.
pub(in crate::nano_arena) const fn handoff_bytes(rows: usize) -> usize {
    rows * 4 * (ROUTER_ROWS[0] + LATENT_ROW) as usize
}

/// A copy on a stream that the default stream does not wait for, so the host chooses the experts while the card computes.
/// The lock keeps the owner `Sync`. The stream drops first and waits for the copy.
pub(super) struct RouterHandoff {
    queued: Event,
    stream: Mutex<Stream>,
    pages: PinnedBuffer,
}

impl RouterHandoff {
    pub(super) fn bind(card: &Arc<Card>, rows: usize) -> Result<Self, EngineError> {
        Ok(Self {
            queued: card.create_event()?,
            stream: Mutex::new(card.create_stream(StreamKind::non_blocking())?),
            pages: card.alloc_pinned(handoff_bytes(rows))?,
        })
    }

    /// Queue the copy of what the default stream has written to `from` by now. Work queued later runs beside the copy, so
    /// it must leave these bytes alone until [`Self::take`] returned.
    pub(super) fn send(&mut self, from: &DeviceView<'_>) -> Result<(), EngineError> {
        let stream = self
            .stream
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        self.queued.record(None)?;
        stream.wait_event(&self.queued)?;
        Ok(from.read_async(&self.pages, 0, stream)?)
    }

    /// Wait for the copy alone and return its `bytes`.
    pub(super) fn take(&mut self, bytes: usize) -> Result<&[u8], EngineError> {
        self.stream
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .synchronize()?;
        let bytes = self.pages.as_slice().get(..bytes);
        bytes.ok_or_else(|| "oversized Nano handoff".into())
    }
}
