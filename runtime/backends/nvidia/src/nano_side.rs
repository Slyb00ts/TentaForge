// =============================================================================
// File: nano_side.rs
// Description: A second stream of a Nano stage, whose launches run beside the default stream's between two points of a pass.
// Example: side.fork()?; program.launch(&grid, &args, side.stream()?.as_deref())?; side.end()?; side.join()?;
// =============================================================================

use super::error;
use crate::driver::{Card, Event, Stream, StreamKind};
use crate::engine::{EngineError, target_of};
use crate::kernel::Target;
use std::sync::{Arc, Mutex, MutexGuard};

/// Whether a layer's expert branch and small launches run beside its attention. They do on the RTX 3090. The GB10 loses by
/// it as soon as the next pass is queued behind this one, which a server always does: one client of MXFP4 decoded at
/// 27 tok/s so and at 40 with the experts alone beside the shared branch
/// (`evidence/TF-P02-142/nvidia-one-client-20261224.md`).
pub(super) const fn forks_early(target: Target) -> bool {
    !matches!(target, Target::Sm121a)
}

/// What runs beside the default stream, or on it where [`Self::beside_attention`] has none. In a recorded row the two
/// events alone order its launches with the others, so no launch of either road waits for memory alone. Launched one by one
/// they are in order with everything on the default stream, for the stream is a blocking one: a row that fails between the
/// two events leaves nothing that a wait for the card would miss.
pub(super) struct SideRoad(Option<Road>);

struct Road {
    begun: Event,
    done: Event,
    stream: Mutex<Stream>,
}

impl SideRoad {
    pub(super) fn new(card: &Arc<Card>) -> Result<Self, EngineError> {
        Ok(Self(Some(Road {
            begun: card.create_event()?,
            done: card.create_event()?,
            stream: Mutex::new(card.create_stream(StreamKind::blocking())?),
        })))
    }

    /// A road for launches beside the attention, the default stream itself where the target does not fork so early.
    pub(super) fn beside_attention(card: &Arc<Card>) -> Result<Self, EngineError> {
        if forks_early(target_of(card)?) {
            Self::new(card)
        } else {
            Ok(Self(None))
        }
    }

    /// Start a road behind what the default stream has queued. What goes to [`Self::stream`] from here to [`Self::end`] runs
    /// beside the default stream's own work, up to [`Self::join`].
    pub(super) fn fork(&self) -> Result<(), EngineError> {
        let Some(road) = &self.0 else { return Ok(()) };
        road.begun.record(None)?;
        Ok(road.stream()?.wait_event(&road.begun)?)
    }

    /// The road's stream, `None` where that is the default one.
    pub(super) fn stream(&self) -> Result<Option<MutexGuard<'_, Stream>>, EngineError> {
        self.0.as_ref().map(Road::stream).transpose()
    }

    pub(super) fn end(&self) -> Result<(), EngineError> {
        let Some(road) = &self.0 else { return Ok(()) };
        Ok(road.done.record(Some(&*road.stream()?))?)
    }

    /// Make the default stream wait for the road that [`Self::end`] ended.
    pub(super) fn join(&self) -> Result<(), EngineError> {
        let Some(road) = &self.0 else { return Ok(()) };
        Ok(road.done.hold_default()?)
    }
}

impl Road {
    fn stream(&self) -> Result<MutexGuard<'_, Stream>, EngineError> {
        self.stream.lock().map_err(error)
    }
}
