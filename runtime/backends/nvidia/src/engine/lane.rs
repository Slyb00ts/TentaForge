// =============================================================================
// File: lane.rs
// Description: A second stream a decode graph's recording forks independent launches onto (the products of one normed
//              input, the quantisers of two kinds), so the graph holds them as parallel branches. The kernels and
//              their arguments are the ones the single stream launches; only their order against each other is free.
// Example: let lane = SideLane::new(&card)?; lane.fork(&stream)?; /* launches on lane.stream() */ lane.join(&stream)?;
// =============================================================================

use std::sync::Arc;

use super::{R, fail};
use crate::driver::{Card, Event, Stream};

/// A side stream with the two events that fork it off a stream and join it back.
pub(super) struct SideLane {
    stream: Stream,
    forked: Event,
    joined: Event,
}

impl SideLane {
    pub(super) fn new(card: &Arc<Card>) -> R<Self> {
        Ok(Self {
            stream: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            forked: card.create_event().map_err(fail)?,
            joined: card.create_event().map_err(fail)?,
        })
    }

    pub(super) const fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Makes the lane wait for everything queued on `from` so far.
    pub(super) fn fork(&self, from: &Stream) -> R<()> {
        self.forked.record(Some(from)).map_err(fail)?;
        self.stream.wait_event(&self.forked).map_err(fail)
    }

    /// Makes `to` wait for everything queued on the lane so far.
    pub(super) fn join(&self, to: &Stream) -> R<()> {
        self.joined.record(Some(&self.stream)).map_err(fail)?;
        to.wait_event(&self.joined).map_err(fail)
    }
}
