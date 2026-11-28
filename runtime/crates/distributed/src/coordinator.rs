// =============================================================================
// File: coordinator.rs
// Description: The ten steps in one place, and the collocated mode that is the same ten steps.
// Example: let received = coordinator.transfer_delta(&mut channel, &delta)?;
// =============================================================================

//! Chapter 29 makes the collocated mode first class: on one node the handoff epoch degenerates to a
//! local publication of state with no network transfer, and **the protocol stays semantically
//! identical**.
//!
//! The temptation is to give it a shorter path. That would be two semantics, and two semantics
//! drift. So the only thing the mode changes here is which [`DeltaChannel`] the bytes go through —
//! a socket or a queue in this process — and the delta is encoded and decoded by the same codec
//! either way. `collocated_handoff_is_semantically_identical` runs one assertion set through both.
//!
//! The delta may be moved only once the fence is durable and the delta is closed for exactly the
//! reported set, which is why [`HandoffCoordinator::transfer_delta`] asks the epoch machine first.

use crate::epoch::{HandoffEpochMachine, HandoffPhase};
use crate::error::{HandoffError, HandoffErrorKind, HandoffResult};
use crate::wire::{HandoffDelta, decode_delta, encode_delta};
use std::collections::VecDeque;
use std::fmt;

/// Where the final delta's bytes go.
///
/// One byte string in, one byte string out. Deliberately not a typed `HandoffDelta` in and out: the
/// receiving side must decode untrusted bytes, and a channel that moved a struct would let the
/// collocated mode skip the decoding the distributed mode has to do.
pub trait DeltaChannel: fmt::Debug {
    fn send_delta(&mut self, bytes: &[u8]) -> HandoffResult<()>;
    fn receive_delta(&mut self) -> HandoffResult<Vec<u8>>;
}

/// The channel of a handoff that does not leave the node.
///
/// It still carries bytes, and the receiver still decodes them with the bounded decoder. What it
/// does not do is open a socket.
#[derive(Debug, Default)]
pub struct CollocatedChannel {
    queue: VecDeque<Vec<u8>>,
}

impl CollocatedChannel {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl DeltaChannel for CollocatedChannel {
    fn send_delta(&mut self, bytes: &[u8]) -> HandoffResult<()> {
        self.queue.push_back(bytes.to_vec());
        Ok(())
    }

    fn receive_delta(&mut self) -> HandoffResult<Vec<u8>> {
        self.queue.pop_front().ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::WireTruncated {
                needed: 1,
                available: 0,
            })
        })
    }
}

/// Whether the two ends of this handoff are two nodes or one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HandoffMode {
    /// Two nodes, a real transfer.
    Distributed,
    /// One node. The epoch degenerates to a local publication; the protocol does not.
    Collocated,
}

impl HandoffMode {
    pub const ALL: [Self; 2] = [Self::Distributed, Self::Collocated];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Distributed => "distributed",
            Self::Collocated => "collocated",
        }
    }

    /// Whether this mode moves bytes between nodes. It changes the channel and nothing else.
    #[must_use]
    pub const fn crosses_the_network(self) -> bool {
        matches!(self, Self::Distributed)
    }
}

/// One handoff, driven through chapter 29's ten steps.
#[derive(Debug)]
pub struct HandoffCoordinator {
    mode: HandoffMode,
    machine: HandoffEpochMachine,
}

impl HandoffCoordinator {
    #[must_use]
    pub const fn new(mode: HandoffMode, machine: HandoffEpochMachine) -> Self {
        Self { mode, machine }
    }

    #[must_use]
    pub const fn mode(&self) -> HandoffMode {
        self.mode
    }

    #[must_use]
    pub const fn machine(&self) -> &HandoffEpochMachine {
        &self.machine
    }

    pub const fn machine_mut(&mut self) -> &mut HandoffEpochMachine {
        &mut self.machine
    }

    /// Step 6, carried out: the closed delta goes over the channel and comes back decoded.
    ///
    /// Refused before the delta is closed, which is refused before the fence is durable. The bytes
    /// that arrive are decoded by [`decode_delta`], which trusts none of them, in both modes.
    pub fn transfer_delta(
        &self,
        channel: &mut dyn DeltaChannel,
        delta: &HandoffDelta,
    ) -> HandoffResult<HandoffDelta> {
        if self.machine.phase() != HandoffPhase::DeltaClosed {
            return Err(HandoffError::new(
                HandoffErrorKind::FinalDeltaBeforeDurableFence,
            ));
        }
        channel.send_delta(&encode_delta(delta))?;
        let bytes = channel.receive_delta()?;
        decode_delta(&bytes)
    }
}
