// =============================================================================
// File: script.rs
// Description: One card's packets for a whole NemoChonk block or step with the turns between them, the signals the cards and the host lower for one another, and the buffers both cards reach.
// Example: script.stage([packet]); script.post(signals.address(slot))?; let ticket = submitted(&mut card, &script)?;
// =============================================================================

//! A block of rows ([`super::block`]) and a single token ([`super::decode`]) reach a card as one submission each. Inside it
//! the card waits for the other card and for the host by signals. A signal stands at one until what it speaks of is
//! there, and whoever wrote that lowers it.

use super::refused;
use super::rows::READ_BEHIND;
use super::sparse::Choice;
use super::target::PairCard;
use crate::kernels::group::{SIGNAL_KIND_USER, SIGNAL_STRIDE};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::SubmittedPlan;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

/// The longest a card may be on its way to one event. A whole block takes a part of a second.
const PATIENCE: Duration = Duration::from_secs(20);

/// Places in one buffer, one behind the other. A walk may read behind the last row of a plane.
pub(super) struct Shelf(pub(super) u64);

impl Shelf {
    pub(super) fn take(&mut self, bytes: usize) -> u64 {
        let at = self.0;
        self.0 = (at + (bytes + READ_BEHIND) as u64).next_multiple_of(4096);
        at
    }
}

/// The packets of one card, with the turns between them.
#[derive(Default)]
pub(super) struct Script {
    pub(super) plan: Vec<Dispatch>,
    /// What the first packet waits for.
    pub(super) gate: Option<u64>,
    /// Behind a packet: the signal it lowers, and the one the next packet waits for. Zero is none.
    pub(super) turns: Vec<(usize, u64, u64)>,
    /// The packets that score positions, and the block's rows each scores them for. Their workgroups follow the block's
    /// place in the seat.
    scored: Vec<(usize, Range<usize>)>,
}

impl Script {
    /// Sets the packets to a block that starts at position `first`.
    pub(super) fn set(&mut self, first: usize) -> io::Result<()> {
        for (packet, rows) in &self.scored {
            let groups = Choice::groups(rows.len(), first + rows.end);
            self.plan[*packet].workgroups = u32::try_from(groups).map_err(super::other)?;
        }
        Ok(())
    }
    /// Packets that may run beside each other, behind all before them.
    pub(super) fn stage(&mut self, stage: impl IntoIterator<Item = Dispatch>) {
        for (i, mut packet) in stage.into_iter().enumerate() {
            packet.barrier = i == 0;
            self.plan.push(packet);
        }
    }
    /// The choice of positions for `rows` of the block: the scores, then the lists.
    pub(super) fn choose(&mut self, choice: &Choice, rows: Range<usize>) -> io::Result<()> {
        self.scored.push((self.plan.len(), rows));
        for packet in choice.packets(choice.stride)? {
            self.stage([packet]);
        }
        Ok(())
    }
    /// Lowers a signal once all packets so far have retired.
    pub(super) fn post(&mut self, signal: u64) -> io::Result<()> {
        let after = self.plan.len().checked_sub(1);
        let after = after.ok_or_else(|| refused("a card that has nothing to tell yet"))?;
        self.turns.push((after, signal, 0));
        Ok(())
    }
    /// Holds the packets behind this one until a signal is lowered.
    pub(super) fn wait(&mut self, signal: u64) -> io::Result<()> {
        let Some(after) = self.plan.len().checked_sub(1) else {
            return match self.gate.replace(signal) {
                None => Ok(()),
                Some(_) => Err(refused("a card that waits twice before it starts")),
            };
        };
        match self.turns.last_mut() {
            Some((last, _, wait)) if *last == after && *wait == 0 => *wait = signal,
            _ => self.turns.push((after, 0, signal)),
        }
        Ok(())
    }
}

/// Submits a script without waiting for it. The caller waits with [`PairCard::finish_plan`].
pub(super) fn submitted(card: &mut PairCard, script: &Script) -> io::Result<SubmittedPlan> {
    if let Some(gate) = script.gate {
        card.runner.gate_next(gate);
    }
    let turns = script.turns.iter();
    let submitted = turns
        .copied()
        .try_for_each(|(after, posted, done)| card.runner.turn_to_host_after(after, posted, done))
        .and_then(|()| card.runner.submit_deferred(&script.plan));
    if submitted.is_err() {
        card.runner.unlink();
    }
    submitted
}

/// A buffer the first card's peer reaches too, where there is one. It is given back only once the peer has let it go.
pub(super) struct Joint {
    pub(super) buffer: ManuallyDrop<MemoryBuffer>,
    peer: Option<NativeContext>,
}

impl Joint {
    pub(super) fn of(buffer: MemoryBuffer, peer: Option<&NativeContext>) -> io::Result<Self> {
        // A mapping that fails half way leaves the buffer with the process, which the wrapper sees to.
        let buffer = ManuallyDrop::new(buffer);
        if let Some(peer) = peer {
            buffer.map_into_peer(peer)?;
        }
        Ok(Self {
            buffer,
            peer: peer.cloned(),
        })
    }
    /// Where an address of the buffer lies in it.
    pub(super) fn offset(&self, address: u64) -> io::Result<usize> {
        address
            .checked_sub(self.buffer.va())
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| refused("a write in front of the planes of a card"))
    }
}

impl Drop for Joint {
    fn drop(&mut self) {
        let free = match &self.peer {
            Some(peer) => self.buffer.unmap_from_peer(peer).is_ok(),
            None => true,
        };
        if free {
            // SAFETY: dropped once, here, and never used behind it.
            unsafe { ManuallyDrop::drop(&mut self.buffer) };
        }
    }
}

/// The signals of a block or a step, in host memory.
pub(super) struct Signals {
    joint: Joint,
    count: usize,
}

impl Signals {
    pub(super) const fn bytes(count: usize) -> u64 {
        (count * SIGNAL_STRIDE) as u64
    }
    /// `count` signals the first card and its peer reach.
    pub(super) fn open(
        first: &NativeContext,
        peer: Option<&NativeContext>,
        count: usize,
    ) -> io::Result<Self> {
        let mut buffer = MemoryBuffer::allocate(first, Self::bytes(count), MemoryKind::HostData)?;
        buffer.zero()?;
        for slot in 0..count {
            buffer.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
        }
        Ok(Self {
            joint: Joint::of(buffer, peer)?,
            count,
        })
    }
    /// The address of the first signal. The next one lies [`SIGNAL_STRIDE`] behind it.
    pub(super) fn va(&self) -> u64 {
        self.joint.buffer.va()
    }
    /// Raises every signal. What was written for the cards goes first: their memory is reached through write-combining
    /// buffers.
    pub(super) fn raise(&mut self) -> io::Result<()> {
        for slot in 0..self.count {
            self.joint
                .buffer
                .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)?;
        }
        fence(Ordering::SeqCst);
        Ok(())
    }
    /// Lowers a signal behind everything written so far.
    pub(super) fn lower(&mut self, slot: usize) -> io::Result<()> {
        fence(Ordering::SeqCst);
        self.joint
            .buffer
            .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 0)
    }
    /// Waits until a card has lowered a signal. `what` names it in the refusal of a card that does not come.
    pub(super) fn await_lowered(&self, slot: usize, what: impl Fn() -> String) -> io::Result<()> {
        let at = slot * SIGNAL_STRIDE + 8;
        let start = Instant::now();
        while self.joint.buffer.read_u64_volatile(at)? != 0 {
            if start.elapsed() > PATIENCE {
                let text = format!("NemoChonk: the first card did not reach {}", what());
                return Err(io::Error::new(io::ErrorKind::TimedOut, text));
            }
            std::hint::spin_loop();
        }
        fence(Ordering::Acquire);
        Ok(())
    }
}

/// The address of a signal of a run that starts at `first`.
pub(super) const fn signal_at(first: u64, slot: usize) -> u64 {
    first + (slot * SIGNAL_STRIDE) as u64
}
