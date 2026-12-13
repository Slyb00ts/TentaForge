// =============================================================================
// File: slot_copies.rs
// Description: The copy queue of a model's weights kept in host memory: each staged unit (a layer's
//              span) copied into its card slot on the card's SDMA engine, behind the consumed signal
//              of the slot's unit before it and lowering its own ready signal, so the next layer's
//              copy runs while the compute queue reads the current one (`tenta_spill::CardSlots`).
// Example: copies.arm(unit)?; copies.copy(unit, behind, slot, source, bytes)?; copies.wait()?;
// =============================================================================

//! **Two engines, one card, the ring's signals.** The compute queue gates a unit's first reader on
//! its ready signal and lowers its consumed signal after its last reader
//! ([`WhisperRunner::gate_next`](super::whisper_runner::WhisperRunner::gate_next),
//! [`WhisperRunner::hand_off_last`](super::whisper_runner::WhisperRunner::hand_off_last)); the SDMA
//! queue polls the consumed signal of the slot's unit before it off its armed value, copies the unit,
//! and fences its ready signal to zero, as the streamed KV ring orders its banks
//! (`schedule::kv_stream`). The host arms both signals of a unit before either queue is given a
//! packet naming them, and waits for nothing in between.
//!
//! **Why the DMA engine.** A `CopyFlat` dispatch on a second compute queue hid 13 % of its time beside
//! memory-bound compute (`ring_queue`'s card test: a 256 MiB fetch 9.3 ms alone, 14.9 ms of compute,
//! 23.0 ms together): its workgroups take the compute units the products need. The SDMA engine takes
//! none of them.
//!
//! **A pass that fails** answers by `tenta_spill::CardSlots::fail`. Where every reader it handed the
//! compute queue is known retired, [`SlotCopies::abandon`] lowers every signal the pass armed from the
//! host and drains the queue, so the engine polls no consumed signal no reader will lower. Where a
//! compute submission's completion is uncertain, nothing is lowered (a reader may still be reading a
//! slot, and its consumed gate is what keeps the next copy off it): the slots are quarantined, the
//! submission record stays, and on drop the queue is retired by its retention record while the signal
//! bank is kept mapped for the process ([`RingSignals`]' drop), as the card's retention owner keeps what
//! a queue it cannot prove quiescent may still touch (ADR-0032).

use std::io;
use std::time::Duration;

use std::mem::ManuallyDrop;

use super::ring_queue::RingSignals;
use crate::queue::sdma::{COPY_BYTES_MOST, SdmaQueue, copy_linear, fence_write, poll_not_equal};
use crate::submit::NativeContext;

/// How long the copies of one pass may run before they are reported lost.
const DEADLINE: Duration = Duration::from_secs(120);

/// **The copy queue of a model's card slots**: the SDMA queue, two ring signals a unit (ready,
/// consumed), the units the pass in flight has armed, its last submission until its completion is
/// confirmed, and whether a submission of either queue was left uncertain. Every part of it is host
/// memory (the SDMA queue's ring, control page and placeholders, `queue::sdma`), so it takes nothing
/// from the card.
pub(crate) struct SlotCopies {
    sdma: ManuallyDrop<SdmaQueue>,
    signals: ManuallyDrop<RingSignals>,
    units: usize,
    armed: usize,
    published: Option<u64>,
    uncertain: bool,
}

impl SlotCopies {
    /// **A copy queue on `context`'s card for passes of at most `units` staged units.**
    ///
    /// # Errors
    /// No unit, or a queue or signal bank the card refuses.
    pub(crate) fn open(context: &NativeContext, units: usize) -> io::Result<Self> {
        Ok(Self {
            sdma: ManuallyDrop::new(SdmaQueue::create(context)?),
            signals: ManuallyDrop::new(RingSignals::open(context, 2 * units)?),
            units,
            armed: 0,
            published: None,
            uncertain: false,
        })
    }

    /// The address of unit `unit`'s ready signal.
    pub(crate) fn ready(&self, unit: usize) -> u64 {
        self.signals.va(2 * unit)
    }

    /// The address of unit `unit`'s consumed signal.
    pub(crate) fn consumed(&self, unit: usize) -> u64 {
        self.signals.va(2 * unit + 1)
    }

    /// **Arms unit `unit`'s ready and consumed signals**, the pass's next unit, before any packet names them.
    ///
    /// # Errors
    /// A unit out of the pass's order or past the bank.
    pub(crate) fn arm(&mut self, unit: usize) -> io::Result<()> {
        if unit != self.armed || unit >= self.units {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a weights slot's unit {unit} out of its pass's order or past its {} signals",
                    self.units
                ),
            ));
        }
        self.signals.arm(2 * unit)?;
        self.signals.arm(2 * unit + 1)?;
        self.armed += 1;
        Ok(())
    }

    /// **Submits unit `unit`'s copy**, armed: a poll of `behind`'s consumed signal off its armed value where its slot
    /// held that unit before, the `bytes` at `source` into `slot`, then a fence lowering `unit`'s ready signal. The
    /// engine runs it as soon as its poll passes, while the host still builds the pass.
    ///
    /// # Errors
    /// A unit not armed or behind a later one, no byte, or the queue's refusal.
    pub(crate) fn copy(
        &mut self,
        unit: usize,
        behind: Option<usize>,
        slot: u64,
        source: u64,
        bytes: u64,
    ) -> io::Result<()> {
        if unit >= self.armed || behind.is_some_and(|behind| behind >= unit) || bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a weights slot's copy of a unit not armed, behind a later unit, or of no byte",
            ));
        }
        let mut packets = Vec::new();
        if let Some(behind) = behind {
            packets.extend(poll_not_equal(self.consumed(behind) + 8, 1));
        }
        let mut at = 0;
        while at < bytes {
            let count = (bytes - at).min(COPY_BYTES_MOST as u64);
            packets.extend(copy_linear(slot + at, source + at, count as usize)?);
            at += count;
        }
        packets.extend(fence_write(self.ready(unit) + 8, 0));
        // (a submission refused part way may have reached the engine: its outcome is uncertain)
        match self.sdma.submit(&packets) {
            Ok(index) => {
                self.published = Some(index);
                Ok(())
            }
            Err(error) => {
                self.uncertain = true;
                Err(error)
            }
        }
    }

    /// **Waits for every copy of the pass** (its readers have run, so its copies have landed) and ends the pass. The
    /// submission record is dropped only once its completion is confirmed; a wait that fails leaves it and marks the
    /// queue uncertain.
    ///
    /// # Errors
    /// A copy that faults or outlives the deadline.
    pub(crate) fn wait(&mut self) -> io::Result<()> {
        if let Some(index) = self.published {
            if let Err(error) = self.sdma.wait(index, DEADLINE) {
                self.uncertain = true;
                return Err(error);
            }
            self.published = None;
        }
        self.armed = 0;
        Ok(())
    }

    /// **A compute submission that read the slots was left uncertain**: nothing of the pass is lowered, and the queue
    /// and its signals are kept as a queue the card cannot prove quiescent is kept.
    pub(crate) fn hold_uncertain(&mut self) {
        self.uncertain = true;
    }

    /// **Lets a failed pass's copies go, its readers known retired** (`tenta_spill::PassFailure::OpenGates`: no
    /// reader of the pass was handed to the compute queue, or every one's completion was confirmed): every signal
    /// the pass armed is lowered from the host, so no copy polls a reader that will never run, and the queue is
    /// drained ([`Self::wait`]). Never called while a reader may still run.
    ///
    /// # Errors
    /// [`Self::wait`]'s, or a copy submission whose outcome was left uncertain.
    pub(crate) fn abandon(&mut self) -> io::Result<()> {
        for unit in 0..self.armed {
            self.signals.lower(2 * unit)?;
            self.signals.lower(2 * unit + 1)?;
        }
        self.wait()?;
        if self.uncertain {
            return Err(io::Error::other(
                "a weights slot copy's submission has an uncertain outcome: the slots may still be written",
            ));
        }
        Ok(())
    }
}

impl Drop for SlotCopies {
    /// **Retires the queue and gives the signal bank back** where nothing is uncertain: the queue's last submission
    /// confirmed and no compute submission left uncertain, the queue retired with certainty. Anything else keeps the
    /// bank mapped for the process ([`RingSignals`]' own drop), the queue retired by its retention record.
    fn drop(&mut self) {
        // Safety: each taken once, here.
        let (sdma, signals) = unsafe {
            (
                ManuallyDrop::take(&mut self.sdma),
                ManuallyDrop::take(&mut self.signals),
            )
        };
        if self.uncertain || self.published.is_some() {
            drop(sdma);
            drop(signals);
            return;
        }
        if sdma.retire() {
            signals.give_back();
        } else {
            drop(signals);
        }
    }
}
