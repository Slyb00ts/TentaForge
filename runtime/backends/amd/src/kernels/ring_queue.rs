// =============================================================================
// File: ring_queue.rs
// Description: The copy queue of the streamed KV ring (memory plan of 2026-11-14, section 3.6b): the
//              bank of ready and consumed signals, and the two enqueue calls that order a layer's
//              fetch on a second queue of the card against its attention on the first. A card test
//              holds the order and measures the copy against compute running beside it.
// Example: let signals = RingSignals::open(&context, 4)?; queues.fetch(&mut copy_runner, &plan, 0, &[])?;
// =============================================================================

//! **The two fences are the signals the tensor group's exchange already uses** (E3,
//! `DispatchRunner::enqueue_linked`): a barrier-AND packet after a plan's last dispatch decrements a
//! signal, and a barrier-AND packet ahead of a plan's first dispatch holds the queue until the signals
//! it names are zero, on the device. A layer's **ready** signal is armed to one by the host, lowered by
//! the copy queue after the layer's last copy retires, and gates the layer's first attention dispatch
//! on the attention queue; its **consumed** signal is armed to one, lowered by the attention queue
//! after the layer's last attention dispatch retires, and gates the next fetch that reuses its slots on
//! the copy queue. Nothing waits on the host in between (the host arms before it enqueues).
//!
//! The signal bank is one host-coherent buffer of 64-byte slots (kind, value, the event words), the
//! layout of every other bank here (`group::signal_bank`).

use std::io;
use std::mem::ManuallyDrop;

use crate::kernels::group::{SIGNAL_KIND_USER, SIGNAL_STRIDE};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

/// **A bank of ring signals**: `count` user signals in host-coherent memory, all lowered, armed one
/// at a time by [`Self::arm`]. Kept mapped on drop (a queue may still read it, ADR-0032).
pub struct RingSignals {
    buffer: ManuallyDrop<MemoryBuffer>,
    count: usize,
}

impl RingSignals {
    /// A bank of `count` signals on `context`'s card.
    ///
    /// # Errors
    ///
    /// An allocation that fails, or a bank of no signal.
    pub fn open(context: &NativeContext, count: usize) -> io::Result<Self> {
        if count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a signal bank of no signal",
            ));
        }
        let mut buffer = ManuallyDrop::new(MemoryBuffer::allocate(
            context,
            (count * SIGNAL_STRIDE) as u64,
            MemoryKind::HostData,
        )?);
        buffer.zero()?;
        for slot in 0..count {
            buffer.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
        }
        Ok(Self { buffer, count })
    }

    /// Signals in the bank.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// The address of signal `slot`.
    #[must_use]
    pub fn va(&self, slot: usize) -> u64 {
        self.buffer.va() + (slot * SIGNAL_STRIDE) as u64
    }

    /// Arms signal `slot` to one: the queue that lowers it is not yet enqueued.
    ///
    /// # Errors
    ///
    /// A slot past the bank.
    pub fn arm(&mut self, slot: usize) -> io::Result<()> {
        if slot >= self.count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a signal past the bank",
            ));
        }
        self.buffer.write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)
    }

    /// Writes `value` into signal `slot` from the host.
    ///
    /// # Errors
    ///
    /// A slot past the bank.
    pub fn set(&mut self, slot: usize, value: u64) -> io::Result<()> {
        if slot >= self.count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a signal past the bank",
            ));
        }
        self.buffer
            .write_u64_volatile(slot * SIGNAL_STRIDE + 8, value)
    }

    /// Lowers signal `slot` from the host: a gate on it opens.
    ///
    /// # Errors
    ///
    /// A slot past the bank.
    pub fn lower(&mut self, slot: usize) -> io::Result<()> {
        if slot >= self.count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a signal past the bank",
            ));
        }
        self.buffer.write_u64_volatile(slot * SIGNAL_STRIDE + 8, 0)
    }
}

/// **A signal's value as another thread of this process reads and writes it** (a staged pass's
/// reading thread lowers a layer's ready signal and polls a consumed one, `schedule::kv_stage`):
/// volatile words of a bank that stays mapped for the process's life ([`RingSignals`]' drop), so
/// the word outlives every thread that holds it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SignalWord(std::ptr::NonNull<u64>);

// Safety: the word is device-shared memory that stays mapped, read and written whole and volatile;
// what orders a write against a read is the signal's own protocol (armed by the host before the
// queues that lower or wait on it are enqueued).
unsafe impl Send for SignalWord {}
unsafe impl Sync for SignalWord {}

impl SignalWord {
    /// The signal's value now.
    #[must_use]
    pub(crate) fn load(self) -> u64 {
        // Safety: the type's invariant
        unsafe { std::ptr::read_volatile(self.0.as_ptr()) }
    }

    /// Writes the signal's value (zero opens a gate on it).
    pub(crate) fn store(self, value: u64) {
        // Safety: the type's invariant
        unsafe { std::ptr::write_volatile(self.0.as_ptr(), value) }
    }
}

impl RingSignals {
    /// Signal `slot`'s value word, for another thread.
    ///
    /// # Errors
    /// A slot past the bank.
    pub(crate) fn word(&self, slot: usize) -> io::Result<SignalWord> {
        if slot >= self.count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a signal past the bank",
            ));
        }
        self.buffer
            .host_word(slot * SIGNAL_STRIDE + 8)
            .map(SignalWord)
    }
}

impl RingSignals {
    /// **Frees the bank**, where every queue that could read or write it has been retired with certainty (its
    /// owner's proof): the bank's buffer goes back through the card's retention owner as any buffer does, instead of
    /// staying mapped for the process.
    pub(crate) fn give_back(self) {
        let mut this = ManuallyDrop::new(self);
        // Safety: `this` is never dropped, so the buffer is taken once.
        drop(unsafe { ManuallyDrop::take(&mut this.buffer) });
    }
}

impl Drop for RingSignals {
    fn drop(&mut self) {
        // Safety: taken once, here; kept mapped rather than freed under a queue that may still read it.
        crate::kernels::group::keep_mapped(unsafe { ManuallyDrop::take(&mut self.buffer) });
    }
}

/// **Enqueues `layer`'s fetch on the copy runner**: arms `ready`, holds the plan behind the
/// `consumed` signals of the layers whose slots it reuses, and lowers `ready` after its last copy
/// retires. Returns the submission to wait for (the copy runner's completion).
///
/// # Errors
///
/// An empty plan, a signal past the bank, or the queue's refusal.
pub fn enqueue_fetch(
    copy: &mut DispatchRunner,
    signals: &mut RingSignals,
    plan: &[Dispatch],
    ready: usize,
    reuses: &[usize],
) -> io::Result<u64> {
    signals.arm(ready)?;
    let gate: Vec<u64> = reuses.iter().map(|slot| signals.va(*slot)).collect();
    copy.enqueue_linked(plan, 0, &gate, &[signals.va(ready)], true)
}

/// **Enqueues `layer`'s attention on the attention runner**: holds the plan behind `ready` and, after
/// its last dispatch retires, lowers `consumed` (armed here), which frees the layer's slots.
///
/// # Errors
///
/// An empty plan, a signal past the bank, or the queue's refusal.
pub fn enqueue_read(
    attend: &mut DispatchRunner,
    signals: &mut RingSignals,
    plan: &[Dispatch],
    ready: usize,
    consumed: usize,
) -> io::Result<u64> {
    signals.arm(consumed)?;
    attend.enqueue_linked(plan, 0, &[signals.va(ready)], &[signals.va(consumed)], true)
}

#[cfg(test)]
mod card_tests {
    use super::*;
    use crate::kernels::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP};
    use crate::kernels::program::Program;
    use std::time::{Duration, Instant};

    fn copy(destination: u64, source: u64, bytes: usize) -> Dispatch {
        let quads = bytes / COPY_QUAD_BYTES;
        Dispatch {
            program: Program::CopyFlat,
            barrier: true,
            workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
            arguments: vec![(0, destination), (8, source), (16, quads as u64)],
        }
    }

    const WAIT: Duration = Duration::from_secs(60);

    /// **The copy queue's order and its cost** (card tests (b) and part of (a) of the order):
    /// 1. a layer's read waits for its fetch: 256 MiB of registered user pages with a pattern are
    ///    fetched into a card buffer on a second queue and read from it on the first, gated on the
    ///    ready signal; the bytes read equal the pattern;
    /// 2. the fetch's rate over registered user pages, alone;
    /// 3. a compute-sized plan (device to device copies, the attention's memory-bound shape) alone,
    ///    then the same beside the fetch on the other queue: the hidden fraction is
    ///    `(compute + fetch - together) / fetch`. Printed, diagnostic.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn a_fetch_lands_before_its_read_and_overlaps_compute() {
        let mut attend = DispatchRunner::open_unprobed().expect("the card opens");
        let mut copy_runner =
            DispatchRunner::open_unprobed_on(attend.context().clone()).expect("a second queue");
        let mut signals = RingSignals::open(attend.context(), 4).expect("signals");
        let bytes = 256 << 20;
        let pattern: Vec<u8> = (0..bytes)
            .map(|at| (at as u32).wrapping_mul(2_654_435_761) as u8)
            .collect();
        let (mut host, _) = MemoryBuffer::allocate_user_pages(
            attend.context(),
            bytes as u64,
            MemoryKind::UserPages,
        )
        .expect("user pages");
        host.write(0, &pattern).expect("pattern");
        let ring = attend.allocate_device(bytes as u64).expect("ring");
        let out = attend.allocate_device(bytes as u64).expect("out");
        // 1. order: the read is enqueued first, behind a ready signal armed before it, and must still
        // see the fetched bytes
        signals.arm(0).expect("armed");
        let read = enqueue_read(
            &mut attend,
            &mut signals,
            &[copy(out.va(), ring.va(), bytes)],
            0,
            1,
        )
        .expect("the read");
        let fetch = enqueue_fetch(
            &mut copy_runner,
            &mut signals,
            &[copy(ring.va(), host.va(), bytes)],
            0,
            &[],
        )
        .expect("the fetch");
        copy_runner.wait_enqueued(fetch, WAIT).expect("fetch done");
        attend.wait_enqueued(read, WAIT).expect("read done");
        let mut got = vec![0u8; bytes];
        out.read(0, &mut got).expect("out read");
        assert!(
            got == pattern,
            "the read saw bytes the fetch had not landed"
        );
        // 2. the fetch alone
        let rate = |seconds: f64, bytes: usize| bytes as f64 / seconds / 1e9;
        let mut alone = f64::INFINITY;
        for _ in 0..3 {
            let started = Instant::now();
            let fetch = enqueue_fetch(
                &mut copy_runner,
                &mut signals,
                &[copy(ring.va(), host.va(), bytes)],
                2,
                &[],
            )
            .expect("fetch");
            copy_runner.wait_enqueued(fetch, WAIT).expect("done");
            alone = alone.min(started.elapsed().as_secs_f64());
        }
        println!(
            "ring-fetch alone bytes={bytes} seconds={alone:.5} rate_gb_s={:.1}",
            rate(alone, bytes)
        );
        // 3. compute-shaped work alone and beside the fetch
        let work_bytes = 512 << 20;
        let a = attend.allocate_device(work_bytes as u64).expect("a");
        let b = attend.allocate_device(work_bytes as u64).expect("b");
        let compute: Vec<Dispatch> = (0..8)
            .map(|round| {
                if round % 2 == 0 {
                    copy(b.va(), a.va(), work_bytes)
                } else {
                    copy(a.va(), b.va(), work_bytes)
                }
            })
            .collect();
        let time_compute = |attend: &mut DispatchRunner| {
            let started = Instant::now();
            let submitted = attend
                .enqueue_linked(&compute, 0, &[], &[], true)
                .expect("compute");
            attend.wait_enqueued(submitted, WAIT).expect("compute done");
            started.elapsed().as_secs_f64()
        };
        let compute_alone = (0..3)
            .map(|_| time_compute(&mut attend))
            .fold(f64::INFINITY, f64::min);
        let mut together = f64::INFINITY;
        for _ in 0..3 {
            let started = Instant::now();
            let fetch = enqueue_fetch(
                &mut copy_runner,
                &mut signals,
                &[copy(ring.va(), host.va(), bytes)],
                3,
                &[],
            )
            .expect("fetch");
            let submitted = attend
                .enqueue_linked(&compute, 0, &[], &[], true)
                .expect("compute");
            attend.wait_enqueued(submitted, WAIT).expect("compute done");
            copy_runner.wait_enqueued(fetch, WAIT).expect("fetch done");
            together = together.min(started.elapsed().as_secs_f64());
        }
        let hidden = ((compute_alone + alone - together) / alone).clamp(0.0, 1.0);
        println!(
            "ring-overlap compute_alone={compute_alone:.5} fetch_alone={alone:.5} together={together:.5} hidden_fraction={hidden:.3}"
        );
        assert!(together < compute_alone + alone, "no overlap at all");
    }
}
