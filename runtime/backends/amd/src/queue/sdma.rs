// =============================================================================
// File: sdma.rs
// Description: An SDMA queue: the copy engine's own KFD queue, fed linear-copy, fence and poll
//              packets, so the streamed KV ring's host-to-card copies run on a DMA engine beside the
//              compute queue instead of on its compute units. Typed packets, one commit road, the
//              process's one event set and the queue use record the AQL queue has.
// Example: let mut queue = SdmaQueue::create(&context)?; let at = queue.submit(&packets)?; queue.wait(at, timeout)?;
// =============================================================================

//! **The packets** are pinned to the Linux master sources, read as data
//! (`competitors/src-linux-sdma/`): SDMA 7.0 (gfx12) includes the **6.0** packet header
//! (`sdma_v7_0.c:41`, `sdma_v6_0_0_pkt_open.h`), every packet whole dwords, the first its header
//! (`op` in bits 7:0, `sub_op` in 15:8, `sdma_v6_0_0_pkt_open.h:111-117`).
//!
//! | packet | dwords | where |
//! |---|---|---|
//! | linear copy (`op` 1, `sub_op` 0, `CPV` bit 19) | header, `bytes - 1` (30 bits), 0, source low, source high, destination low, destination high, 0 | `sdma_v7_0.c:1756-1773` (`sdma_v7_0_emit_copy_buffer`), header bits `sdma_v6_0_0_pkt_open.h:135` (`CPV`), count mask `:152` |
//! | fence (`op` 5) | header with the memory type 3 (uncached) in bits 18:16, address low, address high, the 32-bit data | `sdma_v7_0.c:364-375` (`sdma_v7_0_ring_emit_fence`), `sdma_v6_0_0_pkt_open.h:4124-4127` (`MTYPE`) |
//! | poll memory (`op` 8) | header with `FUNC` 3 (equal) in bits 30:28 and `MEM_POLL` in bit 31, address low (`& 0xfffffffc`), address high, reference, mask, retry count 0xfff in bits 27:16 and interval in 15:0 | `sdma_v7_0.c:1183-1192` (`sdma_v7_0_ring_emit_pipeline_sync`), `sdma_v6_0_0_pkt_open.h:4504-4511` and `:4545-4552` |
//!
//! The poll's retry count 0xfff is the value the kernel's own pipeline sync waits with
//! (`sdma_v7_0.c:1191`); a card test holds that the poll does not fall through (a reuse that
//! overwrites a slot its reader has not finished fails the test, never hangs the engine).
//!
//! **The pointers are bytes, 64 bits wide**: the engine's read pointer is stored as bytes (`sdma_v7_0.c:173`) and the
//! host's write pointer is stored and rung as bytes (`sdma_v7_0.c:221-225`, `wptr << 2`).
//!
//! A linear copy moves at most [`COPY_BYTES_MOST`] bytes (`sdma_v7_0.c:1801`, `copy_max_bytes = 1 << 30`). **The pointers are bytes**: the write
//! pointer the host stores and the doorbell it rings with are the byte offset of the ring's end, a
//! number that only grows (the ring wraps by masking), and the read pointer the engine stores is the
//! same kind of number.
//!
//! **One submission, one fence.** [`SdmaQueue::submit`] appends its own fence packet writing the
//! submission's count to a word of the queue's control page; the wait reads that word, so a
//! submission is complete when the engine has retired every packet before its fence.

use super::events::{FaultWatch, KfdEventCalls, ProcessEvents};
use super::{
    CommitTarget, CommitWatch, CompletionProbe, Doorbell, contextual, destroy_queue, retire_queue,
    wait_recorded, wait_watched,
};
use crate::memory::retention::{CommitPermit, QueueBuffers, QueueUseRecord};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use crate::uapi::{self, KfdIoctlCreateQueueArgs};
use std::cell::Cell;
use std::io;
use std::marker::PhantomData;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

/// `KFD_IOC_QUEUE_TYPE_SDMA`.
const KFD_QUEUE_TYPE_SDMA: u32 = 1;
/// Bytes of the ring (a power of two; the pointers are bytes).
pub const RING_BYTES: usize = 256 * 1024;
/// The control page: the write pointer, the read pointer and the submission fence word.
const WRITE_POINTER_OFFSET: usize = 0;
const READ_POINTER_OFFSET: usize = 8;
const FENCE_OFFSET: usize = 64;
/// The most bytes one linear-copy packet moves (`sdma_v7_0.c:1801`).
pub const COPY_BYTES_MOST: usize = 1 << 30;

const OP_COPY: u32 = 1;
/// `CPV` of the copy header (`sdma_v6_0_0_pkt_open.h:135`, set by `sdma_v7_0.c:1768`).
const COPY_CPV: u32 = 1 << 19;
const OP_FENCE: u32 = 5;
const OP_POLL_REGMEM: u32 = 8;
/// Uncached memory type of a fence's write (bits 18:16).
const FENCE_MTYPE_UNCACHED: u32 = 3;
/// The compare functions "equal" and "not equal" and the memory-poll bit of a poll's header: the
/// `FUNC` field (bits 30:28) takes the wait-register-memory function codes, `3` the equal the kernel's
/// pipeline sync names (`sdma_v7_0.c:1186`, `/* equal */`), `4` the not-equal beside it.
const POLL_FUNC_EQUAL: u32 = 3;
const POLL_FUNC_NOT_EQUAL: u32 = 4;
const POLL_MEMORY: u32 = 1 << 31;

/// Dwords of a linear copy, a fence and a poll.
pub const COPY_DWORDS: usize = 8;
pub const FENCE_DWORDS: usize = 4;
pub const POLL_DWORDS: usize = 6;

/// **A linear copy of `bytes` from `source` to `destination`** (device virtual addresses).
///
/// # Errors
///
/// No byte, or more than [`COPY_BYTES_MOST`].
pub fn copy_linear(destination: u64, source: u64, bytes: usize) -> io::Result<[u32; COPY_DWORDS]> {
    if bytes == 0 || bytes > COPY_BYTES_MOST {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("an SDMA copy of {bytes} bytes (1 to {COPY_BYTES_MOST})"),
        ));
    }
    Ok([
        OP_COPY | COPY_CPV,
        (bytes - 1) as u32,
        0,
        source as u32,
        (source >> 32) as u32,
        destination as u32,
        (destination >> 32) as u32,
        0,
    ])
}

/// **A 32-bit fence write** of `data` at `address`, ordered after every packet before it.
#[must_use]
pub fn fence_write(address: u64, data: u32) -> [u32; FENCE_DWORDS] {
    [
        OP_FENCE | (FENCE_MTYPE_UNCACHED << 16),
        address as u32,
        (address >> 32) as u32,
        data,
    ]
}

/// **A poll of the 32-bit word at `address` until it equals `reference`** (all bits compared), the
/// engine retrying `retries` times at `interval` between reads and then going on.
#[must_use]
pub fn poll_equal(address: u64, reference: u32) -> [u32; POLL_DWORDS] {
    [
        OP_POLL_REGMEM | (POLL_FUNC_EQUAL << 28) | POLL_MEMORY,
        (address & 0xffff_fffc) as u32,
        (address >> 32) as u32,
        reference,
        0xffff_ffff,
        4 | (0xfff << 16),
    ]
}

/// **A poll of the 32-bit word at `address` until it differs from `reference`** (all bits compared),
/// with [`poll_equal`]'s retries and interval: the KV ring's wait for a signal to leave its armed value,
/// whatever it is lowered to.
#[must_use]
pub fn poll_not_equal(address: u64, reference: u32) -> [u32; POLL_DWORDS] {
    let mut poll = poll_equal(address, reference);
    poll[0] = OP_POLL_REGMEM | (POLL_FUNC_NOT_EQUAL << 28) | POLL_MEMORY;
    poll
}

/// A queue's submission, a plan of packets written in order.
struct SdmaCommit<'a> {
    descriptor: &'a mut MemoryBuffer,
    doorbell: &'a Doorbell,
    watch: CommitWatch<'a>,
    write_pointer: u64,
}

impl CommitTarget for SdmaCommit<'_> {
    fn fence(&mut self) {
        fence(Ordering::SeqCst);
    }

    fn write_pointer(&mut self, permit: &CommitPermit<'_>, _write_index: u64) -> io::Result<()> {
        self.watch.enter(permit);
        self.descriptor
            .write_u64_volatile(WRITE_POINTER_OFFSET, self.write_pointer)
    }

    fn ring(&mut self, permit: &CommitPermit<'_>, _submitted_index: u64) {
        // The doorbell of an SDMA queue takes the byte offset of the ring's end.
        self.doorbell.ring(permit, self.write_pointer);
    }
}

/// The completion probe of an SDMA wait: the submission fence word.
struct SdmaProbe<'a> {
    queue: &'a SdmaQueue,
    fault_seen: u64,
    reported: Option<u64>,
}

impl CompletionProbe for SdmaProbe<'_> {
    fn signal(&mut self) -> io::Result<u64> {
        Ok(0)
    }

    fn read_index(&mut self) -> io::Result<u64> {
        // the count of submissions whose fence has been written
        Ok(u64::from(
            self.queue.descriptor.read_u32_volatile(FENCE_OFFSET)?,
        ))
    }

    fn standing_fault(&mut self) -> Option<String> {
        let fault = self.queue.events.standing_fault(
            &mut KfdEventCalls::new(self.queue.context.kfd()),
            self.fault_seen,
        )?;
        self.reported = Some(fault.covered);
        Some(fault.text)
    }

    fn wait_slice(&mut self, timeout_ms: u32) -> io::Result<bool> {
        std::thread::sleep(Duration::from_millis(u64::from(timeout_ms.min(1))));
        Ok(false)
    }

    fn fence(&mut self) {
        fence(Ordering::SeqCst);
    }

    fn yield_now(&mut self) {
        std::thread::yield_now();
    }

    fn now(&mut self) -> Instant {
        Instant::now()
    }
}

/// **An SDMA queue.** Not `Sync`, as the AQL queue is: one thread holds it.
#[derive(Debug)]
pub struct SdmaQueue {
    context: NativeContext,
    queue_id: u32,
    usage: Option<QueueUseRecord>,
    events: &'static ProcessEvents,
    unwaited: Cell<Option<FaultWatch>>,
    doorbell: Doorbell,
    ring: MemoryBuffer,
    descriptor: MemoryBuffer,
    _eop: MemoryBuffer,
    _cwsr: MemoryBuffer,
    /// Bytes written to the ring so far (the write pointer).
    write_pointer: u64,
    /// Submissions made so far.
    submissions: u64,
    _one_waiter: PhantomData<Cell<()>>,
}

impl SdmaQueue {
    /// The serial the card's retention owner counts this queue under, while it lives (a
    /// diagnostic's name for it).
    pub(crate) fn serial(&self) -> Option<u64> {
        self.usage.as_ref().map(QueueUseRecord::serial)
    }

    /// **Creates an SDMA queue on `context`'s card** (`CREATE_QUEUE`, type SDMA).
    ///
    /// # Errors
    ///
    /// The kernel's refusal, as its errno (the queue buffers are quarantined as for any refused
    /// `CREATE_QUEUE`), or an allocation or doorbell mapping that fails.
    pub fn create(context: &NativeContext) -> io::Result<Self> {
        let events =
            ProcessEvents::shared(context).map_err(|error| contextual("event creation", error))?;
        events
            .admit(context.retention(), &context.profile().bdf, |handle| {
                ProcessEvents::map_into(context, handle)
            })
            .map_err(io::Error::from)?;
        let mut ring = MemoryBuffer::allocate(context, RING_BYTES as u64, MemoryKind::QueueRing)
            .map_err(|error| contextual("ring allocation", error))?;
        ring.zero()?;
        let mut descriptor = MemoryBuffer::allocate(context, 4096, MemoryKind::QueueControl)
            .map_err(|error| contextual("queue control allocation", error))?;
        descriptor.zero()?;
        // The retention record holds four buffers a queue; an SDMA queue has no end-of-pipe or
        // context-save use for the last two (`CREATE_QUEUE` is told neither), so they are a page
        // each of host memory. **Never the card's** (2026-11-21): as the card's own end-of-pipe and
        // context-save kinds each took a whole allocation granule, so the KV ring's copy queue held
        // 4 MiB of every card no part of the working set names, and the transfer queue 4 MiB more
        // from its first move
        let eop = MemoryBuffer::allocate(context, 4096, MemoryKind::HostData)
            .map_err(|error| contextual("EOP placeholder allocation", error))?;
        let cwsr = MemoryBuffer::allocate(context, 4096, MemoryKind::HostData)
            .map_err(|error| contextual("CWSR placeholder allocation", error))?;
        let mut arguments = KfdIoctlCreateQueueArgs {
            ring_base_address: ring.va(),
            write_pointer_address: descriptor.va() + WRITE_POINTER_OFFSET as u64,
            read_pointer_address: descriptor.va() + READ_POINTER_OFFSET as u64,
            doorbell_offset: 0,
            ring_size: RING_BYTES as u32,
            gpu_id: context.gpu_id(),
            queue_type: KFD_QUEUE_TYPE_SDMA,
            queue_percentage: 100,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: 0,
            eop_buffer_size: 0,
            ctx_save_restore_address: 0,
            ctx_save_restore_size: 0,
            ctl_stack_size: 0,
            sdma_engine_id: 0,
            metadata_ring_size: 0,
        };
        let buffers = QueueBuffers {
            ring,
            descriptor,
            eop,
            cwsr,
        };
        let registration = context.retention().register_queue();
        let created = registration
            .created(
                uapi::ioctl_entered(context.kfd(), uapi::CREATE_QUEUE, &mut arguments),
                buffers,
            )
            .map_err(|error| contextual("CREATE_QUEUE (SDMA)", error))?;
        let doorbell = match Doorbell::map(context, arguments.doorbell_offset) {
            Ok(doorbell) => doorbell,
            Err(error) => {
                let _ = created.abandon(arguments.queue_id, |id| destroy_queue(context.kfd(), id));
                return Err(error);
            }
        };
        let (
            usage,
            QueueBuffers {
                ring,
                descriptor,
                eop,
                cwsr,
            },
        ) = created.into_live();
        // diagnostic (`--diagnostics seat-trace`): which queue the card's retention owner counts,
        // by the serial the seat supply's line names a blocking queue by
        if crate::diagnostics::on(crate::diagnostics::Instrument::SeatTrace) {
            eprintln!(
                "tenta-backend-amd queue_registered gpu_id={} serial={} kind=sdma diagnostic=true",
                context.gpu_id(),
                usage.serial()
            );
        }
        Ok(Self {
            context: context.clone(),
            queue_id: arguments.queue_id,
            usage: Some(usage),
            events,
            unwaited: Cell::new(None),
            doorbell,
            ring,
            descriptor,
            _eop: eop,
            _cwsr: cwsr,
            write_pointer: 0,
            submissions: 0,
            _one_waiter: PhantomData,
        })
    }

    /// The control page's address (the submission fence word is at [`FENCE_OFFSET`]).
    #[must_use]
    pub fn control_va(&self) -> u64 {
        self.descriptor.va()
    }

    /// **Writes `packets`, then a fence packet for this submission, and rings the doorbell once.**
    /// Answers the submission's index, which [`Self::wait`] takes.
    ///
    /// # Errors
    ///
    /// Packets that do not fit the ring (the engine would overwrite what it has not read), or the
    /// commit's refusal.
    pub fn submit(&mut self, packets: &[u32]) -> io::Result<u64> {
        let index = self.submissions;
        let fence_packet = fence_write(
            self.descriptor.va() + FENCE_OFFSET as u64,
            (index + 1) as u32,
        );
        let bytes = (packets.len() + fence_packet.len()) * 4;
        let read = self.descriptor.read_u64_volatile(READ_POINTER_OFFSET)?;
        if self.write_pointer + bytes as u64 > read + RING_BYTES as u64 {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "the SDMA ring has no room for this submission until the engine reads on",
            ));
        }
        let mut at = self.write_pointer;
        for word in packets.iter().chain(fence_packet.iter()) {
            self.ring
                .write_u32_volatile((at as usize) & (RING_BYTES - 1), *word)?;
            at += 4;
        }
        fence(Ordering::SeqCst);
        self.write_pointer = at;
        self.submissions += 1;
        let Some(usage) = self.usage.as_ref() else {
            return Err(io::Error::other("the queue has no use record"));
        };
        let mark = self.events.fault_mark();
        super::commit_recorded(
            usage,
            &mut SdmaCommit {
                descriptor: &mut self.descriptor,
                doorbell: &self.doorbell,
                watch: CommitWatch::new(&self.unwaited, mark, index),
                write_pointer: self.write_pointer,
            },
            index,
            self.submissions,
        )?;
        Ok(index)
    }

    /// **Waits for submission `index`** (its fence written), up to `timeout`.
    ///
    /// # Errors
    ///
    /// A timeout, or a fault the process's event set reports.
    pub fn wait(&self, index: u64, timeout: Duration) -> io::Result<()> {
        let Some(usage) = self.usage.as_ref() else {
            return Err(io::Error::other("the queue has no use record"));
        };
        wait_watched(&self.unwaited, self.events, index, |fault_seen| {
            let mut probe = SdmaProbe {
                queue: self,
                fault_seen,
                reported: None,
            };
            let result = wait_recorded(usage, &mut probe, index, timeout);
            (result, probe.reported)
        })
    }

    /// **Whether submission `index` has completed, without waiting**: its fence word read once.
    /// A completed submission is recorded as waited (the same record [`Self::wait`] makes, so the
    /// card's retention owner sees the queue quiescent through it); one still running answers
    /// `false` and records nothing.
    ///
    /// # Errors
    ///
    /// A control page the host cannot read, or the record's refusal.
    pub fn completed(&self, index: u64) -> io::Result<bool> {
        let fenced = u64::from(self.descriptor.read_u32_volatile(FENCE_OFFSET)?);
        if fenced <= index {
            return Ok(false);
        }
        // what the engine wrote before its fence is read after it
        fence(Ordering::Acquire);
        // the fence is written: the wait answers at its first read and records the completion
        self.wait(index, Duration::ZERO)?;
        Ok(true)
    }

    /// **Destroys the queue now and answers whether its retirement is certain**: `DESTROY_QUEUE`
    /// returned, so the engine runs none of its packets past this point. An uncertain retirement
    /// (the destroy refused) leaves the card frozen in its retention owner, and whatever the
    /// queue's copies could still write must be held, never handed out again (ADR-0032).
    #[must_use]
    pub fn retire(mut self) -> bool {
        let Some(usage) = self.usage.take() else {
            return false;
        };
        let kfd = self.context.kfd();
        let mut certain = false;
        retire_queue(usage, self.queue_id, None, |id| {
            let reply = destroy_queue(kfd, id);
            certain = matches!(reply, crate::uapi::Entered::Returned);
            reply
        });
        certain
    }
}

impl Drop for SdmaQueue {
    fn drop(&mut self) {
        if let Some(usage) = self.usage.take() {
            let kfd = self.context.kfd();
            retire_queue(usage, self.queue_id, None, |id| destroy_queue(kfd, id));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The packets' dwords, field by field, as `sdma_v7_0.c` emits them (the file:line of each is in the module's table).
    #[test]
    fn the_packets_have_the_headers_layout() {
        let copy = copy_linear(0x0000_0001_2345_6780, 0x0000_0002_0000_1000, 4096).unwrap();
        assert_eq!(
            copy,
            [1 | (1 << 19), 4095, 0, 0x0000_1000, 2, 0x2345_6780, 1, 0]
        );
        assert_eq!(copy.len(), COPY_DWORDS);
        let fence = fence_write(0x0000_00ab_dead_be00, 7);
        assert_eq!(fence, [5 | (3 << 16), 0xdead_be00, 0xab, 7]);
        let poll = poll_equal(0x0000_00ab_dead_be08, 0);
        assert_eq!(
            poll,
            [
                8 | (3 << 28) | (1 << 31),
                0xdead_be08,
                0xab,
                0,
                0xffff_ffff,
                4 | (0xfff << 16)
            ]
        );
        let differs = poll_not_equal(0x0000_00ab_dead_be08, 1);
        assert_eq!(differs[0], 8 | (4 << 28) | (1 << 31));
        assert_eq!(
            differs[1..],
            [0xdead_be08, 0xab, 1, 0xffff_ffff, 4 | (0xfff << 16)]
        );
        assert!(copy_linear(0, 0, 0).is_err());
        assert!(copy_linear(0, 0, COPY_BYTES_MOST + 1).is_err());
        assert!(copy_linear(0, 0, COPY_BYTES_MOST).is_ok());
    }
}

#[cfg(test)]
mod card_tests {
    use super::*;
    use crate::kernels::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP};
    use crate::kernels::program::{Dispatch, Program};
    use crate::kernels::qwen::DispatchRunner;
    use crate::kernels::ring_queue::{RingSignals, enqueue_read};

    const WAIT: Duration = Duration::from_secs(30);

    fn pattern(bytes: usize, seed: u32) -> Vec<u8> {
        (0..bytes)
            .map(|at| (at as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) as u8)
            .collect()
    }

    /// The SDMA packets that copy `bytes` from `source` to `destination`, 4 MiB a packet.
    fn copies(destination: u64, source: u64, bytes: usize) -> Vec<u32> {
        let mut packets = Vec::new();
        let mut at = 0;
        while at < bytes {
            let count = (4 << 20).min(bytes - at);
            packets
                .extend(copy_linear(destination + at as u64, source + at as u64, count).unwrap());
            at += count;
        }
        packets
    }

    fn aql_copy(destination: u64, source: u64, bytes: usize) -> Dispatch {
        let quads = bytes / COPY_QUAD_BYTES;
        Dispatch {
            program: Program::CopyFlat,
            barrier: true,
            workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
            arguments: vec![(0, destination), (8, source), (16, quads as u64)],
        }
    }

    fn open() -> (DispatchRunner, SdmaQueue) {
        let runner = DispatchRunner::open_unprobed().expect("the card opens");
        match SdmaQueue::create(runner.context()) {
            Ok(queue) => (runner, queue),
            Err(error) => {
                println!(
                    "sdma-create-refused errno={:?} error={error}",
                    error.raw_os_error()
                );
                panic!("KFD refused an SDMA queue: {error}");
            }
        }
    }

    /// **The queue exists and moves bytes** (first of the order's card tests for the copy engine):
    /// 64 MiB of registered user pages with a pattern, copied by SDMA into card memory and from card
    /// memory into other user pages, every byte checked; the rate of the host-to-card copy printed.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn an_sdma_queue_copies_registered_pages_byte_for_byte() {
        let (runner, mut queue) = open();
        let bytes = 64 << 20;
        let data = pattern(bytes, 1);
        let (mut host, _) = MemoryBuffer::allocate_user_pages(
            runner.context(),
            bytes as u64,
            MemoryKind::UserPages,
        )
        .expect("user pages");
        host.write(0, &data).expect("pattern");
        let card = runner.allocate_device(bytes as u64).expect("card memory");
        let started = Instant::now();
        let at = queue
            .submit(&copies(card.va(), host.va(), bytes))
            .expect("submit");
        queue.wait(at, WAIT).expect("the copy completes");
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "sdma-copy host_to_card bytes={bytes} seconds={seconds:.5} rate_gb_s={:.1}",
            bytes as f64 / seconds / 1e9
        );
        let mut back = vec![0u8; bytes];
        card.read(0, &mut back).expect("card read");
        assert!(back == data, "the card holds bytes SDMA did not copy");
        let (back_host, _) = MemoryBuffer::allocate_user_pages(
            runner.context(),
            bytes as u64,
            MemoryKind::UserPagesCoherent,
        )
        .expect("coherent user pages");
        let at = queue
            .submit(&copies(back_host.va(), card.va(), bytes))
            .expect("submit");
        queue.wait(at, WAIT).expect("the copy back completes");
        let mut again = vec![0u8; bytes];
        back_host
            .shared_pages()
            .expect("shared")
            .read(0, &mut again)
            .expect("read");
        assert!(again == data, "the pages SDMA wrote back differ");
    }

    /// **One host buffer registered at three card addresses is one buffer to the card** (the
    /// staging window of ADR-0069's disk tier: a layer's slice of the blocks below the host store
    /// is read into host pages that every attention layer's arena names at its own address):
    /// pages registered at their own address and twice more at addresses of the registrations'
    /// own; the copy engine and a compute kernel read the same bytes through each address, and
    /// bytes the host writes afterwards are what each address reads next, with no registration
    /// touched in between.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn one_host_buffer_registered_at_three_addresses_is_one_buffer_to_the_card() {
        let (mut runner, mut queue) = open();
        let bytes = 16 << 20;
        let (mut host, _) = MemoryBuffer::allocate_user_pages(
            runner.context(),
            bytes as u64,
            MemoryKind::UserPages,
        )
        .expect("user pages");
        let pages = std::ptr::NonNull::new(host.va() as *mut u8).expect("the pages' address");
        // Safety: the pages are `host`'s, which outlives both registrations (dropped first below)
        let aliases = [(); 2].map(|()| unsafe {
            MemoryBuffer::register_host_pages(runner.context(), pages, bytes as u64)
                .expect("the same pages at another card address")
        });
        let addresses = [host.va(), aliases[0].va(), aliases[1].va()];
        println!("alias addresses={addresses:x?}");
        assert!(
            addresses[0] != addresses[1]
                && addresses[1] != addresses[2]
                && addresses[0] != addresses[2],
            "three addresses"
        );
        let mut by_copy = runner.allocate_device(bytes as u64).expect("card memory");
        let by_kernel = runner.allocate_device(bytes as u64).expect("card memory");
        for seed in [3, 4] {
            let data = pattern(bytes, seed);
            host.write(0, &data).expect("pattern");
            for (index, address) in addresses.into_iter().enumerate() {
                let at = queue
                    .submit(&copies(by_copy.va(), address, bytes))
                    .expect("submit");
                queue.wait(at, WAIT).expect("the copy completes");
                let mut got = vec![0u8; bytes];
                by_copy.read(0, &mut got).expect("card read");
                assert!(got == data, "SDMA through address {index}, seed {seed}");
                runner
                    .submit(&[aql_copy(by_kernel.va(), address, bytes)])
                    .expect("the kernel's copy");
                by_kernel.read(0, &mut got).expect("card read");
                assert!(got == data, "a kernel through address {index}, seed {seed}");
            }
        }
        // and the card writes through one address what the host and the other addresses read
        let data = pattern(bytes, 5);
        by_copy.write(0, &data).expect("card pattern");
        let at = queue
            .submit(&copies(addresses[1], by_copy.va(), bytes))
            .expect("submit");
        queue.wait(at, WAIT).expect("the copy completes");
        let at = queue
            .submit(&copies(by_kernel.va(), addresses[2], bytes))
            .expect("submit");
        queue.wait(at, WAIT).expect("the copy completes");
        let mut got = vec![0u8; bytes];
        by_kernel.read(0, &mut got).expect("card read");
        assert!(
            got == data,
            "written through one address, read through another"
        );
        assert!(
            host.host_slice().expect("the pages") == &data[..],
            "the host reads it"
        );
        drop(aliases);
    }

    /// **Host pages placed behind a slot of two arenas are read at each arena's own address**
    /// (decision 8's window as the pool's arenas will name it, `SlotArena::map_alias`): two arenas
    /// in one reserved range, card memory behind a slot of each and the same host pages behind
    /// the next slot of both; a kernel and the copy engine read the pages at each arena's slot
    /// address, **and again every time the host changed them** (the pages are cached on the
    /// card, and a staged pass's sets are written again before every other layer: eight rounds,
    /// each dispatch reading the bytes of its moment and never an earlier round's); the aliased
    /// slots are no run of an arena's own host pages, a slot is aliased once, KFD is charged a
    /// registration an arena, and everything is given back when the arenas go.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn host_pages_behind_a_slot_of_two_arenas_are_read_at_each_arenas_address() {
        use crate::memory::{SharedRange, SlotArena};
        let (mut runner, mut queue) = open();
        let (slots, slot_bytes) = (4_usize, 4_u64 << 20);
        let bytes = slot_bytes as usize;
        let context = runner.context().clone();
        let _ = context.retention().retire_parked();
        let held = context.resident().kfd_host_memory();
        let range = SharedRange::reserve(&context, 2 * slots as u64 * slot_bytes).expect("a range");
        let mut arenas = [0, slots as u64 * slot_bytes]
            .map(|base| SlotArena::within(&range, base, slots, slot_bytes).expect("an arena"));
        let (mut set, _) =
            MemoryBuffer::allocate_user_pages(&context, slot_bytes, MemoryKind::UserPages)
                .expect("the set's pages");
        let pages = std::ptr::NonNull::new(set.va() as *mut u8).expect("the pages' address");
        for arena in &mut arenas {
            assert!(arena.map(&context, 2).expect("card memory behind slot 2"));
            // Safety: the pages are `set`'s, dropped after both arenas were retired
            assert!(unsafe { arena.map_alias(&context, 3, pages) }.expect("the window"));
            assert!(
                !unsafe { arena.map_alias(&context, 3, pages) }.expect("asked again"),
                "a slot is aliased once"
            );
            assert!(
                arena.host_runs().is_empty(),
                "no run of the arena's own pages"
            );
        }
        assert_eq!(
            context.resident().kfd_host_memory(),
            held + 3 * slot_bytes,
            "the set and a registration an arena"
        );
        let by_copy = runner.allocate_device(slot_bytes).expect("card memory");
        let by_kernel = runner.allocate_device(slot_bytes).expect("card memory");
        for seed in 6..14 {
            let data = pattern(bytes, seed);
            set.write(0, &data).expect("pattern");
            for (index, arena) in arenas.iter().enumerate() {
                let address = arena.slot_va(3);
                assert_eq!(
                    address,
                    arena.slot_va(2) + slot_bytes,
                    "behind the card slot"
                );
                let at = queue
                    .submit(&copies(by_copy.va(), address, bytes))
                    .expect("submit");
                queue.wait(at, WAIT).expect("the copy completes");
                let mut got = vec![0u8; bytes];
                by_copy.read(0, &mut got).expect("card read");
                assert!(got == data, "SDMA at arena {index}, seed {seed}");
                runner
                    .submit(&[aql_copy(by_kernel.va(), address, bytes)])
                    .expect("the kernel's copy");
                by_kernel.read(0, &mut got).expect("card read");
                assert!(got == data, "a kernel at arena {index}, seed {seed}");
            }
        }
        drop(arenas);
        drop(range);
        let _ = context.retention().retire_parked();
        assert_eq!(
            context.resident().kfd_host_memory(),
            held + slot_bytes,
            "the arenas' registrations given back, the set's own left"
        );
        drop(set);
    }

    /// **SDMA's fence lowers the signal the compute queue's barrier waits on** (the ready signal):
    /// the read is enqueued first, behind a ready signal armed before it; SDMA copies the bytes in
    /// and writes zero to the signal's value word; the read sees every byte.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn an_sdma_fence_opens_the_compute_queues_gate() {
        let (mut runner, mut queue) = open();
        let bytes = 32 << 20;
        let data = pattern(bytes, 2);
        let (mut host, _) = MemoryBuffer::allocate_user_pages(
            runner.context(),
            bytes as u64,
            MemoryKind::UserPages,
        )
        .expect("user pages");
        host.write(0, &data).expect("pattern");
        let ring = runner.allocate_device(bytes as u64).expect("ring");
        let out = runner.allocate_device(bytes as u64).expect("out");
        let mut signals = RingSignals::open(runner.context(), 2).expect("signals");
        signals.arm(0).expect("armed");
        let read = enqueue_read(
            &mut runner,
            &mut signals,
            &[aql_copy(out.va(), ring.va(), bytes)],
            0,
            1,
        )
        .expect("the read");
        let mut packets = copies(ring.va(), host.va(), bytes);
        // the value word of signal 0 is the second quadword of its 64-byte slot
        packets.extend(fence_write(signals.va(0) + 8, 0));
        let at = queue.submit(&packets).expect("submit");
        queue.wait(at, WAIT).expect("sdma completes");
        runner
            .wait_enqueued(read, WAIT)
            .expect("the read completes");
        let mut got = vec![0u8; bytes];
        out.read(0, &mut got).expect("out read");
        assert!(got == data, "the read ran before SDMA's bytes landed");
    }

    /// **SDMA's not-equal poll holds while the signal stands at its armed value and goes on at any
    /// other** (the KV ring's consumed fence): a signal armed to one holds the copy behind the poll
    /// (a wait of 300 ms times out); lowered past zero to minus one (a decrement after the host
    /// lowered it) the copy runs and every byte lands.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn sdma_not_equal_poll_opens_at_minus_one_and_holds_at_one() {
        let (runner, mut queue) = open();
        let bytes = 4 << 20;
        let data = pattern(bytes, 5);
        let (mut host, _) = MemoryBuffer::allocate_user_pages(
            runner.context(),
            bytes as u64,
            MemoryKind::UserPages,
        )
        .expect("user pages");
        host.write(0, &data).expect("pattern");
        let card = runner.allocate_device(bytes as u64).expect("card memory");
        let mut signals = RingSignals::open(runner.context(), 1).expect("signals");
        signals.arm(0).expect("armed");
        let mut packets = Vec::new();
        packets.extend(poll_not_equal(signals.va(0) + 8, 1));
        packets.extend(copies(card.va(), host.va(), bytes));
        let at = queue.submit(&packets).expect("submit");
        assert!(
            queue.wait(at, Duration::from_millis(300)).is_err(),
            "the poll went on while the signal stood at one"
        );
        signals.set(0, u64::MAX).expect("minus one");
        queue.wait(at, WAIT).expect("the poll opens at minus one");
        let mut back = vec![0u8; bytes];
        card.read(0, &mut back).expect("card read");
        assert!(back == data, "the copy behind the poll did not land");
    }

    /// **SDMA waits for the consumed signal before it reuses the slots**: the ring holds the old
    /// pattern; SDMA's submission polls the consumed word first and then overwrites the ring with a
    /// new pattern; the compute queue's read of the ring (which lowers the consumed word) runs after
    /// the SDMA submission was enqueued, and must see the OLD pattern.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn sdma_polls_the_consumed_word_before_it_reuses_a_slot() {
        let (mut runner, mut queue) = open();
        let bytes = 32 << 20;
        let old = pattern(bytes, 3);
        let new = pattern(bytes, 4);
        let (mut host, _) = MemoryBuffer::allocate_user_pages(
            runner.context(),
            bytes as u64,
            MemoryKind::UserPages,
        )
        .expect("user pages");
        host.write(0, &new).expect("new pattern");
        let mut ring = runner.allocate_device(bytes as u64).expect("ring");
        ring.write(0, &old).expect("old pattern");
        let out = runner.allocate_device(bytes as u64).expect("out");
        let mut signals = RingSignals::open(runner.context(), 2).expect("signals");
        // consumed (signal 1) is armed: the reader has not finished
        signals.arm(1).expect("armed");
        let mut packets = Vec::new();
        packets.extend(poll_equal(signals.va(1) + 8, 0));
        packets.extend(copies(ring.va(), host.va(), bytes));
        let at = queue.submit(&packets).expect("submit");
        // SDMA is now polling; the reader runs and lowers consumed after its last dispatch
        std::thread::sleep(Duration::from_millis(200));
        // the read copies the ring (the old pattern) out, and lowers consumed after its last dispatch
        let read = runner
            .enqueue_linked(
                &[aql_copy(out.va(), ring.va(), bytes)],
                0,
                &[],
                Some(signals.va(1)),
                true,
            )
            .expect("the read");
        runner
            .wait_enqueued(read, WAIT)
            .expect("the read completes");
        queue
            .wait(at, WAIT)
            .expect("sdma completes after the consumed word fell");
        let mut seen = vec![0u8; bytes];
        out.read(0, &mut seen).expect("out read");
        assert!(
            seen == old,
            "SDMA overwrote a slot its reader had not finished"
        );
        let mut ring_now = vec![0u8; bytes];
        ring.read(0, &mut ring_now).expect("ring read");
        assert!(ring_now == new, "SDMA never wrote the new pattern");
    }
}
