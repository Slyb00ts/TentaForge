// =============================================================================
// File: mod.rs
// Description: Stateful KFD memory allocation and mapping; dropped allocations are retained per card
//              and retired only by the explicit, ordered transaction in `retention` (ADR-0032).
// Example: MemoryBuffer::allocate(context, 4096, MemoryKind::HostData)
// =============================================================================

pub(crate) mod retention;
pub(crate) mod store_pages;
pub(crate) mod system_bound;

use crate::os_compat::AsRawFd;
use crate::submit::NativeContext;
use crate::uapi::{self, Entered, KfdIoctlAllocMemoryArgs, KfdIoctlMapMemoryArgs};
use retention::{
    AllocationRecord, AllocationRetention, DrainOutcome, GpuMapping, HostMapping, KfdObject, Piece,
    PlacedAllocation, RetentionUnit, RetirementCalls,
};
use std::io;
use std::num::NonZeroU32;
use std::ptr::{self, NonNull};
use std::sync::Arc;

pub use retention::{FreezeCause, QueuePhase, QueueQuarantine, RetentionReport};

/// **What an allocation is held as on its card's one ledger** (ADR-0069 step 2a,
/// `evidence/TF-P02-104/amd-device-ledger-classes-20261119.md`): the class account of the card's
/// [`tenta_cache::device_ledger::DeviceLedger`] a card record is charged to from its ALLOC to its
/// retirement (ADR-0032: a parked, quarantined or kernel-owned record stays charged). Every record
/// is placed `Fixed`; a holder that knows what its buffer is names it ([`MemoryBuffer::hold_as`]),
/// and the charge moves at once. `Pooled` and `Graph` bytes are their own accounts' (a pool's grant
/// of the one byte budget, the card's graph class), so the record is charged to no class account
/// past them. A host-memory kind charges nothing to the card whatever it is held as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChargedAs {
    /// A model's weights: a text engine's arena, a drafter's image, a speech, vision or voice
    /// model's own weights.
    Weights,
    /// Everything else an engine holds: scratch, code, kernargs, exchange, queues, and a pool on a
    /// ledger of its own.
    Fixed,
    /// The plugin memory API's allocations.
    Ordinary,
    /// A graph load's span, run state and executor: the card's graph class account holds them.
    Graph,
    /// A pool's piece mapped against a grant of the card's one byte budget: the pool's account
    /// holds it.
    Pooled,
}

pub const PAGE_BYTES: u64 = 4096;

/// **What the card's page tables cost beyond the bytes mapped into them**, as an upper bound by
/// formula (the memory plan's section 3.5: charged by name, no margin): one 4 KiB page-table page
/// for the first GiB and one more for every GiB of address span mapped. Measured on the R9700 with
/// 32 MiB slots (`slot_arena_device_tests`, window of 2026-11-14): 4 KiB at 64 MiB mapped, 0 at
/// 512 MiB, 8 KiB at 2 GiB, 20 KiB at 8 GiB, every figure under this bound, which is 0.0004 % of
/// the bytes mapped.
#[must_use]
pub const fn mapping_overhead_bytes(mapped: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    PAGE_BYTES * (1 + mapped.div_ceil(GIB))
}

const FLAG_VRAM: u32 = 1 << 0;
const FLAG_GTT: u32 = 1 << 1;
/// `KFD_IOC_ALLOC_MEM_FLAGS_USERPTR`: the allocation is pages this process already holds, named by
/// their address in `mmap_offset` (ADR-0068 §4.3, gap G9).
const FLAG_USERPTR: u32 = 1 << 2;
const FLAG_WRITABLE: u32 = 1 << 31;
const FLAG_EXECUTABLE: u32 = 1 << 30;
const FLAG_PUBLIC: u32 = 1 << 29;
const FLAG_NO_SUBSTITUTE: u32 = 1 << 28;
const FLAG_COHERENT: u32 = 1 << 26;
const FLAG_UNCACHED: u32 = 1 << 25;

const PROT_NONE: i32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FIXED: i32 = 0x10;
const MAP_ANONYMOUS: i32 = 0x20;
const MADV_DONTFORK: i32 = 10;
const MADV_HUGEPAGE: i32 = 14;
const MADV_NOHUGEPAGE: i32 = 15;
const MADV_POPULATE_WRITE: i32 = 23;

use crate::os_compat::libc_words::{madvise, mlock, mmap, munmap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    HostData,
    QueueRing,
    QueueControl,
    DeviceCode,
    DeviceData,
    QueueEop,
    /// **Where the firmware saves a queue's waves** when it takes the queue off the card (another process's turn, an eviction):
    /// host memory with the ring's flags, as ROCm's runtime allocates it. The card reads and writes it only then, so its 30 MiB
    /// a queue are not taken from what the card holds.
    ContextSave,
    /// **Registered user pages** (ADR-0068 §4.3, gap G9): anonymous host pages this process
    /// allocated and holds, registered with KFD (`USERPTR`) and mapped into the card's VM at their
    /// own address, so the card reads them over the bus without a copy and the CPU reads them as
    /// ordinary cached memory. Cached on the card (the default memory type), for bytes the host
    /// writes before any dispatch reads them and the card only reads: the host homes of expert units.
    UserPages,
    /// Registered user pages the card **and** the host both write while a submission runs: the miss
    /// mailbox (requests and activations from the card, results and the completion from the host),
    /// mapped uncached on the card (`COHERENT | UNCACHED`) so neither side reads a stale line.
    UserPagesCoherent,
    /// **The host key/value store's memory** (ADR-0069 amendment of 2026-12-08, the store in driver-owned memory): system
    /// pages the driver allocates (`GTT`), mapped into the process at the slot's own address through the render node and
    /// into the card's VM at the same address, cached on both sides (the card the only reader and writer while a pass
    /// runs, the host's copy queue between passes). The kernel's reclaim never takes them: a store of registered user
    /// pages ([`Self::UserPages`]) that the kernel swapped out under memory pressure had KFD evict every queue of the
    /// process until it faulted them back in (0.1 to 2.7 s stalls in a served decode,
    /// `evidence/TF-P02-104/amd-registered-store-evictions-20261208.md`), and a stock account's 8 MiB `RLIMIT_MEMLOCK`
    /// keeps `mlock` from holding them.
    HostStore,
    /// **A region the backend lends the host** (ABI 76 group 49, ADR-0013 amendment of 2026-12-08 on lent regions): the
    /// host's move pool chunks as system pages the driver allocates (`GTT`), mapped into the process through the render
    /// node and into every card of the model at the same address, cached on both sides as [`Self::HostStore`] is (each
    /// card's copy engine moves an image between its memory and them, the host reads and writes them between moves).
    /// The kernel's reclaim never takes them, where the registered user pages of a host region it swapped out had KFD
    /// evict every queue of the process.
    HostRegion,
    /// **A tensor group's flag block** (`tenta_tensor_parallel::flags`): the card's own memory, mapped into every peer
    /// of its group, and never cached on the card (`COHERENT | UNCACHED`, as vLLM allocates its signals on ROCm with
    /// `hipDeviceMallocUncached`). A peer's store lands in the card's memory without touching the card's cache, so a
    /// wait that polls a cached line would read the line it first fetched for as long as the line lives (the flag
    /// prototype of 2026-11-06 read its twelfth flag stale for 100 ms).
    DeviceSignals,
}

impl MemoryKind {
    /// **Every kind there is**, so a census over them cannot miss one that was added later.
    ///
    /// **What catches a new variant, and what does not — stated twice wrong before this.**
    ///
    /// The first answer was that the exhaustive `match` in `flags` would stop compiling. It does,
    /// and adding an arm there is enough to compile again, so nothing pointed here. The second
    /// answer was that the census test's `dedup` length check would see a variant missing from this
    /// array: it cannot, because `dedup` compares this array against itself. A critic added a kind
    /// to the enum, to `flags` and to the census `match`, left it out of here, and every suite
    /// stayed green.
    ///
    /// **What is true**: the census test's wildcard-free `match` forces somebody to say which side
    /// of the bus a new kind is on, and the length check catches a duplicate in this list. A kind
    /// that is classified everywhere and simply absent from this array is **not** caught, and there
    /// is no free way to catch it in a language without variant reflection. Recorded as a gap
    /// rather than claimed a third time.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 12] = [
        Self::HostData,
        Self::QueueRing,
        Self::QueueControl,
        Self::DeviceCode,
        Self::DeviceData,
        Self::QueueEop,
        Self::ContextSave,
        Self::UserPages,
        Self::UserPagesCoherent,
        Self::HostStore,
        Self::HostRegion,
        Self::DeviceSignals,
    ];

    /// **Whether this kind lives in the card's own memory**, which is the split the placement plan
    /// is written in.
    ///
    /// **It is [`Self::crosses_the_pcie_aperture`] and not a list.** It was a hand-written `match`
    /// with the reasoning "`HostData` is GTT and everything else is VRAM", and that is false:
    /// `QueueRing` and `QueueControl` are GTT too. Eight mebibytes of ring, per engine, counted as
    /// card memory and missing from the host figure — in a line whose whole job is to agree with
    /// the card's own counter. The predicate that reads the flags already existed thirty lines
    /// below, and this file's own test already asserted the two kinds this got wrong.
    ///
    /// `host_accessible` is a third question — whether the *host* may touch the mapping — and
    /// answers `true` for `DeviceData`, so it cannot stand in for either.
    pub(crate) const fn on_the_card(self) -> bool {
        self.crosses_the_pcie_aperture()
    }

    const fn flags(self) -> u32 {
        match self {
            Self::HostData => FLAG_GTT | FLAG_WRITABLE | FLAG_COHERENT | FLAG_UNCACHED,
            Self::QueueRing | Self::ContextSave => {
                FLAG_GTT
                    | FLAG_WRITABLE
                    | FLAG_EXECUTABLE
                    | FLAG_NO_SUBSTITUTE
                    | FLAG_COHERENT
                    | FLAG_UNCACHED
            }
            Self::QueueControl => FLAG_GTT | FLAG_WRITABLE | FLAG_COHERENT | FLAG_UNCACHED,
            Self::DeviceCode => {
                FLAG_VRAM | FLAG_WRITABLE | FLAG_EXECUTABLE | FLAG_PUBLIC | FLAG_NO_SUBSTITUTE
            }
            Self::DeviceData => FLAG_VRAM | FLAG_WRITABLE | FLAG_PUBLIC | FLAG_NO_SUBSTITUTE,
            Self::DeviceSignals => {
                FLAG_VRAM
                    | FLAG_WRITABLE
                    | FLAG_PUBLIC
                    | FLAG_NO_SUBSTITUTE
                    | FLAG_COHERENT
                    | FLAG_UNCACHED
            }
            Self::QueueEop => FLAG_VRAM | FLAG_WRITABLE | FLAG_EXECUTABLE | FLAG_NO_SUBSTITUTE,
            Self::UserPages => FLAG_USERPTR | FLAG_WRITABLE,
            Self::UserPagesCoherent => FLAG_USERPTR | FLAG_WRITABLE | FLAG_COHERENT | FLAG_UNCACHED,
            Self::HostStore | Self::HostRegion => FLAG_GTT | FLAG_WRITABLE,
        }
    }

    /// **Whether this kind is registered user pages** ([`Self::UserPages`],
    /// [`Self::UserPagesCoherent`]): the host's own pages, which KFD maps into the card and the host
    /// never maps through the render node.
    pub const fn registered_user_pages(self) -> bool {
        self.flags() & FLAG_USERPTR != 0
    }

    /// **Whether the host maps this kind through the render node** at the allocation's address:
    /// every host-accessible kind but registered user pages, whose host mapping is the pages
    /// themselves.
    pub(crate) const fn render_mapped(self) -> bool {
        self.host_accessible() && !self.registered_user_pages()
    }

    /// Whether a host read of this kind of buffer has to cross the PCIe aperture.
    ///
    /// A `FLAG_VRAM` allocation lives in device memory and, when it is `FLAG_PUBLIC`, the host's
    /// mapping of it is the BAR. A read of that mapping is an uncached walk across the bus:
    /// measured on `0000:07:00.0` with `examples/logit-readback-profile`, a 128,512-byte copy costs
    /// **1350–6750 µs out of a VRAM buffer and 1.6 µs out of a GTT one**. A caller that reads a
    /// buffer of vocabulary size on a per-token path has to know which of the two it is holding,
    /// and this is how it asks instead of reading the flag word.
    pub const fn crosses_the_pcie_aperture(self) -> bool {
        self.flags() & FLAG_VRAM != 0
    }

    const fn host_accessible(self) -> bool {
        matches!(
            self,
            Self::HostData
                | Self::QueueRing
                | Self::QueueControl
                | Self::DeviceCode
                | Self::DeviceData
                | Self::DeviceSignals
                | Self::UserPages
                | Self::UserPagesCoherent
                | Self::HostStore
                | Self::HostRegion
        )
    }
}

/// **One KFD allocation.** Its constructor and accessors are what they always were; what changed
/// is where it goes when it is dropped.
///
/// `Drop` makes no syscall and moves no ledger count. It moves the exact construction record into
/// the card's [`AllocationRetention`], which retires it at the next allocation or ABI
/// `release_devices` on that card, and only while no queue of the card holds a commit without a
/// proven completion (ADR-0032).
#[derive(Debug)]
pub struct MemoryBuffer {
    placed: PlacedAllocation,
    /// `None` only for an arena piece — see [`VaReservation`].
    reservation: Option<VaReservation>,
    retention: Arc<AllocationRetention>,
    kernel_owned: bool,
    /// Set only by `into_parts`; `Drop` then does nothing.
    detached: bool,
}

/// **What a placement that entered ALLOC and did not finish leaves behind**: the exact partial
/// record, and the error the caller receives unchanged.
pub(crate) struct PlacementFailure {
    record: AllocationRecord,
    error: io::Error,
}

/// The construction calls of one placement. The production implementation is `KfdPlacement`.
pub(crate) trait PlacementCalls {
    fn alloc_memory(&mut self, request: AllocRequest) -> KfdReply<AllocReply>;
    fn map_render_fixed(&mut self, address: NonNull<u8>, size: usize, offset: i64) -> HostMapReply;
    /// The value is `n_success`.
    fn map_to_gpu(&mut self, handle: u64, gpu_id: u32) -> KfdReply<u32>;
}

/// The only production `PlacementCalls`: entered ioctls on the context's KFD, `mmap` on its render
/// node. It does not implement `RetirementCalls` (D5).
struct KfdPlacement<'a> {
    context: &'a NativeContext,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AllocRequest {
    va: u64,
    size: u64,
    gpu_id: u32,
    flags: u32,
    /// **Registered user pages at another address than the card's** (a caller's region, ABI 54):
    /// the host pages' own address, which ALLOC takes in `mmap_offset` while the card maps them at
    /// `va`; `None` for pages the card maps at their own address.
    pages: Option<u64>,
}

impl AllocRequest {
    /// **ALLOC's argument block for this request.** For registered user pages `mmap_offset` carries
    /// the pages' own address into ALLOC (the header's "for userptrs this is overloaded to specify
    /// the CPU address"), and the card maps them at that same address, so `va_addr` is it too.
    const fn arguments(self) -> KfdIoctlAllocMemoryArgs {
        KfdIoctlAllocMemoryArgs {
            va_addr: self.va,
            size: self.size,
            handle: 0,
            mmap_offset: if self.flags & FLAG_USERPTR != 0 {
                match self.pages {
                    Some(pages) => pages,
                    None => self.va,
                }
            } else {
                0
            },
            gpu_id: self.gpu_id,
            flags: self.flags,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AllocReply {
    handle: u64,
    mmap_offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KfdReply<T> {
    entered: Entered,
    value: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostMapReply {
    Mapped,
    Failed { errno: i32 },
    Misplaced { at: usize },
}

impl KfdPlacement<'_> {
    /// One entry of ALLOC, never retried.
    fn alloc_once(&self, request: AllocRequest) -> KfdReply<AllocReply> {
        let mut arguments = request.arguments();
        let entered = uapi::ioctl_entered(
            self.context.kfd(),
            uapi::ALLOC_MEMORY_OF_GPU,
            &mut arguments,
        );
        KfdReply {
            entered,
            value: AllocReply {
                handle: arguments.handle,
                mmap_offset: arguments.mmap_offset,
            },
        }
    }
}

/// **ALLOC, with registered user pages' `EAGAIN` tried again inside it** (ADR-0032 amendment of
/// 2026-11-22): every other request, and every other errno, is `once`'s one answer. A `USERPTR`
/// request answered `EAGAIN` is tried again to its time budget
/// ([`system_bound::retry_eagain`]), its pages faulted in again before each try, so only the last
/// answer reaches [`MemoryBuffer::place`] and records: an `EAGAIN` try, which the kernel unwound
/// wholly, leaves no quarantined record and no charge behind.
fn alloc_retrying(
    request: AllocRequest,
    clock: &mut impl system_bound::RetryClock,
    mut once: impl FnMut(AllocRequest) -> KfdReply<AllocReply>,
) -> KfdReply<AllocReply> {
    if request.flags & FLAG_USERPTR == 0 {
        return once(request);
    }
    let pages = request.pages.unwrap_or(request.va);
    let retried = system_bound::retry_eagain(
        request.size,
        clock,
        || populate_pages(pages, request.size),
        || once(request),
        |reply| {
            reply.entered
                == Entered::Failed {
                    errno: system_bound::EAGAIN,
                }
        },
    );
    system_bound::count_retries(&retried);
    retried.answer
}

/// **Faults `size` bytes of host pages at `address` in again for writing** (`MADV_POPULATE_WRITE`)
/// before a registration is tried again: a hint, its answer ignored. It changes no byte of the
/// pages, and a range that is not mapped is refused by the kernel with nothing done.
fn populate_pages(address: u64, size: u64) {
    let (Ok(address), Ok(size)) = (usize::try_from(address), usize::try_from(size)) else {
        return;
    };
    // Safety: the advice only faults present-or-absent anonymous pages of this process in; it
    // neither maps, unmaps nor writes a byte, so it cannot break any reference into the range.
    let _ = unsafe { madvise(address as *mut _, size, MADV_POPULATE_WRITE) };
}

impl PlacementCalls for KfdPlacement<'_> {
    fn alloc_memory(&mut self, request: AllocRequest) -> KfdReply<AllocReply> {
        alloc_retrying(
            request,
            &mut system_bound::WallClock::started(),
            |request| self.alloc_once(request),
        )
    }

    fn map_render_fixed(&mut self, address: NonNull<u8>, size: usize, offset: i64) -> HostMapReply {
        // MAP_FIXED atomically replaces the reservation at the exact GPU VA.
        let mapped = unsafe {
            mmap(
                address.as_ptr().cast(),
                size,
                PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_FIXED,
                self.context.render().as_raw_fd(),
                offset,
            )
        };
        if mapped as isize == -1 {
            return HostMapReply::Failed {
                errno: io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or_default(),
            };
        }
        if mapped != address.as_ptr().cast() {
            return HostMapReply::Misplaced {
                at: mapped as usize,
            };
        }
        HostMapReply::Mapped
    }

    fn map_to_gpu(&mut self, handle: u64, gpu_id: u32) -> KfdReply<u32> {
        let device = [gpu_id];
        let mut map = KfdIoctlMapMemoryArgs {
            handle,
            device_ids_array_ptr: device.as_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        let entered = uapi::ioctl_entered(self.context.kfd(), uapi::MAP_MEMORY_TO_GPU, &mut map);
        KfdReply {
            entered,
            value: map.n_success,
        }
    }
}

/// The piece [`make_free_memory_whole`] asks of the card: small, because a refused allocation is
/// charged and quarantined at its size for good (F8), and no larger one is ever at stake.
const WHOLE_PIECE_BYTES: u64 = 64 << 20;

/// What [`make_free_memory_whole`] leaves untaken of the free memory the driver reports: its
/// figure counts pieces smaller than a granule that a live object keeps from being whole, so the
/// last of it is not asked and the pass does not end on a refusal.
const WHOLE_MARGIN_BYTES: u64 = 256 << 20;

/// **Takes the card's free memory in whole granules and gives it back at once**, before host pages
/// are registered on the card (a pool's host store).
///
/// The driver hands out a card's memory from a buddy allocator, and an object whose size is not
/// whole granules (an FP8 row's pool piece, any program's small object) leaves pieces smaller than
/// a granule behind when it is freed. They are made whole again only when a whole granule is asked.
/// A registered host region is mapped through a page-table object of one page for every 2 MiB of
/// it, thousands for a store, and the driver places those in the smallest free pieces first: a
/// table in each of them keeps its granule from being whole for as long as the store lives. A pool
/// whose pieces are whole granules was then refused with a fifth of the card free
/// (`evidence/TF-P02-104/amd-dense-fp8-cache-served-20261127.md`, section 8: a dense tensor
/// group's f16 start after an FP8 one). Asked whole first and freed, the card's memory is in
/// granules when the tables come, and they fill a few of them.
///
/// Nothing is taken where the card cannot give it back now (a queue not proven quiescent), and
/// the pass ends at the first refusal. Returns the bytes taken and given back.
pub(crate) fn make_free_memory_whole(context: &NativeContext) -> u64 {
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    // (a queue that blocks a drain would leave the pieces parked and the card full)
    if !context.retention().drains_now() {
        return 0;
    }
    let _ = context.retention().retire_parked();
    let Ok(memory) = context.device_memory() else {
        return 0;
    };
    let started = std::time::Instant::now();
    let mut left = memory.available().saturating_sub(WHOLE_MARGIN_BYTES) / granule * granule;
    let mut held = Vec::new();
    let mut taken = 0_u64;
    let mut refused = false;
    while left >= granule {
        let bytes = left.min(WHOLE_PIECE_BYTES);
        let Ok(piece) = MemoryBuffer::allocate(context, bytes, MemoryKind::DeviceData) else {
            refused = true;
            break;
        };
        held.push(piece);
        left -= bytes;
        taken += bytes;
    }
    let pieces = held.len();
    drop(held);
    let outcome = context.retention().retire_parked();
    eprintln!(
        "tenta-backend-amd card_whole card={} taken={taken} pieces={pieces} refused={refused} \
         ms={:.1} given_back={}",
        context.gpu_id(),
        started.elapsed().as_secs_f64() * 1e3,
        matches!(
            outcome,
            DrainOutcome::Completed { .. } | DrainOutcome::NothingParked
        ),
    );
    taken
}

impl MemoryBuffer {
    #[track_caller]
    pub fn allocate(context: &NativeContext, bytes: u64, kind: MemoryKind) -> io::Result<Self> {
        // `--diagnostics memory-trace`: every allocation on stderr with where it was asked
        if crate::diagnostics::memory_trace_on() {
            crate::diagnostics::trace_allocation(
                context.gpu_id(),
                bytes,
                kind,
                std::panic::Location::caller(),
            );
        }
        let retention = context.retention();
        Self::allocate_through(
            retention,
            &mut KfdPlacement { context },
            &mut retention.kfd_retirement(),
            bytes,
            kind,
        )
    }

    /// **The allocation, over the two seams it enters.**
    ///
    /// In order, each step only if the one before did not refuse: validation with no effect; a
    /// drain of this card's parked units, whatever it answers, before the reservation so a retired
    /// range is available to the new one; the reservation; and the placement. A placement that
    /// entered ALLOC and did not finish parks or quarantines its exact partial record and range,
    /// then returns its error unchanged.
    pub(crate) fn allocate_through(
        retention: &Arc<AllocationRetention>,
        placement: &mut impl PlacementCalls,
        retirement: &mut impl RetirementCalls,
        bytes: u64,
        kind: MemoryKind,
    ) -> io::Result<Self> {
        if kind.registered_user_pages() {
            return Self::allocate_over(retention, placement, retirement, bytes, kind, |size| {
                VaReservation::host_pages(size).map(|(range, _)| range)
            });
        }
        Self::allocate_over(
            retention,
            placement,
            retirement,
            bytes,
            kind,
            VaReservation::of,
        )
    }

    /// **Registered user pages** (ADR-0068 §4.3, gap G9): `bytes` (rounded up to a page) of
    /// anonymous host memory this process maps, advised to stay out of a forked child and to take
    /// 2 MiB pages where the kernel gives them, faulted in, locked where the process's limit allows,
    /// then registered with KFD as `USERPTR` and mapped into the card's VM at their own address.
    ///
    /// **The pages are the reservation**: the retention owner releases them (one `munmap`) only after
    /// UNMAP and FREE of the KFD object, and only while the card is quiescent (ADR-0032), exactly as
    /// it releases an ordinary allocation's range — so the card can never read a page the process has
    /// given back. The charge is host memory, by the kind.
    ///
    /// The second value says whether the pages were locked: a hint (`RLIMIT_MEMLOCK` is 8 MiB on an
    /// ordinary account), never a gate. Unlocked pages may be swapped or migrated; KFD then evicts
    /// and restores the process's queues, which costs time and never a bit.
    ///
    /// # Errors
    ///
    /// A kind that is not registered user pages, a zero or overflowing size, the host mapping's
    /// refusal, or ALLOC's or the GPU map's refusal (the pages then retire with the partial record).
    pub fn allocate_user_pages(
        context: &NativeContext,
        bytes: u64,
        kind: MemoryKind,
    ) -> io::Result<(Self, UserPagesLock)> {
        if !kind.registered_user_pages() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "`allocate_user_pages` places registered user pages only",
            ));
        }
        let retention = context.retention();
        let mut locked = UserPagesLock::Unlocked;
        let buffer = Self::allocate_over(
            retention,
            &mut KfdPlacement { context },
            &mut retention.kfd_retirement(),
            bytes,
            kind,
            |size| {
                let (range, lock) = VaReservation::host_pages(size)?;
                locked = lock;
                Ok(range)
            },
        )?;
        Ok((buffer, locked))
    }

    /// **Registers host pages the caller already holds** (ABI 54 group 44's regions): `bytes` at
    /// `address`, both whole pages, registered with KFD as `USERPTR` (`UserPagesCoherent`: the card
    /// writes an export's bytes and reads an import's, uncached on the card) and mapped into this
    /// card's VM at an address of the registration's own ([`Self::va`], a reservation, never the
    /// pages' host address; each card that registers the pages has its own), so a copy engine
    /// moves bytes straight between the card's memory and them.
    ///
    /// **The pages stay the caller's**: the buffer's reservation is of the card's address alone,
    /// never of the pages, so its retirement (UNMAP and FREE through the card's retention owner once
    /// the card is quiescent, ADR-0032) never unmaps or advises them. The registration counts the pages in the card's resident ledger by
    /// the kind until it retires.
    ///
    /// # Safety
    ///
    /// `address .. address + bytes` is one readable, writable mapping of this process that stays
    /// mapped, and is neither freed nor remapped, until the buffer has been dropped and the card's
    /// retention owner has retired it; while a copy the caller submits over it is in flight, the
    /// host neither reads nor writes the bytes it moves.
    ///
    /// # Errors
    ///
    /// A range that is not whole, nonzero pages at a page boundary, or ALLOC's or the GPU map's
    /// refusal (the partial record then parks or quarantines with the card's retention owner).
    pub unsafe fn register_host_pages(
        context: &NativeContext,
        address: NonNull<u8>,
        bytes: u64,
    ) -> io::Result<Self> {
        let page = PAGE_BYTES;
        if bytes == 0
            || !bytes.is_multiple_of(page)
            || !(address.as_ptr() as u64).is_multiple_of(page)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "registered host pages are whole, nonzero pages at a page boundary",
            ));
        }
        let size = usize::try_from(bytes)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "size exceeds usize"))?;
        let retention = context.retention();
        match retention.retire_parked() {
            DrainOutcome::NothingParked
            | DrainOutcome::NotQuiescent { .. }
            | DrainOutcome::Completed { .. } => {}
        }
        // **The card's address is a reservation of the registration's own**, never the pages'
        // address: a region the host frees and allocates again lands at the same address while the
        // old registration waits for the card to be quiescent before it retires, and KFD refuses a
        // second object over a range its VM still maps. A transient `EAGAIN` is tried again inside
        // ALLOC ([`alloc_retrying`]), so only the last answer parks a record.
        let reservation = VaReservation::of(size)?;
        let card = reservation.address();
        match Self::place(
            retention,
            &mut KfdPlacement { context },
            (card, Some(address.as_ptr() as u64)),
            size,
            bytes,
            MemoryKind::UserPagesCoherent,
        ) {
            Ok(placed) => Ok(Self {
                placed,
                reservation: Some(reservation),
                retention: Arc::clone(retention),
                kernel_owned: false,
                detached: false,
            }),
            Err(PlacementFailure { record, error }) => {
                retention.park(RetentionUnit::Buffer {
                    record,
                    range: Some(reservation),
                });
                Err(error)
            }
        }
    }

    /// The allocation over a reservation `reserve` makes of the page-rounded size.
    fn allocate_over(
        retention: &Arc<AllocationRetention>,
        placement: &mut impl PlacementCalls,
        retirement: &mut impl RetirementCalls,
        bytes: u64,
        kind: MemoryKind,
        reserve: impl FnOnce(usize) -> io::Result<VaReservation>,
    ) -> io::Result<Self> {
        if bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "zero-sized KFD allocation",
            ));
        }
        let aligned = bytes
            .checked_add(PAGE_BYTES - 1)
            .map(|value| value & !(PAGE_BYTES - 1))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "size overflow"))?;
        let size = usize::try_from(aligned)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "size exceeds usize"))?;
        // A refused drain must not refuse an unrelated allocation, so every arm continues.
        match retention.retire_parked_with(retirement) {
            DrainOutcome::NothingParked
            | DrainOutcome::NotQuiescent { .. }
            | DrainOutcome::Completed { .. } => {}
        }
        let reservation = reserve(size)?;
        let address = reservation.address();
        match Self::place(retention, placement, (address, None), size, aligned, kind) {
            Ok(placed) => Ok(Self {
                placed,
                reservation: Some(reservation),
                retention: Arc::clone(retention),
                kernel_owned: false,
                detached: false,
            }),
            Err(PlacementFailure { record, error }) => {
                retention.park(RetentionUnit::Buffer {
                    record,
                    range: Some(reservation),
                });
                Err(error)
            }
        }
    }

    /// **The same allocation, at an address the caller already reserved.**
    ///
    /// One weight arena has to be able to live in two places at once — part in the card's memory
    /// and part in host memory the card reads over the bus — while every dispatch still computes a
    /// weight's address as `base + offset`. Two `allocate` calls give two unrelated reservations and
    /// that arithmetic stops being true. So the arena reserves its whole span once and places each
    /// piece inside it, and the address space stays contiguous across the boundary.
    ///
    /// **A piece placed here holds no reservation**, so it cannot release the range it sits in: the
    /// span is released once, by the arena's retirement unit. `bytes` is a whole, nonzero number of
    /// pages that fits `usize`, which `SplitArena::allocate_through` validated before any effect.
    fn place_within(
        retention: &Arc<AllocationRetention>,
        placement: &mut impl PlacementCalls,
        address: NonNull<u8>,
        bytes: u64,
        kind: MemoryKind,
    ) -> Result<Self, PlacementFailure> {
        // Validated by the caller: no larger than the arena's span, which fits `usize`.
        let size = bytes as usize;
        let placed = Self::place(retention, placement, (address, None), size, bytes, kind)?;
        Ok(Self {
            placed,
            reservation: None,
            retention: Arc::clone(retention),
            kernel_owned: false,
            detached: false,
        })
    }

    /// **ALLOC, charge, host map, GPU map — and the exact partial state at the first failure.**
    fn place(
        retention: &Arc<AllocationRetention>,
        placement: &mut impl PlacementCalls,
        (address, pages): (NonNull<u8>, Option<u64>),
        size: usize,
        aligned: u64,
        kind: MemoryKind,
    ) -> Result<PlacedAllocation, PlacementFailure> {
        let gpu_id = retention.gpu_id();
        let reply = placement.alloc_memory(AllocRequest {
            va: address.as_ptr() as u64,
            size: aligned,
            gpu_id,
            flags: kind.flags(),
            pages,
        });
        // **Counted where it is allocated, which is the only place that sees every allocation** —
        // and counted whatever ALLOC answered (F8). A nonzero return does not prove nothing was
        // allocated, and a charge that is never given back is the visible, fail-closed direction.
        // The size recorded is `aligned`, the size the driver takes, not the size asked for.
        retention.resident().took(kind, aligned);
        // **and charged to its class on the card's ledger beside it**, given back with it alone
        retention.charge_class(ChargedAs::Fixed, kind, aligned);
        let host = if kind.render_mapped() {
            HostMapping::NotMapped
        } else {
            HostMapping::NotRequested
        };
        let handle = match reply.entered {
            Entered::Returned => {
                // what KFD's own account took (the system bound reads it, a refusal never enters)
                retention.resident().admitted(kind, aligned);
                reply.value.handle
            }
            Entered::Failed { errno } => {
                return Err(PlacementFailure {
                    record: AllocationRecord {
                        address,
                        size,
                        kind,
                        holding: ChargedAs::Fixed,
                        object: KfdObject::AllocEntered { errno },
                        host,
                        gpu: GpuMapping::NotMapped,
                    },
                    error: io::Error::from_raw_os_error(errno),
                });
            }
        };
        let mut record = AllocationRecord {
            address,
            size,
            kind,
            holding: ChargedAs::Fixed,
            object: KfdObject::Allocated { handle },
            host,
            gpu: GpuMapping::NotMapped,
        };

        if kind.render_mapped() {
            let Ok(offset) = i64::try_from(reply.value.mmap_offset) else {
                return Err(PlacementFailure {
                    record,
                    error: io::Error::new(io::ErrorKind::InvalidInput, "mmap offset exceeds i64"),
                });
            };
            let mapped = placement.map_render_fixed(address, size, offset);
            match mapped {
                HostMapReply::Mapped => record.host = HostMapping::Mapped,
                HostMapReply::Failed { errno } => {
                    record.host = HostMapping::Uncertain(mapped);
                    return Err(PlacementFailure {
                        record,
                        error: io::Error::from_raw_os_error(errno),
                    });
                }
                HostMapReply::Misplaced { .. } => {
                    record.host = HostMapping::Uncertain(mapped);
                    return Err(PlacementFailure {
                        record,
                        error: io::Error::other("render mmap returned a different address"),
                    });
                }
            }
        }

        let map = placement.map_to_gpu(handle, gpu_id);
        // `Failed` takes precedence over `n_success`, as it always did.
        match (map.entered, NonZeroU32::new(map.value)) {
            (Entered::Failed { errno }, _) => {
                record.gpu = GpuMapping::Uncertain {
                    entered: map.entered,
                    n_success: map.value,
                };
                Err(PlacementFailure {
                    record,
                    error: io::Error::from_raw_os_error(errno),
                })
            }
            (Entered::Returned, Some(devices)) if devices.get() == 1 => {
                // the walk that proves a read fresh names memory by the allocation it lies in
                crate::kernels::fresh_reads::register_region(address.as_ptr() as u64, aligned);
                Ok(PlacedAllocation {
                    handle,
                    address,
                    size,
                    kind,
                    holding: ChargedAs::Fixed,
                    devices,
                })
            }
            (Entered::Returned, None) => Err(PlacementFailure {
                record,
                error: io::Error::other("KFD did not map the buffer to the primary GPU"),
            }),
            (Entered::Returned, Some(_)) => {
                record.gpu = GpuMapping::Uncertain {
                    entered: map.entered,
                    n_success: map.value,
                };
                Err(PlacementFailure {
                    record,
                    error: io::Error::other("KFD did not map the buffer to the primary GPU"),
                })
            }
        }
    }

    /// Moves the record and the reservation out and sets `detached`, so `Drop` does nothing.
    /// Callers: `into_arena_piece`, and `QueueBuffers`' quarantine in `retention.rs` (§5.2).
    pub(super) fn into_parts(mut self) -> (AllocationRecord, Option<VaReservation>) {
        self.detached = true;
        (AllocationRecord::from(self.placed), self.reservation.take())
    }

    /// `into_parts` for an arena piece, whose reservation is `None`.
    fn into_arena_piece(self) -> AllocationRecord {
        self.into_parts().0
    }

    pub fn va(&self) -> u64 {
        self.placed.address.as_ptr() as u64
    }

    /// **Names what this allocation is held as on its card's ledger** (ADR-0069 step 2a): its
    /// charge moves from the class it was held as to `holding`'s at once, and stays there until the
    /// record retires.
    pub(crate) fn hold_as(&mut self, holding: ChargedAs) {
        let from = std::mem::replace(&mut self.placed.holding, holding);
        self.retention
            .move_class(self.placed.kind, self.placed.size as u64, from, holding);
    }

    /// [`Self::hold_as`], answering the buffer.
    #[must_use]
    pub(crate) fn held_as(mut self, holding: ChargedAs) -> Self {
        self.hold_as(holding);
        self
    }

    /// **Maps this allocation into another card's GPU VM as well** (multi-GPU slice E2): one
    /// `MAP_MEMORY_TO_GPU` naming `peer`'s `gpu_id`, at the same address — KFD keeps one virtual
    /// address space per process across its cards. For card memory this is a peer-to-peer mapping
    /// over the bus (large BAR); for host memory, a second GART mapping.
    ///
    /// **A buffer mapped here is never given back.** The retention owner unmaps from its own card
    /// only, and `FREE` of an allocation still mapped elsewhere is refused by the kernel, so a
    /// caller keeps the buffer for the life of the process (`kernels::stage::PeerLink` pools them)
    /// — and keeps it whatever this answers, because a map that entered and failed leaves the
    /// mapping in a state nothing here can name (ADR-0032).
    pub(crate) fn map_into_peer(&self, peer: &NativeContext) -> io::Result<()> {
        let device = [peer.gpu_id()];
        let mut map = KfdIoctlMapMemoryArgs {
            handle: self.placed.handle,
            device_ids_array_ptr: device.as_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        match uapi::ioctl_entered(peer.kfd(), uapi::MAP_MEMORY_TO_GPU, &mut map) {
            Entered::Returned if map.n_success == 1 => Ok(()),
            Entered::Returned => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "MAP_MEMORY_TO_GPU into a peer card mapped {} devices",
                    map.n_success
                ),
            )),
            Entered::Failed { errno } => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "MAP_MEMORY_TO_GPU into a peer card refused: errno={errno} n_success={}",
                    map.n_success
                ),
            )),
        }
    }

    /// **Unmaps this allocation from a card [`Self::map_into_peer`] mapped it into** (ABI 76's lent regions): one
    /// `UNMAP_MEMORY_FROM_GPU` naming `peer`'s `gpu_id`, after which the retention owner's own unmap and `FREE` can give
    /// the allocation back. The caller asks it only once nothing the peer runs can still touch the memory (its copy
    /// queue settled with no job naming the memory); an answer that is not one device unmapped leaves the mapping in a
    /// state nothing here can name, so the caller then keeps the buffer for the life of the process.
    pub(crate) fn unmap_from_peer(&self, peer: &NativeContext) -> io::Result<()> {
        let device = [peer.gpu_id()];
        let mut unmap = KfdIoctlMapMemoryArgs {
            handle: self.placed.handle,
            device_ids_array_ptr: device.as_ptr() as u64,
            n_devices: 1,
            n_success: 0,
        };
        match uapi::ioctl_entered(peer.kfd(), uapi::UNMAP_MEMORY_FROM_GPU, &mut unmap) {
            Entered::Returned if unmap.n_success == 1 => Ok(()),
            Entered::Returned => Err(io::Error::other(format!(
                "UNMAP_MEMORY_FROM_GPU from a peer card unmapped {} devices",
                unmap.n_success
            ))),
            Entered::Failed { errno } => Err(io::Error::other(format!(
                "UNMAP_MEMORY_FROM_GPU from a peer card refused: errno={errno} n_success={}",
                unmap.n_success
            ))),
        }
    }

    pub const fn handle(&self) -> u64 {
        self.placed.handle
    }

    /// The card's retention owner this buffer parks with when it is dropped.
    pub(crate) const fn retention(&self) -> &Arc<AllocationRetention> {
        &self.retention
    }

    /// **The bytes of registered user pages the card only reads** ([`MemoryKind::UserPages`]), as
    /// an ordinary cached slice: what a CPU miss worker computes an expert unit from, with no copy
    /// (ADR-0068 §6.2). Borrowed from `self`, so no [`Self::write`] can run while it is held; the
    /// kind is the one the card never writes.
    ///
    /// # Errors
    ///
    /// Any other kind: render-mapped host memory is uncached on the host, and card memory is the BAR.
    pub fn host_slice(&self) -> io::Result<&[u8]> {
        if self.placed.kind != MemoryKind::UserPages {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "only registered user pages the card reads are lent as a slice",
            ));
        }
        // The pages are this buffer's private anonymous mapping of `size` bytes, live until the
        // retention owner releases them after FREE, which cannot happen while `self` is borrowed;
        // the host writes them only through `&mut self`.
        Ok(unsafe { std::slice::from_raw_parts(self.placed.address.as_ptr(), self.placed.size) })
    }

    /// **A shared view of registered user pages** both sides write while a submission runs (the miss
    /// mailbox, ADR-0068 §6.1): bounded copies and atomic control words, usable from several host
    /// threads at once. Borrowed from `self`, so the pages outlive every view.
    ///
    /// # Errors
    ///
    /// A kind that is not registered user pages.
    pub fn shared_pages(&self) -> io::Result<SharedPages<'_>> {
        if !self.placed.kind.registered_user_pages() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "only registered user pages are shared with host threads",
            ));
        }
        Ok(SharedPages {
            base: self.placed.address,
            len: self.placed.size,
            _pages: std::marker::PhantomData,
        })
    }

    pub const fn size(&self) -> usize {
        self.placed.size
    }

    pub(crate) fn mark_kernel_owned(&mut self) {
        self.kernel_owned = true;
    }

    pub fn zero(&mut self) -> io::Result<()> {
        self.zero_range(0, self.placed.size)
    }

    /// Zeroes one span of the buffer.
    ///
    /// A buffer cut into one region a seat is cleared a region at a time: a request starting its
    /// prompt clears the history it carries, and a request already answering in another region is
    /// not part of that. The range is validated exactly as a write's is.
    pub fn zero_range(&mut self, offset: usize, length: usize) -> io::Result<()> {
        self.require_range(offset, length)?;
        // The buffer has not been published to the GPU, so ordinary zeroing is exclusive.
        unsafe { ptr::write_bytes(self.placed.address.as_ptr().add(offset), 0, length) };
        Ok(())
    }

    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> io::Result<()> {
        self.require_range(offset, bytes.len())?;
        // The range is validated and the host owns the buffer before submission.
        unsafe {
            ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.placed.address.as_ptr().add(offset),
                bytes.len(),
            )
        };
        Ok(())
    }

    pub fn write_u32_volatile(&mut self, offset: usize, value: u32) -> io::Result<()> {
        self.require_aligned_range(offset, 4, 4)?;
        // The aligned address belongs to a live MMIO/GTT mapping.
        unsafe {
            ptr::write_volatile(
                self.placed.address.as_ptr().add(offset).cast::<u32>(),
                value,
            )
        };
        Ok(())
    }

    pub fn write_u64_volatile(&mut self, offset: usize, value: u64) -> io::Result<()> {
        self.require_aligned_range(offset, 8, 8)?;
        // The aligned address belongs to a live MMIO/GTT mapping.
        unsafe {
            ptr::write_volatile(
                self.placed.address.as_ptr().add(offset).cast::<u64>(),
                value,
            )
        };
        Ok(())
    }

    /// Copies a range of the buffer back into host memory in one pass.
    ///
    /// The mirror of [`Self::write`], and it exists because the word-at-a-time volatile read is
    /// unusable for anything the size of a vocabulary: measured on `0000:07:00.0`, a 32,128-element
    /// logit row costs 20.5 ms read a word at a time, which is more than a whole decode step.
    /// A single copy lets the core keep several loads in flight over the aperture instead of one.
    ///
    /// Not volatile, and that is the same argument [`Self::write`] already rests on: the caller has
    /// waited on the dispatch's completion signal before it reads, so the device's writes are
    /// already ordered before this call. It is **not** for a location the device is still writing,
    /// for a doorbell, or for a control word — those stay on the volatile accessors.
    pub fn read(&self, offset: usize, into: &mut [u8]) -> io::Result<()> {
        self.require_range(offset, into.len())?;
        // The range is validated, the mapping is live, and the copy is bounded by the destination.
        unsafe {
            ptr::copy_nonoverlapping(
                self.placed.address.as_ptr().add(offset),
                into.as_mut_ptr(),
                into.len(),
            )
        };
        Ok(())
    }

    /// Copies `count` single-precision words of the buffer into a vector of them.
    ///
    /// The same copy as [`Self::read`], landing in the type the caller reads rather than in bytes
    /// it then converts a word at a time. A vocabulary row of `qwen38-27b` is 248,320 words, and
    /// the conversion pass cost about `100 us` a row — measured at `TF-P02-065` as `0.8 ms` of an
    /// eight-row step, beside a `0.3 ms` copy. The buffer holds what the device wrote, which is
    /// little-endian `f32`, and so is the host; nothing is converted because nothing differs.
    ///
    /// Not volatile, for the reason [`Self::read`] gives: the caller has waited on the completion
    /// signal, so the device's writes are ordered before this call.
    pub fn read_f32(&self, offset: usize, count: usize) -> io::Result<Vec<f32>> {
        let length = count.checked_mul(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a read that overflows its byte count",
            )
        })?;
        self.require_aligned_range(offset, length, 4)?;
        let mut values = Vec::<f32>::with_capacity(count);
        // The range is validated, the mapping is live, the copy is bounded by the capacity just
        // reserved, and the length is set only after every word of it has been written.
        unsafe {
            ptr::copy_nonoverlapping(
                self.placed.address.as_ptr().add(offset),
                values.as_mut_ptr().cast::<u8>(),
                length,
            );
            values.set_len(count);
        }
        Ok(values)
    }

    /// Copies `into.len()` single-precision words of the buffer into a slice the caller owns.
    ///
    /// [`Self::read_f32`] without the vector: a caller reading several rows in turn reads each into
    /// the same slice rather than allocating a vocabulary per row. Not volatile, for the reason
    /// [`Self::read`] gives.
    pub fn read_f32_into(&self, offset: usize, into: &mut [f32]) -> io::Result<()> {
        let length = into.len().checked_mul(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a read that overflows its byte count",
            )
        })?;
        self.require_aligned_range(offset, length, 4)?;
        // The range is validated, the mapping is live, and the copy is bounded by the destination
        // slice's own bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                self.placed.address.as_ptr().add(offset),
                into.as_mut_ptr().cast::<u8>(),
                length,
            );
        }
        Ok(())
    }

    /// Copies `values` into the buffer as the little-endian words they already are.
    ///
    /// The mirror of [`Self::read_f32`], for the same reason: a logits row is a vocabulary of
    /// words, and packing it into a byte vector a word at a time before a [`Self::write`] is a
    /// pass over the row and an allocation of it that change nothing. The host is little-endian
    /// `f32` and so is what the reader of this buffer expects.
    pub fn write_f32(&mut self, offset: usize, values: &[f32]) -> io::Result<()> {
        let length = values.len().checked_mul(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a write that overflows its byte count",
            )
        })?;
        self.require_range(offset, length)?;
        // The range is validated, the host owns the buffer before submission, and the copy is
        // bounded by the source slice's own bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr().cast::<u8>(),
                self.placed.address.as_ptr().add(offset),
                length,
            )
        };
        Ok(())
    }

    /// **`count` single-precision words at byte `offset`, cut into parts of `part` words that host
    /// threads write side by side**, the last part shorter where the count is no multiple.
    ///
    /// One thread fills the PCIe aperture through its own few write-combining buffers. The parts do
    /// not overlap and each has one owner, so several threads may share one upload, and a buffer of
    /// another card may be filled beside it. No part is a Rust slice: the aperture is only written.
    pub(crate) fn f32_parts_mut(
        &mut self,
        offset: usize,
        count: usize,
        part: usize,
    ) -> io::Result<Vec<F32Part<'_>>> {
        let length = count
            .checked_mul(4)
            .filter(|_| part > 0)
            .ok_or_else(|| invalid_part("parts of no words, or past the address space"))?;
        self.require_aligned_range(offset, length, 4)?;
        let mut parts = Vec::with_capacity(count.div_ceil(part));
        for first in (0..count).step_by(part) {
            parts.push(F32Part {
                // In bounds by the check above.
                base: unsafe { self.placed.address.add(offset + first * 4) },
                words: part.min(count - first),
                _buffer: std::marker::PhantomData,
            });
        }
        Ok(parts)
    }

    /// **`count` single-precision words of a host-memory buffer, as a slice the caller fills in
    /// place.**
    ///
    /// For a buffer the host is the only reader and writer of — the plugin's ABI allocations, which
    /// no kernel reads or writes — a row can be read straight into it rather than into a vector
    /// first and copied again. Refused for a kind whose host mapping is the PCIe aperture: a Rust
    /// slice over the BAR lets the compiler read it however it likes, and a host read of the BAR is
    /// the 22–43 MB/s walk ADR-0034 Stage 3 S1 measured.
    pub fn f32_window_mut(&mut self, offset: usize, count: usize) -> io::Result<&mut [f32]> {
        if self.placed.kind.crosses_the_pcie_aperture() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "a word view over card memory is refused: its host mapping is the PCIe aperture",
            ));
        }
        let length = count.checked_mul(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a view that overflows its byte count",
            )
        })?;
        self.require_aligned_range(offset, length, 4)?;
        // The range is validated, host-accessible and aligned for `f32`; the mapping is live for as
        // long as `self` is borrowed; the memory is host system memory, so it is ordinary memory
        // and not a device aperture; every bit pattern is a valid `f32`; and the borrow is
        // exclusive, so nothing else on the host touches the range while the slice lives. The
        // caller holds a buffer no kernel writes, which is the one condition this cannot check.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(
                self.placed.address.as_ptr().add(offset).cast::<f32>(),
                count,
            )
        })
    }

    /// **A byte view of a host-memory buffer the host alone writes, for staging** (ADR-0040): the
    /// staging slot a streamed layer is copied into on several threads at once, each owning a
    /// disjoint part of the view. The same guard and the same argument as [`Self::f32_window_mut`]:
    /// refused for a kind whose host mapping is the PCIe aperture; the caller holds a buffer no
    /// kernel writes and no submission reads while the view lives — for a staging slot, what
    /// `kernels::tiers`'s slot ledger enforces.
    pub fn byte_window_mut(&mut self, offset: usize, length: usize) -> io::Result<&mut [u8]> {
        if self.placed.kind.crosses_the_pcie_aperture() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "a byte view over card memory is refused: its host mapping is the PCIe aperture",
            ));
        }
        self.require_range(offset, length)?;
        // The range is validated and host-accessible; the mapping is live for as long as `self` is
        // borrowed; the memory is host system memory, ordinary and not a device aperture; every bit
        // pattern is a valid `u8`; and the borrow is exclusive, so nothing else on the host touches
        // the range while the slice lives. That no kernel reads or writes it meanwhile is the
        // caller's to hold, as for the word view.
        Ok(unsafe {
            std::slice::from_raw_parts_mut(self.placed.address.as_ptr().add(offset), length)
        })
    }

    pub fn read_u32_volatile(&self, offset: usize) -> io::Result<u32> {
        self.require_aligned_range(offset, 4, 4)?;
        // A volatile read observes the device write in host-visible memory.
        Ok(unsafe { ptr::read_volatile(self.placed.address.as_ptr().add(offset).cast::<u32>()) })
    }

    /// **The host address of the 64-bit word at `offset`**: what another thread of this process
    /// reads and writes a signal through while the buffer's owner holds it
    /// (`kernels::ring_queue::SignalWord`).
    ///
    /// # Errors
    /// A word past the buffer or off its alignment.
    pub(crate) fn host_word(&self, offset: usize) -> io::Result<NonNull<u64>> {
        self.require_aligned_range(offset, 8, 8)?;
        // Safety: the aligned range lies inside the buffer's live mapping, whose address is not null
        Ok(unsafe {
            NonNull::new_unchecked(self.placed.address.as_ptr().add(offset).cast::<u64>())
        })
    }

    pub fn read_u64_volatile(&self, offset: usize) -> io::Result<u64> {
        self.require_aligned_range(offset, 8, 8)?;
        // A volatile read observes the device write in host-visible memory.
        Ok(unsafe { ptr::read_volatile(self.placed.address.as_ptr().add(offset).cast::<u64>()) })
    }

    fn require_host(&self) -> io::Result<()> {
        if self.placed.kind.host_accessible() {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "buffer is not host-accessible",
            ))
        }
    }

    fn require_range(&self, offset: usize, length: usize) -> io::Result<()> {
        self.require_host()?;
        if offset
            .checked_add(length)
            .is_none_or(|end| end > self.placed.size)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "range exceeds the KFD buffer",
            ));
        }
        Ok(())
    }

    fn require_aligned_range(
        &self,
        offset: usize,
        length: usize,
        alignment: usize,
    ) -> io::Result<()> {
        self.require_range(offset, length)?;
        if !(self.va() + offset as u64).is_multiple_of(alignment as u64) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unaligned KFD buffer access",
            ));
        }
        Ok(())
    }
}

fn invalid_part(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason)
}

/// **Words of a buffer that one host thread writes** ([`MemoryBuffer::f32_parts_mut`]).
#[derive(Debug)]
pub(crate) struct F32Part<'a> {
    base: NonNull<u8>,
    words: usize,
    _buffer: std::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: a part names words of a buffer it borrows exclusively, and no other part names them. It is
// neither copied nor cloned, so the thread that holds it is their only writer.
unsafe impl Send for F32Part<'_> {}

impl F32Part<'_> {
    /// Copies `values` to the part's words from `first` on.
    ///
    /// # Errors
    ///
    /// A range past the part.
    pub(crate) fn write(&mut self, first: usize, values: &[f32]) -> io::Result<()> {
        if first
            .checked_add(values.len())
            .is_none_or(|end| end > self.words)
        {
            return Err(invalid_part("a write past its part of the buffer"));
        }
        // In bounds and aligned; `values` is a distinct host allocation, and the part is this
        // thread's alone.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                self.base.as_ptr().cast::<f32>().add(first),
                values.len(),
            );
        }
        // Another thread rings the doorbell, and its fence does not empty this thread's
        // write-combining buffers.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

/// **Registered user pages seen from host threads while the card also reads and writes them**
/// ([`MemoryBuffer::shared_pages`]): every access is bounds-checked; bulk bytes move by plain copies
/// and control words by atomic loads and stores, whose orderings are the protocol's (the miss
/// mailbox writes its rows, then releases its word; a reader acquires the word, then copies).
#[derive(Clone, Copy, Debug)]
pub struct SharedPages<'a> {
    base: NonNull<u8>,
    len: usize,
    _pages: std::marker::PhantomData<&'a [u8]>,
}

// SAFETY: the view names pages the buffer it borrows keeps mapped; every access through it is a
// bounded copy or an atomic word, and the protocol that uses it orders them with the atomics.
unsafe impl Send for SharedPages<'_> {}
unsafe impl Sync for SharedPages<'_> {}

impl<'a> SharedPages<'a> {
    /// Bytes in the view.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the view is empty (never, for an allocation).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The card's address of byte `offset`.
    #[must_use]
    pub fn va(&self, offset: usize) -> u64 {
        self.base.as_ptr() as u64 + offset as u64
    }

    fn span(&self, offset: usize, length: usize, alignment: usize) -> io::Result<*mut u8> {
        if offset.checked_add(length).is_none_or(|end| end > self.len)
            || !(self.base.as_ptr() as usize + offset).is_multiple_of(alignment)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a shared-page access outside the pages or unaligned",
            ));
        }
        // In bounds by the check above.
        Ok(unsafe { self.base.as_ptr().add(offset) })
    }

    /// Copies `into.len()` bytes at `offset` out of the pages.
    ///
    /// # Errors
    ///
    /// A range past the pages.
    pub fn read(&self, offset: usize, into: &mut [u8]) -> io::Result<()> {
        let at = self.span(offset, into.len(), 1)?;
        // In bounds; `into` is a distinct host allocation.
        unsafe { ptr::copy_nonoverlapping(at, into.as_mut_ptr(), into.len()) };
        Ok(())
    }

    /// Copies `bytes` into the pages at `offset`.
    ///
    /// # Errors
    ///
    /// A range past the pages.
    pub fn write(&self, offset: usize, bytes: &[u8]) -> io::Result<()> {
        let at = self.span(offset, bytes.len(), 1)?;
        // In bounds; `bytes` is a distinct host allocation.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len()) };
        Ok(())
    }

    /// Copies `into.len()` int8 values at `offset` out of the pages (an activation row's codes).
    ///
    /// # Errors
    ///
    /// A range past the pages.
    pub fn read_i8s(&self, offset: usize, into: &mut [i8]) -> io::Result<()> {
        let at = self.span(offset, into.len(), 1)?;
        // In bounds; `into` is a distinct host allocation; an int8 is a byte.
        unsafe { ptr::copy_nonoverlapping(at.cast::<i8>(), into.as_mut_ptr(), into.len()) };
        Ok(())
    }

    /// Copies `into.len()` little-endian binary32 values at `offset` (four-byte aligned) out of the
    /// pages. The host is little-endian, as the card is.
    ///
    /// # Errors
    ///
    /// An unaligned range or one past the pages.
    pub fn read_f32s(&self, offset: usize, into: &mut [f32]) -> io::Result<()> {
        let length = into.len().checked_mul(4).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "a shared-page read overflows")
        })?;
        let at = self.span(offset, length, 4)?;
        // In bounds and aligned; `into` is a distinct host allocation of the same bytes.
        unsafe { ptr::copy_nonoverlapping(at.cast::<f32>(), into.as_mut_ptr(), into.len()) };
        Ok(())
    }

    /// Copies `values` into the pages at `offset` (four-byte aligned) as little-endian binary32.
    ///
    /// # Errors
    ///
    /// An unaligned range or one past the pages.
    pub fn write_f32s(&self, offset: usize, values: &[f32]) -> io::Result<()> {
        let length = values.len().checked_mul(4).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "a shared-page write overflows")
        })?;
        let at = self.span(offset, length, 4)?;
        // In bounds and aligned; `values` is a distinct host allocation of the same bytes.
        unsafe { ptr::copy_nonoverlapping(values.as_ptr(), at.cast::<f32>(), values.len()) };
        Ok(())
    }

    /// **A view over host memory the caller owns**, for the card-free tests of the protocols that
    /// use the view (a fake card is a host thread writing the same words).
    #[cfg(test)]
    pub(crate) fn over_words(words: &'a [std::sync::atomic::AtomicU64]) -> SharedPages<'a> {
        SharedPages {
            // The words are interior-mutable, so writing through their pointer is a write to them;
            // a slice's pointer is never null.
            base: NonNull::new(words.as_ptr().cast_mut().cast::<u8>())
                .unwrap_or(NonNull::dangling()),
            len: words.len() * 8,
            _pages: std::marker::PhantomData,
        }
    }

    /// The `u32` word at `offset` (four-byte aligned), loaded with `order`.
    ///
    /// # Errors
    ///
    /// An unaligned or out-of-range word.
    pub fn load_u32(&self, offset: usize, order: std::sync::atomic::Ordering) -> io::Result<u32> {
        let at = self.span(offset, 4, 4)?;
        // Aligned, in bounds and live; every host access to a control word is atomic.
        Ok(unsafe { std::sync::atomic::AtomicU32::from_ptr(at.cast()) }.load(order))
    }

    /// Stores `value` into the `u32` word at `offset` with `order`.
    ///
    /// # Errors
    ///
    /// An unaligned or out-of-range word.
    pub fn store_u32(
        &self,
        offset: usize,
        value: u32,
        order: std::sync::atomic::Ordering,
    ) -> io::Result<()> {
        let at = self.span(offset, 4, 4)?;
        // As `load_u32`.
        unsafe { std::sync::atomic::AtomicU32::from_ptr(at.cast()) }.store(value, order);
        Ok(())
    }

    /// The `u64` word at `offset` (eight-byte aligned), loaded with `order`.
    ///
    /// # Errors
    ///
    /// An unaligned or out-of-range word.
    pub fn load_u64(&self, offset: usize, order: std::sync::atomic::Ordering) -> io::Result<u64> {
        let at = self.span(offset, 8, 8)?;
        // As `load_u32`.
        Ok(unsafe { std::sync::atomic::AtomicU64::from_ptr(at.cast()) }.load(order))
    }

    /// Stores `value` into the `u64` word at `offset` with `order`.
    ///
    /// # Errors
    ///
    /// An unaligned or out-of-range word.
    pub fn store_u64(
        &self,
        offset: usize,
        value: u64,
        order: std::sync::atomic::Ordering,
    ) -> io::Result<()> {
        let at = self.span(offset, 8, 8)?;
        // As `load_u32`.
        unsafe { std::sync::atomic::AtomicU64::from_ptr(at.cast()) }.store(value, order);
        Ok(())
    }
}

impl Drop for MemoryBuffer {
    fn drop(&mut self) {
        // **No ioctl, no munmap, no ledger movement.** The record is parked with this card's
        // retention owner, which retires it only while the card is quiescent, in the order UNMAP,
        // FREE, range, ledger. A kernel-owned buffer (the event page) is kept and never retired.
        if self.detached {
            return;
        }
        let record = AllocationRecord::from(self.placed);
        let range = self.reservation.take();
        if self.kernel_owned {
            self.retention.keep_kernel_owned(record, range);
        } else {
            self.retention.park(RetentionUnit::Buffer { record, range });
        }
    }
}

/// **Where an arena's seam falls and which side a write lands on** — the arena's whole arithmetic,
/// with no card in it.
///
/// Split out because it had none of its own tests and could not get any: everything it decides is
/// integer arithmetic, and all of it sat inside a type that needs a device to build. A critic
/// inverted the reservation ownership into an overlapping double `munmap`, undid the straddling
/// split, and removed the page rounding, each with every suite green.
///
/// `Seam` and [`Lands`] are public because the arena's arithmetic is worth reading and testing on
/// its own; nothing outside this crate needs them to build an arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seam {
    /// The arena's whole length, rounded up to a page.
    span: u64,
    /// How much of it is in the card's own memory. A page boundary, never past the end.
    card_bytes: u64,
    /// **How much of it is placed at all** (ADR-0040): a page boundary at or past the card's part.
    /// The span past it is reserved and never placed — the layers a disk tier streams, which a
    /// dispatch reaches through a staging slot and never at `base + offset`, so a pointer that
    /// slipped past the gate faults rather than reading another buffer — past the first page, since
    /// the placed part is rounded up to one. The whole span for every
    /// arena without a disk tier.
    backed: u64,
}

/// Which piece of an arena a write belongs to, and at what offset inside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lands {
    /// Entirely in the card's piece, at this offset.
    OnTheCard(u64),
    /// Entirely in the host's piece, at this offset inside that piece.
    InHostMemory(u64),
    /// Across the seam: this many bytes at the end of the card's piece, the rest at the start of
    /// the host's.
    Across { on_the_card: u64, at: u64 },
}

impl Seam {
    /// **The seam for an arena of `bytes` asked to keep `on_the_card` of them on the card.**
    ///
    /// Rounded **down** to a page, so the card holds no more than it was asked to, and clamped to
    /// the span. Either side may be the whole thing: a card that can hold nothing puts the entire
    /// model in host memory, which is the case the whole mechanism exists for.
    ///
    /// **Asked for all of it, the card gets all of it**, span and all. Rounding down applies to a
    /// split; there is no split here. Without this exception an arena whose length is not a whole
    /// number of pages loses its last partial page to host memory even when nothing asked for a
    /// split at all.
    ///
    /// **It is not what produced the mebibyte this doc used to blame it for.** The measured
    /// `cache_in_host=1048576` on a run with no `--kv-in-host` is explained entirely by the other
    /// cause — `CACHE_SLACK_ROWS` of headroom falling past the seam, `2 097 152 - 2 064 384 =
    /// 32 768` per arena over thirty-two of them — and this rounding contributed nothing to it:
    /// 2 064 384 is 504 whole pages, and a round-down to a page can give up at most 4 095 bytes,
    /// never 32 768. The exception below is still right; the story attached to it was not.
    pub fn of(bytes: u64, on_the_card: u64) -> io::Result<Self> {
        if bytes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a weight arena of no bytes",
            ));
        }
        let span = bytes
            .checked_add(PAGE_BYTES - 1)
            .map(|value| value & !(PAGE_BYTES - 1))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "size overflow"))?;
        Ok(Self {
            span,
            card_bytes: if on_the_card >= bytes {
                span
            } else {
                on_the_card & !(PAGE_BYTES - 1)
            },
            backed: span,
        })
    }

    /// **A seam whose arena is placed only up to `backed`** (ADR-0040): the span is `bytes` rounded
    /// up to a page, the placed part is `backed` rounded up to a page, and the card holds at most
    /// that part — [`Self::of`] over the placed part, with the rest of the span reserved.
    ///
    /// Refused, before any effect, when `backed` is past `bytes`.
    pub fn backed(bytes: u64, backed: u64, on_the_card: u64) -> io::Result<Self> {
        if backed > bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("an arena of {bytes} bytes cannot place {backed} of them"),
            ));
        }
        let span = Self::of(bytes, 0)?.span;
        if backed == 0 {
            return Ok(Self {
                span,
                card_bytes: 0,
                backed: 0,
            });
        }
        let placed = Self::of(backed, on_the_card.min(backed))?;
        Ok(Self {
            span,
            card_bytes: placed.card_bytes.min(placed.span),
            backed: placed.span.min(span),
        })
    }

    /// The arena's whole length, rounded up to a page.
    #[must_use]
    pub const fn span(self) -> u64 {
        self.span
    }

    /// Bytes on the card.
    #[must_use]
    pub const fn card_bytes(self) -> u64 {
        self.card_bytes
    }

    /// Bytes in host memory.
    #[must_use]
    pub const fn host_bytes(self) -> u64 {
        self.backed - self.card_bytes
    }

    /// Bytes placed at all: the card's part and host memory's (ADR-0040).
    #[must_use]
    pub const fn backed_bytes(self) -> u64 {
        self.backed
    }

    /// **Which side a blob of `len` bytes at `offset` lands on.**
    ///
    /// A blob across the seam is split, not refused: the two pieces are contiguous in the card's
    /// address space, so a tensor across the seam is one tensor at one address and only the host's
    /// copy of it is done twice. Refusing made the seam a constraint on the model's packing, and a
    /// real run died on a tensor that happened to span it.
    pub fn lands(self, offset: u64, len: u64) -> io::Result<Lands> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| io::Error::other("a weight blob that does not fit in a machine word"))?;
        if end > self.span {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a weight blob of {len} bytes at offset {offset} runs past an arena of {}",
                    self.span
                ),
            ));
        }
        // **Nothing lands in the reserved part** (ADR-0040): it has no piece, and a blob there
        // belongs to the disk tier, never to this arena.
        if end > self.backed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "a weight blob of {len} bytes at offset {offset} runs past the {} bytes this \
                     arena places",
                    self.backed
                ),
            ));
        }
        // **An empty blob names a side that exists.** The branches below own half-open ranges, so
        // a zero-length blob exactly at the seam fell to the host — including on an arena that is
        // entirely on the card, where `write` then took a host piece that is `None` and refused a
        // write of nothing. The card owns `[0, card_bytes)`, the host owns `[card_bytes, span]`,
        // and the single point where those leave an empty blob homeless is the end of a card-only
        // arena, which the card takes.
        if len == 0 {
            let on_the_card = offset < self.card_bytes
                || (offset == self.card_bytes && self.card_bytes == self.backed);
            return Ok(if on_the_card {
                Lands::OnTheCard(offset)
            } else {
                Lands::InHostMemory(offset - self.card_bytes)
            });
        }
        Ok(if offset >= self.card_bytes {
            Lands::InHostMemory(offset - self.card_bytes)
        } else if end <= self.card_bytes {
            Lands::OnTheCard(offset)
        } else {
            Lands::Across {
                on_the_card: self.card_bytes - offset,
                at: offset,
            }
        })
    }
}

/// **A weight arena that spans the card and host memory, at one contiguous address.**
///
/// The whole point of `TF-P02-068` is a model larger than the card's memory. The weights are the
/// binding part: on this board `qwen38-27b` is 17.69 GiB of them, so no cache policy makes it start
/// on a 4 GiB card. What makes them movable is that every dispatch computes a weight's address as
/// `base + offset`, and that arithmetic is true across the boundary **only if the boundary is
/// inside one address range**. Two `MemoryBuffer::allocate` calls give two unrelated reservations
/// and the arithmetic stops holding at the seam.
///
/// So this reserves the whole span once and places two pieces inside it: the first in the card's
/// own memory, the second in host memory the card reads over the bus. The card's own block table
/// has been read by kernels out of host memory since `TF-P02-054`, so the mechanism is not new —
/// what is new is putting *weights* there.
///
/// **The split is a byte offset rounded down to a page**, because a piece placed inside a
/// reservation must start exactly where the offset arithmetic says it does. Either side may be
/// empty and neither is refused: a card that can hold nothing puts the whole model in host memory,
/// which is the case this exists for, and a card that holds all of it is what every run before the
/// split did. This said it "refuses one that would leave a piece empty", which would have refused
/// the 4 GiB result eleven lines before the code says the opposite.
///
/// **Since `TF-P02-068` step five it holds cache as well as weights.** A pool deeper than the card
/// is the same shape: the low blocks in the card's own memory, the rest in host memory, one
/// address range over both so a block the card holds and a block it reads over the bus are the
/// same block to every dispatch.
pub struct SplitArena {
    /// **The pieces and the range leave together.** The explicit `Drop` below folds both pieces and
    /// the range into one retirement unit, which releases the range only after every KFD object in
    /// it has been unmapped and freed. Neither a piece nor the range makes a syscall when dropped.
    on_the_card: Option<MemoryBuffer>,
    in_host_memory: Option<MemoryBuffer>,
    /// The one range both pieces sit in, released once by the arena's retirement unit. See
    /// [`VaReservation`]; the pieces hold none of their own.
    reservation: Option<VaReservation>,
    retention: Arc<AllocationRetention>,
    address: *mut u8,
    seam: Seam,
}

/// **`--diagnostics memory-trace` for a split arena**: its card piece and its host piece, each as
/// the allocation it is, with the arena's own call site.
#[track_caller]
fn trace_arena(context: &NativeContext, seam: &Seam) {
    if !crate::diagnostics::memory_trace_on() {
        return;
    }
    let at = std::panic::Location::caller();
    let (card, backed) = (seam.card_bytes(), seam.backed_bytes());
    for (bytes, kind) in [
        (card, MemoryKind::DeviceData),
        (backed.saturating_sub(card), MemoryKind::HostData),
    ] {
        if bytes > 0 {
            crate::diagnostics::trace_allocation(context.gpu_id(), bytes, kind, at);
        }
    }
}

impl SplitArena {
    /// Reserves `bytes` and places the first `on_the_card` of them in device memory and the rest in
    /// host memory. **Either part may be the whole thing** — a card that can hold nothing puts the
    /// entire model in host memory, which is the case the mechanism exists for.
    ///
    /// **`pub(crate)`, and the one caller is `chunk.rs`'s `CardArenas::place`** — the placer
    /// `tenta-placement`'s `WeightsArena::arena_now` and `cache_arena` hand their decision to, each
    /// of them deciding and allocating in one call (TF-P02-068 slice S3; it was two callers in
    /// `chunk.rs` before the decisions moved). A `u64` here is a number the statement before the
    /// call can bend, and twice it was — `weights_on_card.max(arena_bytes)` put all 17.69 GiB back
    /// on the card with every test green. Wrapping it in a newtype did not help, because the
    /// function that produced the newtype could be asked for any answer. Fusing the decision to the
    /// allocation is what removes the gap: there is no number between them to bend.
    #[track_caller]
    pub(crate) fn allocate(
        context: &NativeContext,
        bytes: u64,
        on_the_card: u64,
    ) -> io::Result<Self> {
        let seam = Seam::of(bytes, on_the_card)?;
        trace_arena(context, &seam);
        let retention = context.retention();
        Self::allocate_through(
            retention,
            &mut KfdPlacement { context },
            &mut retention.kfd_retirement(),
            seam,
        )
    }

    /// **An arena that reserves `bytes` and places only its first `backed`** (ADR-0040): the
    /// weights a disk tier streams keep their addresses reserved and unplaced, so a pointer into
    /// them faults on the card instead of reading another buffer's bytes. The one caller is the
    /// weight placer in `kernels/tiers.rs`, with the run a streaming decision made.
    #[track_caller]
    pub(crate) fn allocate_backed(
        context: &NativeContext,
        bytes: u64,
        backed: u64,
        on_the_card: u64,
    ) -> io::Result<Self> {
        let seam = Seam::backed(bytes, backed, on_the_card)?;
        trace_arena(context, &seam);
        let retention = context.retention();
        Self::allocate_through(
            retention,
            &mut KfdPlacement { context },
            &mut retention.kfd_retirement(),
            seam,
        )
    }

    /// **The arena, over the two seams it enters.**
    ///
    /// Validation with no effect, then a drain of this card's parked units, then the reservation,
    /// then the card piece and the host piece. If either piece fails, the built piece, the failed
    /// piece's partial record and the range are parked or quarantined as **one** unit, and the
    /// failed piece's error is returned unchanged.
    pub(crate) fn allocate_through(
        retention: &Arc<AllocationRetention>,
        placement: &mut impl PlacementCalls,
        retirement: &mut impl RetirementCalls,
        seam: Seam,
    ) -> io::Result<Self> {
        let aligned = seam.span();
        let card_bytes = seam.card_bytes();
        let backed = seam.backed_bytes();
        let size = usize::try_from(aligned)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "size exceeds usize"))?;
        // A piece placed inside a reservation is a whole number of pages, or the piece after it
        // does not start where its offset says. `Seam::of` makes both sides whole pages; this is
        // where that is required rather than assumed, before any effect.
        if !card_bytes.is_multiple_of(PAGE_BYTES)
            || !(backed - card_bytes).is_multiple_of(PAGE_BYTES)
            || backed > aligned
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a piece placed inside a reservation is a whole number of pages, or the piece after \
                 it does not start where its offset says",
            ));
        }
        // A refused drain must not refuse an unrelated allocation, so every arm continues.
        match retention.retire_parked_with(retirement) {
            DrainOutcome::NothingParked
            | DrainOutcome::NotQuiescent { .. }
            | DrainOutcome::Completed { .. } => {}
        }
        let reservation = VaReservation::of(size)?;
        let address = reservation.address();
        let mut arena = Self {
            on_the_card: None,
            in_host_memory: None,
            reservation: Some(reservation),
            retention: Arc::clone(retention),
            address: address.as_ptr(),
            seam,
        };
        // a block index may reach either piece, each its own allocation (`fresh_reads`' arenas)
        crate::kernels::fresh_reads::register_arena(address.as_ptr() as u64, size as u64);
        if card_bytes > 0 {
            match MemoryBuffer::place_within(
                retention,
                placement,
                address,
                card_bytes,
                MemoryKind::DeviceData,
            ) {
                Ok(piece) => arena.on_the_card = Some(piece),
                Err(failure) => return Err(arena.retain_partial(failure, Piece::Card)),
            }
        }
        if backed > card_bytes {
            // Safety: `card_bytes <= backed <= aligned = size`, so this stays inside the reservation.
            let host_address = unsafe { address.add(card_bytes as usize) };
            // **The host piece is registered user pages where they can be had** (memory plan of
            // 2026-11-14, defect 7): the card reads them at the link's rate (26.9 GB/s coherent,
            // `evidence/TF-P02-138/tiered-experts-host-side-20261112.md` 3.1) where it read
            // `HostData` at about 4.6 GB/s, and the kind is coherent and uncached as `HostData` is,
            // so a host reader and a kernel's write see each other as before. Where the pages
            // cannot be mapped the piece is `HostData`, as it was.
            let kind = match arena.reservation.as_ref().map(|range| {
                range.host_pages_within(card_bytes as usize, (backed - card_bytes) as usize)
            }) {
                Some(Ok(_lock)) => MemoryKind::UserPagesCoherent,
                _ => MemoryKind::HostData,
            };
            match MemoryBuffer::place_within(
                retention,
                placement,
                host_address,
                backed - card_bytes,
                kind,
            ) {
                Ok(piece) => arena.in_host_memory = Some(piece),
                Err(failure) => return Err(arena.retain_partial(failure, Piece::Host)),
            }
        }
        Ok(arena)
    }

    /// Folds the built pieces, the failed piece's partial record and the range into **one** unit,
    /// parks it, and returns the failed piece's error unchanged. The arena is left with no
    /// reservation, so its `Drop` does nothing.
    fn retain_partial(mut self, failure: PlacementFailure, piece: Piece) -> io::Error {
        let PlacementFailure { record, error } = failure;
        let card = self.on_the_card.take().map(MemoryBuffer::into_arena_piece);
        let host = self
            .in_host_memory
            .take()
            .map(MemoryBuffer::into_arena_piece);
        let (card, host) = match piece {
            // An arena has no `Only` or `Slot` piece; the card's slot is the first one placed.
            Piece::Card | Piece::Only | Piece::Slot => (Some(record), host),
            Piece::Host => (card, Some(record)),
        };
        self.retention.park(RetentionUnit::Arena {
            range: self.reservation.take(),
            card,
            host,
        });
        error
    }

    /// The one address every weight offset is added to.
    #[must_use]
    pub fn va(&self) -> u64 {
        self.address as u64
    }

    /// **Names what the arena's card piece is held as on the card's ledger**
    /// ([`MemoryBuffer::hold_as`]); its host piece charges nothing to the card.
    pub(crate) fn hold_card_as(&mut self, holding: ChargedAs) {
        if let Some(piece) = self.on_the_card.as_mut() {
            piece.hold_as(holding);
        }
    }

    /// Bytes of this arena in the card's own memory.
    #[must_use]
    pub const fn card_bytes(&self) -> u64 {
        self.seam.card_bytes()
    }

    /// The whole arena, both pieces, in bytes.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.seam.span()
    }

    /// Bytes of this arena in host memory.
    #[must_use]
    pub const fn host_bytes(&self) -> u64 {
        self.seam.host_bytes()
    }

    /// **Writes a blob at an offset, into whichever piece holds it — or into both.**
    ///
    /// Where it goes is [`Seam::lands`], which is arithmetic and has its own tests; this is the part
    /// that needs a card. A blob across the seam is split rather than refused, because the two
    /// pieces are contiguous in the card's address space: one tensor at one address, whose host-side
    /// copy is done twice. Refusing made the seam a constraint on the model's packing, and the first
    /// real run at `--weights-on-card 9GiB` died on a tensor that happened to span it.
    pub fn write(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        match self.seam.lands(offset, bytes.len() as u64)? {
            Lands::OnTheCard(at) => self.card_piece()?.write(at as usize, bytes),
            Lands::InHostMemory(at) => self.host_piece()?.write(at as usize, bytes),
            Lands::Across { on_the_card, at } => {
                let (head, tail) = bytes.split_at(on_the_card as usize);
                self.card_piece()?.write(at as usize, head)?;
                self.host_piece()?.write(0, tail)
            }
        }
    }

    /// Copies an arena range into caller-provided storage, splitting at the card/host seam.
    pub fn read(&self, offset: u64, into: &mut [u8]) -> io::Result<()> {
        read_split(
            self.seam,
            offset,
            into,
            |at, destination| self.card_piece_read()?.read(at, destination),
            |at, destination| self.host_piece_read()?.read(at, destination),
        )
    }

    /// The card's piece, or the refusal that says there is none. Unreachable while [`Seam::lands`]
    /// only names a side that exists.
    fn card_piece(&mut self) -> io::Result<&mut MemoryBuffer> {
        self.on_the_card
            .as_mut()
            .ok_or_else(|| io::Error::other("no card piece to write into"))
    }

    /// The host's piece, or the refusal that says there is none.
    fn host_piece(&mut self) -> io::Result<&mut MemoryBuffer> {
        self.in_host_memory
            .as_mut()
            .ok_or_else(|| io::Error::other("no host piece to write into"))
    }

    fn card_piece_read(&self) -> io::Result<&MemoryBuffer> {
        self.on_the_card
            .as_ref()
            .ok_or_else(|| io::Error::other("no card piece to read from"))
    }

    fn host_piece_read(&self) -> io::Result<&MemoryBuffer> {
        self.in_host_memory
            .as_ref()
            .ok_or_else(|| io::Error::other("no host piece to read from"))
    }
}

/// **What a placement report reads off an arena**: its whole size and the card's half of it.
///
/// `tenta_placement::Placement::reported` takes the arenas rather than two figures summed at the
/// call site — the defeat that shape was written after is on the trait's own doc — and this is the
/// one implementation. Both answers are the inherent methods above, unchanged.
/// **One allocation, whole where its kind put it** (TF-P02-129): the Whisper engine's seats are
/// plain allocations, so a plan is read off each one's own size and kind.
impl tenta_placement::Seamed for MemoryBuffer {
    fn size(&self) -> u64 {
        self.placed.size as u64
    }

    fn card_bytes(&self) -> u64 {
        if self.placed.kind.on_the_card() {
            self.placed.size as u64
        } else {
            0
        }
    }

    /// A plain allocation streams nothing.
    fn streamed_bytes(&self) -> u64 {
        0
    }
}

impl tenta_placement::Seamed for SplitArena {
    fn size(&self) -> u64 {
        SplitArena::size(self)
    }

    fn card_bytes(&self) -> u64 {
        SplitArena::card_bytes(self)
    }

    /// A split arena streams nothing: its whole span is placed on the card or in host memory.
    fn streamed_bytes(&self) -> u64 {
        0
    }
}

/// **A range of equal slots, each placed on the card on demand and given back when its holder is
/// done** (ADR-0067 step 2, the AMD state pool): one reservation of `slots x slot_bytes` of address
/// space, a piece of device memory placed at a slot's own address by [`Self::map`] and retired by
/// [`Self::unmap`], while every other piece of the range, of this arena and of every other, stays
/// live. A dispatch addresses slot `i` as `va() + i x slot_bytes`, as it did when the whole range
/// was one allocation, so no kernel or address computation changes; only the physical memory
/// behind a slot comes and goes, one piece a slot.
///
/// **A slot is retired when the card is quiescent**: [`Self::unmap`] parks its piece and drains at
/// once; a drain refused for a queue not waited leaves the piece parked (its bytes are not yet
/// the card's), and the next drain, [`Self::trim`] or any allocation's own, retires it. A slot
/// mapped again before that is refused `ResourceBusy` and the caller tries another slot or waits.
#[cfg_attr(not(test), allow(dead_code))] // first used by the new pool kind's engine slice
pub(crate) struct SlotArena {
    pieces: Vec<Option<MemoryBuffer>>,
    /// The handle of a slot's piece while it is parked and not yet retired.
    parked: Vec<Option<u64>>,
    slot_bytes: u64,
    /// The range the slots sit in, from `base` on; shared with the other arenas of one pool.
    range: Arc<SharedRange>,
    base: u64,
    retention: Arc<AllocationRetention>,
    address: *mut u8,
    /// **The one byte budget of the device** (`OneBudget(P)`, the memory plan's section 3.1) every
    /// arena of the pool draws on: a slot is mapped only against a grant and its bytes return at
    /// the retirement of its piece. `None` for an arena outside the pool (a test's).
    ledger: Option<PoolLedger>,
    /// **How each parked slot's bytes are credited** where its piece was registered with the card's
    /// [`ParkedCredits`] (another workspace shared the card at its unmap): the flag whichever credits
    /// it first sets; `None` for a slot the arena credits alone.
    credits: Vec<Option<Arc<std::sync::atomic::AtomicBool>>>,
    /// **The slots placed in host memory** ([`Self::map_host`], the pool's host tier, the memory
    /// plan's section 3.6b): driver-owned host memory the card reads, charged to no ledger of the
    /// card; set from the map until the slot's piece is retired.
    host: Vec<bool>,
    /// **The slots that name pages another owner holds** ([`Self::map_alias`]): host slots (no
    /// byte of the card's budget) whose pages are not in the arena's own range, so they are no
    /// run of the arena's host pages ([`Self::host_runs`]).
    alias: Vec<bool>,
}

/// **One slot's pages, to be placed and faulted in at its arena's reservation** ([`SlotArena::host_page_run`]: a stage
/// window's set, whose pages every arena names through [`SlotArena::map_alias`]): whole pages inside the arena's range,
/// which this span keeps alive (the range is released only once its last holder goes), so faulting them in can never
/// place memory where the process no longer reserves it. Opaque and `Send`.
pub(crate) struct HostPageRun {
    range: Arc<SharedRange>,
    offset: usize,
    size: usize,
}

impl std::fmt::Debug for HostPageRun {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostPageRun")
            .field("offset", &self.offset)
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

impl HostPageRun {
    /// **Places ordinary pages over the span and faults them in** (4 KiB pages, out of a forked
    /// child, locked where the limit allows), before the pages are registered.
    ///
    /// # Errors
    ///
    /// The mapping's refusal, or the fork advice's.
    pub(crate) fn fault_in(&self) -> io::Result<()> {
        self.range
            .reservation
            .as_ref()
            .ok_or_else(|| io::Error::other("a store span with no reservation"))?
            .host_pages_within(self.offset, self.size)
            .map(|_| ())
    }
}

/// **One attention layer's key or value cache arena**: a [`SplitArena`] cut at the pool's size
/// (every pool kind on the wire today), or a [`SlotArena`] of extents reserved at the pool's most
/// and backed an extent at a time from the device's one byte budget (`OneBudget(P)`, the memory
/// plan's section 3.1). A block is at the same offset from [`Self::va`] in both, so no dispatch
/// reads them differently.
pub(crate) enum CacheArena {
    Split(SplitArena),
    Extents(SlotArena),
}

impl CacheArena {
    /// The address block zero starts at.
    #[must_use]
    pub(crate) fn va(&self) -> u64 {
        match self {
            Self::Split(arena) => arena.va(),
            Self::Extents(arena) => arena.va(),
        }
    }

    /// The bytes the arena spans, backed or not.
    #[must_use]
    pub(crate) fn size(&self) -> u64 {
        match self {
            Self::Split(arena) => arena.size(),
            Self::Extents(arena) => arena.span_bytes(),
        }
    }

    /// Bytes of the arena in the card's own memory: the card's piece, or the mapped extents.
    #[must_use]
    pub(crate) fn card_bytes(&self) -> u64 {
        match self {
            Self::Split(arena) => arena.card_bytes(),
            Self::Extents(arena) => arena.mapped_on_card() as u64 * arena.slot_bytes(),
        }
    }

    /// **Bytes of the arena placed in host memory**: the pool's host tier (none for a split arena,
    /// whose host piece is its own).
    #[must_use]
    pub(crate) fn host_tier_bytes(&self) -> u64 {
        match self {
            Self::Split(_) => 0,
            Self::Extents(arena) => arena.mapped_in_host() as u64 * arena.slot_bytes(),
        }
    }

    /// **Writes `bytes` at `offset` of the arena** (a probe's write of a row, a test's fill): a split
    /// arena's own write, an arena of extents through the slots the range lies in.
    ///
    /// # Errors
    ///
    /// The arena's refusal: a range past it, or an extent with no memory behind it.
    pub(crate) fn write(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::Split(arena) => arena.write(offset, bytes),
            Self::Extents(arena) => {
                let runs = slot_runs(arena.slot_bytes(), offset, bytes.len())?;
                // nothing is written unless every slot of the range has memory behind it
                if let Some((slot, _, _)) = runs.iter().find(|(slot, _, _)| !arena.is_mapped(*slot))
                {
                    return Err(io::Error::other(format!(
                        "slot {slot} of the range has no memory behind it"
                    )));
                }
                let mut done = 0;
                for (slot, within, length) in runs {
                    arena.write(slot, within, &bytes[done..done + length])?;
                    done += length;
                }
                Ok(())
            }
        }
    }

    /// **Reads `into.len()` bytes at `offset` of the arena** (a probe's read of a row).
    ///
    /// # Errors
    ///
    /// The arena's refusal: a range past it, or an extent with no memory behind it.
    pub(crate) fn read(&self, offset: u64, into: &mut [u8]) -> io::Result<()> {
        match self {
            Self::Split(arena) => arena.read(offset, into),
            Self::Extents(arena) => {
                let mut done = 0;
                for (slot, within, length) in slot_runs(arena.slot_bytes(), offset, into.len())? {
                    arena.read(slot, within, &mut into[done..done + length])?;
                    done += length;
                }
                Ok(())
            }
        }
    }

    /// The arena of extents, where the pool is the one byte budget's.
    pub(crate) fn extents_mut(&mut self) -> Option<&mut SlotArena> {
        match self {
            Self::Split(_) => None,
            Self::Extents(arena) => Some(arena),
        }
    }

    /// [`Self::extents_mut`], read only.
    #[must_use]
    pub(crate) const fn extents(&self) -> Option<&SlotArena> {
        match self {
            Self::Split(_) => None,
            Self::Extents(arena) => Some(arena),
        }
    }
}

/// **The slots a range of an arena of extents lies in**: `(slot, offset inside it, bytes)` for each
/// slot `length` bytes at `offset` touch, in order.
fn slot_runs(
    slot_bytes: u64,
    offset: u64,
    length: usize,
) -> io::Result<Vec<(usize, usize, usize)>> {
    if slot_bytes == 0 {
        return Err(io::Error::other("an arena of extents with empty slots"));
    }
    let narrow = |value: u64| {
        usize::try_from(value).map_err(|_| io::Error::other("a range past the address space"))
    };
    let mut runs = Vec::new();
    let (mut at, mut left) = (offset, length);
    while left > 0 {
        let within = at % slot_bytes;
        let take = narrow(slot_bytes - within)?.min(left);
        runs.push((narrow(at / slot_bytes)?, narrow(within)?, take));
        at += take as u64;
        left -= take;
    }
    Ok(runs)
}

impl tenta_placement::Seamed for CacheArena {
    fn size(&self) -> u64 {
        Self::size(self)
    }

    fn card_bytes(&self) -> u64 {
        Self::card_bytes(self)
    }

    fn streamed_bytes(&self) -> u64 {
        0
    }
}

/// **The one byte budget's pool as a placement figure** (the memory plan's S3): the bytes it has
/// mapped now, all on the card. Under the budget the ledger and the pool report both read the
/// pool off this, so `cache` is what the card holds for it, not the address range it spans.
pub(crate) struct MappedPool(pub(crate) u64);

impl tenta_placement::Seamed for MappedPool {
    fn size(&self) -> u64 {
        self.0
    }

    fn card_bytes(&self) -> u64 {
        self.0
    }

    fn streamed_bytes(&self) -> u64 {
        0
    }
}

/// **One reserved range several slot arenas sit in** (the memory plan's section 3.1: the pool's 32
/// key/value arenas and the state records in one reservation). Each arena places and retires its
/// own pieces inside its own part; the range is released once, after the last arena that holds it
/// has parked every piece (the retirement transaction retires units oldest first).
pub(crate) struct SharedRange {
    reservation: Option<VaReservation>,
    retention: Arc<AllocationRetention>,
    address: *mut u8,
    size: u64,
}

// The address is a reservation this range owns alone; nothing is read or written through it here.
unsafe impl Send for SharedRange {}
unsafe impl Sync for SharedRange {}

impl SharedRange {
    /// Reserves `bytes` of address space (rounded up to whole pages) and places nothing.
    ///
    /// # Errors
    ///
    /// No byte, a size past a machine word, or the reservation's refusal.
    pub(crate) fn reserve(context: &NativeContext, bytes: u64) -> io::Result<Arc<Self>> {
        Self::reserve_through(context.retention(), bytes)
    }

    /// [`Self::reserve`] for the arenas of `retention`.
    pub(crate) fn reserve_through(
        retention: &Arc<AllocationRetention>,
        bytes: u64,
    ) -> io::Result<Arc<Self>> {
        let size = bytes.div_ceil(PAGE_BYTES) * PAGE_BYTES;
        let span = usize::try_from(size)
            .ok()
            .filter(|&span| span > 0)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a range of no byte, or past usize",
                )
            })?;
        let reservation = VaReservation::of(span)?;
        let address = reservation.address().as_ptr();
        Ok(Arc::new(Self {
            reservation: Some(reservation),
            retention: Arc::clone(retention),
            address,
            size,
        }))
    }

    /// The bytes the range spans.
    #[must_use]
    pub(crate) const fn size(&self) -> u64 {
        self.size
    }

    fn hole(&self, offset: u64, size: u64) -> io::Result<reservation::PieceHole> {
        let range = self
            .reservation
            .as_ref()
            .ok_or_else(|| io::Error::other("a shared range with no reservation"))?;
        range.hole(
            usize::try_from(offset).map_err(|_| io::Error::other("a hole past a machine word"))?,
            usize::try_from(size).map_err(|_| io::Error::other("a hole past a machine word"))?,
        )
    }
}

impl Drop for SharedRange {
    fn drop(&mut self) {
        // **After every arena's pieces**: the last holder drops this once it parked them all.
        if let Some(range) = self.reservation.take() {
            self.retention.park(RetentionUnit::Arena {
                range: Some(range),
                card: None,
                host: None,
            });
        }
    }
}

/// **One workspace's account of its card's one byte budget** (the memory plan's A12), shared by
/// every per-request arena of the workspace that draws on it (its key/value extents, its state
/// records, its drafter's rings, its KV ring's banks): every map is a grant of the card's
/// [`tenta_cache::device_ledger::DeviceLedger`] ([`crate::submit::NativeContext::device_ledger`]),
/// so the bytes another workspace of the card has not mapped are this one's to take, and the card
/// never maps past `P`. A pool whose budget is not the host's `P` of the card (a card test's, an
/// emulated rank's) is an account of a ledger of its own ([`Self::alone`]), byte for byte the
/// per-engine budget it was.
#[derive(Clone, Debug)]
pub(crate) struct PoolLedger(
    Arc<tenta_cache::device_ledger::Account>,
    ParkedCredits,
    /// What the pool's pieces are held as on the card's ledger: `Pooled` for an account of the
    /// card's ledger, `Fixed` for one of a ledger of its own (ADR-0069 step 2a).
    ChargedAs,
);

impl PoolLedger {
    /// The workspace's `account` of its card's ledger, whose given-back pieces wait in the card's
    /// `credits` until they are retired.
    pub(crate) fn on(account: tenta_cache::device_ledger::Account, credits: ParkedCredits) -> Self {
        Self(Arc::new(account), credits, ChargedAs::Pooled)
    }

    /// **What a piece mapped against this pool's grant is held as on the card's ledger**: `Pooled`
    /// where the account is the card's (its bytes are the account's), `Fixed` where the pool keeps a
    /// ledger of its own, which no other account of the card reads (ADR-0069 step 2a).
    #[must_use]
    pub(crate) const fn holding(&self) -> ChargedAs {
        self.2
    }

    /// **An account of a ledger of its own**: `p` bytes in `granule`s nobody else draws on.
    ///
    /// # Panics
    /// A zero granule.
    pub(crate) fn alone(p: u64, granule: u64) -> Self {
        match tenta_cache::device_ledger::DeviceLedger::new().account(p, granule) {
            Ok(account) => Self(
                Arc::new(account),
                ParkedCredits::default(),
                ChargedAs::Fixed,
            ),
            // a ledger nobody holds an account of has no `P` to mismatch
            Err(mismatch) => unreachable!("{mismatch}"),
        }
    }

    /// **Gives back the `bytes` of piece `handle`, which `retention` holds parked**: alone on the card
    /// at once (the per-engine budget's road); beside another workspace registered with the card's
    /// [`ParkedCredits`], credited once the card has retired it, its account kept until then. The flag
    /// of a registered piece.
    pub(crate) fn give_back_parked(
        &self,
        handle: u64,
        bytes: u64,
        retention: &Arc<AllocationRetention>,
    ) -> Option<Arc<std::sync::atomic::AtomicBool>> {
        if self.shared() {
            Some(self.1.park(handle, bytes, retention, &self.0))
        } else {
            self.unmapped(bytes);
            None
        }
    }

    /// **Credits every piece the card has retired since it was given back** to the account it is
    /// charged to ([`ParkedCredits::sweep`]), whichever workspace's arena unmapped it; the bytes
    /// credited.
    pub(crate) fn sweep(&self) -> u64 {
        self.1.sweep()
    }

    /// **The card's given-back pieces of the OTHER accounts that wait to be credited**
    /// ([`ParkedCredits::waiting`] less this account's own): what a seat supply names beside its own
    /// records, so a neighbour's parked piece is said, not only the asking pool's.
    pub(crate) fn parked_beside(&self) -> usize {
        self.1.waiting(Some(&self.0))
    }

    /// **What a grant to this workspace may take now**: what the card's budget leaves free less the
    /// other workspaces' holds ahead, within this account's cap (its own hold is its own to take).
    /// Alone on its card, the budget's free bytes, as the per-engine budget answered them.
    #[must_use]
    pub(crate) fn available(&self) -> u64 {
        self.0.reach().saturating_sub(self.0.own_mapped())
    }
}

/// **A card's given-back pieces not yet retired, each with the account it is charged to** (the
/// memory plan's A12): a piece an arena unmaps stays charged until the card retires it (ADR-0032),
/// which waits for every queue of the card, another workspace's included; the arena that unmapped
/// it credits its account only at its own next map or drain. Where another workspace shares the card
/// that is too late (the other workspace is the one short of the bytes), so the unmap registers the
/// piece here, and a map any account of the card finds short credits every retired piece first. A
/// piece is credited once, by whichever comes first ([`ParkedCredit::credit`]). A workspace alone
/// on its card registers nothing, so its accounting is the arena's own, as before.
#[derive(Clone, Debug, Default)]
pub(crate) struct ParkedCredits(Arc<std::sync::Mutex<Vec<ParkedCredit>>>);

/// One given-back piece of [`ParkedCredits`].
#[derive(Debug)]
struct ParkedCredit {
    handle: u64,
    bytes: u64,
    retention: Arc<AllocationRetention>,
    account: Arc<tenta_cache::device_ledger::Account>,
    credited: Arc<std::sync::atomic::AtomicBool>,
}

impl ParkedCredit {
    /// Credits `bytes` to `account` unless `credited` says it was; whether this call did.
    fn credit(
        credited: &std::sync::atomic::AtomicBool,
        account: &tenta_cache::device_ledger::Account,
        bytes: u64,
    ) -> bool {
        let first = !credited.swap(true, std::sync::atomic::Ordering::AcqRel);
        if first {
            account.unmapped(bytes);
        }
        first
    }
}

impl ParkedCredits {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<ParkedCredit>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Registers piece `handle` of `bytes` charged to `account`; the flag its arena credits it by.
    fn park(
        &self,
        handle: u64,
        bytes: u64,
        retention: &Arc<AllocationRetention>,
        account: &Arc<tenta_cache::device_ledger::Account>,
    ) -> Arc<std::sync::atomic::AtomicBool> {
        let credited = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.lock().push(ParkedCredit {
            handle,
            bytes,
            retention: Arc::clone(retention),
            account: Arc::clone(account),
            credited: Arc::clone(&credited),
        });
        credited
    }

    /// Whether any given-back piece waits to be credited.
    fn holds_any(&self) -> bool {
        !self.lock().is_empty()
    }

    /// **The registered pieces not yet credited**, of every account but `except` (none: every
    /// account's): what a placement read sweeps for ([`crate::kernels::schedule::ScheduleEngine::credit_card_parked`]).
    pub(crate) fn waiting(
        &self,
        except: Option<&Arc<tenta_cache::device_ledger::Account>>,
    ) -> usize {
        self.lock()
            .iter()
            .filter(|piece| !piece.credited.load(std::sync::atomic::Ordering::Acquire))
            .filter(|piece| except.is_none_or(|own| !Arc::ptr_eq(own, &piece.account)))
            .count()
    }

    /// Forgets every registered piece already credited (its arena was dropped, or settled it), so
    /// no entry keeps an account of a workspace that is gone.
    fn forget_credited(&self) {
        self.lock()
            .retain(|piece| !piece.credited.load(std::sync::atomic::Ordering::Acquire));
    }

    /// **Credits every registered piece the card has retired** (or its arena already credited) and
    /// forgets it; the bytes this call credited.
    pub(crate) fn sweep(&self) -> u64 {
        let mut credited = 0;
        self.lock().retain(|piece| {
            if piece.credited.load(std::sync::atomic::Ordering::Acquire) {
                return false;
            }
            if piece.retention.retains(piece.handle) {
                return true;
            }
            if ParkedCredit::credit(&piece.credited, &piece.account, piece.bytes) {
                credited += piece.bytes;
            }
            false
        });
        credited
    }
}

impl std::ops::Deref for PoolLedger {
    type Target = tenta_cache::device_ledger::Account;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// The address is a reservation this arena owns alone; the pieces are as `MemoryBuffer`.
unsafe impl Send for SlotArena {}

#[cfg_attr(not(test), allow(dead_code))]
impl SlotArena {
    /// Reserves `slots` slots of `slot_bytes` each (rounded up to whole pages) and places none.
    ///
    /// # Errors
    ///
    /// No slot, a size past a machine word, or the reservation's refusal.
    pub(crate) fn reserve(
        context: &NativeContext,
        slots: usize,
        slot_bytes: u64,
    ) -> io::Result<Self> {
        let slot_bytes = slot_bytes.div_ceil(PAGE_BYTES) * PAGE_BYTES;
        let span = slot_bytes
            .checked_mul(slots as u64)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an arena of no slot, or past usize",
                )
            })?;
        let range = SharedRange::reserve(context, span as u64)?;
        Self::within(&range, 0, slots, slot_bytes)
    }

    /// **`slots` slots of `slot_bytes` (whole pages) inside `range` from `base`**, placing none:
    /// one arena of several that share one reservation.
    ///
    /// # Errors
    ///
    /// No slot, a base or a slot that is not whole pages, or slots that run past the range.
    pub(crate) fn within(
        range: &Arc<SharedRange>,
        base: u64,
        slots: usize,
        slot_bytes: u64,
    ) -> io::Result<Self> {
        let end = (slots as u64)
            .checked_mul(slot_bytes)
            .and_then(|bytes| bytes.checked_add(base));
        if slots == 0
            || !base.is_multiple_of(PAGE_BYTES)
            || !slot_bytes.is_multiple_of(PAGE_BYTES)
            || end.is_none_or(|end| end > range.size())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "slots that are not whole pages inside their range",
            ));
        }
        // Safety: `base < range.size()`, so the address stays inside the reservation.
        let address = unsafe { range.address.add(base as usize) };
        // an index into the slots may reach any of them, each its own allocation (`fresh_reads`' arenas)
        crate::kernels::fresh_reads::register_arena(address as u64, slots as u64 * slot_bytes);
        Ok(Self {
            pieces: (0..slots).map(|_| None).collect(),
            parked: vec![None; slots],
            credits: vec![None; slots],
            slot_bytes,
            range: Arc::clone(range),
            base,
            retention: Arc::clone(&range.retention),
            address,
            ledger: None,
            host: vec![false; slots],
            alias: vec![false; slots],
        })
    }

    /// [`Self::reserve`] whose slots are mapped only against `ledger`, the extent the granule of
    /// the ledger and the slot a whole number of them.
    ///
    /// # Errors
    ///
    /// What [`Self::reserve`] refuses, and a slot that is not a whole number of the ledger's granules.
    pub(crate) fn reserve_under(
        context: &NativeContext,
        slots: usize,
        slot_bytes: u64,
        ledger: PoolLedger,
    ) -> io::Result<Self> {
        let mut arena = Self::reserve(context, slots, slot_bytes)?;
        arena.ledger = Some(ledger);
        Ok(arena)
    }

    /// **Maps this arena's slots only against `ledger` from now on**: an arena reserved before the
    /// device's budget was sized ([`Self::reserve`]) draws on it once it is. Nothing is mapped yet.
    pub(crate) fn draw_on(&mut self, ledger: PoolLedger) {
        debug_assert_eq!(
            self.mapped(),
            0,
            "an arena that holds slots changes no ledger"
        );
        self.ledger = Some(ledger);
    }

    /// **Draws on no ledger from now on** (a drafter's rings at its detach, the memory plan's A12): every
    /// slot is unmapped first by the caller; a slot still parked is registered with the card's credits
    /// (whatever the sharing), so its bytes are credited to the account once the card retires it and
    /// the arena keeps no hold on the account.
    pub(crate) fn undraw(&mut self) {
        let Some(ledger) = self.ledger.take() else {
            return;
        };
        let charge = self.slot_bytes.div_ceil(ledger.granule().max(1)) * ledger.granule().max(1);
        for slot in 0..self.parked.len() {
            if let (Some(handle), false, None) = (
                self.parked[slot],
                self.host[slot],
                self.credits[slot].take(),
            ) {
                let _ = ledger.1.park(handle, charge, &self.retention, &ledger.0);
            }
        }
        // a parked slot's own settle no longer credits: the card's sweep does
        self.credits.iter_mut().for_each(|credit| *credit = None);
        ledger.1.forget_credited();
    }

    /// **The budget's free bytes once one more slot is mapped** (the slot's bytes in whole granules,
    /// as a map is granted them), zero where they do not cover it; `None` for an arena drawing on no
    /// budget.
    pub(crate) fn budget_free_past_a_slot(&self) -> Option<u64> {
        let slot_bytes = self.slot_bytes;
        self.ledger().map(|ledger| {
            let granule = ledger.granule().max(1);
            ledger
                .available()
                .saturating_sub(slot_bytes.div_ceil(granule) * granule)
        })
    }

    fn ledger(&self) -> Option<&PoolLedger> {
        self.ledger.as_ref()
    }

    /// Settles a parked slot whose piece the driver has given back: its bytes return to the budget.
    fn settle(&mut self, slot: usize) -> bool {
        let Some(handle) = self.parked[slot] else {
            return true;
        };
        if self.retention.retains(handle) {
            return false;
        }
        self.parked[slot] = None;
        self.alias[slot] = false;
        if std::mem::replace(&mut self.host[slot], false) {
            // a host slot was granted nothing of the card's budget
            return true;
        }
        let slot_bytes = self.slot_bytes;
        let credit = self.credits[slot].take();
        if let Some(ledger) = self.ledger() {
            // the bytes the map was granted: whole granules, as `OneBudget::request` rounds them
            let granule = ledger.granule().max(1);
            let bytes = slot_bytes.div_ceil(granule) * granule;
            match credit {
                // a piece of the card's credits: once, by whichever sees it retired first
                Some(credited) => {
                    let _ = ParkedCredit::credit(&credited, &ledger.0, bytes);
                    ledger.1.forget_credited();
                }
                None => ledger.unmapped(bytes),
            }
        }
        true
    }

    /// **The bytes one slot takes from its ledger when mapped**: its bytes in whole granules of the
    /// ledger, its bytes where it draws on none (what `get_seat_supply` prices a seat's record at).
    pub(crate) fn slot_charge(&self) -> u64 {
        self.charged_slot_bytes()
    }

    /// The bytes one slot is charged, in whole granules of the ledger.
    fn charged_slot_bytes(&self) -> u64 {
        let granule = self.ledger().map_or(1, |ledger| ledger.granule().max(1));
        self.slot_bytes.div_ceil(granule) * granule
    }

    /// The address slot 0 starts at.
    #[must_use]
    pub fn va(&self) -> u64 {
        self.address as u64
    }

    /// The bytes of a slot, a whole number of pages.
    #[must_use]
    pub const fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    /// The address of slot `slot`.
    #[must_use]
    pub fn slot_va(&self, slot: usize) -> u64 {
        self.va() + slot as u64 * self.slot_bytes
    }

    /// Whether slot `slot` has memory behind it now.
    #[must_use]
    pub fn is_mapped(&self, slot: usize) -> bool {
        self.pieces.get(slot).is_some_and(Option::is_some)
    }

    /// Lets another card reach a slot's memory ([`MemoryBuffer::map_into_peer`]) until [`Self::unshare`], which comes before
    /// the slot is unmapped or the arena goes.
    pub(crate) fn share(&self, slot: usize, peer: &NativeContext) -> io::Result<()> {
        self.piece(slot)?.map_into_peer(peer)
    }

    /// Ends [`Self::share`]. Nothing the other card runs names the slot any more. Behind a refusal the arena has to stay with
    /// the process.
    pub(crate) fn unshare(&self, slot: usize, peer: &NativeContext) -> io::Result<()> {
        self.piece(slot)?.unmap_from_peer(peer)
    }

    fn piece(&self, slot: usize) -> io::Result<&MemoryBuffer> {
        let piece = self.pieces.get(slot).and_then(Option::as_ref);
        piece.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "a slot with no memory to share",
            )
        })
    }

    /// Slots with memory behind them now, on the card or in host memory.
    #[must_use]
    pub fn mapped(&self) -> usize {
        self.pieces.iter().filter(|piece| piece.is_some()).count()
    }

    /// **Slots with the card's own memory behind them now**: [`Self::mapped`] less the host slots.
    #[must_use]
    pub fn mapped_on_card(&self) -> usize {
        self.pieces
            .iter()
            .zip(&self.host)
            .filter(|(piece, host)| piece.is_some() && !**host)
            .count()
    }

    /// Slots placed in host memory now ([`Self::map_host`]).
    #[must_use]
    pub fn mapped_in_host(&self) -> usize {
        self.pieces
            .iter()
            .zip(&self.host)
            .filter(|(piece, host)| piece.is_some() && **host)
            .count()
    }

    /// **Places driver-owned host memory behind slot `slot`** (the pool's host tier, the memory plan's
    /// section 3.6b, reserved whole at load): `GTT` pages at the slot's own span of the reservation, mapped
    /// into the process and the card's VM at the same address ([`MemoryKind::HostStore`], cached, the card the
    /// only reader and writer while a pass runs), so a block of the host tier is addressed as every other,
    /// `va() + slot x slot_bytes`, and read by the kernels over the link. The kernel's reclaim never takes
    /// them, so a machine short of memory never stops the card's queues for them. Charged to no ledger of the card: its bytes are host memory, which the host's own ceiling
    /// (`--ram`, plan role `kv-host-store`) holds, and KFD's system bound ([`system_bound`]).
    /// `Ok(false)` for a slot that has a piece.
    ///
    /// # Errors
    ///
    /// A slot out of range or still parked, the bound's refusal, or the driver's.
    pub(crate) fn map_host(&mut self, context: &NativeContext, slot: usize) -> io::Result<bool> {
        self.map_host_with(context, slot)
    }

    /// **Every stretch of consecutive slots placed in host memory now**, as `(address, bytes)` in
    /// address order ([`store_pages::StorePages`]: the pages the shared copy queue reads and
    /// writes for the key/value disk tier).
    pub(crate) fn host_runs(&self) -> Vec<(u64, u64)> {
        let mut runs: Vec<(u64, u64)> = Vec::new();
        let mut open = false;
        for slot in 0..self.pieces.len() {
            let host = self.host.get(slot).copied().unwrap_or(false)
                && !self.alias.get(slot).copied().unwrap_or(false)
                && self.is_mapped(slot);
            match (host, open, runs.last_mut()) {
                (true, true, Some(run)) => run.1 += self.slot_bytes,
                (true, ..) => runs.push((self.slot_va(slot), self.slot_bytes)),
                (false, ..) => {}
            }
            open = host;
        }
        runs
    }

    /// The reservation the slots sit in, shared (a holder keeps the address range reserved).
    pub(crate) fn shared_range(&self) -> Arc<SharedRange> {
        Arc::clone(&self.range)
    }

    /// **Slot `slot`'s pages, for placing and faulting in before [`Self::map_alias`] names them**: `None` for a
    /// slot past the range, placed or parked.
    pub(crate) fn host_page_run(&self, slot: usize) -> Option<HostPageRun> {
        if !matches!(self.pieces.get(slot), Some(None)) || self.parked[slot].is_some() {
            return None;
        }
        let size = usize::try_from(self.slot_bytes).ok()?;
        let offset = usize::try_from(self.base).ok()? + slot * size;
        let page = PAGE_BYTES as usize;
        let inside = offset
            .checked_add(size)
            .is_some_and(|end| end as u64 <= self.range.size);
        if size == 0 || !inside || !offset.is_multiple_of(page) || !size.is_multiple_of(page) {
            return None;
        }
        Some(HostPageRun {
            range: Arc::clone(&self.range),
            offset,
            size,
        })
    }

    /// **Places registered user pages another owner holds behind slot `slot`** (the stage window
    /// of ADR-0069's amendment of 2026-11-23, decision 8: one set of host pages that every
    /// attention layer's arena names at its own address): the slot's bytes from `pages`,
    /// registered with KFD as `USERPTR` at the slot's own card address, so a kernel's
    /// `base + id * stride` reads them. The same pages may stand behind slots of several arenas:
    /// they are one buffer to the card. `Ok(false)` when the slot had a piece. The slot is a host
    /// slot (nothing of the card's budget) and no run of the arena's own host pages; KFD's
    /// system bound is charged the slot's bytes, as for every registration.
    ///
    /// **Cached on the card** ([`MemoryKind::UserPages`], as the arena's own host slots): the card
    /// only reads the pages, and the host writes them between the dispatches that read them, never
    /// under one (a staged pass's reading thread writes a set only after the layer that read it
    /// lowered its consumed signal, and the layer that reads it next waits on its ready signal).
    /// Registered uncached (`COHERENT | UNCACHED`, as the window first was) every byte an
    /// attention kernel read crossed the link each time it was read: on the R9700 a staged prompt
    /// chunk of 256 tokens took 0.5 to 1.5 ms more for every block on the tier, and a served prompt of 192K
    /// tokens with a third of it there 1,321 s to its first token.
    ///
    /// # Safety
    ///
    /// `pages .. pages + slot_bytes` is one readable, writable mapping of this process that stays
    /// mapped, and is neither freed nor remapped, until the arena has been dropped and the card's
    /// retention owner has retired the slot's piece; the host writes none of them while a
    /// dispatch that reads them runs, and the first dispatch that reads them after a write is
    /// launched after it behind its barrier with the system-scope acquire (a staged pass's
    /// segment, gated on its ready signal: the card's caches hold no line of the pages from
    /// before the write).
    ///
    /// # Errors
    ///
    /// A slot out of range, pages off a page boundary, a slot whose earlier memory is not given
    /// back yet (`ResourceBusy`), KFD's bound, or the registration's refusal.
    pub(crate) unsafe fn map_alias(
        &mut self,
        context: &NativeContext,
        slot: usize,
        pages: NonNull<u8>,
    ) -> io::Result<bool> {
        let Some(held) = self.pieces.get(slot) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a slot past the range",
            ));
        };
        if held.is_some() {
            return Ok(false);
        }
        if !(pages.as_ptr() as u64).is_multiple_of(PAGE_BYTES) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "aliased pages start at a page boundary",
            ));
        }
        if self.parked[slot].is_some() {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "the slot's earlier memory is not given back yet",
            ));
        }
        system_bound::admit(self.slot_bytes, 1)?;
        // Safety: `slot < slots`, so the slot lies inside the reservation `address` starts.
        let at = unsafe {
            NonNull::new_unchecked(self.address.add((slot as u64 * self.slot_bytes) as usize))
        };
        let retention = Arc::clone(context.retention());
        // (validated at `within`: a slot is whole pages that fit `usize`)
        let size = self.slot_bytes as usize;
        match MemoryBuffer::place(
            &retention,
            &mut KfdPlacement { context },
            (at, Some(pages.as_ptr() as u64)),
            size,
            self.slot_bytes,
            MemoryKind::UserPages,
        ) {
            Ok(placed) => {
                self.pieces[slot] = Some(MemoryBuffer {
                    placed,
                    reservation: None,
                    retention,
                    kernel_owned: false,
                    detached: false,
                });
                self.host[slot] = true;
                self.alias[slot] = true;
                Ok(true)
            }
            Err(PlacementFailure { record, error }) => {
                self.retention
                    .park(RetentionUnit::Piece { record, hole: None });
                if system_bound::refused_by_kfd(&error) {
                    system_bound::learn_from_refusal();
                }
                Err(error)
            }
        }
    }

    fn map_host_with(&mut self, context: &NativeContext, slot: usize) -> io::Result<bool> {
        let Some(held) = self.pieces.get(slot) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a slot past the range",
            ));
        };
        if held.is_some() {
            return Ok(false);
        }
        if self.parked[slot].is_some() {
            return Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "the slot's earlier memory is not given back yet",
            ));
        }
        // the bound KFD puts on every object's system memory, checked before the registration
        system_bound::admit(self.slot_bytes, 1)?;
        // Safety: `slot < slots`, so the slot lies inside the reservation `address` starts.
        let at = unsafe {
            NonNull::new_unchecked(self.address.add((slot as u64 * self.slot_bytes) as usize))
        };
        let retention = Arc::clone(context.retention());
        // a transient `EAGAIN` is tried again inside ALLOC ([`alloc_retrying`]): only the last
        // answer parks a record
        match MemoryBuffer::place_within(
            &retention,
            &mut KfdPlacement { context },
            at,
            self.slot_bytes,
            MemoryKind::HostStore,
        ) {
            Ok(piece) => {
                self.pieces[slot] = Some(piece);
                self.host[slot] = true;
                Ok(true)
            }
            Err(PlacementFailure { record, error }) => {
                self.retention
                    .park(RetentionUnit::Piece { record, hole: None });
                // a refusal the bound admitted teaches the bound (and holds the next try off)
                if system_bound::refused_by_kfd(&error) {
                    system_bound::learn_from_refusal();
                }
                Err(error)
            }
        }
    }

    /// Slots the arena holds, mapped or not.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.pieces.len()
    }

    /// The bytes the arena spans: every slot, mapped or not.
    #[must_use]
    pub fn span_bytes(&self) -> u64 {
        self.slots() as u64 * self.slot_bytes
    }

    /// **Places device memory behind slot `slot`**: `Ok(true)` when a piece was placed, `Ok(false)`
    /// when the slot had one. The driver's pages are not promised zero: the caller zeroes.
    ///
    /// # Errors
    ///
    /// A slot out of range, a slot whose earlier memory a drain has not retired yet
    /// (`ResourceBusy`), or the driver's refusal to allocate.
    pub(crate) fn map(&mut self, context: &NativeContext, slot: usize) -> io::Result<bool> {
        let retention = Arc::clone(context.retention());
        self.map_through(
            &mut KfdPlacement { context },
            &mut retention.kfd_retirement(),
            &mut || {
                context
                    .device_memory()
                    .map_or(0, |memory| memory.available())
            },
            slot,
        )
    }

    pub(crate) fn map_through(
        &mut self,
        placement: &mut impl PlacementCalls,
        retirement: &mut impl RetirementCalls,
        device_free: &mut dyn FnMut() -> u64,
        slot: usize,
    ) -> io::Result<bool> {
        let Some(held) = self.pieces.get(slot) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a slot past the range",
            ));
        };
        if held.is_some() {
            return Ok(false);
        }
        if self.parked[slot].is_some() {
            let _ = self.retention.retire_parked_with(retirement);
            if !self.settle(slot) {
                return Err(io::Error::new(
                    io::ErrorKind::ResourceBusy,
                    "the slot's earlier memory is not given back yet: a queue of the card is not waited",
                ));
            }
        }
        // **Only against a grant of the one budget**: past `P_effective` nothing is placed, and the
        // refusal is the pool's (`OutOfMemory`), told with the bytes over.
        let slot_bytes = self.slot_bytes;
        let grant = match self.ledger() {
            Some(ledger) => {
                // **Memory a refusal took away comes back once the card has it again** (the memory
                // plan's section 3.5): the card is read only while the budget is shrunk
                if ledger.pool_shrunk() > 0 {
                    let shrunk = ledger.pool_shrunk();
                    ledger.recovered(device_free());
                    if ledger.pool_shrunk() < shrunk {
                        eprintln!("tenta-backend-amd one_budget recovered {}", ledger.report());
                    }
                }
                // a shortfall beside another workspace first credits the card's retired pieces,
                // whoever gave them back ([`ParkedCredits`])
                let asked = match ledger.request(slot_bytes) {
                    Err(_) if ledger.shared() || ledger.1.holds_any() => {
                        let _ = self.retention.retire_parked_with(retirement);
                        let _ = ledger.sweep();
                        ledger.request(slot_bytes)
                    }
                    asked => asked,
                };
                match asked {
                    Ok(grant) => Some(grant),
                    Err(shortfall) => {
                        return Err(io::Error::new(
                            io::ErrorKind::OutOfMemory,
                            format!(
                                "the pool holds {} bytes free of the {slot_bytes} a slot maps: {} over",
                                shortfall.free,
                                shortfall.over()
                            ),
                        ));
                    }
                }
            }
            None => None,
        };
        let offset = slot as u64 * self.slot_bytes;
        // Safety: `slot < slots`, so the slot lies inside the reservation `address` starts.
        let at = unsafe { NonNull::new_unchecked(self.address.add(offset as usize)) };
        match MemoryBuffer::place_within(
            &self.retention,
            placement,
            at,
            self.slot_bytes,
            MemoryKind::DeviceData,
        ) {
            Ok(mut piece) => {
                if let (Some(grant), Some(ledger)) = (grant, self.ledger()) {
                    ledger.mapped(grant);
                    // the piece's bytes are the grant's: on the card's ledger, the pool's account's
                    piece.hold_as(ledger.holding());
                }
                self.pieces[slot] = Some(piece);
                Ok(true)
            }
            Err(failure) => {
                let PlacementFailure { record, error } = failure;
                // no hole: a partial object at this address is never retired into it again
                self.retention
                    .park(RetentionUnit::Piece { record, hole: None });
                // **A card that refuses memory shrinks the pool and never fails the device** (the
                // memory plan's section 3.5, owner decision 1 of 2026-11-14): the budget falls to
                // what the card can still give, the loss is reported (`pool_shrunk=`), and the
                // caller gets the pool's shortfall (`OutOfMemory`), which every map of the budget
                // answers as a dry pool: give back, wait, or draft less, never a lost device. Any
                // other refusal (an address the driver will not take, a host mapping that failed) is
                // the device's own error, the grant cancelled and the budget as it was. A card whose
                // free memory cannot be read answers zero, so the budget falls to what is mapped
                // until a later read takes it back.
                if error.kind() != io::ErrorKind::OutOfMemory {
                    if let (Some(grant), Some(ledger)) = (grant, self.ledger()) {
                        ledger.cancelled(grant);
                    }
                    return Err(error);
                }
                if let (Some(grant), Some(ledger)) = (grant, self.ledger()) {
                    let shrunk = ledger.pool_shrunk();
                    let shortfall = ledger.refused(grant, device_free());
                    if ledger.pool_shrunk() > shrunk {
                        eprintln!("tenta-backend-amd one_budget {}", ledger.report());
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        format!(
                            "the card refused to map {slot_bytes} bytes of the one byte budget \
                             ({error}): {} bytes free of it now, {}",
                            shortfall.free,
                            ledger.report()
                        ),
                    ));
                }
                Err(error)
            }
        }
    }

    /// **Gives slot `slot`'s memory back**: parks its piece and drains now when every queue of the
    /// card is waited. `Ok(false)` for a slot with no memory. A refused drain leaves the piece
    /// parked and the slot unusable until a later drain ([`Self::trim`]).
    ///
    /// # Errors
    ///
    /// A slot out of range, or a hole that cannot be named.
    pub(crate) fn unmap(&mut self, context: &NativeContext, slot: usize) -> io::Result<bool> {
        let retention = Arc::clone(context.retention());
        self.unmap_through(&mut retention.kfd_retirement(), slot)
    }

    pub(crate) fn unmap_through(
        &mut self,
        retirement: &mut impl RetirementCalls,
        slot: usize,
    ) -> io::Result<bool> {
        let Some(held) = self.pieces.get_mut(slot) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a slot past the range",
            ));
        };
        let Some(piece) = held.as_ref() else {
            return Ok(false);
        };
        let handle = piece.handle();
        let hole = self
            .range
            .hole(self.base + slot as u64 * self.slot_bytes, self.slot_bytes)?;
        if let Some(piece) = held.take() {
            self.retention.park(RetentionUnit::Piece {
                record: piece.into_arena_piece(),
                hole: Some(hole),
            });
        }
        self.parked[slot] = Some(handle);
        // **beside another workspace of the card, the piece's bytes are the card's to credit** once
        // it is retired, whichever workspace's map asks first ([`ParkedCredits`])
        if !self.host[slot]
            && let Some(ledger) = self.ledger.as_ref()
            && ledger.shared()
        {
            let bytes = self.charged_slot_bytes();
            let ledger = ledger.clone();
            self.credits[slot] = Some(ledger.1.park(handle, bytes, &self.retention, &ledger.0));
        }
        let _ = self.retention.retire_parked_with(retirement);
        let _ = self.settle(slot);
        Ok(true)
    }

    /// **Retires every parked piece now** (a drain, refused while a queue is not waited); the
    /// number of slots still waiting for one.
    pub(crate) fn trim(&mut self, context: &NativeContext) -> usize {
        let retention = Arc::clone(context.retention());
        let _ = retention.retire_parked_with(&mut retention.kfd_retirement());
        for slot in 0..self.parked.len() {
            let _ = self.settle(slot);
        }
        self.parked
            .iter()
            .filter(|waiting| waiting.is_some())
            .count()
    }

    /// **Credits what was given back and the card has retired since, before the budget is read**
    /// (the seat supply of 2026-11-20): every parked piece the card can retire now is retired and
    /// this arena's own slots are settled, as [`Self::trim`] does before a map, and where the card's
    /// pieces wait in its [`ParkedCredits`] (another workspace shares the card) every retired one is
    /// credited to its account, as a map that finds the budget short does. A piece a queue still
    /// holds stays charged. The slots still waiting for a drain.
    pub(crate) fn credit_retired(&mut self, context: &NativeContext) -> usize {
        let retention = Arc::clone(context.retention());
        self.credit_retired_through(&mut retention.kfd_retirement())
    }

    pub(crate) fn credit_retired_through(
        &mut self,
        retirement: &mut impl RetirementCalls,
    ) -> usize {
        let _ = self.retention.retire_parked_with(retirement);
        for slot in 0..self.parked.len() {
            let _ = self.settle(slot);
        }
        if let Some(ledger) = self.ledger()
            && (ledger.shared() || ledger.1.holds_any())
        {
            let _ = ledger.sweep();
        }
        self.parked
            .iter()
            .filter(|waiting| waiting.is_some())
            .count()
    }

    /// Whether any slot's earlier piece is parked and not yet settled.
    #[must_use]
    pub(crate) fn holds_parked(&self) -> bool {
        self.parked.iter().any(Option::is_some)
    }

    /// Zeroes the whole of slot `slot` (a mapped slot).
    ///
    /// # Errors
    ///
    /// A slot with no memory, or the piece's own refusal.
    pub fn zero(&mut self, slot: usize) -> io::Result<()> {
        self.piece_mut(slot)?.zero()
    }

    /// Zeroes `length` bytes at `offset` of slot `slot` (a mapped slot).
    ///
    /// # Errors
    ///
    /// A slot with no memory, or a range past the slot.
    pub fn zero_range(&mut self, slot: usize, offset: usize, length: usize) -> io::Result<()> {
        self.piece_mut(slot)?.zero_range(offset, length)
    }

    /// Writes `bytes` at `offset` of slot `slot` (a mapped slot).
    ///
    /// # Errors
    ///
    /// A slot with no memory, or a range past the slot.
    pub fn write(&mut self, slot: usize, offset: usize, bytes: &[u8]) -> io::Result<()> {
        self.piece_mut(slot)?.write(offset, bytes)
    }

    /// Reads `into.len()` bytes at `offset` of slot `slot` (a mapped slot).
    ///
    /// # Errors
    ///
    /// A slot with no memory, or a range past the slot.
    pub(crate) fn read(&self, slot: usize, offset: usize, into: &mut [u8]) -> io::Result<()> {
        self.pieces
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| io::Error::other("a slot with no memory behind it"))?
            .read(offset, into)
    }

    fn piece_mut(&mut self, slot: usize) -> io::Result<&mut MemoryBuffer> {
        self.pieces
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| io::Error::other("a slot with no memory behind it"))
    }
}

impl Drop for SlotArena {
    fn drop(&mut self) {
        crate::kernels::fresh_reads::forget_arena(self.address as u64);
        // **Every piece, then the range**: the pieces are parked here and the range by the last
        // holder of `range` after them, so the drain retires every object before the range.
        let charge = self.charged_slot_bytes();
        let ledger = self.ledger.clone();
        // every mapped or parked slot's bytes leave the budget with the arena: alone on the card at
        // once (they are retired by the drain that follows, oldest first); beside another workspace
        // only once the card has retired them ([`PoolLedger::give_back_parked`]), so the other does not
        // map bytes the card still holds (ADR-0032)
        for (slot, held) in self.pieces.iter_mut().enumerate() {
            let Some(piece) = held.take() else { continue };
            let handle = piece.handle();
            let hole = self
                .range
                .hole(self.base + slot as u64 * self.slot_bytes, self.slot_bytes)
                .ok();
            self.retention.park(RetentionUnit::Piece {
                record: piece.into_arena_piece(),
                hole,
            });
            if !self.host[slot]
                && let Some(ledger) = ledger.as_ref()
            {
                let _ = ledger.give_back_parked(handle, charge, &self.retention);
            }
        }
        for slot in 0..self.parked.len() {
            // a piece already registered with the card's credits is the sweep's to credit
            if let (Some(handle), false, None) = (
                self.parked[slot],
                self.host[slot],
                self.credits[slot].as_ref(),
            ) && let Some(ledger) = ledger.as_ref()
            {
                let _ = ledger.give_back_parked(handle, charge, &self.retention);
            }
        }
        if let Some(ledger) = ledger.as_ref() {
            // the card forgets the pieces already credited, and with them their hold on the account
            ledger.1.forget_credited();
        }
    }
}

fn read_split<CardRead, HostRead>(
    seam: Seam,
    offset: u64,
    into: &mut [u8],
    mut card_read: CardRead,
    mut host_read: HostRead,
) -> io::Result<()>
where
    CardRead: FnMut(usize, &mut [u8]) -> io::Result<()>,
    HostRead: FnMut(usize, &mut [u8]) -> io::Result<()>,
{
    match seam.lands(offset, into.len() as u64)? {
        Lands::OnTheCard(at) => card_read(
            usize::try_from(at).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "card read offset exceeds usize",
                )
            })?,
            into,
        ),
        Lands::InHostMemory(at) => host_read(
            usize::try_from(at).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "host read offset exceeds usize",
                )
            })?,
            into,
        ),
        Lands::Across { on_the_card, at } => {
            let head_length = usize::try_from(on_the_card).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "card read length exceeds usize",
                )
            })?;
            let card_offset = usize::try_from(at).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "card read offset exceeds usize",
                )
            })?;
            let (head, tail) = into.split_at_mut(head_length);
            card_read(card_offset, head)?;
            host_read(0, tail)
        }
    }
}

impl Drop for SplitArena {
    fn drop(&mut self) {
        crate::kernels::fresh_reads::forget_arena(self.address as u64);
        // **One unit: both pieces and the range they sit in.** No syscall here. The retirement
        // transaction unmaps and frees the card piece, then the host piece, and releases the range
        // last — the order that keeps a 17 GiB range from going back to the allocator while a KFD
        // object still owns a GPU VA inside it.
        if let Some(range) = self.reservation.take() {
            let card = self.on_the_card.take().map(MemoryBuffer::into_arena_piece);
            let host = self
                .in_host_memory
                .take()
                .map(MemoryBuffer::into_arena_piece);
            self.retention.park(RetentionUnit::Arena {
                range: Some(range),
                card,
                host,
            });
        }
    }
}

/// **What holds an acquired card awake for this process: KFD's own runtime power reference of the
/// process on the card, taken by the page this hold allocates at once after the card's
/// `ACQUIRE_VM`** (2026-11-20, `evidence/TF-P02-104/amd-card1-fault-20261120.md`).
///
/// A card the driver may runtime-suspend (`0000:07:00.0`: `power/control=auto`, autosuspend after
/// 5 s idle, and no display to keep it awake) suspended again between this process's
/// `ACQUIRE_VM` and its first allocation on it whenever the two were more than about 5 s apart:
/// the render node's open drops the runtime power reference it takes, and `ACQUIRE_VM` takes none.
/// After that resume the driver's trap handler page (`0x0000ffffffbf0000`) was no longer mapped in
/// the card's address space (the probe: 0 of 3 mapped after a 12 s sleep, 3 of 3 with none), and
/// the first wave that trapped there (most likely a context save) faulted fetching the handler
/// and the card reset the process's queues.
///
/// **The hold is the driver's, and this page is what takes it.** Read from the upstream driver's
/// source (not on the machine that measured this): KFD binds a process to a card at the process's
/// first allocation, queue or memory policy on the card (`kfd_bind_process_to_device`); the bind
/// takes one runtime power reference of the card for the process (`pdd->runtime_inuse`), and the
/// driver gives it back only when it destroys the KFD process (`kfd_process_destroy_pdds`, at the
/// process's end), whatever the process allocates or frees in between. Measured: a card bound
/// here, well inside its autosuspend, never suspends with this process's address space set up, at
/// the open or while serving; the permanent card tests `trap_handler_card_tests` hold the handler
/// page present on every card after an idle stretch at the open, mid-serve with queues alive, and
/// with a model loaded and nothing running.
///
/// **Not covered: the window between a card's render-node open and its own `ACQUIRE_VM`**, which
/// is `crate::submit::RENDER_OPEN_SETTLE` (about 100 ms today) plus the acquires of the cards
/// before it, far inside the autosuspend; a settle grown past it would need the bind earlier.
///
/// **The page: a deliberate exception to ADR-0032 that is never retired.** One page of host memory
/// (`HostData`'s flags) in an address range of its own that is never released (a `VaReservation`
/// dropped outside a retention unit keeps its range), never mapped into a card or the host and
/// never freed: the driver frees it with the process. KFD charges it to its account of system
/// memory, so it is **charged in this process's mirror of that account**
/// ([`Self::held_bytes`], read by [`crate::submit::kfd_host_memory_over_every_card`]) for every
/// card bound, as every admitted host object is (F8); it is on no card's ledger, since it holds no
/// device memory. The price is that every acquired card stays awake as long as the process runs,
/// also a card the process never computes on (the process acquires every card the machine has,
/// [`crate::discovery::Device::present`]).
///
/// **The ALLOC is entered once and never retried, by choice** (ADR-0032): an ALLOC interrupted
/// after the driver made its object would make a second one on a retry. So a signal that lands on
/// it costs the open: the refusal (`EINTR` like any other) is the process's cached KFD error, and
/// whatever object the driver may have made is freed with the process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardHold {
    /// Read by the card tests only: the hold is the driver's, and this names the card it binds.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "the hold names its card for the card tests")
    )]
    gpu_id: u32,
}

/// **The holds' pages KFD admitted** (one a bound card), in bytes: [`CardHold::held_bytes`].
static HOLDS_ADMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl CardHold {
    /// The bytes a hold allocates: one page.
    pub(crate) const BYTES: u64 = PAGE_BYTES;

    /// **Binds this process to the acquired card `gpu_id`**: one page allocated on it through the
    /// process's KFD. Called only by `ProcessKfd::open`, on the line after the card's
    /// `ACQUIRE_VM`.
    ///
    /// # Errors
    ///
    /// The address range's reservation, or ALLOC's refusal, entered once (the range then stays
    /// reserved), each named with the card's `gpu_id` and keeping its kind.
    pub(crate) fn bind(kfd: &std::fs::File, gpu_id: u32) -> io::Result<Self> {
        let size = usize::try_from(Self::BYTES).expect("a page fits usize");
        let range = reservation::VaReservation::of(size).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "the card hold's address range on gpu_id {gpu_id} was not reserved: {error}"
                ),
            )
        })?;
        let mut arguments = KfdIoctlAllocMemoryArgs {
            va_addr: range.address().as_ptr() as u64,
            size: Self::BYTES,
            handle: 0,
            mmap_offset: 0,
            gpu_id,
            flags: MemoryKind::HostData.flags(),
        };
        // **Entered once, never retried** (see the type): a refusal is the open's error.
        match uapi::ioctl_entered(kfd, uapi::ALLOC_MEMORY_OF_GPU, &mut arguments) {
            Entered::Returned => {
                HOLDS_ADMITTED.fetch_add(Self::BYTES, std::sync::atomic::Ordering::Relaxed);
                Ok(Self { gpu_id })
            }
            Entered::Failed { errno } => Err(io::Error::new(
                io::Error::from_raw_os_error(errno).kind(),
                format!(
                    "the card hold's ALLOC_MEMORY_OF_GPU on gpu_id {gpu_id} refused: errno={errno}"
                ),
            )),
        }
    }

    /// **What the holds of every bound card hold of KFD's system memory account**:
    /// [`Self::BYTES`] for every card bound, never given back (the driver frees the pages with the
    /// process).
    #[must_use]
    pub(crate) fn held_bytes() -> u64 {
        HOLDS_ADMITTED.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The card the hold binds.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn gpu_id(&self) -> u32 {
        self.gpu_id
    }
}

/// **The one place a private address range can be created, and the only way to hold one.**
///
/// A module rather than a bare type, and the wall is the whole point. It was a `bool` on
/// `MemoryBuffer` saying whether that buffer's drop should also unmap the range it sat in — false
/// for a piece placed inside an arena's reservation, true for a buffer that reserved its own. A
/// critic flipped the literal at the one call site, which makes every piece unmap its sub-range
/// *and* the arena unmap the whole span: an overlapping double `munmap`, the classic shape for
/// releasing a range the allocator has since given to somebody else. Every suite stayed green, and
/// no test without a card can see it.
///
/// Making it a struct with two fields fixed nothing, which a second critic showed in one safe line
/// in this file: `Some(VaReservation { address, size })` at what was then `allocate_within`'s call
/// to `place` restores the same overlapping double unmap, with no `unsafe` and no visible change at
/// any boundary. A struct literal is as flippable as a `bool` when the fields are in scope.
///
/// Here they are not. The fields are private to this module, [`VaReservation::of`] is the only
/// constructor, and it is the only caller of `mmap` for a reservation — so the only way to hold a
/// reservation over an address is to be the code that created that address. Every use outside is
/// `Some(reservation)` for the value `of` returned, or `None`.
///
/// **And since ADR-0032 it has no `Drop`.** Release is [`VaReservation::release`], which consumes
/// the reservation and which only the retirement transaction reaches, after FREE.
mod reservation {
    use super::{
        MADV_DONTFORK, MADV_HUGEPAGE, MADV_NOHUGEPAGE, MADV_POPULATE_WRITE, MAP_ANONYMOUS,
        MAP_FIXED, MAP_PRIVATE, PROT_NONE, PROT_READ, PROT_WRITE, UserPagesLock, madvise, mlock,
        mmap, munmap,
    };
    use std::io;
    use std::ptr::{self, NonNull};

    /// A private address range. **It has no `Drop`**: it is released only by [`Self::release`],
    /// which only the retirement transaction reaches, after every KFD object in the range was
    /// freed. A reservation dropped outside a retention unit leaks its range; it never unmaps.
    #[derive(Debug)]
    pub(crate) struct VaReservation {
        address: NonNull<u8>,
        size: usize,
    }

    /// What one release of a range answered.
    #[derive(Debug)]
    pub(crate) enum RangeRelease {
        Released,
        /// `munmap` returned nonzero: the range is still this process's, and is handed back.
        Retained {
            range: VaReservation,
            errno: i32,
        },
    }

    impl VaReservation {
        /// **Reserves `size` bytes of address space.** The only constructor there is.
        pub(super) fn of(size: usize) -> io::Result<Self> {
            Ok(Self {
                address: reserve(size)?,
                size,
            })
        }

        /// **Reserves `size` bytes of readable, writable anonymous host memory**, the pages registered
        /// user pages are (ADR-0068 §4.3). Advised out of a forked child (a child's copy-on-write
        /// would leave the card reading pages the parent no longer maps) and onto 2 MiB pages where
        /// the kernel gives them (a hint), then faulted in and zero, then locked where the limit
        /// allows (the second value; a hint, never a gate). Released exactly as a reservation is, by
        /// [`Self::release`] after FREE.
        pub(super) fn host_pages(size: usize) -> io::Result<(Self, UserPagesLock)> {
            // A fresh private anonymous mapping, at an address the kernel chooses.
            let address = unsafe {
                mmap(
                    ptr::null_mut(),
                    size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if address as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            let Some(address) = NonNull::new(address.cast::<u8>()) else {
                return Err(io::Error::other("host pages were placed at zero"));
            };
            let range = Self { address, size };
            // The advice and the lock name only the mapping made above, whole. `DONTFORK` must
            // hold: without it a fork would break the registration, so its refusal releases the
            // pages and refuses. The huge-page advice, the population and the lock are hints.
            let cast = address.as_ptr().cast();
            if unsafe { madvise(cast, size, MADV_DONTFORK) } != 0 {
                let error = io::Error::last_os_error();
                let _ = range.release();
                return Err(error);
            }
            let _ = unsafe { madvise(cast, size, MADV_HUGEPAGE) };
            let _ = unsafe { madvise(cast, size, MADV_POPULATE_WRITE) };
            let lock = if unsafe { mlock(cast, size) } == 0 {
                UserPagesLock::Locked
            } else {
                UserPagesLock::Unlocked
            };
            Ok((range, lock))
        }

        /// Where the range starts.
        pub(super) const fn address(&self) -> NonNull<u8> {
            self.address
        }

        /// How long the range is.
        pub(super) const fn size(&self) -> usize {
            self.size
        }

        /// **One `munmap` of the whole range, not retried.**
        pub(super) fn release(self) -> RangeRelease {
            // The address came from `mmap` in `reserve`, and consuming `self` releases it once.
            let result = unsafe { munmap(self.address.as_ptr().cast(), self.size) };
            if result == 0 {
                RangeRelease::Released
            } else {
                RangeRelease::Retained {
                    errno: io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or_default(),
                    range: self,
                }
            }
        }
    }

    /// **The part of a live reservation that one retired piece leaves behind** (a slot or an extent
    /// of a cache range): made only by [`VaReservation::hole`]
    /// from the reservation it lies in, so it names no address this process did not reserve, and
    /// consumed by [`Self::restore`], which only the retirement transaction reaches, after FREE.
    /// The reservation itself stays whole and is released once, with the arena.
    #[derive(Debug)]
    pub(crate) struct PieceHole {
        address: NonNull<u8>,
        size: usize,
    }

    /// What one restore of a hole answered.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum HoleRestore {
        Restored,
        /// `mmap` refused, or placed the inaccessible mapping anywhere but the hole: what the hole
        /// maps is not known, so nothing is placed there again.
        Failed {
            errno: i32,
        },
    }

    impl VaReservation {
        /// **Backs `offset .. offset + size` of this range with registered-user-pages memory**: a
        /// private anonymous `MAP_FIXED` mapping over the reservation's own inaccessible span (never
        /// outside it), advised out of a forked child (required, as for [`Self::host_pages`]) and
        /// onto 2 MiB pages and populated (hints). The piece placed over it is `USERPTR`, whose GPU
        /// address is these pages' own, so a piece of a split arena keeps the address arithmetic of
        /// the card's piece. Released with the range, once, by the arena's retirement unit.
        ///
        /// # Errors
        ///
        /// A span that is not whole pages inside the range, the mapping's refusal, or the fork
        /// advice's (the span is then left as an anonymous mapping inside the range, which the
        /// piece the caller falls back to replaces).
        pub(super) fn host_pages_within(
            &self,
            offset: usize,
            size: usize,
        ) -> io::Result<UserPagesLock> {
            let page = super::PAGE_BYTES as usize;
            let inside = offset.checked_add(size).is_some_and(|end| end <= self.size);
            if size == 0 || !inside || !offset.is_multiple_of(page) || !size.is_multiple_of(page) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "user pages of {size} bytes at {offset} are not whole pages inside a range of {}",
                        self.size
                    ),
                ));
            }
            // Safety: `offset + size <= self.size`, so the address stays inside this reservation.
            let at = unsafe { self.address.as_ptr().add(offset) };
            // Safety: the span is inside this live reservation, whole pages
            unsafe { prefault_within(at, size) }
        }
    }

    /// **Places ordinary pages over `size` bytes at `at` of a live reservation and faults them in**
    /// (a store chunk's piece, at load on one of the threads that touch the store, which makes no
    /// KFD call): `MAP_FIXED` replaces the reservation's inaccessible mapping with private
    /// anonymous pages at the same address, advised out of a forked child (that must hold), onto
    /// 4 KiB pages (see the advice's comment) and faulted in, then locked where the limit allows.
    ///
    /// # Safety
    ///
    /// `at .. at + size` is whole pages inside a reservation of this process that stays reserved,
    /// and nothing else places memory over it while this runs.
    ///
    /// # Errors
    ///
    /// The mapping's refusal, or the fork advice's.
    unsafe fn prefault_within(at: *mut u8, size: usize) -> io::Result<UserPagesLock> {
        {
            let placed = unsafe {
                mmap(
                    at.cast(),
                    size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                    -1,
                    0,
                )
            };
            if placed != at.cast() {
                return Err(io::Error::last_os_error());
            }
            let cast = at.cast();
            if unsafe { madvise(cast, size, MADV_DONTFORK) } != 0 {
                return Err(io::Error::last_os_error());
            }
            // **4 KiB pages, never the 2 MiB advice** (the store's chunks, 2026-11-18): under
            // fragmented host memory the huge-page advice sends the population into direct
            // compaction (24 chunks of 256 MiB: 2,964 compaction stalls and 1.56 s against 0.95 s
            // without it, `memory::host_pages_device_tests`; 91.5 s in the served RAM cell), and
            // khugepaged collapsing a registered range would invalidate its registration. A hint.
            let _ = unsafe { madvise(cast, size, MADV_NOHUGEPAGE) };
            let _ = unsafe { madvise(cast, size, MADV_POPULATE_WRITE) };
            Ok(if unsafe { mlock(cast, size) } == 0 {
                UserPagesLock::Locked
            } else {
                UserPagesLock::Unlocked
            })
        }
    }

    impl VaReservation {
        /// **The hole a piece placed at `offset .. offset + size` of this range leaves** once it is
        /// retired. Refused for a span that is not inside the range or not a whole number of pages
        /// from its start.
        pub(super) fn hole(&self, offset: usize, size: usize) -> io::Result<PieceHole> {
            let page = super::PAGE_BYTES as usize;
            let inside = offset.checked_add(size).is_some_and(|end| end <= self.size);
            if size == 0 || !inside || !offset.is_multiple_of(page) || !size.is_multiple_of(page) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "a hole of {size} bytes at {offset} is not whole pages inside a range of {}",
                        self.size
                    ),
                ));
            }
            // Safety: `offset + size <= self.size`, so the address stays inside the reservation.
            let address = unsafe { self.address.as_ptr().add(offset) };
            Ok(PieceHole {
                address: NonNull::new(address)
                    .ok_or_else(|| io::Error::other("a hole at address zero"))?,
                size,
            })
        }
    }

    impl PieceHole {
        /// Where the hole starts.
        pub(super) const fn address(&self) -> NonNull<u8> {
            self.address
        }

        /// How long it is.
        pub(super) const fn size(&self) -> usize {
            self.size
        }

        /// **One inaccessible `MAP_FIXED` mapping over the hole, not retried**: it replaces the
        /// retired piece's host mapping atomically, which drops the last reference the render node
        /// held to the freed object, and keeps the span this process's, so the next piece is placed
        /// at the same address and no other mapping of the process can land inside the arena.
        pub(super) fn restore(self) -> HoleRestore {
            // The hole is inside a live reservation of this process (`VaReservation::hole`).
            let placed = unsafe {
                mmap(
                    self.address.as_ptr().cast(),
                    self.size,
                    PROT_NONE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                    -1,
                    0,
                )
            };
            if placed == self.address.as_ptr().cast() {
                HoleRestore::Restored
            } else {
                HoleRestore::Failed {
                    errno: io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or_default(),
                }
            }
        }
    }

    /// **Private to this module**, so a reservation is the only thing a reserved address can be
    /// carried in. It was a file-level function, which is what let a caller build a second
    /// reservation over an address it had not reserved.
    fn reserve(size: usize) -> io::Result<NonNull<u8>> {
        // Creates an inaccessible private VA reservation later replaced by the render mapping.
        let address = unsafe {
            mmap(
                ptr::null_mut(),
                size,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if address as isize == -1 {
            Err(io::Error::last_os_error())
        } else {
            // Without `MAP_FIXED` the kernel does not place a mapping at address zero.
            NonNull::new(address.cast())
                .ok_or_else(|| io::Error::other("an address reservation was placed at zero"))
        }
    }
}

use reservation::{HoleRestore, PieceHole, RangeRelease, VaReservation};

/// **Whether registered user pages were locked** (`mlock`) when they were reserved: a hint, never a
/// gate (`RLIMIT_MEMLOCK` is 8 MiB on an ordinary account), reported on the start line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserPagesLock {
    Locked,
    Unlocked,
}

#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, unused_imports, unused_variables, unused_mut)
)]
#[cfg(test)]
mod host_pages_device_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// **Parts of a buffer are written by their own threads, each inside its own words.**
    ///
    /// **Mutation.** Drop the bound in `F32Part::write`, or count it in bytes: a refusal fails.
    #[test]
    fn a_part_of_a_buffer_is_written_by_its_thread_alone() {
        let mut words = vec![0f32; 12];
        let parts = words.chunks_mut(5).map(|part| F32Part {
            words: part.len(),
            base: NonNull::new(part.as_mut_ptr().cast()).unwrap(),
            _buffer: std::marker::PhantomData,
        });
        std::thread::scope(|threads| {
            for (i, mut part) in parts.enumerate() {
                threads.spawn(move || {
                    let (words, value) = (part.words, i as f32 + 1.);
                    part.write(1, &vec![value; words - 1]).unwrap();
                    assert!(part.write(2, &vec![value; words - 1]).is_err());
                    assert!(part.write(usize::MAX, &[value]).is_err());
                    part.write(words, &[]).unwrap();
                });
            }
        });
        assert_eq!(words, [0., 1., 1., 1., 1., 0., 2., 2., 2., 2., 0., 3.]);
    }

    #[test]
    fn memory_flags_are_closed_per_role() {
        assert_eq!(MemoryKind::HostData.flags(), 0x8600_0002);
        assert_eq!(MemoryKind::QueueRing.flags(), 0xd600_0002);
        assert_eq!(MemoryKind::QueueControl.flags(), 0x8600_0002);
        assert_eq!(MemoryKind::DeviceCode.flags(), 0xf000_0001);
        assert_eq!(MemoryKind::DeviceData.flags(), 0xb000_0001);
        assert_eq!(MemoryKind::QueueEop.flags(), 0xd000_0001);
        assert_eq!(MemoryKind::ContextSave.flags(), 0xd600_0002);
        assert_eq!(MemoryKind::UserPages.flags(), 0x8000_0004);
        assert_eq!(MemoryKind::UserPagesCoherent.flags(), 0x8600_0004);
    }

    /// **ALLOC of registered user pages names the pages' address twice**: as the card's address and,
    /// overloaded, as `mmap_offset`; every other kind sends `mmap_offset` zero.
    ///
    /// **Mutation.** Send zero for user pages, or the address for card memory: a row fails.
    #[test]
    fn user_pages_carry_their_address_into_alloc() {
        for kind in MemoryKind::ALL {
            let request = AllocRequest {
                va: 0x7f00_0000_0000,
                size: 8192,
                gpu_id: 7,
                flags: kind.flags(),
                pages: None,
            };
            let arguments = request.arguments();
            assert_eq!(arguments.va_addr, 0x7f00_0000_0000);
            assert_eq!(arguments.size, 8192);
            assert_eq!(arguments.gpu_id, 7);
            assert_eq!(arguments.flags, kind.flags());
            let expected = match kind {
                MemoryKind::UserPages | MemoryKind::UserPagesCoherent => 0x7f00_0000_0000,
                MemoryKind::HostData
                | MemoryKind::QueueRing
                | MemoryKind::QueueControl
                | MemoryKind::DeviceCode
                | MemoryKind::DeviceData
                | MemoryKind::DeviceSignals
                | MemoryKind::QueueEop
                | MemoryKind::ContextSave
                | MemoryKind::HostStore
                | MemoryKind::HostRegion => 0,
            };
            assert_eq!(arguments.mmap_offset, expected, "{kind:?}");
            assert_eq!(kind.registered_user_pages(), expected != 0, "{kind:?}");
            // **a caller's region** (ABI 54): the card maps it at its own range, ALLOC names the pages
            let region = AllocRequest {
                pages: Some(0x7e00_0000_0000),
                ..request
            }
            .arguments();
            assert_eq!(region.va_addr, 0x7f00_0000_0000);
            let expected = if kind.registered_user_pages() {
                0x7e00_0000_0000
            } else {
                0
            };
            assert_eq!(region.mmap_offset, expected, "{kind:?}");
        }
    }

    /// **The seam falls on a page, never past the end, and either side may be the whole arena.**
    ///
    /// `SplitArena` had no tests of any kind — not one line of it — and everything it decides is
    /// integer arithmetic that needs no card. A critic removed the page rounding, undid the
    /// straddling split and inverted the reservation ownership into an overlapping double `munmap`,
    /// each with every suite green. This is the half that can be tested, and it is the half every
    /// one of those defeats touched.
    #[test]
    fn a_seam_falls_on_a_page_and_either_side_may_be_the_whole_arena() {
        use super::Seam;
        let page = PAGE_BYTES;

        // **A span that cannot be rounded up is refused, not wrapped.** `Seam::of` rounds the span
        // up to a page with `checked_add`; `wrapping_add` there gives `Seam::of(u64::MAX, x)` a
        // span of zero — an arena that silently refuses every write, in a function whose error
        // path says "size overflow". Nothing fed it a size near the top of the word.
        for bytes in [u64::MAX, u64::MAX - 1, u64::MAX - (page - 2)] {
            let refused = Seam::of(bytes, 0);
            assert!(
                refused.is_err(),
                "a span of {bytes} rounded up to {:?} instead of being refused",
                refused.map(Seam::span)
            );
        }
        // And the largest span that *does* round up is still accepted, so the guard is a guard and
        // not an off-by-one that refuses a legal arena.
        let largest = Seam::of(u64::MAX - (page - 1), 0).expect("the largest whole-page span");
        assert_eq!(largest.span(), u64::MAX - (page - 1));

        // **An arena asked to hold all of itself holds all of itself**, including the part-page
        // at the end. Rounding the card's side down is for a split, and this is not one: without
        // the exception a length that is not a whole number of pages loses its tail to host memory
        // with nothing having asked for a split. Measured as `cache_in_host=1048576` on a run with
        // no host allowance at all.
        let ragged = Seam::of(4 * page + 1, 4 * page + 1).expect("a whole arena of ragged length");
        assert_eq!(ragged.span(), 5 * page, "the span rounds up");
        assert_eq!(
            ragged.card_bytes(),
            5 * page,
            "a part-page tail went to host memory on a card asked to hold the whole arena"
        );
        assert_eq!(ragged.host_bytes(), 0, "and host memory holds none of it");
        // One byte short of the whole is still a split, and still rounds down.
        let split = Seam::of(4 * page + 1, 4 * page).expect("a split just under the whole");
        assert_eq!(split.card_bytes(), 4 * page);
        assert_eq!(split.host_bytes(), page);

        // **An empty blob at the end of a card-only arena lands on the card**, which is the only
        // side there is. `lands` asked "is the offset past the seam" first, so `lands(span, 0)`
        // answered `InHostMemory(0)`, `write` took a host piece that does not exist, and an arena
        // entirely on the card refused a zero-length write.
        let whole = Seam::of(4 * page, 4 * page).expect("a card-only arena");
        assert_eq!(
            whole.lands(4 * page, 0).expect("inside the arena"),
            super::Lands::OnTheCard(4 * page),
            "an empty blob at the end of a card-only arena named the side that is not there"
        );
        let none = Seam::of(4 * page, 0).expect("a host-only arena");
        assert_eq!(
            none.lands(0, 0).expect("inside the arena"),
            super::Lands::InHostMemory(0),
            "and on a host-only arena the empty blob is in host memory"
        );

        // **Rounded down**, so the card holds no more than it was asked to, and a request inside
        // the first page keeps nothing on the card at all — which is why `--weights-on-card 1` is
        // the same as `0` and the parser refuses the latter as a typo.
        let seam = Seam::of(10 * page, 3 * page + 17).expect("a seam");
        assert_eq!(seam.card_bytes(), 3 * page);
        assert_eq!(seam.host_bytes(), 7 * page);
        assert_eq!(
            Seam::of(10 * page, page - 1).expect("a seam").card_bytes(),
            0
        );

        // The span is rounded up, and the seam is clamped to it rather than running past.
        let ragged = Seam::of(4 * page + 1, u64::MAX).expect("a seam");
        assert_eq!(ragged.span(), 5 * page);
        assert_eq!(
            ragged.card_bytes(),
            5 * page,
            "a seam past the end is the end"
        );
        assert_eq!(ragged.host_bytes(), 0);

        // Either side may be everything. Both are cases the engine really produces: a card that
        // holds the model, and one that can hold none of it.
        assert_eq!(Seam::of(page, 0).expect("a seam").host_bytes(), page);
        assert_eq!(Seam::of(page, page).expect("a seam").card_bytes(), page);
        Seam::of(0, 0).expect_err("an arena of no bytes");
    }

    /// **A blob lands on the side that holds it, and one across the seam is split at the seam.**
    ///
    /// The split is the fix that let `qwen38-27b` load at all: refusing made the seam a constraint
    /// on the model's packing, and a real run died on a tensor that spanned it. Undoing that fix
    /// passed every suite before this test existed.
    #[test]
    fn a_blob_across_the_seam_is_split_at_the_seam() {
        use super::{Lands, Seam};
        let page = PAGE_BYTES;
        let seam = Seam::of(8 * page, 3 * page).expect("a seam");

        assert_eq!(seam.lands(0, 16).expect("inside"), Lands::OnTheCard(0));
        assert_eq!(
            seam.lands(3 * page - 16, 16)
                .expect("the card's last bytes"),
            Lands::OnTheCard(3 * page - 16),
            "a blob ending exactly at the seam is wholly on the card"
        );
        assert_eq!(
            seam.lands(3 * page, 16).expect("the host's first bytes"),
            Lands::InHostMemory(0),
            "a blob starting exactly at the seam is wholly in host memory, at its offset zero"
        );
        assert_eq!(
            seam.lands(5 * page, 32).expect("well inside the host"),
            Lands::InHostMemory(2 * page),
            "an offset in the host piece is measured from the seam, not from the arena"
        );
        assert_eq!(
            seam.lands(3 * page - 10, 30).expect("across"),
            Lands::Across {
                on_the_card: 10,
                at: 3 * page - 10
            },
            "ten bytes finish the card's piece and the other twenty start the host's"
        );

        // A blob past the end is a refusal, and so is one that overflows the arithmetic.
        seam.lands(8 * page - 4, 8)
            .expect_err("a blob running past the arena");
        seam.lands(u64::MAX, 2)
            .expect_err("a blob that does not fit in a machine word");

        // An arena entirely in host memory never names the card, and one entirely on the card never
        // names the host — the two cases where a piece does not exist to be written into.
        let host_only = Seam::of(4 * page, 0).expect("a seam");
        assert_eq!(
            host_only.lands(0, 4 * page).expect("all of it"),
            Lands::InHostMemory(0)
        );
        let card_only = Seam::of(4 * page, 4 * page).expect("a seam");
        assert_eq!(
            card_only.lands(0, 4 * page).expect("all of it"),
            Lands::OnTheCard(0)
        );
    }

    #[test]
    fn split_read_routes_card_host_and_cross_seam_ranges() {
        let page = PAGE_BYTES;
        let seam = Seam::of(8 * page, 3 * page).expect("a seam");
        let card: Vec<u8> = (0..(3 * page as usize)).map(|value| value as u8).collect();
        let host: Vec<u8> = (0..(5 * page as usize))
            .map(|value| (value as u8).wrapping_add(100))
            .collect();
        let mut card_output = [0_u8; 4];
        read_split(
            seam,
            17,
            &mut card_output,
            |offset, into| {
                into.copy_from_slice(&card[offset..offset + into.len()]);
                Ok(())
            },
            |_, _| Err(io::Error::other("host callback must not run")),
        )
        .expect("card read");
        assert_eq!(card_output, card[17..21]);

        let mut host_output = [0_u8; 4];
        read_split(
            seam,
            3 * page + 23,
            &mut host_output,
            |_, _| Err(io::Error::other("card callback must not run")),
            |offset, into| {
                into.copy_from_slice(&host[offset..offset + into.len()]);
                Ok(())
            },
        )
        .expect("host read");
        assert_eq!(host_output, host[23..27]);

        let mut output = [0_u8; 4];
        read_split(
            seam,
            3 * page - 2,
            &mut output,
            |offset, into| {
                into.copy_from_slice(&card[offset..offset + into.len()]);
                Ok(())
            },
            |offset, into| {
                into.copy_from_slice(&host[offset..offset + into.len()]);
                Ok(())
            },
        )
        .expect("cross-seam read");
        assert_eq!(
            output,
            [
                card[3 * page as usize - 2],
                card[3 * page as usize - 1],
                host[0],
                host[1]
            ]
        );
    }

    #[test]
    fn split_read_rejects_invalid_ranges_before_piece_callbacks() {
        use std::cell::Cell;

        let seam = Seam::of(2 * PAGE_BYTES, PAGE_BYTES).expect("a seam");
        let mut output = [0_u8; 2];
        let called = Cell::new(false);
        let result = read_split(
            seam,
            2 * PAGE_BYTES,
            &mut output,
            |_, _| {
                called.set(true);
                Ok(())
            },
            |_, _| {
                called.set(true);
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(!called.get());
        let overflow = read_split(
            seam,
            u64::MAX,
            &mut output,
            |_, _| {
                called.set(true);
                Ok(())
            },
            |_, _| {
                called.set(true);
                Ok(())
            },
        );
        assert!(overflow.is_err());
        assert!(!called.get());
    }

    #[test]
    fn split_read_propagates_piece_failures_without_reading_other_piece() {
        let seam = Seam::of(2 * PAGE_BYTES, PAGE_BYTES).expect("a seam");
        let mut output = [0_u8; 2];
        let card_called = std::cell::Cell::new(false);
        let host_called = std::cell::Cell::new(false);
        let card_result = read_split(
            seam,
            PAGE_BYTES - 1,
            &mut output,
            |_, _| {
                card_called.set(true);
                Err(io::Error::other("card read failed"))
            },
            |_, _| {
                host_called.set(true);
                Ok(())
            },
        );
        assert!(card_result.is_err());
        assert!(card_called.get());
        assert!(!host_called.get());

        let host_card_called = std::cell::Cell::new(false);
        let host_result = read_split(
            seam,
            PAGE_BYTES - 1,
            &mut output,
            |_, _| {
                host_card_called.set(true);
                Ok(())
            },
            |_, _| Err(io::Error::other("host read failed")),
        );
        assert!(host_result.is_err());
        assert!(host_card_called.get());
    }

    #[test]
    #[ignore = "requires the designated AMD device"]
    fn split_arena_readback_on_device() {
        let context = NativeContext::open_primary().expect("primary AMD device");
        let page = PAGE_BYTES;

        for (arena_bytes, card_bytes) in [(2 * page, 2 * page), (2 * page, 0), (8 * page, 3 * page)]
        {
            let mut arena =
                SplitArena::allocate(&context, arena_bytes, card_bytes).expect("split arena");
            let first = vec![0x31_u8; (arena_bytes / 2) as usize];
            let second = vec![0x72_u8; (arena_bytes - arena_bytes / 2) as usize];
            arena
                .write(arena_bytes / 2, &second)
                .expect("second upload");
            arena.write(0, &first).expect("first upload");

            let mut readback = vec![0_u8; arena_bytes as usize];
            arena.read(0, &mut readback).expect("arena readback");
            assert_eq!(&readback[..first.len()], first.as_slice());
            assert_eq!(&readback[first.len()..], second.as_slice());
            assert!(arena.read(arena_bytes, &mut [0_u8; 1]).is_err());
        }
    }

    #[test]
    fn split_read_accepts_empty_ranges_on_each_side() {
        let seam = Seam::of(2 * PAGE_BYTES, PAGE_BYTES).expect("a seam");
        let mut output = [];
        read_split(
            seam,
            0,
            &mut output,
            |offset, into| {
                assert_eq!(offset, 0);
                assert!(into.is_empty());
                Ok(())
            },
            |offset, into| {
                assert_eq!(offset, 0);
                assert!(into.is_empty());
                Ok(())
            },
        )
        .expect("empty card read");
        read_split(
            seam,
            2 * PAGE_BYTES,
            &mut output,
            |_, _| Err(io::Error::other("card callback must not run")),
            |offset, into| {
                assert_eq!(offset, PAGE_BYTES as usize);
                assert!(into.is_empty());
                Ok(())
            },
        )
        .expect("empty host read");
    }

    /// **The ledger's split is the flags', for every kind there is.**
    ///
    /// `on_the_card` was a hand-written `match` — "`HostData` is GTT and everything else is VRAM" —
    /// and `QueueRing` and `QueueControl` are GTT too. Eight mebibytes of ring per engine counted as
    /// card memory and missing from the host figure, in a line whose entire purpose is to agree with
    /// the card's own counter. The test that would have caught it was already in this file, thirty
    /// lines below, asserting those two kinds against `crosses_the_pcie_aperture`.
    ///
    /// So the two are held to each other over every variant, and the list of variants is the one
    /// `ALL` declares rather than one written again here.
    #[test]
    fn the_ledgers_split_is_the_flags_split() {
        // **Named, not compared to itself.** `on_the_card` *is* `crosses_the_pcie_aperture`, so
        // asserting the two agree is `f(x) == f(x)`: inverting that single source passed this test
        // and was caught by two others. What a census has to carry is the answer, so here it is,
        // per kind, written out. The `match` is wildcard-free, so a kind added later stops this
        // compiling until somebody says which side of the bus it is on.
        for kind in MemoryKind::ALL {
            let expected = match kind {
                MemoryKind::HostData
                | MemoryKind::QueueRing
                | MemoryKind::QueueControl
                | MemoryKind::ContextSave
                | MemoryKind::UserPages
                | MemoryKind::UserPagesCoherent
                | MemoryKind::HostStore
                | MemoryKind::HostRegion => false,
                MemoryKind::DeviceCode
                | MemoryKind::DeviceData
                | MemoryKind::DeviceSignals
                | MemoryKind::QueueEop => true,
            };
            assert_eq!(
                kind.on_the_card(),
                expected,
                "{kind:?} is counted on the card: {}, and belongs there: {expected}",
                kind.on_the_card()
            );
            assert_eq!(
                kind.crosses_the_pcie_aperture(),
                expected,
                "{kind:?}'s flags disagree with where the ledger is told to put it"
            );
        }
        let mut seen = MemoryKind::ALL.to_vec();
        seen.dedup();
        assert_eq!(
            seen.len(),
            MemoryKind::ALL.len(),
            "a kind is listed twice in `ALL`, so the loop above asks about fewer than it looks"
        );
    }

    /// **The ledger adds what was taken and subtracts what was given back, per side.**
    ///
    /// It had no test at all: halving what it recorded passed every suite, and so did inverting the
    /// side every allocation landed on. It is pure atomic arithmetic and needs no card, which is
    /// the reason there was no excuse.
    #[test]
    fn the_resident_ledger_counts_each_side_of_the_bus() {
        use crate::submit::ResidentLedger;
        let ledger = ResidentLedger::default();
        assert_eq!(ledger.on_the_card(), 0);
        assert_eq!(ledger.in_host_memory(), 0);

        ledger.took(MemoryKind::DeviceData, 4096);
        ledger.took(MemoryKind::QueueEop, 1024);
        ledger.took(MemoryKind::HostData, 64);
        ledger.took(MemoryKind::QueueRing, 32);
        assert_eq!(
            ledger.on_the_card(),
            4096 + 1024,
            "the two VRAM kinds are on the card and the two GTT kinds are not"
        );
        assert_eq!(ledger.in_host_memory(), 64 + 32);

        ledger.gave_back(MemoryKind::DeviceData, 4096);
        ledger.gave_back(MemoryKind::HostData, 64);
        assert_eq!(ledger.on_the_card(), 1024);
        assert_eq!(ledger.in_host_memory(), 32);

        // **A release larger than what is held saturates rather than wrapping.** A ledger that
        // wrapped would report a card holding sixteen exabytes, which reads as a free card rather
        // than as the defect it is.
        ledger.gave_back(MemoryKind::DeviceData, u64::MAX);
        ledger.gave_back(MemoryKind::HostData, u64::MAX);
        assert_eq!(ledger.on_the_card(), 0);
        assert_eq!(ledger.in_host_memory(), 0);
    }

    /// **Every card record is charged to its class on the card's ledger from its ALLOC to its
    /// retirement** (ADR-0069 step 2a, ADR-0032): placed `Fixed` in whole granules, moved at once to
    /// the class its holder names, nothing for a host kind or for a pool's or a graph's piece (their
    /// own accounts hold them), still charged while parked behind a queue in flight and while
    /// quarantined, and given back only once it retires. A placement that entered ALLOC and failed
    /// stays charged, as the resident ledger keeps it. The class accounts take nothing of `P`.
    ///
    /// **Mutation.** Charge at the drop instead of at the retirement, give a parked record back,
    /// charge a host kind, or leave a `Pooled` piece in `Fixed`: an assertion below fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn every_card_record_is_its_class_until_it_retires() {
        let card = tenta_cache::device_ledger::DeviceLedger::new();
        let (owner, scripted) = (owner_on(&card), ScriptedNativeCalls::default());
        let granule = CLASS_GRANULE;
        let pool = card.account(8 * granule, granule).expect("the card's P");
        let base = owner.class_backed();
        let moved = |owner: &AllocationRetention| {
            let now = owner.class_backed();
            (
                now.weights - base.weights,
                now.fixed - base.fixed,
                now.ordinary - base.ordinary,
            )
        };
        // a record of three pages is placed `Fixed`, in one whole granule; host memory is no card's
        let mut weights = allocate(&owner, &scripted, 3 * PAGE, MemoryKind::DeviceData).unwrap();
        let host = allocate(&owner, &scripted, 3 * PAGE, MemoryKind::HostData).unwrap();
        assert_eq!(moved(&owner), (0, granule, 0));
        weights.hold_as(ChargedAs::Weights);
        assert_eq!(
            moved(&owner),
            (granule, 0, 0),
            "named, the charge moves at once"
        );
        let pooled = allocate(&owner, &scripted, granule + PAGE, MemoryKind::DeviceData)
            .unwrap()
            .held_as(ChargedAs::Pooled);
        let graph = allocate(&owner, &scripted, PAGE, MemoryKind::DeviceCode)
            .unwrap()
            .held_as(ChargedAs::Graph);
        let ordinary = allocate(&owner, &scripted, PAGE, MemoryKind::HostData)
            .unwrap()
            .held_as(ChargedAs::Ordinary);
        assert_eq!(
            moved(&owner),
            (granule, 0, 0),
            "a pool's and a graph's pieces are their own accounts', host memory is nobody's"
        );
        // **parked behind a queue in flight, still charged**; retired, given back
        let (usage, _queue) = super::retention::tests::live_queue(&owner, &scripted);
        let queue_fixed = moved(&owner).1;
        assert!(
            queue_fixed > 0,
            "the queue's card areas are the card's fixed holding"
        );
        usage.commit_through(0, |_| Ok(())).expect("a commit");
        drop((weights, host, pooled, graph, ordinary));
        assert!(matches!(
            drain(&owner, &scripted),
            DrainOutcome::NotQuiescent { .. }
        ));
        assert_eq!(moved(&owner), (granule, queue_fixed, 0), "parked: charged");
        usage.wait_through(0, || Ok(())).expect("a wait");
        let _ = drain(&owner, &scripted);
        assert_eq!(moved(&owner), (0, queue_fixed, 0), "retired: given back");
        // **a placement that entered ALLOC and failed stays charged, for good**: nothing proves the
        // driver took nothing (F8), as the resident ledger keeps it
        scripted.alloc([Entered::Failed { errno: ENOMEM }]);
        assert!(allocate(&owner, &scripted, PAGE, MemoryKind::DeviceData).is_err());
        let _ = drain(&owner, &scripted);
        let fixed = queue_fixed + granule;
        assert_eq!(moved(&owner), (0, fixed, 0), "the partial record, charged");
        // **a record whose UNMAP failed is quarantined with its charge, for good**
        let kept = allocate(&owner, &scripted, PAGE, MemoryKind::DeviceData)
            .unwrap()
            .held_as(ChargedAs::Weights);
        scripted.unmap([failed(EIO)]);
        drop(kept);
        let _ = drain(&owner, &scripted);
        assert_eq!(moved(&owner), (granule, fixed, 0), "quarantined: charged");
        // the classes take nothing of `P` and count no pool account
        assert_eq!(card.accounts(), 1);
        assert_eq!(pool.free(), 8 * granule);
    }

    /// **A pool's slot is the pool's account's on the card's ledger, and counted once** (ADR-0069
    /// step 2a): a slot mapped against a grant of the card's `P` is held `Pooled`, so the card's
    /// classes do not count it again; a pool on a ledger of its own is on no other account of the
    /// card, so its slot is the card's fixed holding.
    ///
    /// **Mutation.** Leave the slot `Fixed` after the grant, or hold an own-ledger pool's slot
    /// `Pooled`: an assertion below fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_pools_slot_is_counted_once_on_the_cards_ledger() {
        let card = tenta_cache::device_ledger::DeviceLedger::new();
        let (owner, scripted) = (owner_on(&card), ScriptedNativeCalls::default());
        let granule = CLASS_GRANULE;
        let shared = PoolLedger::on(
            card.account(4 * granule, granule).expect("the card's P"),
            ParkedCredits::default(),
        );
        let alone = PoolLedger::alone(4 * granule, granule);
        assert_eq!(shared.holding(), ChargedAs::Pooled);
        assert_eq!(alone.holding(), ChargedAs::Fixed);
        let range = SharedRange::reserve_through(&owner, 4 * granule).expect("one range");
        let mut on_card = SlotArena::within(&range, 0, 2, granule).expect("an arena");
        let mut own = SlotArena::within(&range, 2 * granule, 2, granule).expect("an arena");
        on_card.draw_on(shared.clone());
        own.draw_on(alone.clone());
        let map = |slots: &mut SlotArena| {
            slots.map_through(
                &mut scripted.placement(),
                &mut scripted.retirement(),
                &mut || u64::MAX,
                0,
            )
        };
        assert!(map(&mut on_card).expect("a slot of the card's P"));
        assert_eq!(shared.own_mapped(), granule);
        assert_eq!(owner.class_backed(), ClassBacked::default(), "counted once");
        assert!(map(&mut own).expect("a slot of its own P"));
        assert_eq!(alone.own_mapped(), granule);
        assert_eq!(
            owner.class_backed().fixed,
            granule,
            "the card's fixed holding"
        );
        assert_eq!(
            card.backed(),
            2 * granule,
            "the card's ledger holds each slot once"
        );
    }

    #[test]
    fn only_the_vram_roles_cross_the_pcie_aperture() {
        assert!(MemoryKind::DeviceData.crosses_the_pcie_aperture());
        assert!(MemoryKind::DeviceCode.crosses_the_pcie_aperture());
        assert!(MemoryKind::QueueEop.crosses_the_pcie_aperture());
        assert!(!MemoryKind::ContextSave.crosses_the_pcie_aperture());
        assert!(!MemoryKind::HostData.crosses_the_pcie_aperture());
        assert!(!MemoryKind::QueueRing.crosses_the_pcie_aperture());
        assert!(!MemoryKind::QueueControl.crosses_the_pcie_aperture());
    }

    // ---- ADR-0032 construction witnesses, over the scripted seam of `retention::tests` ----

    #[cfg_attr(not(target_os = "linux"), allow(unused_imports, dead_code))]
    use super::retention::tests::{
        EINTR, EINVAL, EIO, ENOMEM, GPU, NativeCall, PAGE, ScriptedNativeCalls, buffer, failed,
        owner, owner_on, returned,
    };
    #[cfg_attr(not(target_os = "linux"), allow(unused_imports, dead_code))]
    use super::retention::{
        CLASS_GRANULE, ClassBacked, ConstructionUncertainty, DrainOutcome, QuarantineCause,
        QueueEntry, QueueUseState,
    };

    #[cfg_attr(not(target_os = "linux"), allow(unused_imports, dead_code))]
    fn drain(owner: &AllocationRetention, scripted: &ScriptedNativeCalls) -> DrainOutcome {
        owner.retire_parked_with(&mut scripted.retirement())
    }

    #[cfg_attr(not(target_os = "linux"), allow(unused_imports, dead_code))]
    fn allocate(
        owner: &Arc<AllocationRetention>,
        scripted: &ScriptedNativeCalls,
        bytes: u64,
        kind: MemoryKind,
    ) -> io::Result<MemoryBuffer> {
        MemoryBuffer::allocate_through(
            owner,
            &mut scripted.placement(),
            &mut scripted.retirement(),
            bytes,
            kind,
        )
    }

    #[cfg_attr(not(target_os = "linux"), allow(unused_imports, dead_code))]
    fn arena(
        owner: &Arc<AllocationRetention>,
        scripted: &ScriptedNativeCalls,
        bytes: u64,
        on_the_card: u64,
    ) -> io::Result<SplitArena> {
        SplitArena::allocate_through(
            owner,
            &mut scripted.placement(),
            &mut scripted.retirement(),
            Seam::of(bytes, on_the_card)?,
        )
    }

    /// **A map the card refuses shrinks the one budget and is the pool's shortfall, never the
    /// device's** (the memory plan's section 3.5, owner decision 1 of 2026-11-14): the refused slot
    /// holds nothing, `P_effective` falls to what is mapped plus what the card says it can still
    /// give, the answer is `OutOfMemory` naming `pool_shrunk=`, and a later map once the card has
    /// memory again takes the loss back first.
    ///
    /// An address the driver will not take is the device's own error, the budget as it was.
    ///
    /// **Mutation caught:** a memory refusal answered without the budget's report, a budget left as it
    /// was, a shrink never recovered, or a refusal of another kind shrinking the budget.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_map_the_card_refuses_shrinks_the_budget_and_comes_back() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let granule = 2 * PAGE;
        let ledger = PoolLedger::alone(10 * granule, granule);
        let range = SharedRange::reserve_through(&owner, 5 * granule).expect("one range");
        let mut slots = SlotArena::within(&range, 0, 5, granule).expect("an arena");
        slots.draw_on(ledger.clone());
        let map = |slots: &mut SlotArena, slot: usize, free: u64| {
            slots.map_through(
                &mut scripted.placement(),
                &mut scripted.retirement(),
                &mut || free,
                slot,
            )
        };
        assert!(map(&mut slots, 0, u64::MAX).expect("a map"));
        // an address the driver will not take: the device's error, nothing charged or shrunk
        scripted.alloc([Entered::Failed { errno: EINVAL }]);
        let invalid = map(&mut slots, 4, 0).expect_err("refused");
        assert_ne!(invalid.kind(), io::ErrorKind::OutOfMemory, "{invalid}");
        assert_eq!(ledger.pool_shrunk(), 0);
        assert_eq!(ledger.available(), 9 * granule);
        let _ = drain(&owner, &scripted);
        // the card refuses the next map and says it can give one more granule
        scripted.alloc([Entered::Failed { errno: ENOMEM }]);
        let refused = map(&mut slots, 1, granule).expect_err("refused");
        assert_eq!(refused.kind(), io::ErrorKind::OutOfMemory, "{refused}");
        assert!(refused.to_string().contains("pool_shrunk="), "{refused}");
        assert!(!slots.is_mapped(1));
        assert_eq!(ledger.own_mapped(), granule);
        assert_eq!(
            ledger.p_effective(),
            2 * granule,
            "mapped plus what the card can give"
        );
        assert_eq!(ledger.pool_shrunk(), 8 * granule);
        // one granule still fits, the third does not while the card reads the same
        assert!(map(&mut slots, 2, granule).expect("a map within what is left"));
        let short = map(&mut slots, 3, 0).expect_err("the shrunk budget is out");
        assert_eq!(short.kind(), io::ErrorKind::OutOfMemory);
        // the card has memory again: the next map takes the loss back first
        assert!(map(&mut slots, 3, 20 * granule).expect("a map once the card has memory"));
        assert_eq!(ledger.pool_shrunk(), 0);
        assert_eq!(ledger.p_effective(), 10 * granule);
        assert_eq!(ledger.own_mapped(), 3 * granule);
        drop(slots);
        drop(range);
        let _ = drain(&owner, &scripted);
    }

    /// **Records given back and retired since are credited before a seat supply reads the budget**
    /// (the two-model cell of 2026-11-20): beside another workspace a record a retired seat gave
    /// back while a queue was in flight stays charged after the queue is waited, until a map credits
    /// it, so a supply read then answers no seat. [`SlotArena::credit_retired_through`], which the
    /// supply now runs before it reads, retires it and credits it, and the same reading gives a
    /// seat.
    ///
    /// **Mutation.** Skip the drain in `credit_retired_through`: the supply stays at zero. Skip the
    /// settle: the card's sweep still credits the record, but it is still reported waiting, so the
    /// `nothing waits` assertion fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn records_given_back_and_retired_are_credited_before_the_supply_reads() {
        use crate::kernels::schedule::one_budget_seat_supply;
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let granule = 2 * PAGE;
        let card = tenta_cache::device_ledger::DeviceLedger::new();
        let credits = ParkedCredits::default();
        let account = || {
            PoolLedger::on(
                card.account(4 * granule, granule).expect("one P"),
                credits.clone(),
            )
        };
        let (records_ledger, other_ledger) = (account(), account());
        let range = SharedRange::reserve_through(&owner, 8 * granule).expect("one range");
        let mut records = SlotArena::within(&range, 0, 4, granule).expect("an arena");
        let mut other = SlotArena::within(&range, 4 * granule, 4, granule).expect("an arena");
        records.draw_on(records_ledger.clone());
        other.draw_on(other_ledger.clone());
        let map = |slots: &mut SlotArena, slot: usize| {
            slots.map_through(
                &mut scripted.placement(),
                &mut scripted.retirement(),
                &mut || u64::MAX,
                slot,
            )
        };
        // the other workspace holds one slot, the records the other three: the budget is full
        assert!(map(&mut other, 0).expect("the other workspace's slot"));
        for slot in 0..3 {
            assert!(map(&mut records, slot).expect("a record"));
        }
        let supply = |ledger: &PoolLedger| {
            one_budget_seat_supply(8, ledger.available(), granule, 0, 0).map(|(seats, _)| seats)
        };
        assert_eq!(supply(&records_ledger), Some(0), "the budget is full");
        // a seat retired while a queue of the card is in flight gives its record back: parked, charged
        let (usage, _queue) = super::retention::tests::live_queue(&owner, &scripted);
        usage.commit_through(0, |_| Ok(())).expect("a commit");
        assert!(
            records
                .unmap_through(&mut scripted.retirement(), 2)
                .expect("given back")
        );
        usage.wait_through(0, || Ok(())).expect("a wait");
        assert_eq!(records_ledger.own_mapped(), 3 * granule, "still charged");
        assert_eq!(
            supply(&records_ledger),
            Some(0),
            "read without the credit: no seat"
        );
        // credited first, the same reading gives the seat an acquire would take
        assert_eq!(
            records.credit_retired_through(&mut scripted.retirement()),
            0,
            "nothing waits once the queue is waited"
        );
        assert_eq!(records_ledger.own_mapped(), 2 * granule, "credited");
        assert!(
            supply(&records_ledger) >= Some(1),
            "the record given back, credited"
        );
        assert!(map(&mut records, 3).expect("the acquire's record"));
        drop((records, other));
        drop(range);
        let _ = drain(&owner, &scripted);
        let _ = records_ledger.sweep();
    }

    /// **Two workspaces' arenas on one card draw on the card's one budget** (the memory plan's A12):
    /// each arena is its workspace's account of one ledger, so the busy arena maps every slot the idle
    /// one has not, a map past `P` is refused on either with nothing placed, a slot one gives back is
    /// the other's, a hold ahead keeps its bytes from the other, and a map the card refuses shrinks
    /// `P_effective` for both.
    ///
    /// **Mutation caught:** an arena charging a ledger of its own (the busy arena maps past `P`), a
    /// hold the other arena's map ignores, or a shrink kept to one account.
    #[cfg(target_os = "linux")]
    #[test]
    fn two_workspaces_arenas_on_one_card_draw_on_its_one_budget() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let granule = 2 * PAGE;
        let card = tenta_cache::device_ledger::DeviceLedger::new();
        let credits = ParkedCredits::default();
        let account = || {
            PoolLedger::on(
                card.account(6 * granule, granule).expect("one P"),
                credits.clone(),
            )
        };
        let (busy_ledger, idle_ledger) = (account(), account());
        let range = SharedRange::reserve_through(&owner, 12 * granule).expect("one range");
        let mut busy = SlotArena::within(&range, 0, 6, granule).expect("an arena");
        let mut idle = SlotArena::within(&range, 6 * granule, 6, granule).expect("an arena");
        busy.draw_on(busy_ledger.clone());
        idle.draw_on(idle_ledger.clone());
        let map = |slots: &mut SlotArena, slot: usize, free: u64| {
            slots.map_through(
                &mut scripted.placement(),
                &mut scripted.retirement(),
                &mut || free,
                slot,
            )
        };
        assert!(map(&mut idle, 0, u64::MAX).expect("the idle workspace's one slot"));
        for slot in 0..5 {
            assert!(map(&mut busy, slot, u64::MAX).expect("the idle workspace's room"));
        }
        assert_eq!(card.accounts(), 2);
        assert_eq!(busy_ledger.device_mapped(), 6 * granule);
        for (arena, slot) in [(&mut busy, 5), (&mut idle, 1)] {
            let short = map(arena, slot, u64::MAX).expect_err("past P");
            assert_eq!(short.kind(), io::ErrorKind::OutOfMemory, "{short}");
            assert!(!arena.is_mapped(slot));
        }
        // the busy workspace gives two slots back: the idle one holds one ahead, the busy one may
        // take only the other
        assert!(
            busy.unmap_through(&mut scripted.retirement(), 4)
                .expect("given back")
        );
        assert!(
            busy.unmap_through(&mut scripted.retirement(), 3)
                .expect("given back")
        );
        let _ = drain(&owner, &scripted);
        idle_ledger
            .hold_ahead(granule)
            .expect("a promise of one slot");
        assert!(map(&mut busy, 3, u64::MAX).expect("the slot nobody holds"));
        let held = map(&mut busy, 4, u64::MAX).expect_err("the idle workspace's promise");
        assert_eq!(held.kind(), io::ErrorKind::OutOfMemory, "{held}");
        assert!(map(&mut idle, 1, u64::MAX).expect("its own promise"));
        assert_eq!(idle_ledger.held_ahead(), 0, "the map drew the hold down");
        // **a piece given back while another workspace's queue is in flight** stays charged until
        // the card retires it; the busy workspace's own arena would credit it only at its next
        // map, so the idle workspace's map that finds the budget short credits it (the card's
        // parked credits)
        let (usage, _queue) = super::retention::tests::live_queue(&owner, &scripted);
        usage.commit_through(0, |_| Ok(())).expect("a commit");
        assert!(
            busy.unmap_through(&mut scripted.retirement(), 3)
                .expect("given back")
        );
        assert_eq!(
            busy_ledger.own_mapped(),
            4 * granule,
            "parked, still charged"
        );
        let blocked = map(&mut idle, 2, u64::MAX).expect_err("not retired yet");
        assert_eq!(blocked.kind(), io::ErrorKind::OutOfMemory, "{blocked}");
        usage.wait_through(0, || Ok(())).expect("a wait");
        assert!(map(&mut idle, 2, u64::MAX).expect("the busy workspace's piece, credited"));
        assert_eq!(busy_ledger.own_mapped(), 3 * granule);
        assert_eq!(idle_ledger.own_mapped(), 3 * granule);
        assert!(
            idle.unmap_through(&mut scripted.retirement(), 2)
                .expect("given back")
        );
        let _ = drain(&owner, &scripted);
        // a refusal of the card shrinks the budget of both workspaces
        assert!(
            busy.unmap_through(&mut scripted.retirement(), 0)
                .expect("given back")
        );
        let _ = drain(&owner, &scripted);
        scripted.alloc([Entered::Failed { errno: ENOMEM }]);
        let refused = map(&mut idle, 2, 0).expect_err("the card refuses");
        assert_eq!(refused.kind(), io::ErrorKind::OutOfMemory, "{refused}");
        assert_eq!(busy_ledger.p_effective(), 4 * granule);
        assert_eq!(idle_ledger.p_effective(), 4 * granule);
        // **a dropped arena's pieces stay charged until the card retires them** (ADR-0032): beside
        // another workspace they are the card's credits, so the other workspace's map is refused
        // while a queue holds them and credited them once it is waited
        let (held, _held_queue) = super::retention::tests::live_queue(&owner, &scripted);
        held.commit_through(0, |_| Ok(())).expect("a commit");
        drop(busy);
        assert_eq!(
            busy_ledger.own_mapped(),
            2 * granule,
            "parked, still charged"
        );
        let blocked = map(&mut idle, 3, 0).expect_err("not retired yet");
        assert_eq!(blocked.kind(), io::ErrorKind::OutOfMemory, "{blocked}");
        held.wait_through(0, || Ok(())).expect("a wait");
        assert!(map(&mut idle, 3, 0).expect("the dropped arena's pieces, credited"));
        assert_eq!(busy_ledger.own_mapped(), 0);
        drop(idle);
        drop(range);
        let _ = drain(&owner, &scripted);
        let _ = idle_ledger.sweep();
        assert_eq!(busy_ledger.device_mapped(), 0, "both gave everything back");
    }

    /// **Ten thousand mixed maps and unmaps over arenas that share one range and one budget lose no
    /// byte** (the memory plan's acceptance cell A8): 32 arenas of extents of two sizes and one of
    /// records, all inside one reserved range and drawing on one `OneBudget`; every step maps or
    /// unmaps a random slot of a random arena, and after each the budget's mapped bytes are the sum of
    /// every arena's mapped slots, a map past the budget is refused with nothing placed and nothing
    /// charged, and once every arena and the range are dropped and drained the budget holds nothing.
    ///
    /// **Mutation caught:** a map that charges the ledger and then fails to place, an unmap that does
    /// not give its slot's bytes back, or an arena whose slots overlap another's part of the range.
    #[cfg(target_os = "linux")]
    #[test]
    fn ten_thousand_maps_and_unmaps_over_one_range_and_one_budget_lose_no_byte() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let granule = 2 * PAGE;
        // the budget holds about a third of every slot at once, so maps are refused often
        let (kv_slots, records) = (6_usize, 5_usize);
        let sizes: Vec<u64> = (0..32)
            .map(|arena| if arena % 2 == 0 { 2 * granule } else { granule })
            .chain(std::iter::once(3 * granule))
            .collect();
        let slots_of = |arena: usize| if arena == 32 { records } else { kv_slots };
        let span: u64 = sizes
            .iter()
            .enumerate()
            .map(|(arena, bytes)| bytes * slots_of(arena) as u64)
            .sum();
        let ledger = PoolLedger::alone(span / 3, granule);
        let range = SharedRange::reserve_through(&owner, span).expect("one range");
        let mut base = 0;
        let mut arenas: Vec<SlotArena> = sizes
            .iter()
            .enumerate()
            .map(|(arena, bytes)| {
                let mut slots =
                    SlotArena::within(&range, base, slots_of(arena), *bytes).expect("an arena");
                slots.draw_on(ledger.clone());
                base += bytes * slots_of(arena) as u64;
                slots
            })
            .collect();
        assert!(
            SlotArena::within(&range, base, 1, PAGE).is_err(),
            "past the range"
        );
        let mapped_bytes = |ledger: &PoolLedger| ledger.own_mapped();
        let mut seed = 0x9e37_79b9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as usize
        };
        let (mut placed, mut refused) = (0_usize, 0_usize);
        for _ in 0..10_000 {
            let arena = next() % arenas.len();
            let slot = next() % arenas[arena].slots();
            let free_before = ledger.available();
            if arenas[arena].is_mapped(slot) {
                arenas[arena]
                    .unmap_through(&mut scripted.retirement(), slot)
                    .expect("an unmap");
            } else {
                match arenas[arena].map_through(
                    &mut scripted.placement(),
                    &mut scripted.retirement(),
                    &mut || u64::MAX,
                    slot,
                ) {
                    Ok(_) => placed += 1,
                    Err(error) => {
                        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory, "{error}");
                        assert!(free_before < arenas[arena].slot_bytes());
                        assert!(!arenas[arena].is_mapped(slot));
                        refused += 1;
                    }
                }
            }
            let held: u64 = arenas
                .iter()
                .map(|arena| arena.mapped() as u64 * arena.slot_bytes())
                .sum();
            assert_eq!(
                mapped_bytes(&ledger),
                held,
                "the budget is every mapped slot's bytes"
            );
            assert!(held <= span / 3);
        }
        assert!(
            placed > 1_000 && refused > 100,
            "{placed} placed, {refused} refused"
        );
        drop(arenas);
        drop(range);
        assert!(matches!(
            drain(&owner, &scripted),
            DrainOutcome::Completed { quarantined: 0, .. }
        ));
        assert_eq!(mapped_bytes(&ledger), 0, "every byte went back");
    }

    /// **A backed seam places the run's front and reserves the rest** (ADR-0040): the span is the
    /// whole arena, the card holds at most the placed part, host memory holds the placed part the
    /// card does not, nothing lands past the placed part, and a placed part past the arena is
    /// refused before any effect.
    ///
    /// **Mutation.** Make `backed` the span; drop `.min(backed)` on the card's share; let `lands`
    /// accept a blob past the placed part: a row fails.
    #[test]
    fn a_backed_seam_places_only_up_to_the_run_and_reserves_the_rest() {
        let page = PAGE_BYTES;
        let seam = Seam::backed(10 * page + 5, 6 * page + 1, 2 * page).expect("a backed seam");
        assert_eq!(seam.span(), 11 * page);
        assert_eq!(seam.backed_bytes(), 7 * page);
        assert_eq!(seam.card_bytes(), 2 * page);
        assert_eq!(seam.host_bytes(), 5 * page);
        assert!(seam.lands(6 * page, page).is_ok());
        assert!(
            seam.lands(7 * page, 1).is_err(),
            "a blob in the reserved part"
        );
        assert!(
            seam.lands(7 * page - 1, 2).is_err(),
            "a blob across the run's edge"
        );
        // The card asked for more than is placed holds exactly the placed part, and no host piece.
        let card_only = Seam::backed(10 * page, 4 * page, 9 * page).expect("a card-held front");
        assert_eq!(card_only.card_bytes(), 4 * page);
        assert_eq!(card_only.host_bytes(), 0);
        // Nothing placed: the whole arena is reserved.
        let nothing = Seam::backed(10 * page, 0, 3 * page).expect("nothing placed");
        assert_eq!((nothing.card_bytes(), nothing.host_bytes()), (0, 0));
        assert!(nothing.lands(0, 1).is_err());
        assert!(Seam::backed(10 * page, 10 * page + 1, 0).is_err());
    }

    /// **A backed arena places its two pieces and nothing for the reserved part** (ADR-0040): the
    /// charges are the placed part's, split at the seam, and the reservation is the whole span.
    ///
    /// **Mutation.** Place the host piece up to the span instead of `backed`: the host charge fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_backed_arena_places_and_charges_only_its_front() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let built = SplitArena::allocate_through(
            &owner,
            &mut scripted.placement(),
            &mut scripted.retirement(),
            Seam::backed(10 * PAGE, 6 * PAGE, 2 * PAGE).expect("a backed seam"),
        )
        .expect("a backed arena");
        assert_eq!(built.size(), 10 * PAGE);
        assert_eq!(built.card_bytes(), 2 * PAGE);
        assert_eq!(built.host_bytes(), 4 * PAGE);
        assert_eq!(owner.resident().on_the_card(), 2 * PAGE);
        assert_eq!(owner.resident().in_host_memory(), 4 * PAGE);
        let allocs = scripted
            .calls()
            .into_iter()
            .filter(|call| matches!(call, NativeCall::Alloc { .. }))
            .count();
        assert_eq!(
            allocs, 2,
            "one card piece and one host piece, nothing reserved placed"
        );
    }

    /// The error of a result that must be one.
    #[cfg_attr(not(target_os = "linux"), allow(unused_imports, dead_code))]
    fn refused<T>(result: io::Result<T>, what: &str) -> io::Error {
        match result {
            Ok(_) => panic!("{what}: it succeeded"),
            Err(error) => error,
        }
    }

    /// **W1: a successful allocation enters ALLOC, maps the host only where it may, maps the GPU,
    /// and charges the aligned size once, on the right side.**
    ///
    /// **Mutation.** Drop the `took`; map the host for `QueueEop`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w01_a_successful_allocation_calls_in_order_and_charges_once() {
        for (kind, host_mapped) in [
            (MemoryKind::DeviceData, true),
            (MemoryKind::QueueEop, false),
            (MemoryKind::UserPages, false),
            (MemoryKind::UserPagesCoherent, false),
            (MemoryKind::HostStore, true),
            (MemoryKind::HostRegion, true),
        ] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            let built = allocate(&owner, &scripted, PAGE + 1, kind).expect("an allocation");
            let calls = scripted.calls();
            let expected: Vec<&str> = if host_mapped {
                vec!["Alloc", "MapRender", "MapToGpu"]
            } else {
                vec!["Alloc", "MapToGpu"]
            };
            assert_eq!(scripted.names(), expected, "{kind:?}");
            assert_eq!(
                calls[0],
                NativeCall::Alloc {
                    va: built.va() as usize,
                    size: 2 * PAGE,
                    gpu_id: GPU
                },
                "{kind:?}"
            );
            assert_eq!(
                *calls.last().expect("a GPU map"),
                NativeCall::MapToGpu {
                    handle: built.handle(),
                    gpu_id: GPU
                },
                "{kind:?}"
            );
            let (card, host) = if kind.on_the_card() {
                (2 * PAGE, 0)
            } else {
                (0, 2 * PAGE)
            };
            assert_eq!(owner.resident().on_the_card(), card, "{kind:?}");
            assert_eq!(owner.resident().in_host_memory(), host, "{kind:?}");
            assert_eq!(
                owner.resident().changes(),
                1,
                "{kind:?}: charged more than once"
            );
            assert_eq!(built.size(), 2 * PAGE as usize);
            let snapshot = owner.snapshot();
            assert!(snapshot.parked.is_empty() && snapshot.quarantined.is_empty());
        }
    }

    /// **Registered user pages are the host's own pages, lent and shared by kind** (gap G9): what the
    /// host writes before a submission is what the slice of [`MemoryKind::UserPages`] reads, the
    /// shared view's words and copies land in the same bytes, the pages begin zero, and neither
    /// accessor is lent for a kind the card writes behind the host's back (render-mapped GTT, card
    /// memory) or a kind it is not for.
    ///
    /// **Mutation.** Lend `host_slice` for `UserPagesCoherent` or `HostData`; drop the bound check
    /// of the shared view: a row fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn user_pages_are_lent_and_shared_by_kind() {
        use std::sync::atomic::Ordering;
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let mut pages =
            allocate(&owner, &scripted, 3 * PAGE, MemoryKind::UserPages).expect("user pages");
        assert!(pages.host_slice().expect("lent").iter().all(|b| *b == 0));
        pages.write(4095, &[1, 2, 3]).expect("written");
        let slice = pages.host_slice().expect("lent");
        assert_eq!(&slice[4094..4099], &[0, 1, 2, 3, 0]);
        assert_eq!(slice.as_ptr() as u64, pages.va());
        let shared = pages.shared_pages().expect("shared");
        shared
            .store_u32(8, 0xdead_beef, Ordering::Release)
            .expect("a word");
        assert_eq!(
            shared.load_u32(8, Ordering::Acquire).expect("read"),
            0xdead_beef
        );
        shared
            .store_u64(16, u64::MAX - 1, Ordering::Release)
            .expect("a word");
        assert_eq!(
            shared.load_u64(16, Ordering::Acquire).expect("read"),
            u64::MAX - 1
        );
        shared
            .write(3 * 4096 - 2, &[9, 8])
            .expect("the last two bytes");
        let mut back = [0u8; 2];
        shared.read(3 * 4096 - 2, &mut back).expect("read back");
        assert_eq!(back, [9, 8]);
        assert!(
            shared.write(3 * 4096 - 1, &[9, 8]).is_err(),
            "past the pages"
        );
        assert!(shared.load_u32(2, Ordering::Acquire).is_err(), "unaligned");
        assert!(
            shared.load_u64(3 * 4096, Ordering::Acquire).is_err(),
            "past the pages"
        );
        assert_eq!(shared.va(64), pages.va() + 64);
        let coherent = allocate(&owner, &scripted, PAGE, MemoryKind::UserPagesCoherent)
            .expect("coherent user pages");
        assert!(coherent.host_slice().is_err());
        assert!(coherent.shared_pages().is_ok());
        let gtt = allocate(&owner, &scripted, PAGE, MemoryKind::HostData).expect("gtt");
        assert!(gtt.host_slice().is_err());
        assert!(gtt.shared_pages().is_err());
        assert_eq!(owner.resident().in_host_memory(), 5 * PAGE);
    }

    /// **W2: an entered nonzero ALLOC is returned unchanged, quarantined with its range, and charged**
    /// (F7, F8).
    ///
    /// **Mutation.** Loop on `EINTR` in `place`; park `AllocEntered`; leave it uncharged; wrap the
    /// error in a payload: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w02_a_failed_alloc_is_quarantined_charged_and_returned_unchanged() {
        for errno in [EINTR, ENOMEM] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            scripted.alloc([Entered::Failed { errno }]);
            let error = allocate(&owner, &scripted, 3 * PAGE, MemoryKind::DeviceData)
                .expect_err("ALLOC failed");
            let reference = io::Error::from_raw_os_error(errno);
            assert_eq!(scripted.names(), vec!["Alloc"], "errno {errno}");
            assert_eq!(error.raw_os_error(), Some(errno));
            assert_eq!(error.kind(), reference.kind());
            assert_eq!(error.to_string(), reference.to_string());
            let snapshot = owner.snapshot();
            assert!(snapshot.parked.is_empty(), "errno {errno}: parked");
            let (unit, cause) = &snapshot.quarantined[0];
            assert_eq!(
                *cause,
                QuarantineCause::Construction(ConstructionUncertainty::AllocEntered)
            );
            assert_eq!(unit.records[0].object, KfdObject::AllocEntered { errno });
            assert!(
                unit.range.is_some(),
                "errno {errno}: the range was not held"
            );
            assert_eq!(owner.resident().on_the_card(), 3 * PAGE, "errno {errno}");
            assert_eq!(owner.resident().changes(), 1, "errno {errno}");
            scripted.clear();
            assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
            assert!(scripted.calls().is_empty());
        }
    }

    /// **W3: a host map that was entered and failed or misplaced is quarantined, never unmapped.**
    ///
    /// **Mutation.** Treat a host failure as parked; release the range: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w03_an_uncertain_host_map_is_quarantined() {
        for reply in [
            HostMapReply::Failed { errno: ENOMEM },
            HostMapReply::Misplaced { at: 0x1000 },
        ] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            scripted.map_render([reply]);
            let error = allocate(&owner, &scripted, PAGE, MemoryKind::HostData)
                .expect_err("the host map failed");
            match reply {
                HostMapReply::Failed { errno } => assert_eq!(error.raw_os_error(), Some(errno)),
                _ => assert_eq!(
                    error.to_string(),
                    "render mmap returned a different address"
                ),
            }
            let snapshot = owner.snapshot();
            assert!(snapshot.parked.is_empty());
            assert_eq!(
                snapshot.quarantined[0].1,
                QuarantineCause::Construction(ConstructionUncertainty::HostMap)
            );
            assert_eq!(
                snapshot.quarantined[0].0.records[0].host,
                HostMapping::Uncertain(reply)
            );
            assert!(
                snapshot.quarantined[0].0.range.is_some(),
                "{reply:?}: the range left with an uncertain host map"
            );
            assert_eq!(owner.resident().in_host_memory(), PAGE);
            scripted.clear();
            assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
            assert!(scripted.calls().is_empty(), "{reply:?}: retired");
        }
    }

    /// **W4: an mmap offset refused before the call parks a retirable unit with no GPU mapping.**
    ///
    /// **Mutation.** UNMAP a `NotMapped` record; skip the FREE: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w04_a_host_offset_refused_before_the_call_parks_and_retires_without_unmap() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        scripted.mmap_offset([u64::MAX]);
        let error = allocate(&owner, &scripted, PAGE, MemoryKind::HostData)
            .expect_err("the offset is refused");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "mmap offset exceeds i64");
        assert_eq!(scripted.names(), vec!["Alloc"]);
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.parked.len(), 1);
        assert_eq!(snapshot.parked[0].records[0].host, HostMapping::NotMapped);
        scripted.clear();
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert_eq!(scripted.names(), vec!["Free", "Release"]);
        assert_eq!(owner.resident().in_host_memory(), 0);
    }

    /// **W5: a GPU map that failed, or returned more devices than asked, is quarantined.**
    ///
    /// **Mutation.** Trust `n_success` on a failed map: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w05_an_uncertain_gpu_map_is_quarantined() {
        // A failed map that also reports one device mapped, and a return of two devices.
        for reply in [
            KfdReply {
                entered: Entered::Failed { errno: EIO },
                value: 1,
            },
            returned(2),
        ] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            scripted.map_to_gpu([reply]);
            let _ = allocate(&owner, &scripted, PAGE, MemoryKind::DeviceData);
            let snapshot = owner.snapshot();
            assert!(snapshot.parked.is_empty(), "{reply:?}: parked");
            assert_eq!(
                snapshot.quarantined.first().map(|(_, cause)| *cause),
                Some(QuarantineCause::Construction(
                    ConstructionUncertainty::GpuMap
                )),
                "{reply:?}"
            );
            scripted.clear();
            assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
            assert!(scripted.calls().is_empty());
        }
        // And a return of two devices says what a refused map says.
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        scripted.map_to_gpu([returned(2)]);
        let error = allocate(&owner, &scripted, PAGE, MemoryKind::DeviceData)
            .expect_err("two devices mapped");
        assert_eq!(
            error.to_string(),
            "KFD did not map the buffer to the primary GPU"
        );
        assert_eq!(owner.snapshot().quarantined.len(), 1);
    }

    /// **W6: a GPU map that returned zero devices parks a retirable unit.**
    ///
    /// **Mutation.** Record `Mapped { 1 }` for it: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w06_a_gpu_map_of_no_device_parks_and_retires_without_unmap() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        scripted.map_to_gpu([returned(0)]);
        let error = allocate(&owner, &scripted, PAGE, MemoryKind::DeviceData)
            .expect_err("no device mapped");
        assert_eq!(
            error.to_string(),
            "KFD did not map the buffer to the primary GPU"
        );
        assert_eq!(owner.snapshot().parked.len(), 1);
        scripted.clear();
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert_eq!(scripted.names(), vec!["Free", "Release"]);
    }

    /// **W7: dropping a built buffer makes no call and moves no ledger count.**
    ///
    /// **Mutation.** Restore the old `Drop` (`gave_back` in `Drop`): this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w07_dropping_a_buffer_parks_it_without_a_call() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let built = buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData);
        let changes = owner.resident().changes();
        scripted.clear();
        drop(built);
        assert!(scripted.calls().is_empty());
        assert_eq!(owner.resident().on_the_card(), PAGE);
        assert_eq!(owner.resident().changes(), changes);
        assert_eq!(owner.snapshot().parked.len(), 1);
    }

    /// **W17: a failed host piece folds the built card piece, its own partial record and the range
    /// into one quarantined unit.**
    ///
    /// **Mutation.** Park the pieces individually; retire the good card piece: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w17_a_failed_host_piece_quarantines_the_whole_arena() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        scripted.alloc([Entered::Returned, Entered::Failed { errno: ENOMEM }]);
        let error = refused(
            arena(&owner, &scripted, 8 * PAGE, 3 * PAGE),
            "the host piece failed",
        );
        assert_eq!(error.raw_os_error(), Some(ENOMEM));
        let snapshot = owner.snapshot();
        assert!(snapshot.parked.is_empty());
        assert_eq!(
            snapshot.quarantined.len(),
            1,
            "the pieces were retained separately"
        );
        let (unit, _) = &snapshot.quarantined[0];
        assert!(unit.arena);
        assert!(unit.range.is_some());
        assert_eq!(unit.records.len(), 2);
        assert_eq!(unit.records[0].piece, Piece::Card);
        assert_eq!(owner.resident().on_the_card(), 3 * PAGE);
        assert_eq!(owner.resident().in_host_memory(), 5 * PAGE);
        scripted.clear();
        assert_eq!(drain(&owner, &scripted), DrainOutcome::NothingParked);
        assert!(scripted.calls().is_empty());
    }

    /// **W18: a whole arena is retired as one unit, pieces first, range once, last.**
    ///
    /// **Mutation.** Release the range per piece; release before the host FREE; skip the host
    /// UNMAP: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w18_an_arena_is_retired_pieces_first_and_its_range_once() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let built = arena(&owner, &scripted, 8 * PAGE, 3 * PAGE).expect("an arena");
        let base = built.va() as usize;
        let card = built.card_piece_read().expect("a card piece").handle();
        let host = built.host_piece_read().expect("a host piece").handle();
        scripted.clear();
        drop(built);
        assert!(scripted.calls().is_empty());
        assert_eq!(owner.snapshot().parked.len(), 1);
        assert_eq!(
            drain(&owner, &scripted),
            DrainOutcome::Completed {
                retired: 1,
                quarantined: 0
            }
        );
        assert_eq!(
            scripted.calls(),
            vec![
                NativeCall::Unmap {
                    handle: card,
                    gpu_id: GPU,
                    devices: 1
                },
                NativeCall::Free { handle: card },
                NativeCall::Unmap {
                    handle: host,
                    gpu_id: GPU,
                    devices: 1
                },
                NativeCall::Free { handle: host },
                NativeCall::Release {
                    address: base,
                    size: 8 * PAGE as usize
                },
            ]
        );
        assert_eq!(owner.resident().on_the_card(), 0);
        assert_eq!(owner.resident().in_host_memory(), 0);
    }

    /// **W19: an arena whose only piece failed its GPU map is one quarantined unit, parked once.**
    ///
    /// **Mutation.** Park twice, from `retain_partial` and from `Drop`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w19_a_failed_card_piece_is_retained_once() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        scripted.map_to_gpu([failed(EIO)]);
        refused(
            arena(&owner, &scripted, 4 * PAGE, 4 * PAGE),
            "the card piece failed",
        );
        let snapshot = owner.snapshot();
        assert_eq!(snapshot.quarantined.len(), 1);
        assert!(snapshot.quarantined[0].0.arena);
        assert!(
            snapshot.parked.is_empty(),
            "the arena was parked a second time"
        );
    }

    /// **W21: a piece placed inside a range it does not own is never parked as retirable.**
    ///
    /// **Mutation.** Park it as retirable: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w21_a_piece_dropped_outside_an_arena_is_quarantined() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        let range = VaReservation::of(PAGE as usize).expect("a reservation");
        let piece = MemoryBuffer::place_within(
            &owner,
            &mut scripted.placement(),
            range.address(),
            PAGE,
            MemoryKind::DeviceData,
        )
        .unwrap_or_else(|_| panic!("a scripted piece"));
        drop(piece);
        let snapshot = owner.snapshot();
        assert!(snapshot.parked.is_empty());
        assert_eq!(
            snapshot.quarantined[0].1,
            QuarantineCause::PieceOutsideArena
        );
        // `range` has no `Drop`: it leaks at the end of the test rather than being released under a
        // quarantined piece.
    }

    /// **W27: the drain runs after validation and before the reservation, and never refuses.**
    ///
    /// **Mutation.** Delete the drain; drain after `place`; drain before validation; refuse the
    /// allocation on `NotQuiescent`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w27_an_allocation_drains_before_it_reserves_and_never_refuses() {
        // For `MemoryBuffer`, then for `SplitArena`.
        for arena_shaped in [false, true] {
            let build =
                |owner: &Arc<AllocationRetention>, scripted: &ScriptedNativeCalls, bytes| {
                    if arena_shaped {
                        arena(owner, scripted, bytes, bytes).map(|_| ())
                    } else {
                        allocate(owner, scripted, bytes, MemoryKind::DeviceData).map(|_| ())
                    }
                };
            let what = if arena_shaped { "arena" } else { "buffer" };

            // (1) One parked unit, quiescent card: retired before the new allocation.
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
            scripted.clear();
            build(&owner, &scripted, PAGE).expect("an allocation");
            assert_eq!(
                scripted.names(),
                vec!["Unmap", "Free", "Release", "Alloc", "MapRender", "MapToGpu"],
                "{what}"
            );

            // (2) A committed queue: nothing retired, the allocation still made.
            let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
            let (usage, _buffers) = super::retention::tests::live_queue(&owner, &scripted);
            usage.commit_through(0, |_| Ok(())).expect("a commit");
            let dropped = buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData);
            let dropped_handle = dropped.handle();
            drop(dropped);
            scripted.clear();
            build(&owner, &scripted, PAGE).expect("an allocation is not refused");
            assert_eq!(
                scripted.names(),
                vec!["Alloc", "MapRender", "MapToGpu"],
                "{what}"
            );
            assert!(
                owner
                    .snapshot()
                    .parked
                    .iter()
                    .any(|unit| unit.holds(dropped_handle)),
                "{what}: the parked unit was retired past a committed queue"
            );
            assert!(matches!(
                owner.snapshot().queues[0].1,
                QueueEntry::Live(QueueUseState::Committed { .. })
            ));
            usage.destroy_through(|| Entered::Returned);

            // (3) A zero-size request: no call, nothing drained.
            let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
            drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
            scripted.clear();
            build(&owner, &scripted, 0).expect_err("a zero-sized request");
            assert!(scripted.calls().is_empty(), "{what}");
            assert_eq!(owner.snapshot().parked.len(), 1, "{what}");

            // (4) A reservation failure: drained first, the OS error returned, nothing retained.
            let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
            drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
            scripted.clear();
            let error = build(&owner, &scripted, (isize::MAX as u64) & !4095)
                .expect_err("the reservation fails");
            assert!(error.raw_os_error().is_some(), "{what}: {error}");
            assert_eq!(scripted.names(), vec!["Unmap", "Free", "Release"], "{what}");
            let snapshot = owner.snapshot();
            assert!(snapshot.parked.is_empty() && snapshot.quarantined.is_empty());
        }
    }

    /// **W34: an arena's errors are the originals, and a validation refusal drains nothing** (F7).
    ///
    /// **Mutation.** Wrap the error in a payload; drain before `Seam::of`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w34_arena_errors_are_unchanged_and_validation_drains_nothing() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        scripted.alloc([Entered::Failed { errno: ENOMEM }]);
        let error = refused(
            arena(&owner, &scripted, 4 * PAGE, 2 * PAGE),
            "the card ALLOC failed",
        );
        assert_eq!(error.raw_os_error(), Some(ENOMEM));

        let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
        drop(buffer(&owner, &scripted, PAGE, MemoryKind::DeviceData));
        scripted.clear();
        let validation = refused(arena(&owner, &scripted, 0, 0), "an arena of no bytes");
        assert_eq!(validation.to_string(), "a weight arena of no bytes");
        assert_eq!(validation.kind(), io::ErrorKind::InvalidInput);
        assert!(scripted.calls().is_empty());
        assert_eq!(owner.snapshot().parked.len(), 1);
    }

    #[test]
    fn only_explicit_roles_are_host_accessible() {
        assert!(MemoryKind::HostData.host_accessible());
        assert!(MemoryKind::QueueRing.host_accessible());
        assert!(MemoryKind::QueueControl.host_accessible());
        assert!(MemoryKind::DeviceCode.host_accessible());
        assert!(MemoryKind::DeviceData.host_accessible());
        assert!(!MemoryKind::QueueEop.host_accessible());
        assert!(!MemoryKind::ContextSave.host_accessible());
        assert!(MemoryKind::UserPages.host_accessible());
        assert!(MemoryKind::UserPagesCoherent.host_accessible());
        assert!(!MemoryKind::UserPages.render_mapped());
        assert!(MemoryKind::HostData.render_mapped());
    }

    // ---- the ADR-0032 amendment of 2026-11-22: registered user pages' EAGAIN tried inside ALLOC ----

    /// A scripted clock for [`alloc_retrying`]: time moves by each wait alone.
    #[cfg(target_os = "linux")]
    #[derive(Default)]
    struct WaitClock(std::time::Duration);

    #[cfg(target_os = "linux")]
    impl system_bound::RetryClock for WaitClock {
        fn elapsed(&self) -> std::time::Duration {
            self.0
        }

        fn sleep(&mut self, wait: std::time::Duration) {
            self.0 += wait;
        }
    }

    /// The scripted seam with production's ALLOC retry around it.
    #[cfg(target_os = "linux")]
    struct Retrying<'a> {
        inner: super::retention::tests::ScriptedPlacement<'a>,
        clock: WaitClock,
    }

    #[cfg(target_os = "linux")]
    impl PlacementCalls for Retrying<'_> {
        fn alloc_memory(&mut self, request: AllocRequest) -> KfdReply<AllocReply> {
            let Self { inner, clock } = self;
            alloc_retrying(request, clock, |request| inner.alloc_memory(request))
        }

        fn map_render_fixed(
            &mut self,
            address: NonNull<u8>,
            size: usize,
            offset: i64,
        ) -> HostMapReply {
            self.inner.map_render_fixed(address, size, offset)
        }

        fn map_to_gpu(&mut self, handle: u64, gpu_id: u32) -> KfdReply<u32> {
            self.inner.map_to_gpu(handle, gpu_id)
        }
    }

    #[cfg(target_os = "linux")]
    fn allocate_retrying(
        owner: &Arc<AllocationRetention>,
        scripted: &ScriptedNativeCalls,
        bytes: u64,
        kind: MemoryKind,
    ) -> io::Result<MemoryBuffer> {
        MemoryBuffer::allocate_through(
            owner,
            &mut Retrying {
                inner: scripted.placement(),
                clock: WaitClock::default(),
            },
            &mut scripted.retirement(),
            bytes,
            kind,
        )
    }

    #[cfg(target_os = "linux")]
    const EAGAIN_TRY: Entered = Entered::Failed {
        errno: system_bound::EAGAIN,
    };

    #[cfg(target_os = "linux")]
    fn allocs(scripted: &ScriptedNativeCalls) -> usize {
        scripted
            .names()
            .iter()
            .filter(|name| **name == "Alloc")
            .count()
    }

    /// **W-EAGAIN-1: registered user pages answered `EAGAIN` three times then admitted land with no
    /// quarantined record and one charge**: the four tries are one placement, the last answer the
    /// only one that records (the kernel unwound each `EAGAIN` try wholly).
    ///
    /// **Mutation.** No retry inside ALLOC (the first `EAGAIN` is the answer, quarantined); a
    /// retry in `place` (each try charged); a retry that stops one try short: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w_eagain_1_user_pages_retried_inside_alloc_leave_no_record() {
        for kind in [MemoryKind::UserPages, MemoryKind::UserPagesCoherent] {
            let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
            scripted.alloc([EAGAIN_TRY, EAGAIN_TRY, EAGAIN_TRY, Entered::Returned]);
            let buffer = allocate_retrying(&owner, &scripted, 2 * PAGE, kind).expect("admitted");
            assert_eq!(allocs(&scripted), 4, "{kind:?}");
            let snapshot = owner.snapshot();
            assert!(
                snapshot.quarantined.is_empty(),
                "{kind:?}: no try quarantined"
            );
            assert!(snapshot.parked.is_empty(), "{kind:?}");
            assert_eq!(
                owner.resident().in_host_memory(),
                2 * PAGE,
                "{kind:?}: one charge"
            );
            assert_eq!(owner.resident().changes(), 1, "{kind:?}");
            drop(buffer);
            assert!(matches!(
                drain(&owner, &scripted),
                DrainOutcome::Completed { .. }
            ));
            assert_eq!(
                owner.resident().in_host_memory(),
                0,
                "{kind:?}: all given back"
            );
        }
    }

    /// **W-EAGAIN-2: `EAGAIN` past the budget is quarantined once, not once a try**, and every other
    /// errno of user pages and every errno of any other kind is the first try's answer, as W2 has it.
    ///
    /// **Mutation.** Retry every kind's `EAGAIN`, or `ENOMEM` too; record each try: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn w_eagain_2_only_the_last_answer_records() {
        let (owner, scripted) = (owner(), ScriptedNativeCalls::default());
        scripted.alloc([EAGAIN_TRY; 64]);
        let error = allocate_retrying(&owner, &scripted, PAGE, MemoryKind::UserPages)
            .expect_err("the budget ran out");
        assert_eq!(error.raw_os_error(), Some(system_bound::EAGAIN));
        assert_eq!(
            allocs(&scripted),
            37,
            "the first try and 36 within one second"
        );
        let snapshot = owner.snapshot();
        assert_eq!(
            snapshot.quarantined.len(),
            1,
            "the last answer alone records"
        );
        assert_eq!(owner.resident().in_host_memory(), PAGE, "one charge");

        for (kind, errno) in [
            (MemoryKind::UserPages, ENOMEM),
            (MemoryKind::UserPagesCoherent, EINTR),
            (MemoryKind::DeviceData, system_bound::EAGAIN),
            (MemoryKind::HostData, system_bound::EAGAIN),
        ] {
            let (owner, scripted) = (self::owner(), ScriptedNativeCalls::default());
            scripted.alloc([Entered::Failed { errno }, Entered::Returned]);
            let error = allocate_retrying(&owner, &scripted, PAGE, kind).expect_err("refused");
            assert_eq!(error.raw_os_error(), Some(errno), "{kind:?}");
            assert_eq!(
                allocs(&scripted),
                1,
                "{kind:?} errno {errno}: not tried again"
            );
            assert_eq!(owner.snapshot().quarantined.len(), 1, "{kind:?}");
        }
    }
}
