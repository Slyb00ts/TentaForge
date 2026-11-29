// =============================================================================
// File: mod.rs
// Description: Native KFD context and stateful lifecycle for minimal proof of execution.
// Example: NativeContext::open_primary()
// =============================================================================

use crate::discovery::{self, HostStamp, TargetProfile};
use crate::memory::retention::AllocationRetention;
use crate::memory::{CardHold, RetentionReport};
use crate::os_compat::AsRawFd;
use crate::uapi::{
    self, KfdIoctlAcquireVmArgs, KfdIoctlGetAvailableMemoryArgs, KfdIoctlGetProcessAperturesArgs,
    KfdIoctlRuntimeEnableArgs, KfdProcessDeviceApertures,
};
use std::fs::{File, OpenOptions};
use std::io;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// **What is left of a card's memory, as the two owners of it count** — declared in
/// `tenta-placement` since TF-P02-068 slice S2, because a fitted [`crate::kernels::chunk::KvPool`]
/// carries it and the pool is that crate's now.
///
/// KFD's figure is its own accounting of the device; the card's counter (`mem_info_vram_used`) is
/// the memory manager's, over every client of the card. Reading the two is this backend's —
/// [`NativeContext::device_memory`] and `card_free` below stay here — and what the pair means for
/// an allocation, the smaller of the two, is the neutral crate's.
pub use tenta_placement::DeviceMemory;

/// **What the card's sysfs directory says about its two tiers**, each figure absent when the driver
/// does not expose it. See [`NativeContext::memory_totals`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemoryTotals {
    /// The card's own memory, in all.
    pub(crate) device_total: Option<u64>,
    /// The host memory the card can be given (its GTT), in all.
    pub(crate) host_total: Option<u64>,
    /// Of that, what every client of the card holds now.
    pub(crate) host_used: Option<u64>,
}

/// The card's total less what its clients use, when both counters were read.
fn card_free(total: Option<u64>, used: Option<u64>) -> Option<u64> {
    total
        .zip(used)
        .map(|(total, used)| total.saturating_sub(used))
}

/// **What this process has put on one card and in host memory for it, counted as it is allocated.**
///
/// The placement plan owes an agreement with the device's own memory counter, and a plan assembled
/// from what each engine remembers asking for is a declaration rather than a measurement. Every
/// allocation in this backend goes through `MemoryBuffer::allocate` with its kind; this is where
/// that fact is kept, so both engines and the diagnostics read one ledger instead of three
/// summaries.
///
/// Shared through the context because the context is already the thing every allocation holds, so
/// a second engine on **the same card** in this process adds to the same totals.
///
/// **One ledger per card, not per process.** This used to say the opposite, and it was true while
/// the process could hold one open card: what this process had put on the card and what it had put
/// on *a* card were the same sentence. `NativeContext::open` ended that. What is on one card is not
/// on the other, and a placement reads its own card's ledger against its own card's
/// [`NativeContext::opened_with`].
#[derive(Debug, Default)]
pub struct ResidentLedger {
    on_the_card: std::sync::atomic::AtomicU64,
    in_host_memory: std::sync::atomic::AtomicU64,
    /// **Bytes of host memory KFD admitted for this card and has not freed** (registered user pages
    /// and GTT objects whose ALLOC returned, until their FREE returned): what KFD's own account of
    /// system memory holds of this process, which a refused ALLOC never enters. The fail-closed
    /// [`Self::in_host_memory`] keeps a refused ALLOC charged; this one does not, so the system bound
    /// ([`crate::memory::system_bound`]) reads what the kernel counts.
    kfd_host: std::sync::atomic::AtomicU64,
    /// **How many times either counter has moved.** Not a size: a version, so a reading of the
    /// card taken before an allocation can be told from one taken after. See
    /// [`crate::kernels::chunk::CardReading`].
    changes: std::sync::atomic::AtomicU64,
}

impl ResidentLedger {
    /// Records an allocation whose ALLOC was entered, in the size the driver takes — whatever ALLOC
    /// answered (ADR-0032, F8).
    ///
    /// The one production call site is `memory/mod.rs`'s `MemoryBuffer::place`, which every
    /// allocation passes through; the scripted construction witnesses there reach it without a
    /// device. `the_resident_ledger_counts_each_side_of_the_bus` pins the arithmetic.
    pub(crate) fn took(&self, kind: crate::memory::MemoryKind, bytes: u64) {
        self.counter(kind)
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        self.moved();
    }

    /// Records a retention unit retired. Saturating, because a ledger that wraps would report a card
    /// with sixteen exabytes free rather than a defect.
    ///
    /// The only production caller is `memory/retention.rs`'s `retire_parked_with`, after UNMAP, FREE
    /// and the range release of the unit all succeeded; a `Drop` never gives anything back.
    pub(crate) fn gave_back(&self, kind: crate::memory::MemoryKind, bytes: u64) {
        let counter = self.counter(kind);
        let mut held = counter.load(std::sync::atomic::Ordering::Relaxed);
        loop {
            let left = held.saturating_sub(bytes);
            match counter.compare_exchange_weak(
                held,
                left,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.moved();
                    return;
                }
                Err(current) => held = current,
            }
        }
    }

    /// **How many allocations and releases this ledger has seen**, for telling a reading of the
    /// card taken before them from one taken after. Wrapping, because it is compared for equality
    /// and never for size; a reading that survives 2^64 allocations has other problems.
    #[must_use]
    pub fn changes(&self) -> u64 {
        self.changes.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn moved(&self) {
        self.changes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Bytes of the card's own memory this process holds.
    #[must_use]
    pub fn on_the_card(&self) -> u64 {
        self.on_the_card.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// **Records an ALLOC KFD admitted** (it returned a handle): host kinds enter
    /// [`Self::kfd_host_memory`].
    pub(crate) fn admitted(&self, kind: crate::memory::MemoryKind, bytes: u64) {
        if !kind.on_the_card() {
            self.kfd_host
                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// **Records a FREE KFD returned** for an object it admitted: host kinds leave
    /// [`Self::kfd_host_memory`]. Saturating.
    pub(crate) fn freed(&self, kind: crate::memory::MemoryKind, bytes: u64) {
        if kind.on_the_card() {
            return;
        }
        let _ = self.kfd_host.try_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |held| Some(held.saturating_sub(bytes)),
        );
    }

    /// Bytes of host memory KFD admitted for this card and has not freed (see the field).
    #[must_use]
    pub fn kfd_host_memory(&self) -> u64 {
        self.kfd_host.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Bytes of host memory this process holds for the card to read.
    #[must_use]
    pub fn in_host_memory(&self) -> u64 {
        self.in_host_memory
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn counter(&self, kind: crate::memory::MemoryKind) -> &std::sync::atomic::AtomicU64 {
        if kind.on_the_card() {
            &self.on_the_card
        } else {
            &self.in_host_memory
        }
    }
}

/// **Every card's cached open** ([`NativeContext::open`]), indexed by [`card_slot`]: one context a
/// card for the life of the process, so what the process holds over every card is read here.
static OPENED: [OnceLock<NativeContext>; discovery::Device::COUNT] =
    [const { OnceLock::new() }; discovery::Device::COUNT];

/// **Whether this process has opened a card yet** (and so its KFD): a card test that measures what
/// an idle stretch at the open does asks it first.
#[cfg(test)]
pub(crate) fn a_card_was_opened() -> bool {
    OPENED.iter().any(|context| context.get().is_some())
}

/// **The host memory KFD admitted for this process over every open card and has not freed**
/// ([`ResidentLedger::kfd_host_memory`]): what KFD's own system-memory account holds of this process,
/// a refused ALLOC never counted; and the page each acquired card's hold took
/// ([`CardHold::held_bytes`]), which KFD counts too and which no card's ledger carries.
pub(crate) fn kfd_host_memory_over_every_card() -> u64 {
    OPENED
        .iter()
        .filter_map(OnceLock::get)
        .map(|context| context.resident.kfd_host_memory())
        .fold(CardHold::held_bytes(), u64::saturating_add)
}

#[derive(Clone, Debug)]
pub struct NativeContext {
    kfd: Arc<File>,
    render: Arc<File>,
    _runtime: Arc<RuntimeGuard>,
    profile: TargetProfile,
    /// The software versions every number this process produces is stamped with, read off the
    /// machine that was probed. Provenance only (ADR-0030).
    host_stamp: HostStamp,
    /// The running kernel's UAPI header this process's ioctl layouts were checked against, `None`
    /// on a machine that holds no header of its kernel.
    layouts: Option<uapi::header_layout::LayoutReport>,
    apertures: KfdProcessDeviceApertures,
    /// See [`ResidentLedger`]. `Arc` because the context is cloned into every buffer and into the
    /// cached open of this card, and all of them must add to one set of totals.
    ///
    /// **Per card, not per process.** Two cards open at once are two sets of totals: what is on one
    /// card is not on the other, and a placement reads its own card's ledger against its own card's
    /// `opened_with`.
    resident: Arc<ResidentLedger>,
    /// **What the card had free before this process allocated anything**, read once, here.
    ///
    /// It belongs to the context and not to an engine because the ledger it is compared against is
    /// this card's, and both are the context's. The engines read it after `DispatchRunner::open`,
    /// which by then had already taken the context-save area, the kernarg arena, the ring and the
    /// code object — some thirty-eight mebibytes that the ledger counted and the difference of the
    /// two card readings did not. The residue that comparison printed was that bias, and it was
    /// read as a fact about another client of the card.
    ///
    /// Sampled after the device is opened and before this process allocates, so
    /// `opened_with - available()` covers exactly what the ledger covers.
    opened_with: u64,
    /// **What other clients held of the card at the open**: KFD's free count less the card's own
    /// (`mem_info_vram_total - mem_info_vram_used`), read with [`Self::opened_with`]. What a reading
    /// waiting for this process's releases to reach the card allows for
    /// ([`crate::kernels::chunk::settle_card`]).
    opened_gap: u64,
    /// **This card's retention owner** (ADR-0032): where every dropped, partial or uncertain
    /// allocation of this card goes, and the card's queue-use records. Built once, from this
    /// context's own KFD descriptor, discovered `gpu_id` and ledger, and shared by every clone —
    /// including the cached open of the card, which holds it for the life of the process.
    retention: Arc<AllocationRetention>,
    /// **The card's one byte budget over every workspace loaded on it** (the memory plan's A12):
    /// each pool under the host's `P` of the card is an account of it, so a long request of one model
    /// takes the room an idle model has not mapped, and the card never maps past `P`. Per card, held
    /// by the cached open and shared by every clone; the budget lives while an account does, so a
    /// card whose last workspace went takes the next `P` afresh.
    ledger: tenta_cache::device_ledger::DeviceLedger,
    /// **The card's given-back pieces still waiting to be retired**, each with the account of
    /// [`Self::ledger`] it is charged to: credited by whichever workspace's map finds the budget short.
    parked_credits: crate::memory::ParkedCredits,
}

/// **One process, one KFD.** What this process holds once, whichever card the work runs on.
///
/// The kernel draws this line, not a preference: `/dev/kfd` is per process, `RUNTIME_ENABLE` is per
/// process, and `ACQUIRE_VM` is per process *and* card — a second acquire of a card this process
/// already holds is refused. So opening the second card cannot be opening the first card again with
/// another identity; it is a second view over this. That is what lets two cards be open at once,
/// which the engine needs before any of it can run on more than one.
#[derive(Debug)]
struct ProcessKfd {
    kfd: Arc<File>,
    runtime: Arc<RuntimeGuard>,
    /// The running kernel's UAPI header this process's ioctl layouts were checked against, `None`
    /// on a machine that holds none. A property of the host and not of a card: both cards are
    /// behind the same driver.
    layouts: Option<uapi::header_layout::LayoutReport>,
    /// One render node per card this machine has, indexed by [`card_slot`], acquired here so that
    /// no order of opening the cards can acquire one of them twice. A slot the machine has no
    /// card for holds nothing ([`discovery::Device::present`]).
    ///
    /// Sized off [`discovery::Device::COUNT`] rather than off a literal, so that this array, the
    /// per-card opens in [`NativeContext::open`] and [`discovery::Device::ALL`] cannot be three
    /// different lengths.
    render: [Option<Arc<File>>; discovery::Device::COUNT],
    /// The discovered `(gpu_id, drm_render_minor)` each card was acquired with, indexed like
    /// `render`. A context compares its own probe with this before it uses the render node.
    acquired: [Option<(u32, u32)>; discovery::Device::COUNT],
    /// **What holds each acquired card awake for the life of this process**, indexed like
    /// `render`: KFD's runtime power reference of the process on the card, taken by the page each
    /// [`CardHold`] allocates on the line after the card's `ACQUIRE_VM` and given back only when the
    /// driver destroys this process's KFD (see [`CardHold`]).
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "the holds are the driver's references, kept by name; the card tests read them"
        )
    )]
    holds: [Option<CardHold>; discovery::Device::COUNT],
}

/// Which of the frozen cards a device is, as an index into [`ProcessKfd::render`] and into the
/// per-card opens — or nothing, for a card that is not one of them.
///
/// **A lookup in the one list, not a second copy of it.** This was a hand-written match, on the
/// argument that a device open should not walk a two-element array. It is walked once per card per
/// process, beside several ioctls and a sysfs read, so the argument was worth nothing — and what it
/// cost was real: a card added to [`discovery::Device`] with an arm here and *not* to
/// [`discovery::Device::ALL`] compiled cleanly, took a slot past the end of both arrays, and
/// panicked out of bounds on the first open of that card. Nothing could catch that, including the
/// test written to, because everything that could look iterated `ALL`.
///
/// Now there is one list, and a card either is in it or has no slot at all.
fn card_slot(device: discovery::Device) -> Option<usize> {
    discovery::Device::ALL
        .iter()
        .position(|frozen| *frozen == device)
}

/// A discovery refusal, as an `io::Error` that keeps the kind it had.
///
/// `io::Error::other` would flatten every one of them to `ErrorKind::Other`, including the
/// `NotFound` a bare seat produces — which is the same flattening `ProcessKfd::shared` was fixed for
/// two functions later in this file. Keeping the kind here makes the whole open path consistent.
fn discovery_refusal(refusal: discovery::DiscoveryError) -> io::Error {
    let kind = refusal.io_kind();
    io::Error::new(kind, refusal.to_string())
}

/// The refusal a card gets that the process's KFD open did not acquire: the machine had no card
/// in its slot when the process opened.
fn not_acquired(device: discovery::Device) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "{device:?} ({}) is not a card this process acquired: this machine has {}",
            device.bdf(),
            discovery::Device::present().len()
        ),
    )
}

/// The refusal a card outside [`discovery::Device::ALL`] gets, instead of somebody else's slot.
fn not_a_frozen_card(device: discovery::Device) -> io::Error {
    io::Error::other(format!(
        "{device:?} ({}) is not one of the {} frozen cards this process acquires",
        device.bdf(),
        discovery::Device::COUNT
    ))
}

/// **How long every render node is held open before the first `ACQUIRE_VM`.** A mitigation of a
/// kernel-driver race, not a property of this backend (TF-P02-068, 2026-09-25,
/// `evidence/TF-P02-068/kv-in-host-fault-2026-09-25.md`).
///
/// Measured: with `ACQUIRE_VM` on the line after the render node's open, the driver's trap handler
/// page (`0x0000ffffffbf0000`) was **not mapped in most processes** (a vector load of it faults
/// `TCP`, `PERMISSION_FAULTS 0x3`); with 1 ms or more between the two it was mapped in every
/// process.
/// Nothing shows until a wave traps — a context save when another process shares the card, or a
/// memory violation — and then the handler's fetch faults (`SQC (inst)`), MES cannot remove the
/// queue and the card takes a `MODE1` reset.
///
/// Read from the driver's source, not observed: opening a render node queues DMA page-table jobs
/// for that file's address space (its root and the driver's sequence area just above the trap
/// area); `ACQUIRE_VM` switches the same address space to CPU page-table updates after a wait that
/// does not cover those jobs, and maps the handler in tables they may still clear. That needs the
/// driver's CPU-update mode, which it picks for compute address spaces on a card whose memory is
/// wholly visible to the host, as this one's is.
///
/// The measured window was under a millisecond; the margin is for a DMA engine that other clients
/// keep busy, and it is a margin, not a proof.
pub(crate) const RENDER_OPEN_SETTLE: std::time::Duration = std::time::Duration::from_millis(100);

/// **Every card's render node opened, then `settle` slept, then every card acquired.**
///
/// `open` probes, admits and opens card `i`; `acquire` takes its address space. An open that fails
/// returns before anything is acquired or slept; an acquire that fails returns with the cards
/// before it acquired, which the caller records through its own flag. The sleep is here, not in
/// the caller, so the tests below time it; that `ProcessKfd::open` passes
/// [`RENDER_OPEN_SETTLE`] and acquires nowhere else is held by a census of this file.
fn open_settle_acquire<N>(
    cards: usize,
    mut open: impl FnMut(usize) -> io::Result<N>,
    settle: std::time::Duration,
    mut acquire: impl FnMut(usize, &N) -> io::Result<()>,
) -> io::Result<Vec<N>> {
    let mut nodes = Vec::with_capacity(cards);
    for card in 0..cards {
        nodes.push(open(card)?);
    }
    std::thread::sleep(settle);
    for (card, node) in nodes.iter().enumerate() {
        acquire(card, node)?;
    }
    Ok(nodes)
}

impl ProcessKfd {
    /// The process's KFD, opened on first use and held for the life of the process.
    ///
    /// `probed` is the profile the caller has already made and admitted. Its kernel release and KFD
    /// version are properties of the host rather than of a card, so whichever card is opened first
    /// names them for the process, and every card is probed and admitted with them before it is
    /// acquired.
    fn shared(probed: &TargetProfile) -> io::Result<&'static Self> {
        // **A failure that got as far as acquiring a card is cached; one that did not is not.**
        //
        // After a successful `ACQUIRE_VM`, this process may hold that card's address space, and a
        // retry would then be refused by the kernel — reporting `EBUSY` in place of whatever
        // actually went wrong. Whether dropping the `/dev/kfd` descriptor releases the acquire is
        // *not* established here: it depends on when the kernel tears the KFD process down, and
        // that cannot be read off this tree. So the first cause is kept rather than a later one
        // guessed at.
        //
        // A failure before the first acquire — a missing header, a `/dev/kfd` that would not open,
        // a card that is not in the machine — took nothing, so it is not cached and a retry runs
        // the open again. Caching those too would have made a transient condition permanent for the
        // process on no argument at all.
        static PROCESS: OnceLock<Result<ProcessKfd, (io::ErrorKind, String)>> = OnceLock::new();
        // A `OnceLock` on its own would not do here: its initialiser cannot fail, and two threads
        // that both found the cell empty would both run `open` — where the second `ACQUIRE_VM` of a
        // card this process already holds is refused by the kernel. So the fallible open is
        // serialised, and the thread that waited finds the cell filled.
        static OPENING: Mutex<()> = Mutex::new(());
        fn answer(
            cell: &'static Result<ProcessKfd, (io::ErrorKind, String)>,
        ) -> io::Result<&'static ProcessKfd> {
            // The kind travels with the message. A caller that matched on `NotFound` for a bare
            // seat would otherwise have been handed `Other` for every refusal this cell holds.
            cell.as_ref().map_err(|(kind, refusal)| {
                io::Error::new(*kind, format!("this process's KFD did not open: {refusal}"))
            })
        }
        if let Some(process) = PROCESS.get() {
            return answer(process);
        }
        let _serialised = OPENING.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(process) = PROCESS.get() {
            return answer(process);
        }
        let mut acquired = false;
        match Self::open(probed, &mut acquired) {
            Ok(process) => {
                let _ = PROCESS.set(Ok(process));
                answer(PROCESS.get().expect("the KFD this thread just opened"))
            }
            Err(error) if acquired => {
                let _ = PROCESS.set(Err((error.kind(), error.to_string())));
                answer(
                    PROCESS
                        .get()
                        .expect("the refusal this thread just recorded"),
                )
            }
            Err(error) => Err(error),
        }
    }

    /// Opens the process's KFD, setting `acquired` as soon as one card's address space is taken.
    ///
    /// The flag is an out-parameter rather than part of the error because it is true of a *success*
    /// too, and because the caller needs it precisely when there is an error to look at.
    fn open(probed: &TargetProfile, acquired: &mut bool) -> io::Result<Self> {
        // The layouts first, and against the header the running kernel was built from rather than
        // inferred from a version string: one that disagrees refuses before this process opens or
        // acquires anything. A machine that holds no such header (no headers package, a
        // container) compares nothing and is served on the kernel's own answers (ADR-0030
        // amendment of 2026-11-29).
        let layouts = uapi::header_layout::verify_installed_layouts(
            probed.kernel_release.as_deref().unwrap_or(""),
        )
        .map_err(io::Error::other)?;
        let kfd = Arc::new(OpenOptions::new().read(true).write(true).open("/dev/kfd")?);
        // Every card is probed and admitted before it is acquired, and acquired with the numbers
        // this probe discovered: the render node and `gpu_id` are the ones sysfs reports for the
        // card's PCI address now, not remembered ones (ADR-0030 point 6). Every render node is
        // opened before the first acquire, and the opens are left to settle in between;
        // `RENDER_OPEN_SETTLE` says why. Each card is bound on the line after its acquire
        // ([`CardHold`]).
        //
        // **The cards are the ones this machine has** ([`discovery::Device::present`]): one or
        // two, wherever they sit. A machine with none is refused here by name, before any ioctl.
        let present = discovery::Device::present();
        if present.is_empty() {
            return Err(discovery_refusal(discovery::DiscoveryError::CardAbsent {
                second: false,
            }));
        }
        let mut holds = Vec::with_capacity(present.len());
        let opened = open_settle_acquire(
            present.len(),
            |card| {
                let device = *present
                    .get(card)
                    .ok_or_else(|| io::Error::other("a card past the machine's list"))?;
                let profile = discovery::probe_with(
                    probed.kernel_release.clone(),
                    probed.kfd_version,
                    device,
                )
                .map_err(discovery_refusal)?;
                discovery::validate(&profile, device).map_err(discovery_refusal)?;
                let node = Arc::new(
                    OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(format!("/dev/dri/renderD{}", profile.drm_render_minor))?,
                );
                Ok((node, (profile.gpu_id, profile.drm_render_minor)))
            },
            RENDER_OPEN_SETTLE,
            |_, (node, (gpu_id, _))| {
                let mut acquire = KfdIoctlAcquireVmArgs {
                    drm_fd: u32::try_from(node.as_raw_fd())
                        .map_err(|_| io::Error::other("negative render-node file descriptor"))?,
                    gpu_id: *gpu_id,
                };
                uapi::ioctl_mut(&kfd, uapi::ACQUIRE_VM, &mut acquire)?;
                *acquired = true;
                // **The card is bound at once, inside its autosuspend.** A card left idle past it
                // here suspended with this address space set up and came back without the driver's
                // trap handler page (2026-11-20); the hold's page takes KFD's runtime power
                // reference of this process on the card until the process ends.
                holds.push(CardHold::bind(&kfd, *gpu_id)?);
                Ok(())
            },
        )?;
        // Every card of the list was opened, acquired and bound, or the loop returned its error.
        let mut render: [Option<Arc<File>>; discovery::Device::COUNT] =
            [const { None }; discovery::Device::COUNT];
        let mut numbers: [Option<(u32, u32)>; discovery::Device::COUNT] =
            [None; discovery::Device::COUNT];
        let mut held: [Option<CardHold>; discovery::Device::COUNT] =
            [None; discovery::Device::COUNT];
        if opened.len() != present.len() || holds.len() != present.len() {
            return Err(io::Error::other(format!(
                "the acquire loop bound fewer than the {} cards of this machine",
                present.len()
            )));
        }
        for ((device, (node, discovered)), hold) in present.iter().zip(opened).zip(holds) {
            let slot = card_slot(*device).ok_or_else(|| not_a_frozen_card(*device))?;
            render[slot] = Some(node);
            numbers[slot] = Some(discovered);
            held[slot] = Some(hold);
        }
        let mut runtime = KfdIoctlRuntimeEnableArgs {
            r_debug: 0,
            mode_mask: 1,
            capabilities_mask: 0,
        };
        uapi::ioctl_mut(&kfd, uapi::RUNTIME_ENABLE, &mut runtime)?;
        let runtime = Arc::new(RuntimeGuard {
            kfd: Arc::clone(&kfd),
        });
        Ok(Self {
            kfd,
            runtime,
            layouts,
            render,
            acquired: numbers,
            holds: held,
        })
    }
}

thread_local! {
    /// The card a thread opens as its primary one, when it was given one.
    static THREAD_CARD: std::cell::Cell<Option<discovery::Device>> = const { std::cell::Cell::new(None) };
}

impl NativeContext {
    /// The card the host selected ([`discovery::Device::selected`], the first unless it named
    /// another) — or the card this thread was given by [`Self::with_card`].
    pub fn open_primary() -> io::Result<Self> {
        if let Some(device) = THREAD_CARD.with(std::cell::Cell::get) {
            return Self::open(device);
        }
        Self::open(discovery::Device::selected())
    }

    /// **Runs `body` with `device` as this thread's primary card.** Two engines of one process, one
    /// a card (tensor-parallel decode), are each cut on their own thread inside this, so neither
    /// opens the selected card. The setting ends with `body`; other threads are not touched.
    pub fn with_card<R>(device: discovery::Device, body: impl FnOnce() -> R) -> R {
        let before = THREAD_CARD.with(|cell| cell.replace(Some(device)));
        let answer = body();
        THREAD_CARD.with(|cell| cell.set(before));
        answer
    }

    /// **A named card — and the other one as well, if it is asked for.**
    ///
    /// One open per card, cached and cloned after that: the context is a handle over the process's
    /// KFD, its own render node, its own probe and admission, and its own ledger. Two of them can
    /// be alive at once, which is what a second card, and eventually a second backend, needs.
    ///
    /// It was one open for the whole process until now, so the first card to be opened was the only
    /// card this process could ever address, whatever it was later asked for.
    pub fn open(device: discovery::Device) -> io::Result<Self> {
        static OPENING: Mutex<()> = Mutex::new(());
        let cached = &OPENED[card_slot(device).ok_or_else(|| not_a_frozen_card(device))?];
        if let Some(context) = cached.get() {
            return Ok(context.clone());
        }
        // Serialised for the same reason `ProcessKfd::shared` is, and with the reading of
        // `opened_with` besides: two threads opening one card would take two readings of what the
        // card had free, and the one that lost the race would have taken the wrong one.
        let _serialised = OPENING.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(context) = cached.get() {
            return Ok(context.clone());
        }
        let context = Self::open_uncached(device)?;
        let _ = cached.set(context);
        Ok(cached
            .get()
            .expect("the card this thread just opened")
            .clone())
    }

    fn open_uncached(device: discovery::Device) -> io::Result<Self> {
        let profile = discovery::probe(device).map_err(discovery_refusal)?;
        // The start-up gate: the card at the selected PCI address, its vendor/device ID and gfx
        // target, its render node's ownership and the KFD major of the running driver's
        // `GET_VERSION`. Software versions and kernel-assigned numbers are not compared (ADR-0030).
        //
        // **Before `ProcessKfd::shared`, and that ordering is the gate.** Between 2026-09-13's two
        // commits it ran *after* two `ACQUIRE_VM`s and `RUNTIME_ENABLE`, because the process-wide
        // open had been hoisted above it; a wrong card or a declared KFD ABI break must refuse
        // before any ioctl is sent to it.
        discovery::validate(&profile, device).map_err(discovery_refusal)?;
        let host_stamp = HostStamp::of(&profile);
        let process = ProcessKfd::shared(&profile)?;
        let slot = card_slot(device).ok_or_else(|| not_a_frozen_card(device))?;
        // The process acquired this card with the numbers its own probe discovered, possibly
        // earlier. A card the driver renumbered in between is refused rather than addressed through
        // a render node or `gpu_id` that is no longer its own.
        let discovered = (profile.gpu_id, profile.drm_render_minor);
        let (Some(acquired), Some(render)) = (
            process.acquired.get(slot).copied().flatten(),
            process.render.get(slot).and_then(Option::as_ref),
        ) else {
            return Err(not_acquired(device));
        };
        if acquired != discovered {
            return Err(io::Error::other(format!(
                "the card {} was acquired as gpu_id {} on renderD{} and is now reported as gpu_id {} \
                 on renderD{}",
                device.bdf(),
                acquired.0,
                acquired.1,
                discovered.0,
                discovered.1
            )));
        }
        let apertures = query_apertures(&process.kfd, profile.gpu_id)?;
        let resident = Arc::<ResidentLedger>::default();
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        // **every record the card's owner holds is charged to a class of the card's one ledger**
        // (ADR-0069 step 2a)
        let retention = Arc::new(AllocationRetention::on_ledger(
            Arc::clone(&process.kfd),
            profile.gpu_id,
            Arc::clone(&resident),
            &ledger,
        ));
        Self {
            kfd: Arc::clone(&process.kfd),
            render: Arc::clone(render),
            _runtime: Arc::clone(&process.runtime),
            profile,
            host_stamp,
            resident,
            retention,
            ledger,
            parked_credits: crate::memory::ParkedCredits::default(),
            // Replaced immediately below, before this process allocates anything. The reading needs
            // the assembled context, so it cannot be made in this literal.
            opened_with: 0,
            opened_gap: 0,
            layouts: process.layouts.clone(),
            apertures,
        }
        .sampling_what_the_card_had()
    }

    /// **Reads what the card had free before this process allocated anything.**
    ///
    /// Called on the freshly assembled context, which is the last moment at which that sentence is
    /// true: the queues, the kernarg arena and the code object are allocated through this context
    /// afterwards, and the ledger counts them. The engines used to take this reading after
    /// `DispatchRunner::open` instead, so some thirty-eight mebibytes were inside the ledger and
    /// outside the difference of the two card readings — a bias the placement line printed as a
    /// residue and the prose read as another client of the card moving.
    fn sampling_what_the_card_had(mut self) -> io::Result<Self> {
        let memory = self.device_memory()?;
        self.opened_with = memory.available();
        self.opened_gap = memory
            .card_free
            .map_or(0, |card| memory.kfd_available.saturating_sub(card));
        Ok(self)
    }

    pub(crate) fn kfd(&self) -> &File {
        &self.kfd
    }

    pub(crate) fn render(&self) -> &File {
        &self.render
    }

    pub const fn gpu_id(&self) -> u32 {
        self.profile.gpu_id
    }

    /// **What holds this card awake while this process runs** ([`CardHold`]): the page bound on
    /// the line after the card's `ACQUIRE_VM`, every acquired card's at the process's KFD open.
    #[cfg(test)]
    pub(crate) fn card_hold(&self) -> io::Result<CardHold> {
        let slot = discovery::Device::ALL
            .iter()
            .position(|device| device.bdf() == self.profile.bdf)
            .ok_or_else(|| io::Error::other("a context of no frozen card"))?;
        ProcessKfd::shared(&self.profile)?
            .holds
            .get(slot)
            .copied()
            .flatten()
            .ok_or_else(|| io::Error::other("a context of a card the process did not acquire"))
    }

    /// The gfx target the card was admitted with: what a tensor-parallel group compares, since its
    /// cards run one program a family (ADR-0049, ruling O5).
    #[must_use]
    pub const fn gfx_target_version(&self) -> u32 {
        self.profile.gfx_target_version
    }

    /// What this process has put on the card and in host memory, counted as it was allocated.
    #[must_use]
    pub fn resident(&self) -> &ResidentLedger {
        &self.resident
    }

    /// **The card's one byte budget** every workspace under the host's `P` draws its maps from (the
    /// memory plan's A12).
    #[must_use]
    pub(crate) const fn device_ledger(&self) -> &tenta_cache::device_ledger::DeviceLedger {
        &self.ledger
    }

    /// The card's given-back pieces still waiting to be retired (the memory plan's A12).
    #[must_use]
    pub(crate) const fn parked_credits(&self) -> &crate::memory::ParkedCredits {
        &self.parked_credits
    }

    /// **What the card's `Weights`, `Fixed` and `Ordinary` accounts hold now** (ADR-0069 step 2a):
    /// every card record of this process, granule-charged, by the class it is held as, until it
    /// retires; a pool's pieces and the graph class are their own accounts'.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn class_backed(&self) -> crate::memory::retention::ClassBacked {
        self.retention.class_backed()
    }

    /// What the card had free before this process allocated anything.
    #[must_use]
    pub const fn opened_with(&self) -> u64 {
        self.opened_with
    }

    /// What other clients held of the card at the open ([`Self::opened_gap`]'s field).
    #[must_use]
    pub const fn opened_gap(&self) -> u64 {
        self.opened_gap
    }

    /// This card's retention owner. Crate-private: nothing outside the crate can drain it.
    pub(crate) const fn retention(&self) -> &Arc<AllocationRetention> {
        &self.retention
    }

    /// **What this card's retention owner holds, and whether it is retiring**, read under its lock.
    /// Read-only; there is no public drain (ADR-0032).
    #[must_use]
    pub fn retention_report(&self) -> RetentionReport {
        self.retention.report()
    }

    /// **How much device memory is left on this card, read two ways.** See [`DeviceMemory`].
    pub fn device_memory(&self) -> io::Result<DeviceMemory> {
        let mut arguments = KfdIoctlGetAvailableMemoryArgs {
            available: 0,
            gpu_id: self.gpu_id(),
            pad: 0,
        };
        uapi::ioctl_mut(self.kfd(), uapi::AVAILABLE_MEMORY, &mut arguments)?;
        let card = format!(
            "/sys/class/drm/renderD{}/device",
            self.profile.drm_render_minor
        );
        let read = |name: &str| {
            std::fs::read_to_string(format!("{card}/{name}"))
                .ok()
                .and_then(|text| text.trim().parse::<u64>().ok())
        };
        Ok(DeviceMemory {
            kfd_available: arguments.available,
            card_free: card_free(read("mem_info_vram_total"), read("mem_info_vram_used")),
        })
    }

    /// **The card's own memory and the host memory it can be given, as totals and what is in use**
    /// — `mem_info_vram_total`, `mem_info_gtt_total` and `mem_info_gtt_used` from the card's sysfs
    /// directory, each `None` when the driver does not expose it.
    ///
    /// What the placement report's two tiers are read from (ADR-0039), beside [`Self::device_memory`]
    /// for what the card has free. A figure the driver does not expose is reported as absent, and
    /// the report that needs it refuses rather than inventing one.
    #[must_use]
    pub(crate) fn memory_totals(&self) -> MemoryTotals {
        let card = format!(
            "/sys/class/drm/renderD{}/device",
            self.profile.drm_render_minor
        );
        let read = |name: &str| {
            std::fs::read_to_string(format!("{card}/{name}"))
                .ok()
                .and_then(|text| text.trim().parse::<u64>().ok())
        };
        MemoryTotals {
            device_total: read("mem_info_vram_total"),
            host_total: read("mem_info_gtt_total"),
            host_used: read("mem_info_gtt_used"),
        }
    }

    /// The software versions every number this process produces is stamped with.
    ///
    /// Observed provenance: `kernel_release`, `kfd_ioctl_minor` and `gpu_firmware` are what this
    /// machine reported at start-up. A consumer about to publish a number hands these to
    /// `tenta_telemetry::HostEnvironment::new`; nothing gates on them (ADR-0030).
    #[must_use]
    pub const fn host_stamp(&self) -> &HostStamp {
        &self.host_stamp
    }

    /// The running kernel's UAPI header this process's ioctl layouts were compared against, and
    /// how much of them was compared; `None` on a machine that holds no header of its kernel.
    #[must_use]
    pub const fn uapi_layouts(&self) -> Option<&uapi::header_layout::LayoutReport> {
        self.layouts.as_ref()
    }

    pub const fn profile(&self) -> &TargetProfile {
        &self.profile
    }

    pub const fn apertures(&self) -> &KfdProcessDeviceApertures {
        &self.apertures
    }
}

#[derive(Debug)]
struct RuntimeGuard {
    kfd: Arc<File>,
}

impl Drop for RuntimeGuard {
    fn drop(&mut self) {
        let mut runtime = KfdIoctlRuntimeEnableArgs {
            r_debug: 0,
            mode_mask: 0,
            capabilities_mask: 0,
        };
        let _ = uapi::ioctl_mut(&self.kfd, uapi::RUNTIME_ENABLE, &mut runtime);
    }
}

fn query_apertures(kfd: &File, gpu_id: u32) -> io::Result<KfdProcessDeviceApertures> {
    let mut query = KfdIoctlGetProcessAperturesArgs::default();
    uapi::ioctl_mut(kfd, uapi::GET_PROCESS_APERTURES_NEW, &mut query)?;
    if query.num_of_nodes == 0 || query.num_of_nodes > 64 {
        return Err(io::Error::other("invalid number of KFD apertures"));
    }
    let mut entries = vec![KfdProcessDeviceApertures::default(); query.num_of_nodes as usize];
    query.apertures_ptr = entries.as_mut_ptr() as u64;
    uapi::ioctl_mut(kfd, uapi::GET_PROCESS_APERTURES_NEW, &mut query)?;
    entries
        .into_iter()
        .take(query.num_of_nodes as usize)
        .find(|entry| entry.gpu_id == gpu_id)
        .ok_or_else(|| io::Error::other(format!("apertures for gpu_id {gpu_id} are missing")))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::io;
    use std::time::{Duration, Instant};

    /// **Every render node is open before the settle, and the settle is slept before any acquire.**
    ///
    /// The fault `super::RENDER_OPEN_SETTLE` prevents is a race between a card's open and its
    /// acquire, so no acquire may come before every open plus the settle.
    ///
    /// **Mutation.** Acquire inside the open loop, skip or shorten the sleep, or sleep after the
    /// acquires: this fails.
    #[test]
    fn every_render_node_is_opened_and_settled_before_the_first_acquire() {
        let settle = Duration::from_millis(30);
        let steps = RefCell::new(Vec::new());
        let nodes = super::open_settle_acquire(
            2,
            |card| {
                steps
                    .borrow_mut()
                    .push((format!("open {card}"), Instant::now()));
                Ok(card * 10)
            },
            settle,
            |card, node| {
                steps
                    .borrow_mut()
                    .push((format!("acquire {card} node {node}"), Instant::now()));
                Ok(())
            },
        )
        .expect("nothing refused");
        assert_eq!(nodes, vec![0, 10]);
        let steps = steps.into_inner();
        let names: Vec<&str> = steps.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            ["open 0", "open 1", "acquire 0 node 0", "acquire 1 node 10"]
        );
        assert!(
            steps[2].1.duration_since(steps[1].1) >= settle,
            "the first acquire came before the settle had passed"
        );
    }

    /// **A refused open acquires nothing and does not wait; a refused acquire stops the rest.**
    ///
    /// **Mutation.** Sleep or acquire before every open has succeeded, or go on acquiring after a
    /// refusal: this fails.
    #[test]
    fn a_refusal_stops_the_sequence_where_it_happens() {
        let steps = RefCell::new(Vec::new());
        let started = Instant::now();
        let refused = super::open_settle_acquire(
            2,
            |card| {
                steps.borrow_mut().push(format!("open {card}"));
                if card == 1 {
                    Err(io::Error::other("no render node"))
                } else {
                    Ok(card)
                }
            },
            Duration::from_secs(60),
            |card, _| {
                steps.borrow_mut().push(format!("acquire {card}"));
                Ok(())
            },
        );
        assert_eq!(
            refused.expect_err("an open refused").to_string(),
            "no render node"
        );
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "a refused open slept"
        );
        assert_eq!(steps.replace(Vec::new()), ["open 0", "open 1"]);

        let refused = super::open_settle_acquire(
            2,
            |card| {
                steps.borrow_mut().push(format!("open {card}"));
                Ok(card)
            },
            Duration::ZERO,
            |card, _| {
                steps.borrow_mut().push(format!("acquire {card}"));
                if card == 0 {
                    Err(io::Error::other("busy"))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(refused.expect_err("an acquire refused").to_string(), "busy");
        assert_eq!(steps.into_inner(), ["open 0", "open 1", "acquire 0"]);
    }

    /// **The process acquires in one place, after the settle, with the production margin.**
    ///
    /// A census of this file's production text: exactly one `ACQUIRE_VM` ioctl, inside the
    /// `open_settle_acquire` call of `ProcessKfd::open`, after the argument that passes
    /// `RENDER_OPEN_SETTLE`; and the margin is at least 50 ms, fifty times the 1 ms gap that
    /// mapped the handler in every process measured.
    ///
    /// **And every card is bound on the line after its acquire**: one `CardHold::bind`, inside the
    /// same closure as the `ACQUIRE_VM`, after it and before the next statement could wait
    /// (`evidence/TF-P02-104/amd-card1-fault-20261120.md`: a card left past its autosuspend between
    /// the two came back without the driver's trap handler page).
    ///
    /// **Mutation.** Put the old per-card loop back, pass a zero or literal settle, add a second
    /// acquire site, or shorten the settle below 50 ms; bind outside the acquire closure, before
    /// the acquire, after a statement that could wait, or in a second place of the crate: this
    /// fails.
    #[test]
    fn the_process_acquires_only_after_the_production_settle() {
        let source = include_str!("mod.rs");
        let production = &source[..source
            .find("#[cfg(test)]\nmod tests {")
            .expect("the test module")];
        assert_eq!(production.matches("uapi::ACQUIRE_VM").count(), 1);
        let call = production
            .find("let opened = open_settle_acquire(")
            .expect("ProcessKfd::open calls open_settle_acquire");
        let settle = call
            + production[call..]
                .find("            RENDER_OPEN_SETTLE,\n")
                .expect("the call passes RENDER_OPEN_SETTLE");
        let acquire = production.find("uapi::ACQUIRE_VM").expect("the acquire");
        let end = call
            + production[call..]
                .find("\n        )?;")
                .expect("the end of the call");
        assert!(call < settle && settle < acquire && acquire < end);
        assert!(super::RENDER_OPEN_SETTLE >= Duration::from_millis(50));
        // spelt in two pieces, so the census does not count itself
        let call = concat!("CardHold", "::bind(");
        assert_eq!(production.matches(call).count(), 1);
        let bind = production.find(call).expect("the bind");
        assert!(
            acquire < bind && bind < end,
            "the bind is inside the acquire"
        );
        // nothing that could wait between the two: the acquire's own line, the flag, comments,
        // and the bind's own `holds.push(`
        let mut lines = production[acquire..bind].lines();
        assert_eq!(
            lines.next().map(str::trim),
            Some("uapi::ACQUIRE_VM, &mut acquire)?;"),
            "the acquire's own line"
        );
        let lines: Vec<&str> = lines.map(str::trim).collect();
        let (last, middle) = lines.split_last().expect("the bind's own line");
        assert_eq!(*last, "holds.push(", "the bind's own line");
        for line in middle {
            assert!(
                line.is_empty() || line.starts_with("//") || *line == "*acquired = true;",
                "only the flag and comments stand between the acquire and the bind: `{line}`"
            );
        }
        // and the bind is called nowhere else in the crate
        let calls: usize = crate::uapi::tests::crate_sources()
            .iter()
            .map(|(_, text)| text.matches(call).count())
            .sum();
        assert_eq!(calls, 1, "one bind site in the crate");
    }

    /// **No two frozen cards share a slot.**
    ///
    /// That is all this checks, and the whole of what is left to check. A slot is a *position* in
    /// [`super::discovery::Device::ALL`], which is also what sizes the render nodes and the per-card
    /// opens, so "the slot is in range" and "every slot belongs to a card" are true by construction
    /// — as is "a card outside the list has none", which is why `super::card_slot` answers `Option`
    /// and `NativeContext::open` refuses on `None`. A duplicate is the one thing the shape does not
    /// rule out, and a duplicate means one card handed another's context.
    ///
    /// **Mutation.** Put a card in `ALL` twice: this fails.
    #[test]
    fn no_two_cards_share_a_slot() {
        let mut filled = [false; super::discovery::Device::COUNT];
        for device in super::discovery::Device::ALL {
            let slot = super::card_slot(device).expect("a card of the list has a position in it");
            assert!(
                !filled[slot],
                "{device:?} shares slot {slot} with a card acquired before it"
            );
            filled[slot] = true;
        }
    }

    /// **The card's own counter is its total less what its clients use, and absent when either is.**
    ///
    /// The other half of this test — that what an allocation may count on is the smaller of this
    /// and KFD's figure — moved with `DeviceMemory::available` to `tenta-placement`
    /// (`the_memory_an_allocation_can_count_on_is_the_smaller_reading`, TF-P02-068 slice S2).
    ///
    /// **Mutation.** Subtract the wrong way round, stop saturating, or answer a figure when one of
    /// the two counters was not read: this fails.
    #[test]
    fn the_cards_own_counter_is_its_total_less_what_its_clients_use() {
        assert_eq!(super::card_free(Some(10), Some(3)), Some(7));
        assert_eq!(super::card_free(Some(3), Some(10)), Some(0));
        assert_eq!(super::card_free(None, Some(3)), None);
        assert_eq!(super::card_free(Some(10), None), None);
    }
}
