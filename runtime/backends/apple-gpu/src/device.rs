// =============================================================================
// File: device.rs
// Description: The Metal device, its identity, the one allocation path, run-time libraries and the queue.
// Example: let device = MetalDevice::open_default()?; let buffer = device.allocate(4096)?
// =============================================================================

use std::sync::{Arc, Mutex, PoisonError};

use crate::error::MetalError;
use crate::ffi;
pub use crate::platform::HeldAs;

/// Buffer slots of a compute encoder (`setBuffer:offset:atIndex:` accepts 0 to 30).
const MAX_ARGUMENTS: usize = 31;
/// The `setBytes:length:atIndex:` limit.
const MAX_INLINE_BYTES: usize = 4096;
/// `MTLGPUFamilyApple1`; family N is this plus N minus one.
const GPU_FAMILY_APPLE1: isize = 1001;
/// The oldest GPU this backend serves: Apple7 is the M1 and the A14, so the A16 of the iPhone 14 Pro
/// (Apple8) and every later Mac and iPhone are inside it. Every kernel must therefore run without
/// bfloat arithmetic and without the matrix units of Apple10; faster paths for newer families are
/// additions chosen by family, never the only path.
pub const MINIMUM_APPLE_FAMILY: u32 = 7;
/// The highest Apple family probed. A device newer than this reports this, which is a floor.
const HIGHEST_PROBED_APPLE_FAMILY: u32 = 12;

/// What the device says about itself, read once when it is opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalIdentity {
    pub name: String,
    /// `registryID`: stable for the device across processes until reboot.
    pub registry_id: u64,
    /// The highest `MTLGPUFamilyAppleN` the device supports, or `None` for a non-Apple GPU.
    pub apple_family: Option<u32>,
    pub unified_memory: bool,
    pub recommended_working_set_bytes: u64,
    pub max_buffer_bytes: usize,
    pub max_threadgroup_memory_bytes: usize,
    /// The GPU cores the registry publishes for the device, or `None` where it publishes none.
    pub gpu_cores: Option<u32>,
}

/// Every buffer made on one device and not yet dropped, read and changed as one value.
#[derive(Default)]
struct Ledger(Mutex<LedgerTotals>, std::sync::atomic::AtomicU64);

impl Ledger {
    fn totals(&self) -> LedgerTotals {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The buffers ever made on the device in this process (a dropped one stays counted).
    fn made(&self) -> u64 {
        self.1.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn change(&self, change: impl FnOnce(&mut LedgerTotals)) {
        change(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner));
    }
}

/// One ledger per device for the whole process, keyed by `registryID`. Metal answers the same
/// device to every opener, and its allocation counter is the device's, so a ledger per opener
/// would not be comparable with it.
static LEDGERS: Mutex<Vec<(u64, Arc<Ledger>)>> = Mutex::new(Vec::new());

fn ledger_of(registry_id: u64) -> Arc<Ledger> {
    let mut ledgers = LEDGERS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, ledger)) = ledgers.iter().find(|(id, _)| *id == registry_id) {
        return Arc::clone(ledger);
    }
    let ledger = Arc::new(Ledger::default());
    ledgers.push((registry_id, Arc::clone(&ledger)));
    ledger
}

/// **One byte budget per device for the whole process**, keyed by `registryID` as [`LEDGERS`] is: the host opens the device
/// once a model it loads (each source row its own backend and opening), and every workspace under `OneBudget(P)` on the device
/// must draw from one `P` (the memory plan's A12). The handle holds no budget while no account is alive, so a device whose
/// workspaces are all gone starts clean.
static BUDGET_LEDGERS: Mutex<Vec<(u64, Arc<DeviceAccounts>)>> = Mutex::new(Vec::new());

fn accounts_of(identity: &MetalIdentity, device: ffi::MtlDevice) -> Arc<DeviceAccounts> {
    let registry_id = identity.registry_id;
    let mut ledgers = BUDGET_LEDGERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some((_, accounts)) = ledgers.iter().find(|(id, _)| *id == registry_id) {
        return Arc::clone(accounts);
    }
    let accounts = Arc::new(DeviceAccounts::new(identity, device));
    ledgers.push((registry_id, Arc::clone(&accounts)));
    accounts
}

/// **The device's one ledger and its class accounts** (ADR-0069 step 2a): one a registry id for the whole process. The
/// class accounts are the device's own (its records name the models), every one-budget workspace opens its `Pool`
/// account of the same ledger, and a buffer is charged where it is allocated ([`MetalDevice::allocate_as`]), in the
/// whole pages it is allocated in (the accounts' granule is one byte).
pub(crate) struct DeviceAccounts {
    ledger: tenta_cache::device_ledger::DeviceLedger,
    weights: tenta_cache::device_ledger::Account,
    fixed: tenta_cache::device_ledger::Account,
    graph: tenta_cache::device_ledger::Account,
    ordinary: tenta_cache::device_ledger::Account,
    room: Arc<MetalRoom>,
    /// The baseline of the device's reported free figure ([`MetalDevice::report_baseline`]), taken once.
    report_baseline: std::sync::OnceLock<u64>,
}

/// A promise of a class of the device's ledger ([`MetalDevice::promise`]): what is left of it is given back when
/// it is dropped.
pub struct ClassPromise {
    holding: HeldAs,
    /// What the ledger still holds for it: the grant it was made with, less what buffers took, and any top-up.
    grants: Vec<tenta_cache::one_budget::Grant>,
    accounts: Arc<DeviceAccounts>,
}

impl ClassPromise {
    /// `pages` taken off the promise for a buffer, or `None` where no grant of it holds that many.
    fn take(&mut self, pages: u64) -> Option<tenta_cache::one_budget::Grant> {
        let at = self
            .grants
            .iter()
            .position(|grant| grant.bytes() >= pages)?;
        if self.grants.get(at)?.bytes() == pages {
            return Some(self.grants.swap_remove(at));
        }
        self.grants.get_mut(at)?.split(pages)
    }

    /// **Promises `bytes` more** (buffers taken off the promise and then dropped went back to the class, not to the
    /// promise): answers whether the ledger gave them; nothing is taken when it does not.
    pub fn top_up(&mut self, bytes: u64) -> bool {
        let Some(account) = self.accounts.account(self.holding) else {
            return true;
        };
        match account.request(bytes) {
            Ok(grant) => {
                self.grants.push(grant);
                true
            }
            Err(_) => false,
        }
    }
}

impl ClassPromise {
    /// What the ledger still holds for the promise.
    #[cfg(test)]
    pub(crate) fn left(&self) -> u64 {
        self.grants
            .iter()
            .map(tenta_cache::one_budget::Grant::bytes)
            .sum()
    }
}

impl Drop for ClassPromise {
    fn drop(&mut self) {
        if let Some(account) = self.accounts.account(self.holding) {
            for grant in self.grants.drain(..) {
                account.cancelled(grant);
            }
        }
    }
}

/// **The cap of the device's graph account: none** (the ADR-0047 amendment of 2026-12-01 retired the
/// 4 GiB figure). The account counts the weights spans plus `seats x arena` of every live graph load,
/// page-charged, on the device's one ledger; the host's graph account holds the graphs to the
/// device's room under `--vram` before a begin, and a load past the device's whole memory is refused
/// by [`crate::graph_host::never_held`].
pub(crate) const APPLE_GRAPH_ACCOUNT_UNCAPPED: u64 = u64::MAX;

/// **The baseline of the device's reported free figure** ([`MetalDevice::report_baseline`]): what the device can
/// give, what its ledger has backed put back, and the reserve the report names, never past the device's total.
pub(crate) const fn baseline_of(can_give: u64, backed: u64, headroom: u64, total: u64) -> u64 {
    let baseline = can_give.saturating_add(backed).saturating_add(headroom);
    if baseline > total { total } else { baseline }
}

/// The owner the device's class accounts name: the device itself.
const DEVICE_OWNER: tenta_cache::device_ledger::OwnerKey = tenta_cache::device_ledger::OwnerKey(0);

/// **The device's live room** ([`tenta_cache::device_ledger::RoomSource`], ADR-0069 step 2a): what it can still
/// give now, read at every decision of its ledger. The device's own figure (its recommended working set less what is
/// allocated through it) and, on the one unified memory, never more than the operating system's room for a new
/// allocation ([`crate::placement::reclaimable_room`]), which is where another process's memory shows. macOS does not
/// refuse a shared buffer past either, it compresses or swaps, so a buffer that was made proves nothing: the ledger
/// holds every request to this figure before the buffer is made (`RoomRule::BeforeMap`).
struct MetalRoom {
    device: ffi::MtlDevice,
    working_set: u64,
    /// The operating system's room as last read and when ([`Self::system`]).
    system: Mutex<Option<(std::time::Instant, Option<u64>)>>,
    /// **The room the device's report leaves** ([`MetalDevice::report_baseline`]), once a report was asked: the
    /// baseline less the reserve the report names beside it, and the ledger whose backing comes off it.
    reported: std::sync::OnceLock<(u64, tenta_cache::device_ledger::DeviceLedger)>,
}

/// **Which figure an admission of the device was short of** ([`MetalDevice::short_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoomArm {
    /// What the device and the operating system can give now.
    Live,
    /// What the device's report says is free (the figure the host planned from), which the live room passes.
    Reported,
}

/// **How long one reading of the operating system's page counters stands** ([`MetalRoom::system`]). The device's own
/// counter is read at every decision (22 ns); the kernel's five counters cost 2.6 µs a reading, and a pass makes its
/// transient buffers in one burst (seven a decode step of the Qwen 3.5 0.8B, 0.5 % of the step at a reading each).
/// Within this window a burst shares one reading: the counters are not one snapshot of the kernel's in any case, and
/// a buffer just made has touched no page, so they do not show it yet either way.
const SYSTEM_ROOM_STANDS: std::time::Duration = std::time::Duration::from_micros(100);

/// **The bytes of files mapped into this process as no-copy Metal buffers now** (the key/value disk tier read in place,
/// `crate::kv_stream::MappedTier`): `currentAllocatedSize` counts a no-copy buffer's whole length, but its pages are the
/// file's, in the system's file cache, never the device's. Every read of the device's own count here is taken without
/// them ([`device_count`]).
pub(crate) static MAPPED_FILE_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// **The bytes two buffers over the same pages both count now** ([`MetalDevice::lengthened`]): from the longer buffer's
/// making until the shorter one has left the device.
static TWICE_COUNTED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One longer buffer's part of [`TWICE_COUNTED_BYTES`], taken out as it drops.
struct Twice(u64);

impl Twice {
    fn of(bytes: usize) -> Self {
        TWICE_COUNTED_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        Self(bytes as u64)
    }
}

impl Drop for Twice {
    fn drop(&mut self) {
        TWICE_COUNTED_BYTES.fetch_sub(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// **The device's own count of what is allocated through it, each page once and without the files mapped into it**
/// (`currentAllocatedSize` less [`MAPPED_FILE_BYTES`] and [`TWICE_COUNTED_BYTES`]): what the room, the ledger's checks and
/// the host's post-load holding read.
pub(crate) fn device_count(current_allocated: usize) -> u64 {
    [&MAPPED_FILE_BYTES, &TWICE_COUNTED_BYTES]
        .into_iter()
        .fold(current_allocated as u64, |count, not_held| {
            count.saturating_sub(not_held.load(std::sync::atomic::Ordering::Relaxed))
        })
}

impl MetalRoom {
    /// The device's own figure: its working set less what is allocated through it (the files mapped into it aside).
    fn own(&self) -> u64 {
        #[cfg(test)]
        if let Some(free) = refusals::reported_free() {
            return free;
        }
        self.working_set
            .saturating_sub(device_count(allocated_now(&self.device)))
    }
}

impl MetalRoom {
    /// The operating system's room for a new allocation ([`crate::placement::reclaimable_room`]), read from the
    /// kernel's counters unless a reading of the last [`SYSTEM_ROOM_STANDS`] stands; `None` where the kernel does not
    /// publish them.
    fn system(&self) -> Option<u64> {
        let now = std::time::Instant::now();
        let mut last = self.system.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, room)) = *last
            && now.saturating_duration_since(at) < SYSTEM_ROOM_STANDS
        {
            return room;
        }
        let room = crate::platform::os_page_counts()
            .zip(crate::platform::page_bytes())
            .and_then(|(counts, page)| crate::placement::reclaimable_room(&counts, page).ok());
        *last = Some((now, room));
        room
    }
}

impl MetalRoom {
    /// What the device and the operating system can give now.
    fn live(&self) -> u64 {
        let own = self.own();
        self.system().map_or(own, |room| own.min(room))
    }

    /// **What the device's report leaves**: its baseline less the reserve it names, less what the ledger has backed
    /// (the promises come off in the ledger, as off the live room); `None` until a report was asked.
    fn reported(&self) -> Option<u64> {
        self.reported
            .get()
            .map(|(limit, ledger)| limit.saturating_sub(ledger.backed()))
    }
}

/// **An admission is held to the smaller of the live room and the report** (the AMD coordinator's decision of
/// 2026-11-19, after the streamed fit that passed the host's carve): the report is what the host plans from, and a
/// device that takes more than it told the host was free breaks the host's ledger. The two part where the ledger backs
/// a buffer no page was touched in (the kernel's counters do not show it) and where another process gives memory back
/// after the baseline, which is then not usable: the report did not offer it either.
impl tenta_cache::device_ledger::RoomSource for MetalRoom {
    fn free_now(&self) -> u64 {
        let live = self.live();
        self.reported().map_or(live, |reported| live.min(reported))
    }
}

impl DeviceAccounts {
    fn new(identity: &MetalIdentity, device: ffi::MtlDevice) -> Self {
        use tenta_cache::device_ledger::{AccountClass, DeviceLedger, RoomRule};
        let max_buffer_bytes = identity.max_buffer_bytes as u64;
        let room = Arc::new(MetalRoom {
            device,
            working_set: identity.recommended_working_set_bytes,
            system: Mutex::new(None),
            reported: std::sync::OnceLock::new(),
        });
        let ledger = DeviceLedger::with_room(RoomRule::BeforeMap, Arc::clone(&room) as _);
        let open = |class| {
            ledger
                .open(DEVICE_OWNER, class, 1)
                .unwrap_or_else(|_| unreachable!("a class account never mismatches"))
        };
        Self {
            weights: open(AccountClass::Weights),
            fixed: open(AccountClass::Fixed),
            // one account a device, every backend of the process loads its graphs on it; no cap of its own (the
            // ADR-0047 amendment of 2026-12-01): the device's room holds it
            graph: open(AccountClass::Graph {
                cap: APPLE_GRAPH_ACCOUNT_UNCAPPED,
            }),
            // no bound of rows and the device's own largest buffer: what the memory API admitted before the ledger
            ordinary: open(AccountClass::Ordinary {
                rows: u32::MAX,
                most: max_buffer_bytes,
            }),
            ledger,
            room,
            report_baseline: std::sync::OnceLock::new(),
        }
    }

    /// The account of a class, or `None` for a buffer a `Pool` account holds.
    const fn account(&self, holding: HeldAs) -> Option<&tenta_cache::device_ledger::Account> {
        match holding {
            HeldAs::Weights => Some(&self.weights),
            HeldAs::Fixed => Some(&self.fixed),
            HeldAs::Graph => Some(&self.graph),
            HeldAs::Ordinary => Some(&self.ordinary),
            HeldAs::Pooled => None,
        }
    }
}

/// The ledger's totals at one instant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LedgerTotals {
    pub buffers: usize,
    /// Bytes asked for.
    pub requested_bytes: usize,
    /// Bytes Metal reports it took (`allocatedSize`), page-rounded.
    pub allocated_bytes: usize,
    /// Of them, the bytes of buffers a `Pool` account of the device's ledger holds ([`HeldAs::Pooled`]).
    pub pooled_bytes: usize,
}

/// One opened Metal device and its command queue.
pub struct MetalDevice {
    device: ffi::MtlDevice,
    queue: ffi::MtlQueue,
    identity: MetalIdentity,
    ledger: Arc<Ledger>,
    /// **The one byte budget every workspace on this device draws from** (the memory plan's A12,
    /// `evidence/TF-P02-104/shared-device-ledger-design-20261115.md`): each pool under `OneBudget(P)` is an account of it,
    /// so the bytes an idle model has not mapped are a busy one's to take. Every opening of the device in the process holds
    /// the same one ([`accounts_of`]).
    accounts: Arc<DeviceAccounts>,
    /// **The device's residency set** ([`ffi::MtlResidencySet`]), one a registry id for the process, attached to this
    /// opening's queue: every buffer made here is in it until it drops. `None` where the system has none.
    residency: Option<Arc<ffi::MtlResidencySet>>,
    /// **The device's keep-warm** ([`crate::keep_warm`]): every batch holds it busy while it runs, and this opening
    /// holds it open (it ticks only while an opening of the device is alive).
    keep_warm: Option<Arc<crate::keep_warm::KeepWarm>>,
    /// Whether a buffer grows in place here ([`Self::grows_in_place`]), once asked.
    growing: std::sync::OnceLock<bool>,
    _opened: Option<crate::keep_warm::DeviceOpening>,
}

impl Drop for MetalDevice {
    /// The residency set's removals of what this opening made are committed as it closes (a model's unload), not left
    /// to the next work of another opening; with no opening left, a buffer dropped later commits its removal at once.
    fn drop(&mut self) {
        if let Some(set) = &self.residency {
            set.closed();
        }
    }
}

/// Every device's residency set in the process, by `registryID` ([`residency_of`]).
static RESIDENCY_SETS: Mutex<Vec<(u64, Arc<ffi::MtlResidencySet>)>> = Mutex::new(Vec::new());

/// **The residency set of the device `identity` names**, made at its first opening, holding at most the device's
/// recommended working set; `None` where the system has none.
/// **`currentAllocatedSize` with no removal pending**: every residency set's removals are committed first, so a buffer
/// dropped since the last commit (whose retain waits for that commit, [`ffi::MtlResidencySet`]) is no longer counted.
/// Every read of the device's own count goes through here: a ledger charge leaves at the drop, and the room an admission
/// reads must leave with it, or a graph unloaded beside an open device would keep its bytes counted until the next
/// allocation, which a refused admission never reaches.
pub(crate) fn allocated_now(device: &ffi::MtlDevice) -> usize {
    let sets: Vec<Arc<ffi::MtlResidencySet>> = RESIDENCY_SETS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .map(|(_, set)| Arc::clone(set))
        .collect();
    for set in sets {
        set.commit_removals();
    }
    device.current_allocated_bytes()
}

fn residency_of(
    identity: &MetalIdentity,
    device: &ffi::MtlDevice,
) -> Option<Arc<ffi::MtlResidencySet>> {
    let mut sets = RESIDENCY_SETS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some((_, set)) = sets.iter().find(|(id, _)| *id == identity.registry_id) {
        return Some(Arc::clone(set));
    }
    let set = Arc::new(device.new_residency_set(identity.recommended_working_set_bytes)?);
    if crate::diagnostics::get().keep_warm {
        eprintln!(
            "tenta apple residency-set on capacity_bytes={} (--diagnostics apple-keep-warm)",
            identity.recommended_working_set_bytes
        );
    }
    sets.push((identity.registry_id, Arc::clone(&set)));
    Some(set)
}

impl MetalDevice {
    /// Opens the system default device, refusing a GPU older than [`MINIMUM_APPLE_FAMILY`].
    pub fn open_default() -> Result<Self, MetalError> {
        let device = ffi::MtlDevice::system_default().ok_or(MetalError::NoDevice)?;
        let queue = device.new_queue().ok_or(MetalError::NoQueue)?;
        let apple_family = (1..=HIGHEST_PROBED_APPLE_FAMILY)
            .rev()
            .find(|family| device.supports_family(GPU_FAMILY_APPLE1 + *family as isize - 1));
        match apple_family {
            Some(family) if family >= MINIMUM_APPLE_FAMILY => {}
            found => {
                return Err(MetalError::UnsupportedFamily {
                    found,
                    minimum: MINIMUM_APPLE_FAMILY,
                });
            }
        }
        let identity = MetalIdentity {
            name: device.name(),
            registry_id: device.registry_id(),
            apple_family,
            unified_memory: device.has_unified_memory(),
            recommended_working_set_bytes: device.recommended_working_set_bytes(),
            max_buffer_bytes: device.max_buffer_bytes(),
            max_threadgroup_memory_bytes: device.max_threadgroup_memory_bytes(),
            gpu_cores: crate::ffi::gpu_core_count(),
        };
        let ledger = ledger_of(identity.registry_id);
        let room_device = ffi::MtlDevice::system_default().ok_or(MetalError::NoDevice)?;
        let accounts = accounts_of(&identity, room_device);
        let residency = residency_of(&identity, &device).filter(|set| queue.add_residency_set(set));
        if let Some(set) = &residency {
            set.opened();
        }
        let keep_warm = crate::keep_warm::of(identity.registry_id, residency.as_ref());
        let opened = keep_warm.as_ref().map(crate::keep_warm::KeepWarm::open);
        Ok(Self {
            device,
            queue,
            identity,
            ledger,
            accounts,
            residency,
            keep_warm,
            growing: std::sync::OnceLock::new(),
            _opened: opened,
        })
    }

    /// Tests: this opening with a ledger and totals of its own, so what the test allocates is all they hold (the
    /// process's other tests allocate on the device's shared ones at the same time).
    #[cfg(test)]
    pub(crate) fn alone(mut self) -> Self {
        self.ledger = Arc::new(Ledger::default());
        if let Some(device) = ffi::MtlDevice::system_default() {
            self.accounts = Arc::new(DeviceAccounts::new(&self.identity, device));
        }
        self
    }

    /// **This device's one byte budget** (the memory plan's A12): every workspace under `OneBudget(P)` takes an account of it.
    pub fn budget_ledger(&self) -> &tenta_cache::device_ledger::DeviceLedger {
        &self.accounts.ledger
    }

    /// **What the device's ledger admits now**: what the device can still give ([`Self::can_give`]) less every
    /// promise of the ledger nothing backs yet (a pool's hold ahead, a pending grant, the control tables' charge). One
    /// figure for every admission of the device.
    pub fn room_now(&self) -> u64 {
        self.accounts
            .ledger
            .room_now()
            .unwrap_or_else(|| self.can_give())
    }

    /// **The baseline of the free figure the device reports** (ADR-0069 step 2a, slice (d)), taken once for the
    /// device's ledger, at the first asking in the process: what the device can give then ([`Self::can_give`]), with
    /// what the ledger had backed put back and `headroom` (the reserve the report names beside it) added, never past
    /// `total` (the working set the report answers as the device's total: a baseline past it would leave the first
    /// holdings unseen under the report's own bound). Every backend of the process reads one baseline, so the report
    /// moves between any two readings by exactly what the ledger's holdings moved, whichever backend asks.
    pub fn report_baseline(&self, headroom: u64, total: u64) -> u64 {
        let baseline = *self
            .accounts
            .report_baseline
            .get_or_init(|| baseline_of(self.can_give(), self.backed(), headroom, total));
        // from the first report on every admission is held to it too ([`MetalRoom`]'s rule)
        self.accounts.room.reported.get_or_init(|| {
            (
                baseline.saturating_sub(headroom),
                self.accounts.ledger.clone(),
            )
        });
        baseline
    }

    /// **`refusal` naming the figure it was short of**: a room refusal is the report's
    /// ([`crate::refusal::AppleRefusal::PastReportedFree`]) where the report leaves less than the live room
    /// ([`Self::short_of`]); every other refusal as it is.
    pub(crate) fn named(
        &self,
        refusal: crate::refusal::AppleRefusal,
    ) -> crate::refusal::AppleRefusal {
        match refusal {
            crate::refusal::AppleRefusal::OutOfDeviceMemory { charged, free }
                if self.short_of() == RoomArm::Reported =>
            {
                crate::refusal::AppleRefusal::PastReportedFree { charged, free }
            }
            other => other,
        }
    }

    /// Tests: what the device and the operating system can give now, whatever the report leaves.
    #[cfg(test)]
    pub(crate) fn live_room(&self) -> u64 {
        self.accounts.room.live()
    }

    /// **Which figure a request the device's room refused was short of**: the report where it leaves less than the
    /// live room, else the live room.
    pub(crate) fn short_of(&self) -> RoomArm {
        match self.accounts.room.reported() {
            Some(reported) if reported < self.accounts.room.live() => RoomArm::Reported,
            _ => RoomArm::Live,
        }
    }

    /// What the device's ledger has backed now, every class and every pool account.
    pub fn backed(&self) -> u64 {
        self.accounts.ledger.backed()
    }

    /// What the device's ledger holds promised and not backed now.
    pub fn promised(&self) -> u64 {
        self.accounts.ledger.promised()
    }

    /// **A promise of the device's fixed class that no buffer of the device backs** (host memory the device's own
    /// counter never shows, on the one unified memory): held to the device's room when it is made, it comes off the
    /// room every later request is held to, and goes back when it is dropped.
    ///
    /// # Errors
    /// The ledger's shortfall, with nothing taken, when the room does not hold it.
    pub fn promise_fixed(
        &self,
        bytes: u64,
    ) -> Result<ClassPromise, tenta_cache::one_budget::Shortfall> {
        self.promise(HeldAs::Fixed, bytes)
    }

    /// **A promise of `bytes` of a class**, held to the class's cap and the device's room when it is made, taken by
    /// the buffers made for it ([`Self::allocate_promised`]) and given back, what is left of it, when it is dropped.
    /// A promise of `Pooled` holds nothing: a `Pool` account promises its own.
    ///
    /// # Errors
    /// The ledger's shortfall, with nothing taken.
    pub fn promise(
        &self,
        holding: HeldAs,
        bytes: u64,
    ) -> Result<ClassPromise, tenta_cache::one_budget::Shortfall> {
        let grants = match self.accounts.account(holding) {
            Some(account) => vec![account.request(bytes)?],
            None => Vec::new(),
        };
        Ok(ClassPromise {
            holding,
            grants,
            accounts: Arc::clone(&self.accounts),
        })
    }

    /// **The process-once Metal library and pipelines are a holding of the device's fixed class** (`bytes`, what the
    /// device's own counter moved by when they were made): mapped and never given back, as the device never gives
    /// them back. The class asks the room as for any holding (the bytes are in the device's counter already, so a
    /// device with less than them still free leaves them unheld: the counter shows them either way).
    pub fn hold_library(&self, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if let Ok(grant) = self.accounts.fixed.request(bytes) {
            self.accounts.fixed.mapped(grant);
        }
    }

    /// **What each class of the device's ledger has backed now**, `(weights, fixed, graph, ordinary)`: with what the
    /// `Pool` accounts mapped, every buffer of the device in this process.
    pub fn class_backed(&self) -> (u64, u64, u64, u64) {
        let accounts = &self.accounts;
        (
            accounts.weights.own_mapped(),
            accounts.fixed.own_mapped(),
            accounts.graph.own_mapped(),
            accounts.ordinary.own_mapped(),
        )
    }

    pub fn identity(&self) -> &MetalIdentity {
        &self.identity
    }

    /// The device's own count of bytes allocated through it (`currentAllocatedSize`), which also
    /// covers what Metal allocates for queues, libraries and pipelines, without the files mapped into it
    /// ([`device_count`]).
    pub fn device_allocated_bytes(&self) -> usize {
        usize::try_from(device_count(allocated_now(&self.device))).unwrap_or(usize::MAX)
    }

    /// **The bytes the device can still give**: its recommended working set less what is allocated
    /// through it (`recommendedMaxWorkingSetSize` less `currentAllocatedSize`), the free-memory read
    /// a refused map lowers the pool's one budget to (the memory plan's 3.5).
    pub fn free_bytes(&self) -> u64 {
        self.accounts.room.own()
    }

    /// **What the device can still give now** (the room source of its ledger, [`MetalRoom`]): the stricter of
    /// [`Self::free_bytes`] and the operating system's room for a new allocation.
    pub fn can_give(&self) -> u64 {
        use tenta_cache::device_ledger::RoomSource as _;
        self.accounts.room.free_now()
    }

    /// **The buffers ever made on this device in this process**, a dropped one still counted: what a test reads before
    /// and after a stretch of work to hold it to no allocation (a decode step's working buffers are kept from pass to
    /// pass).
    pub fn buffers_made(&self) -> u64 {
        self.ledger.made()
    }

    /// The totals of every buffer of this device in this process, whoever opened it.
    pub fn ledger(&self) -> LedgerTotals {
        self.ledger.totals()
    }

    /// A zero-filled buffer of `bytes` in shared storage: one memory, visible to the CPU and the
    /// GPU. The only allocation path of this backend.
    ///
    /// The length is rounded up to whole pages. Metal places a buffer smaller than a page inside a
    /// pool it already counted, so its `allocatedSize` would be charged to the ledger without the
    /// device counter moving; whole pages make every buffer its own allocation, and the ledger and
    /// the device counter agree to the byte.
    pub fn allocate(&self, bytes: usize) -> Result<MetalBuffer, MetalError> {
        self.allocate_as(HeldAs::Fixed, bytes)
    }

    /// **A shared-storage buffer over `length` bytes of a file mapped at `at`** (page-aligned, no copy; the key/value
    /// disk tier read in place): counted in the ledger as a buffer of its requested bytes and no allocated byte, since
    /// its pages are the file's. The caller adds `length` to [`MAPPED_FILE_BYTES`] before and takes it out after the
    /// buffer drops, and unmaps the file after that.
    pub(crate) fn wrap_mapped(&self, at: usize, length: usize) -> Result<MetalBuffer, MetalError> {
        let buffer = self
            .device
            .new_no_copy_buffer(at, length)
            .ok_or(MetalError::AllocationFailed { bytes: length })?;
        self.ledger.change(|totals| {
            totals.buffers += 1;
            totals.requested_bytes += length;
        });
        Ok(MetalBuffer {
            _resident: None,
            buffer,
            charge: LedgerCharge {
                requested: length,
                counted: length,
                allocated: 0,
                pooled: 0,
                classed: (HeldAs::Fixed, 0),
                ledger: Arc::clone(&self.ledger),
                accounts: Arc::clone(&self.accounts),
            },
            twice: None,
            range: None,
        })
    }

    /// [`Self::allocate`], the buffer held as `holding`: its pages are requested of that class's account of the device's
    /// ledger before the buffer is made, mapped when it is, given back if the device refuses it, and unmapped when the
    /// buffer drops. A class the ledger cannot give (the graph class past its cap) is a refused allocation.
    pub fn allocate_as(&self, holding: HeldAs, bytes: usize) -> Result<MetalBuffer, MetalError> {
        self.allocate_with(holding, None, bytes)
    }

    /// [`Self::allocate_as`] for a buffer a promise of its class was made for ([`Self::promise`]): its pages are
    /// taken off the promise, which the ledger already holds, so nothing more is asked of the class or the room; a
    /// buffer past what the promise still holds is asked as any other.
    pub fn allocate_promised(
        &self,
        promise: &mut ClassPromise,
        bytes: usize,
    ) -> Result<MetalBuffer, MetalError> {
        self.allocate_with(promise.holding, Some(promise), bytes)
    }

    /// **[`Self::allocate_as`] for a buffer that grows in place up to `reach` bytes** ([`Self::lengthened`]): it covers the
    /// start of a range reserved at `reach`, whose other pages nothing takes. A device that does not grow a buffer so
    /// ([`Self::grows_in_place`]), or a range the system refuses, gets an ordinary buffer.
    pub(crate) fn allocate_growing(
        &self,
        holding: HeldAs,
        bytes: usize,
        reach: usize,
    ) -> Result<MetalBuffer, MetalError> {
        let reach = reach.max(bytes).next_multiple_of(ffi::page_bytes());
        let range = self
            .grows_in_place()
            .then(|| ffi::Reserved::of(reach))
            .flatten()
            .map(Arc::new);
        self.allocate_over(holding, None, bytes, range, None)
    }

    /// **`old`'s pages under a longer buffer of `bytes`** (between command buffers): what `old` holds is in it, no byte is
    /// copied, and the pages past it are fresh and zero. Only those are charged, and the charge of the two becomes one where
    /// the longer buffer takes the place of `old` ([`Self::replace`]). `None` for a buffer that does not reach
    /// `bytes` in place.
    pub(crate) fn lengthened(
        &self,
        old: &MetalBuffer,
        bytes: usize,
    ) -> Option<Result<MetalBuffer, MetalError>> {
        let range = old
            .range
            .as_ref()
            .filter(|range| bytes >= old.byte_len() && bytes <= range.length())?;
        let holding = old.charge.classed.0;
        Some(self.allocate_over(holding, None, bytes, Some(Arc::clone(range)), Some(old)))
    }

    /// **What makes every buffer made so far resident**, for a thread beside the writes of a load's arena: behind them the first
    /// command would wait until the whole arena is wired. Nothing where that is done, or on a system without residency sets.
    pub(crate) fn resident_soon(&self) -> impl FnOnce() + Send + use<> {
        let set = self.residency.clone();
        move || {
            if let Some(set) = set {
                set.commit_pending();
            }
        }
    }

    /// **The pages of `buffers` made resident now, by several threads** ([`RESIDENCY_THREADS`]), before the next command
    /// buffer asks for them one after another: each thread holds its share in a residency set of its own until the
    /// device's set holds them all. Nothing on a system without residency sets, where the first pass does it.
    pub(crate) fn resident_at_once(&self, buffers: &[&MetalBuffer]) {
        let Some(set) = &self.residency else {
            return;
        };
        let device = &self.device;
        let share = buffers.len().div_ceil(RESIDENCY_THREADS).max(1);
        let held: Vec<_> = std::thread::scope(|scope| {
            let threads: Vec<_> = buffers
                .chunks(share)
                .map(|share| {
                    scope.spawn(move || {
                        let own = Arc::new(device.new_residency_set(u64::MAX)?);
                        // (a set in use commits its removals together)
                        own.opened();
                        let held: Vec<_> = share.iter().map(|one| own.add(&one.buffer)).collect();
                        own.commit_pending();
                        Some((held, own))
                    })
                })
                .collect();
            threads
                .into_iter()
                .filter_map(|thread| thread.join().ok().flatten())
                .collect()
        });
        set.commit_pending();
        for (entries, own) in held {
            drop(entries);
            own.closed();
        }
    }

    /// **Whether this device grows a buffer in place**, asked of it once, at its first growing buffer: a buffer over the
    /// start of a reserved range, then a longer one over the same range, and the device and the host each read what the
    /// other wrote through both.
    pub(crate) fn grows_in_place(&self) -> bool {
        *self
            .growing
            .get_or_init(|| self.probe_growing().unwrap_or(false))
    }

    /// The known answers of [`Self::grows_in_place`].
    fn probe_growing(&self) -> Result<bool, MetalError> {
        let page = ffi::page_bytes();
        let Some(range) = ffi::Reserved::of(4 * page).map(Arc::new) else {
            return Ok(false);
        };
        let library = self.compile(GROWING_PROBE)?;
        let add = self.pipeline(&library, "add_place")?;
        let words = page / 4;
        let add_to = |buffer: &mut MetalBuffer, words: usize| {
            self.run(&[MetalDispatch::checked(
                &add,
                vec![MetalBinding::Write(buffer)],
                [words / 256, 1, 1],
                [256, 1, 1],
            )])
        };
        let word = |buffer: &MetalBuffer, at: usize| {
            buffer.as_bytes()[4 * at..4 * at + 4]
                .try_into()
                .map(u32::from_le_bytes)
                .unwrap_or_default()
        };
        let over = |bytes, old: Option<&MetalBuffer>| {
            self.allocate_over(HeldAs::Fixed, None, bytes, Some(Arc::clone(&range)), old)
        };
        let mut buffer = over(page, None)?;
        for (at, four) in buffer
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            four.copy_from_slice(&(7 * at as u32).to_le_bytes());
        }
        add_to(&mut buffer, words)?;
        let longer = over(3 * page, Some(&buffer))?;
        self.replace(std::slice::from_mut(&mut buffer), [(0, longer)]);
        add_to(&mut buffer, 3 * words)?;
        Ok((0..3 * words).all(|at| {
            let place = at as u32;
            word(&buffer, at) == if at < words { 9 * place } else { place }
        }))
    }

    fn allocate_with(
        &self,
        holding: HeldAs,
        promise: Option<&mut ClassPromise>,
        bytes: usize,
    ) -> Result<MetalBuffer, MetalError> {
        self.allocate_over(holding, promise, bytes, None, None)
    }

    /// The one road of every charged buffer: pages of Metal's own, or the start of `range`, where `shorter` already holds and
    /// is charged for its own part.
    fn allocate_over(
        &self,
        holding: HeldAs,
        promise: Option<&mut ClassPromise>,
        bytes: usize,
        range: Option<Arc<ffi::Reserved>>,
        shorter: Option<&MetalBuffer>,
    ) -> Result<MetalBuffer, MetalError> {
        if bytes == 0 {
            return Err(MetalError::EmptyBuffer);
        }
        let maximum = self.identity.max_buffer_bytes;
        if bytes > maximum {
            return Err(MetalError::BufferTooLarge {
                requested: bytes,
                maximum,
            });
        }
        #[cfg(test)]
        if refusals::refuses(bytes) {
            return Err(MetalError::AllocationFailed { bytes });
        }
        if let Some(set) = &self.residency {
            set.commit_removals();
        }
        let pages = bytes.next_multiple_of(ffi::page_bytes()).min(maximum);
        let account = self.accounts.account(holding);
        let (held, asked_before) =
            shorter.map_or((0, 0), |old| (old.allocated_bytes(), old.charge.requested));
        let more = pages.saturating_sub(held) as u64;
        let promised = promise.and_then(|promise| promise.take(more));
        let grant = match (account, promised) {
            (Some(_), Some(part)) => Some(part),
            (Some(account), None) => Some(
                account
                    .request(more)
                    .map_err(|_| MetalError::AllocationFailed { bytes })?,
            ),
            (None, _) => None,
        };
        let made = match &range {
            Some(range) => self.device.new_no_copy_buffer(range.address(), pages),
            None => self.device.new_shared_buffer(pages),
        };
        let Some(buffer) = made else {
            if let (Some(account), Some(grant)) = (account, grant) {
                account.cancelled(grant);
            }
            return Err(MetalError::AllocationFailed { bytes });
        };
        let allocated = buffer.allocated_bytes().saturating_sub(held);
        let counted = bytes - asked_before.min(bytes);
        let classed = grant
            .as_ref()
            .map_or(0, tenta_cache::one_budget::Grant::bytes);
        if let (Some(account), Some(grant)) = (account, grant) {
            account.mapped(grant);
        }
        let pooled = if holding == HeldAs::Pooled {
            allocated
        } else {
            0
        };
        self.ledger
            .1
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.ledger.change(|totals| {
            totals.buffers += 1;
            totals.requested_bytes += counted;
            totals.allocated_bytes += allocated;
            totals.pooled_bytes += pooled;
        });
        Ok(MetalBuffer {
            _resident: self.residency.as_ref().and_then(|set| set.add(&buffer)),
            buffer,
            charge: LedgerCharge {
                requested: bytes,
                counted,
                allocated,
                pooled,
                classed: (holding, classed),
                ledger: Arc::clone(&self.ledger),
                accounts: Arc::clone(&self.accounts),
            },
            twice: shorter.map(|_| Twice::of(held)),
            range,
        })
    }

    /// **Puts each of `new` in the place it names in `buffers`**: another buffer, or a longer one over the same pages
    /// ([`Self::lengthened`]), which then holds the charge of both. The device's count is of the new ones alone behind it.
    /// Between command buffers: Metal orders two passes by the buffer they name, and these are two of them.
    pub(crate) fn replace(
        &self,
        buffers: &mut [MetalBuffer],
        new: impl IntoIterator<Item = (usize, MetalBuffer)>,
    ) {
        let twice: Vec<_> = new
            .into_iter()
            .map(|(place, new)| buffers[place].replace_by(new))
            .collect();
        // (a buffer leaves the device with the residency set's next changes)
        if let Some(set) = &self.residency {
            set.commit_removals();
        }
        drop(twice);
    }

    /// Compiles Metal Shading Language source at run time with the system compiler, in safe math
    /// mode with precise library functions. This is how the backend obtains a program it was not
    /// built with.
    pub fn compile(&self, source: &str) -> Result<MetalLibrary, MetalError> {
        self.library_of(source, None)
    }

    /// [`Self::compile`] in **Metal Shading Language 4.1**, whose tensors hold packed numeric formats (`MXFP4`'s among
    /// them).
    ///
    /// # Errors
    ///
    /// [`MetalError::Compile`], on a system before macOS 27 and iOS 27 too.
    pub(crate) fn compile_packed_numeric(&self, source: &str) -> Result<MetalLibrary, MetalError> {
        self.library_of(source, Some((4 << 16) + 1))
    }

    fn library_of(
        &self,
        source: &str,
        language: Option<usize>,
    ) -> Result<MetalLibrary, MetalError> {
        self.device
            .new_library(source, language)
            .map(|library| MetalLibrary { library })
            .map_err(MetalError::Compile)
    }

    /// A compute pipeline for `function` of `library`. The kernels of this backend assume 32-lane
    /// SIMD groups, so a pipeline of any other width is refused. A function that declares function
    /// constants is built with none set (each reads its own fallback; `pipeline_with` sets them).
    pub fn pipeline(
        &self,
        library: &MetalLibrary,
        function: &str,
    ) -> Result<MetalPipeline, MetalError> {
        let compiled = library
            .library
            .function(function)
            .ok_or_else(|| MetalError::MissingFunction(function.to_owned()))?;
        if compiled.has_constants() {
            return self.pipeline_with(library, function, &[]);
        }
        self.pipeline_of(function, &compiled)
    }

    /// A compute pipeline for `function` of `library` built for `constants`, its function
    /// constants in order (each a `uint`).
    pub fn pipeline_with(
        &self,
        library: &MetalLibrary,
        function: &str,
        constants: &[u32],
    ) -> Result<MetalPipeline, MetalError> {
        let compiled = library
            .library
            .function_with(function, constants)
            .map_err(|reason| MetalError::Pipeline {
                function: function.to_owned(),
                reason,
            })?;
        self.pipeline_of(function, &compiled)
    }

    fn pipeline_of(
        &self,
        function: &str,
        compiled: &ffi::MtlFunction,
    ) -> Result<MetalPipeline, MetalError> {
        let (pipeline, buffer_sizes) =
            self.device
                .new_pipeline(compiled)
                .map_err(|reason| MetalError::Pipeline {
                    function: function.to_owned(),
                    reason,
                })?;
        let width = pipeline.thread_execution_width();
        if width != SIMD_WIDTH {
            return Err(MetalError::UnsupportedSimdWidth {
                function: function.to_owned(),
                width,
            });
        }
        Ok(MetalPipeline {
            max_threads: pipeline.max_threads_per_threadgroup(),
            buffer_sizes,
            pipeline,
            function: function.to_owned(),
        })
    }

    /// Runs `dispatches` in order as one command buffer and waits for it. Every dispatch is
    /// validated before anything is encoded, so a refusal submits nothing.
    pub fn run(&self, dispatches: &[MetalDispatch<'_>]) -> Result<RunReport, MetalError> {
        let mut encoded = Vec::with_capacity(dispatches.len());
        for dispatch in dispatches {
            encoded.push(dispatch.encode()?);
        }
        self.commit_residency();
        let _busy = self.busy();
        self.queue
            .run(&encoded)
            .map(|completion| RunReport {
                gpu_seconds: completion.gpu_seconds,
            })
            .map_err(MetalError::Execution)
    }
}

/// **Many dispatches in one command buffer, over a set of buffers the batch holds exclusively.**
///
/// [`MetalDevice::run`] takes every dispatch at once, so Rust's borrows forbid a sequence in which
/// one dispatch writes a buffer and a later one reads it — which is every layer of a model. A batch
/// encodes each dispatch as it is built instead: the builder borrows the set only for the call, the
/// dispatch is encoded into the open command buffer, and Metal's hazard tracking orders it after the
/// earlier dispatches it depends on. Nothing outside the GPU can touch the set until the batch is
/// finished or dropped — the batch holds it by `&mut` for its whole life — and everything else a
/// builder captures lives at least as long as the batch (`F: 's`), so the unretained command buffer
/// never outlives a resource it was handed. Dropping an unfinished batch commits it and waits.
pub struct MetalBatch<'s> {
    set: &'s mut [MetalBuffer],
    /// **A buffer read beside the set** ([`MetalDevice::batch_beside`]): a sealed weights arena the engine does not own,
    /// lent to each dispatch builder ([`BatchSet::external`]).
    external: Option<&'s MetalBuffer>,
    batch: ffi::MtlBatch,
    /// Dropped after `batch`, whose drop waits for the device.
    busy: Option<crate::keep_warm::Busy>,
    dispatches: usize,
    /// `--diagnostics apple-profile` (diagnostic): the kernel of each dispatch, one command buffer each.
    profiled: Option<Vec<(String, usize)>>,
    /// `--diagnostics apple-segments` (diagnostic): the kernels of each segment, one command buffer each.
    segments: Option<Segments>,
    /// This batch among every batch of the process ([`MetalBatch::serial`]).
    serial: u64,
}

/// The next batch's [`MetalBatch::serial`].
static NEXT_BATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **`--diagnostics apple-profile` (diagnostic, never on in serving)**: every dispatch of a batch is committed in a
/// command buffer of its own and the device span of each is summed by kernel name, so the table says where a pass spends
/// its device time. The sum of isolated spans is not the pass's wall time: dispatches that ran beside each other
/// (`encode_unordered`) and the gaps between command buffers are not in it.
pub(crate) fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::diagnostics::get().profile.is_some();
        if on {
            eprintln!(
                "tenta apple profile=on (--diagnostics apple-profile, diagnostic): every dispatch is its own command buffer; timings are not serving timings"
            );
        }
        on
    })
}

/// **`--diagnostics apple-segments` (diagnostic, never on in serving)**: a batch is committed in a command buffer at
/// every buffer barrier, so each command buffer is one segment as the pass serves it (the dispatches that run beside one
/// another, and the drain before the next), and its device span is summed by the segment's kernels
/// ([`segments_report`]). The gaps between the command buffers are not in the sums.
pub(crate) fn segmenting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::diagnostics::get().segments;
        if on {
            eprintln!(
                "tenta apple segments=on (--diagnostics apple-segments, diagnostic): a command buffer at every buffer barrier; timings are not serving timings"
            );
        }
        on
    })
}

/// **The segments of a batch** (`--diagnostics apple-segments`): the kernels of each committed command buffer, and of
/// the open one.
#[derive(Default)]
struct Segments {
    done: Vec<Vec<String>>,
    open: Vec<String>,
}

impl Segments {
    /// The open segment ends with the command buffer just committed.
    fn cut(&mut self) {
        self.done.push(std::mem::take(&mut self.open));
    }

    /// Every segment, the open one last (the batch's last command buffer).
    fn all(mut self) -> Vec<Vec<String>> {
        self.cut();
        self.done
    }
}

/// A segments table's rows: a segment's kernels, its segments and their device seconds.
type SegmentRows = Vec<(String, usize, f64)>;

/// The segments table: its rows, and the batches since the last print.
static SEGMENT_TABLE: std::sync::Mutex<(SegmentRows, usize)> =
    std::sync::Mutex::new((Vec::new(), 0));

/// The batches a segments table sums before [`segments_report`] prints it.
const SEGMENT_BATCHES: usize = 128;

/// Adds a finished batch's segments to the table, and prints it every [`SEGMENT_BATCHES`] batches.
fn record_segments(segments: Option<Segments>, spans: &[f64]) {
    let Some(segments) = segments else {
        return;
    };
    let full = {
        let mut table = SEGMENT_TABLE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (kernels, seconds) in segments.all().into_iter().zip(spans) {
            let key = if kernels.is_empty() {
                "(none)".to_owned()
            } else {
                kernels.join(" + ")
            };
            match table.0.iter_mut().find(|entry| entry.0 == key) {
                Some(entry) => {
                    entry.1 += 1;
                    entry.2 += seconds;
                }
                None => table.0.push((key, 1, *seconds)),
            }
        }
        table.1 += 1;
        table.1 >= SEGMENT_BATCHES
    };
    if full {
        segments_report();
    }
}

/// Prints the segments table gathered since the last print, slowest first, as milliseconds a batch, and clears it.
pub fn segments_report() {
    let mut table = SEGMENT_TABLE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let batches = table.1.max(1) as f64;
    let total: f64 = table.0.iter().map(|entry| entry.2).sum();
    let count: usize = table.0.iter().map(|entry| entry.1).sum();
    table.0.sort_by(|a, b| b.2.total_cmp(&a.2));
    eprintln!(
        "tenta apple segments over {} batches: {:.3} ms of device time a batch, {:.1} segments a batch",
        table.1,
        total * 1e3 / batches,
        count as f64 / batches
    );
    for (kernels, segments, seconds) in &table.0 {
        eprintln!(
            "tenta apple segments   {:>8.3} ms {:>6.1} x {:>7.4} ms  {kernels}",
            seconds * 1e3 / batches,
            *segments as f64 / batches,
            seconds * 1e3 / *segments as f64
        );
    }
    table.0.clear();
    table.1 = 0;
}

/// The profile table: kernel name to (dispatches, device seconds).
static PROFILE: std::sync::Mutex<Vec<(String, usize, f64, usize)>> =
    std::sync::Mutex::new(Vec::new());

/// Prints the table `--diagnostics apple-profile` gathered since the last print, slowest kernel first, and clears it;
/// a no-op when the diagnostic is off.
pub fn profile_report(title: &str) {
    if !profiling() {
        return;
    }
    // `--diagnostics apple-profile=<GB/s>` names the device's read peak: the table then ranks by the milliseconds a
    // kernel spends above what its largest read buffer would take at that rate (`lost`).
    let peak: Option<f64> = crate::diagnostics::get().profile.flatten();
    let mut table = PROFILE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let lost = |entry: &(String, usize, f64, usize)| {
        peak.map_or(0.0, |peak| entry.2 - entry.3 as f64 / (peak * 1e9))
    };
    let total: f64 = table.iter().map(|entry| entry.2).sum();
    let dispatches: usize = table.iter().map(|entry| entry.1).sum();
    if peak.is_some() {
        table.sort_by(|a, b| lost(b).total_cmp(&lost(a)));
    } else {
        table.sort_by(|a, b| b.2.total_cmp(&a.2));
    }
    eprintln!(
        "tenta apple profile {title}: {dispatches} dispatches, {:.3} ms of isolated device time",
        total * 1e3
    );
    for entry in table.iter() {
        let (name, count, seconds, bytes) = entry;
        eprintln!(
            "tenta apple profile   {name:<44} x{count:<5} {:>9.3} ms {:>5.1} %  read {:>8.1} MB  {:>6.1} GB/s  lost {:>8.3} ms",
            seconds * 1e3,
            100.0 * seconds / total.max(f64::MIN_POSITIVE),
            *bytes as f64 / 1e6,
            *bytes as f64 / seconds.max(f64::MIN_POSITIVE) / 1e9,
            lost(entry) * 1e3,
        );
    }
    table.clear();
}

/// Tests: drops the profile table's figures so far (a diagnostic reads only the passes it names).
#[cfg(test)]
pub(crate) fn profile_clear() {
    PROFILE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

/// The bytes of the largest buffer or view a dispatch only reads: the weights of a product, the table of a gather.
fn largest_read(dispatch: &MetalDispatch<'_>) -> usize {
    dispatch
        .bindings
        .iter()
        .map(|binding| match binding {
            MetalBinding::Read(buffer) => buffer.byte_len(),
            MetalBinding::ReadAt(view) => view.byte_len(),
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

impl MetalDevice {
    /// **The residency set's changes committed** (its residency requested after an addition) before a command buffer
    /// that may read them opens. A buffer made after a batch opened joins the set at the next batch: it is resident
    /// already, being new, so only the set's standing request waits for it.
    fn commit_residency(&self) {
        if let Some(set) = &self.residency {
            set.commit_pending();
        }
    }

    /// **Real work is about to run**: the keep-warm is held busy until the answered guard drops after the work
    /// completed.
    fn busy(&self) -> Option<crate::keep_warm::Busy> {
        self.keep_warm
            .as_ref()
            .map(crate::keep_warm::KeepWarm::begin)
    }

    /// **A shared event of this device** at value zero ([`MetalEvent`]).
    pub(crate) fn shared_event(&self) -> Result<MetalEvent, MetalError> {
        self.queue
            .shared_event()
            .map(MetalEvent)
            .map_err(MetalError::Execution)
    }

    /// A batch over `set`. See [`MetalBatch`].
    pub fn batch<'s>(&'s self, set: &'s mut [MetalBuffer]) -> Result<MetalBatch<'s>, MetalError> {
        self.batch_with(set, false)
    }

    /// [`Self::batch`] with `external` read beside the set (a sealed arena the engine reads in place; `None` none).
    pub fn batch_beside<'s>(
        &'s self,
        set: &'s mut [MetalBuffer],
        external: Option<&'s MetalBuffer>,
    ) -> Result<MetalBatch<'s>, MetalError> {
        let mut batch = self.batch_with(set, false)?;
        batch.external = external;
        Ok(batch)
    }

    /// [`Self::batch`] over a concurrent encoder, when the batch has independent dispatches to
    /// run side by side ([`MetalBatch::encode_unordered`]); a serial one otherwise.
    pub fn batch_with<'s>(
        &'s self,
        set: &'s mut [MetalBuffer],
        concurrent: bool,
    ) -> Result<MetalBatch<'s>, MetalError> {
        self.commit_residency();
        let batch = self
            .queue
            .begin(concurrent)
            .map_err(MetalError::Execution)?;
        Ok(MetalBatch {
            set,
            external: None,
            batch,
            busy: self.busy(),
            dispatches: 0,
            profiled: profiling().then(Vec::new),
            segments: segmenting().then(Segments::default),
            serial: NEXT_BATCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        })
    }
}

#[cfg(test)]
thread_local! {
    /// **An ablation (a diagnostic of the tests alone)**: a batch on this thread encodes no dispatch whose kernel's name
    /// begins with one of these, so a step's device time with a family left out says what the family costs in place, beside its
    /// neighbours, where `--diagnostics apple-profile` isolates each dispatch. Its rows are wrong; only the time is read. An
    /// ordered dispatch left out still puts its barrier, so the unordered group after it keeps its order.
    pub(crate) static ABLATED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`ABLATED`] leaves `dispatch` out (never outside the tests).
fn ablated(dispatch: &MetalDispatch<'_>) -> bool {
    #[cfg(test)]
    {
        ABLATED.with(|names| {
            names
                .borrow()
                .iter()
                .any(|name| dispatch.pipeline.function().starts_with(name.as_str()))
        })
    }
    #[cfg(not(test))]
    {
        let _ = dispatch;
        false
    }
}

impl<'s> MetalBatch<'s> {
    /// Builds one dispatch over the batch's set and encodes it. A refused dispatch encodes nothing;
    /// the batch stays usable.
    pub fn encode<F>(&mut self, build: F) -> Result<(), MetalError>
    where
        F: for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
    {
        self.launch((true, None), build)
    }

    /// **[`Self::encode_beside`] of a dispatch that an earlier one may take back.** Its threadgroups lie as three words at byte
    /// `at` of the set's last buffer, `slot`: the host writes them now, and a kernel encoded before it may lay zeros there, which
    /// run nothing. Such a kernel runs before the host writes only where a flush lies between the two, and then the dispatch runs.
    /// It names no buffer from `slot` on. One whose grid the device counts keeps that grid, for the kernel to lay zeros in.
    ///
    /// # Errors
    ///
    /// Those of [`Self::encode`], or words outside the buffer.
    pub(crate) fn encode_gated<F>(
        &mut self,
        beside: bool,
        gate: (usize, usize),
        build: F,
    ) -> Result<(), MetalError>
    where
        F: for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
    {
        self.launch((!beside, Some(gate)), build)
    }

    /// One dispatch, behind a barrier where it is `ordered`, under the grid at `gate` where one is named.
    fn launch<F>(
        &mut self,
        (ordered, gate): (bool, Option<(usize, usize)>),
        build: F,
    ) -> Result<(), MetalError>
    where
        F: for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
    {
        let own = self.set.len();
        let own = gate.map_or(own, |(slot, _)| slot.min(own));
        let (buffers, behind) = self.set.split_at_mut(own);
        let mut dispatch = build(BatchSet {
            buffers,
            external: self.external,
            map: None,
            _scope: std::marker::PhantomData,
        })?;
        if let Some((_, at)) = gate
            && dispatch.grid.is_none()
        {
            let grid = behind.first_mut().ok_or(MetalError::EmptyGrid)?;
            admit_view(grid.byte_len(), at, 12)?;
            let words = grid.as_bytes_mut()[at..at + 12].as_chunks_mut::<4>().0;
            for (word, count) in words.iter_mut().zip(dispatch.threadgroups) {
                let count = u32::try_from(count).map_err(|_| MetalError::EmptyGrid)?;
                *word = count.to_le_bytes();
            }
            dispatch.grid = Some((grid, at));
        }
        let name = self.profiled.is_some().then(|| {
            (
                dispatch.pipeline.function().to_string(),
                largest_read(&dispatch),
            )
        });
        let segment_name = self
            .segments
            .is_some()
            .then(|| dispatch.pipeline.function().to_string());
        if ablated(&dispatch) {
            // the group after it keeps the order the dispatch's own barrier gave it
            if ordered {
                self.batch.barrier();
            }
            return Ok(());
        }
        let encoded = dispatch.encode()?;
        // a barrier ends a segment: under `apple-segments` its command buffer is committed here
        if let Some(segments) = self.segments.as_mut().filter(|_| ordered)
            && !segments.open.is_empty()
        {
            self.batch.flush().map_err(MetalError::Execution)?;
            segments.cut();
        }
        self.batch.encode(&encoded, ordered);
        self.dispatches += 1;
        if let (Some(segments), Some(kernel)) = (self.segments.as_mut(), segment_name) {
            segments.open.push(kernel);
        }
        if let (Some(names), Some(name)) = (self.profiled.as_mut(), name) {
            names.push(name);
            self.batch.flush().map_err(MetalError::Execution)?;
        }
        Ok(())
    }

    /// [`Self::encode_unordered`] where `beside` holds, [`Self::encode`] otherwise: a dispatch whose independence of the
    /// group before it holds on one road only.
    pub fn encode_beside<F>(&mut self, beside: bool, build: F) -> Result<(), MetalError>
    where
        F: for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
    {
        if beside {
            self.encode_unordered(build)
        } else {
            self.encode(build)
        }
    }

    /// [`Self::encode`] for a dispatch that **reads and writes nothing an earlier unordered
    /// dispatch since the last ordered one writes**: it is not held behind a barrier, so it may run
    /// beside them. The first dispatch of a group of independent ones is encoded ordered.
    pub fn encode_unordered<F>(&mut self, build: F) -> Result<(), MetalError>
    where
        F: for<'c> FnOnce(BatchSet<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
    {
        self.launch((false, None), build)
    }

    /// **Commits what is encoded so far without waiting**: the GPU starts on it while the CPU goes
    /// on encoding the rest into a next command buffer of the same queue, which runs after it (the
    /// buffers' hazard tracking orders what depends on what).
    pub fn flush(&mut self) -> Result<(), MetalError> {
        self.batch.flush().map_err(MetalError::Execution)?;
        self.cut_segment();
        Ok(())
    }

    /// Under `apple-segments`, the open segment ends with the command buffer a flush just committed.
    fn cut_segment(&mut self) {
        if let Some(segments) = self.segments.as_mut() {
            segments.cut();
        }
    }

    /// **[`Self::flush`], the work encoded after it waiting on the device until `event` reaches `value`** (ABI 79: a
    /// chained round's pass waits for the side rows the host stages behind it). `event` must stay allocated until the
    /// batch's command buffers completed.
    pub(crate) fn flush_behind(
        &mut self,
        event: &MetalEvent,
        value: u64,
    ) -> Result<(), MetalError> {
        self.batch
            .flush_behind(&event.0, value)
            .map_err(MetalError::Execution)?;
        self.cut_segment();
        Ok(())
    }

    /// **This batch among every batch of the process**: a command buffer index ([`Self::committed`]) is this batch's
    /// only; a batch finished before this one waited for all of its own.
    pub const fn serial(&self) -> u64 {
        self.serial
    }

    /// **The command buffers this batch committed so far** ([`Self::flush`]): what is encoded now goes into the one of
    /// this index.
    pub fn committed(&self) -> usize {
        self.batch.committed()
    }

    /// **Waits for the batch's `index`-th committed command buffer** (ADR-0069 B3's read-ahead: a stream window is
    /// staged again once the buffer that last read it has completed, while the buffers after it run).
    pub fn wait_committed(&self, index: usize) -> Result<(), MetalError> {
        self.batch
            .wait_committed(index)
            .map_err(MetalError::Execution)
    }

    /// **Commits what is encoded so far and waits for it**, then goes on encoding into a next command buffer (ADR-0069
    /// B3: the host stages a stream window only once the work that wrote the pool and read the window before is done).
    pub fn flush_and_wait(&mut self) -> Result<(), MetalError> {
        self.batch.flush_wait().map_err(MetalError::Execution)?;
        self.cut_segment();
        Ok(())
    }

    /// Dispatches encoded so far.
    pub const fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// Commits, waits, and reports the GPU span.
    pub fn finish(self) -> Result<RunReport, MetalError> {
        self.finish_spans().map(|(report, _)| report)
    }

    /// [`Self::finish`] with the device's own span of each command buffer the batch was cut into
    /// by [`Self::flush`], in commit order (the last is the open one).
    pub fn finish_spans(self) -> Result<(RunReport, Vec<f64>), MetalError> {
        let completion = self.batch.finish().map_err(MetalError::Execution)?;
        record_segments(self.segments, &completion.spans);
        Ok(report(self.profiled, completion))
    }

    /// **Commits what is encoded and answers without waiting** (ABI 67, two graph calls in flight): the device runs it
    /// while the caller does other work; [`MetalInFlight::finish`] waits.
    ///
    /// # Safety
    ///
    /// The batch's command buffers hold no reference to its set: every buffer of the set (and every buffer a dispatch
    /// named) must stay allocated, and no host write may reach what the device reads or writes of them, until the
    /// answered handle is finished or dropped. The borrow of the set ends here, so the caller holds that promise.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn detach(self) -> MetalInFlight {
        MetalInFlight {
            // SAFETY: forwarded from the caller.
            batch: unsafe { self.batch.detach() },
            _busy: self.busy,
            profiled: self.profiled,
            segments: self.segments,
        }
    }
}

/// **A shared event** ([`MetalDevice::shared_event`]): a value the host sets and a batch's later command buffers wait
/// for ([`MetalBatch::flush_behind`]).
pub(crate) struct MetalEvent(ffi::MtlSharedEvent);

impl MetalEvent {
    /// Sets the value: the work waiting for at most `value` goes on.
    pub(crate) fn signal(&self, value: u64) {
        self.0.signal(value);
    }

    /// The value now.
    pub(crate) fn signaled(&self) -> u64 {
        self.0.signaled()
    }
}

/// **A batch committed and not yet waited on** ([`MetalBatch::detach`]): dropped unfinished, it waits.
pub(crate) struct MetalInFlight {
    batch: ffi::MtlInFlight,
    /// Dropped after `batch`, whose drop waits for the device.
    _busy: Option<crate::keep_warm::Busy>,
    profiled: Option<Vec<(String, usize)>>,
    segments: Option<Segments>,
}

impl MetalInFlight {
    /// Where it stands, with no wait: `None` while it runs, then whether it completed (`false`: it failed).
    pub(crate) fn state(&self) -> Option<bool> {
        self.batch.state()
    }

    /// Waits for the device and reports the span; an error if a command buffer did not complete.
    pub(crate) fn finish(self) -> Result<RunReport, MetalError> {
        self.finish_spans().map(|(report, _)| report)
    }

    /// [`Self::finish`] with each command buffer's span, in commit order.
    pub(crate) fn finish_spans(self) -> Result<(RunReport, Vec<f64>), MetalError> {
        let completion = self.batch.finish().map_err(MetalError::Execution)?;
        record_segments(self.segments, &completion.spans);
        Ok(report(self.profiled, completion))
    }
}

/// A finished batch's report and spans, each dispatch's span added to the profile table where the batch was profiled
/// (`--diagnostics apple-profile`).
fn report(
    names: Option<Vec<(String, usize)>>,
    completion: ffi::MtlCompletion,
) -> (RunReport, Vec<f64>) {
    if let Some(names) = names {
        let mut table = PROFILE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for ((name, bytes), seconds) in names.into_iter().zip(completion.spans.iter()) {
            match table.iter_mut().find(|entry| entry.0 == name) {
                Some(entry) => {
                    entry.1 += 1;
                    entry.2 += seconds;
                    entry.3 += bytes;
                }
                None => table.push((name, 1, *seconds, bytes)),
            }
        }
    }
    (
        RunReport {
            gpu_seconds: completion.gpu_seconds,
        },
        completion.spans,
    )
}

/// **The batch's set, lent to one dispatch builder.** The phantom `&'c &'s ()` says the loan is
/// shorter than the batch, which is what lets a builder return a dispatch that also borrows what it
/// captured for the batch's life.
pub struct BatchSet<'c, 's> {
    buffers: &'c mut [MetalBuffer],
    external: Option<&'s MetalBuffer>,
    /// Where the first slots stand in the set, for a builder that names them by other numbers.
    map: Option<&'s [usize]>,
    _scope: std::marker::PhantomData<&'c &'s ()>,
}

impl<'c, 's> BatchSet<'c, 's> {
    /// The buffer the batch reads beside its set ([`MetalDevice::batch_beside`]), `None` none.
    pub const fn external(&self) -> Option<&'s MetalBuffer> {
        self.external
    }

    /// **The same set for a dispatch whose slot `n` is buffer `map[n]`**; a number past the map is the buffer's own.
    #[must_use]
    pub const fn mapped(self, map: &'s [usize]) -> Self {
        Self {
            map: Some(map),
            ..self
        }
    }

    fn placed(&self, slot: usize) -> usize {
        let own = self.map.and_then(|map| map.get(slot));
        own.copied().unwrap_or(slot)
    }

    /// `reads` shared and `writes` exclusively. See [`slots`].
    pub fn slots<const R: usize, const W: usize>(
        self,
        reads: [usize; R],
        writes: [usize; W],
    ) -> Result<([&'c MetalBuffer; R], [&'c mut MetalBuffer; W]), MetalError> {
        let reads = reads.map(|slot| self.placed(slot));
        let writes = writes.map(|slot| self.placed(slot));
        slots(self.buffers, reads, writes)
    }

    /// [`Self::slots`] over lists whose lengths the caller knows only at run time: `reads` shared (a slot may repeat)
    /// and `writes` exclusively, answered in the lists' orders.
    #[allow(clippy::type_complexity)]
    pub fn slots_listed(
        self,
        reads: &[usize],
        writes: &[usize],
    ) -> Result<(Vec<&'c MetalBuffer>, Vec<&'c mut MetalBuffer>), MetalError> {
        let placed = |slots: &[usize]| {
            let own = slots.iter().map(|&slot| self.placed(slot));
            own.collect::<Vec<_>>()
        };
        let (reads, writes) = (&placed(reads)[..], &placed(writes)[..]);
        let length = self.buffers.len();
        let refuse = |reason: String| MetalError::InvalidShape {
            kernel: "slots",
            reason,
        };
        for (position, write) in writes.iter().enumerate() {
            if *write >= length || reads.contains(write) || writes[..position].contains(write) {
                return Err(refuse(format!(
                    "slot {write} of a {length}-buffer set is outside it, read or written twice"
                )));
            }
        }
        if let Some(read) = reads.iter().find(|read| **read >= length) {
            return Err(refuse(format!(
                "slot {read} is outside a {length}-buffer set"
            )));
        }
        let mut shared: Vec<Option<&'c MetalBuffer>> = vec![None; reads.len()];
        let mut exclusive: Vec<Option<&'c mut MetalBuffer>> = writes.iter().map(|_| None).collect();
        for (index, buffer) in self.buffers.iter_mut().enumerate() {
            if let Some(position) = writes.iter().position(|write| *write == index) {
                if let Some(slot) = exclusive.get_mut(position) {
                    *slot = Some(buffer);
                }
            } else if reads.contains(&index) {
                let buffer: &'c MetalBuffer = buffer;
                for (slot, read) in shared.iter_mut().zip(reads) {
                    if *read == index {
                        *slot = Some(buffer);
                    }
                }
            }
        }
        let missing = || refuse("a slot was not found".to_owned());
        let shared = shared
            .into_iter()
            .map(|slot| slot.ok_or_else(missing))
            .collect::<Result<Vec<_>, _>>()?;
        let exclusive = exclusive
            .into_iter()
            .map(|slot| slot.ok_or_else(missing))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((shared, exclusive))
    }

    /// [`Self::slots`], and `places` exclusively besides (a [`MetalBinding::Places`] table's buffers, in order),
    /// refusing a place that is also read, written or named twice.
    #[allow(clippy::type_complexity)]
    pub fn slots_and_places<const R: usize, const W: usize>(
        self,
        reads: [usize; R],
        writes: [usize; W],
        places: &[usize],
    ) -> Result<
        (
            [&'c MetalBuffer; R],
            [&'c mut MetalBuffer; W],
            Vec<&'c mut MetalBuffer>,
        ),
        MetalError,
    > {
        let reads = reads.map(|slot| self.placed(slot));
        let writes = writes.map(|slot| self.placed(slot));
        let places = places.iter().map(|&slot| self.placed(slot));
        let places = &places.collect::<Vec<_>>()[..];
        let length = self.buffers.len();
        for (position, place) in places.iter().enumerate() {
            if *place >= length
                || reads.contains(place)
                || writes.contains(place)
                || places[..position].contains(place)
            {
                return Err(MetalError::InvalidShape {
                    kernel: "slots",
                    reason: format!(
                        "place {place} of a {length}-buffer set is outside it, read, written or named twice"
                    ),
                });
            }
        }
        // the places taken out of the set first (each its own slice element), the rest borrowed as `slots` borrows
        let mut taken: Vec<Option<&'c mut MetalBuffer>> = (0..places.len()).map(|_| None).collect();
        let mut rest: Vec<(usize, &'c mut MetalBuffer)> = Vec::with_capacity(length);
        for (index, buffer) in self.buffers.iter_mut().enumerate() {
            match places.iter().position(|place| *place == index) {
                Some(position) => taken[position] = Some(buffer),
                None => rest.push((index, buffer)),
            }
        }
        let places: Vec<&'c mut MetalBuffer> = taken.into_iter().flatten().collect();
        let refuse = |reason: String| MetalError::InvalidShape {
            kernel: "slots",
            reason,
        };
        for (position, write) in writes.iter().enumerate() {
            if *write >= length || reads.contains(write) || writes[..position].contains(write) {
                return Err(refuse(format!(
                    "slot {write} of a {length}-buffer set is outside it, read or written twice"
                )));
            }
        }
        if let Some(read) = reads.iter().find(|read| **read >= length) {
            return Err(refuse(format!(
                "slot {read} is outside a {length}-buffer set"
            )));
        }
        let mut shared: [Option<&'c MetalBuffer>; R] = [None; R];
        let mut exclusive: [Option<&'c mut MetalBuffer>; W] = std::array::from_fn(|_| None);
        for (index, buffer) in rest {
            if let Some(position) = writes.iter().position(|write| *write == index) {
                exclusive[position] = Some(buffer);
            } else if reads.contains(&index) {
                let buffer: &'c MetalBuffer = buffer;
                for (position, read) in reads.iter().enumerate() {
                    if *read == index {
                        shared[position] = Some(buffer);
                    }
                }
            }
        }
        let missing = || refuse("a slot was not found".to_owned());
        let shared = shared.map(|slot| slot.ok_or_else(missing));
        let exclusive = exclusive.map(|slot| slot.ok_or_else(missing));
        if shared.iter().any(Result::is_err) || exclusive.iter().any(Result::is_err) {
            return Err(missing());
        }
        Ok((
            shared.map(|slot| slot.unwrap_or_else(|_| unreachable!("checked above"))),
            exclusive.map(|slot| slot.unwrap_or_else(|_| unreachable!("checked above"))),
            places,
        ))
    }
}

/// **Borrows `reads` of `set` shared and `writes` exclusively**, refusing an index outside the set
/// or a write index that is also read or written twice.
pub fn slots<const R: usize, const W: usize>(
    set: &mut [MetalBuffer],
    reads: [usize; R],
    writes: [usize; W],
) -> Result<([&MetalBuffer; R], [&mut MetalBuffer; W]), MetalError> {
    let length = set.len();
    let refuse = |reason: String| MetalError::InvalidShape {
        kernel: "slots",
        reason,
    };
    for (position, write) in writes.iter().enumerate() {
        if *write >= length || reads.contains(write) || writes[..position].contains(write) {
            return Err(refuse(format!(
                "slot {write} of a {length}-buffer set is outside it, read or written twice"
            )));
        }
    }
    if let Some(read) = reads.iter().find(|read| **read >= length) {
        return Err(refuse(format!(
            "slot {read} is outside a {length}-buffer set"
        )));
    }
    let mut shared: [Option<&MetalBuffer>; R] = [None; R];
    let mut exclusive: [Option<&mut MetalBuffer>; W] = std::array::from_fn(|_| None);
    for (index, buffer) in set.iter_mut().enumerate() {
        if let Some(position) = writes.iter().position(|write| *write == index) {
            exclusive[position] = Some(buffer);
        } else if reads.contains(&index) {
            let buffer: &MetalBuffer = buffer;
            for (position, read) in reads.iter().enumerate() {
                if *read == index {
                    shared[position] = Some(buffer);
                }
            }
        }
    }
    let missing = || refuse("a slot was not found".to_owned());
    let shared = shared.map(|slot| slot.ok_or_else(missing));
    let exclusive = exclusive.map(|slot| slot.ok_or_else(missing));
    if shared.iter().any(Result::is_err) || exclusive.iter().any(Result::is_err) {
        return Err(missing());
    }
    Ok((
        shared.map(|slot| slot.unwrap_or_else(|_| unreachable!("checked above"))),
        exclusive.map(|slot| slot.unwrap_or_else(|_| unreachable!("checked above"))),
    ))
}

/// **The threads that make a grown pool's pages resident**: 20 GB grown to 25 took one 227 ms on an M5 Max, four 82 and
/// eight 83, and passes over the old buffers went on beside them (`evidence/TF-P02-142/apple-pool-growth-20261225.md`).
const RESIDENCY_THREADS: usize = 4;

/// The kernel of [`MetalDevice::grows_in_place`]: every word a place adds itself to.
const GROWING_PROBE: &str = r"
#include <metal_stdlib>
using namespace metal;
kernel void add_place(device uint *words [[buffer(0)]], uint place [[thread_position_in_grid]]) {
    words[place] += place;
}
";

/// The SIMD width every kernel of this backend is written for.
pub(crate) const SIMD_WIDTH: usize = 32;

/// A shared-storage buffer, accounted in its device's ledger until dropped.
///
/// The fields drop in declaration order: the Metal buffer is released before its charge leaves the
/// ledger, so the ledger never shows less than the device holds.
pub struct MetalBuffer {
    /// Its place in the device's residency set, left first (it holds a retain of its own, so the order is not what
    /// keeps the buffer alive).
    _resident: Option<ffi::ResidentEntry>,
    buffer: ffi::MtlBuffer,
    /// What the device counts twice while the shorter buffer this one was made over lives beside it.
    twice: Option<Twice>,
    charge: LedgerCharge,
    /// The reserved range whose start this buffer covers ([`MetalDevice::allocate_growing`]), let go last; `None` for pages
    /// of Metal's own.
    range: Option<Arc<ffi::Reserved>>,
}

/// One buffer's share of its device's ledger, returned when it drops.
struct LedgerCharge {
    requested: usize,
    /// The requested bytes the totals count for it: without those of the shorter buffer it was made over.
    counted: usize,
    allocated: usize,
    /// The allocated bytes where a `Pool` account holds the buffer, else zero.
    pooled: usize,
    /// The class the buffer is held as and the bytes its account mapped for it.
    classed: (HeldAs, u64),
    ledger: Arc<Ledger>,
    accounts: Arc<DeviceAccounts>,
}

impl LedgerCharge {
    /// What `shorter` was charged for, from now on this charge's.
    fn absorb(&mut self, mut shorter: Self) {
        self.counted += std::mem::take(&mut shorter.counted);
        self.allocated += std::mem::take(&mut shorter.allocated);
        self.pooled += std::mem::take(&mut shorter.pooled);
        self.classed.1 += std::mem::take(&mut shorter.classed.1);
    }
}

impl Drop for LedgerCharge {
    fn drop(&mut self) {
        let (requested, allocated, pooled) = (self.counted, self.allocated, self.pooled);
        self.ledger.change(|totals| {
            totals.buffers -= 1;
            totals.requested_bytes -= requested;
            totals.allocated_bytes -= allocated;
            totals.pooled_bytes -= pooled;
        });
        let (holding, bytes) = self.classed;
        if let Some(account) = self.accounts.account(holding) {
            account.unmapped(bytes);
        }
    }
}

impl MetalBuffer {
    /// Puts `new` in this buffer's place ([`MetalDevice::replace`]) and answers what the device counts twice until the old
    /// one has left it.
    fn replace_by(&mut self, new: Self) -> Option<Twice> {
        let old = std::mem::replace(self, new);
        if let (Some(own), Some(before)) = (&self.range, &old.range)
            && Arc::ptr_eq(own, before)
        {
            let Self {
                _resident,
                buffer,
                charge,
                ..
            } = old;
            drop((_resident, buffer));
            self.charge.absorb(charge);
        }
        self.twice.take()
    }

    /// The bytes this buffer reaches in place, `None` for one that does not grow.
    pub(crate) fn reach(&self) -> Option<usize> {
        self.range.as_ref().map(|range| range.length())
    }

    /// The bytes asked for when the buffer was made.
    pub fn byte_len(&self) -> usize {
        self.charge.requested
    }

    /// The bytes Metal reports it took.
    pub fn allocated_bytes(&self) -> usize {
        self.charge.allocated
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buffer.contents()[..self.charge.requested]
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let requested = self.charge.requested;
        &mut self.buffer.contents_mut()[..requested]
    }

    /// **The buffer's requested bytes as the pool's host copy thread reaches them** (a retain of the buffer,
    /// [`ffi::SharedMemory`]'s rule).
    pub(crate) fn shared_memory(&self) -> ffi::SharedMemory {
        self.buffer.shared_memory(self.charge.requested)
    }

    /// The page padding past the requested length, which no kernel of this backend may write.
    #[cfg(test)]
    pub(crate) fn padding(&self) -> &[u8] {
        &self.buffer.contents()[self.charge.requested..]
    }

    /// Copies `bytes` over the whole buffer.
    pub fn write(&mut self, bytes: &[u8]) -> Result<(), MetalError> {
        if bytes.len() != self.charge.requested {
            return Err(MetalError::LengthMismatch {
                expected: self.charge.requested,
                actual: bytes.len(),
            });
        }
        self.as_bytes_mut().copy_from_slice(bytes);
        Ok(())
    }
}

/// A library compiled from source.
pub struct MetalLibrary {
    library: ffi::MtlLibrary,
}

/// One kernel function ready to dispatch.
pub struct MetalPipeline {
    pipeline: ffi::MtlPipeline,
    function: String,
    max_threads: usize,
    /// `(index, data size)` of every buffer argument the compiler reflected.
    buffer_sizes: Vec<(usize, usize)>,
}

impl MetalPipeline {
    pub fn function(&self) -> &str {
        &self.function
    }

    pub fn max_threads_per_threadgroup(&self) -> usize {
        self.max_threads
    }

    /// The data size the compiler reflected for the buffer argument at `index`, if it has one.
    pub fn buffer_data_size(&self, index: usize) -> Option<usize> {
        self.buffer_sizes
            .iter()
            .find(|(at, _)| *at == index)
            .map(|(_, size)| *size)
    }
}

/// One argument of a dispatch, bound at its position in the list.
pub enum MetalBinding<'a> {
    /// A buffer the kernel only reads.
    Read(&'a MetalBuffer),
    /// A buffer the kernel writes: held exclusively until the command buffer completes.
    Write(&'a mut MetalBuffer),
    /// A checked byte range of a buffer the kernel only reads, bound at its offset.
    ReadAt(MetalView<'a>),
    /// A checked byte range of a buffer the kernel writes, bound at its offset; the whole buffer
    /// is held exclusively until the command buffer completes.
    WriteAt(MetalViewMut<'a>),
    /// Up to 4 KiB copied into the command stream.
    Inline(Vec<u8>),
    /// **A table of places** (the seats form of a decode step's kernels, a seat's extents): as many device addresses as the
    /// kernel's table has, place `r` run `r`'s record buffer (zero past the last), copied into the command stream as
    /// [`Self::Inline`] is; every buffer it names is marked used by the dispatch, read and written.
    Places(Vec<u8>, Vec<&'a mut MetalBuffer>),
}

/// **The places a pass's [`MetalBinding::Places`] table holds** (the kernels' `STREAM_MOST_PLACES`): its rows at most.
pub const STREAM_MOST_PLACES: usize = 128;

impl<'a> MetalBinding<'a> {
    /// **A table of `places`, one a run in run order** ([`MetalBinding::Places`]), `most` of them in the kernel's own, or
    /// `None` where a place has no device address (a system without Metal 3's) or there are more than those.
    pub(crate) fn places(places: Vec<&'a mut MetalBuffer>, most: usize) -> Option<Self> {
        if places.is_empty() || places.len() > most {
            return None;
        }
        let mut table = vec![0_u8; most * 8];
        for (index, place) in places.iter().enumerate() {
            let address = place.buffer.gpu_address()?;
            table[index * 8..index * 8 + 8].copy_from_slice(&address.to_le_bytes());
        }
        Some(Self::Places(table, places))
    }
}

/// The alignment a view's offset keeps: every element a kernel of this backend reads — `f32`,
/// `u32`, `half`, the halves and bytes of a GGUF block — sits at a multiple of four within a view
/// that starts on one, and Metal requires a buffer offset aligned to what the function consumes.
pub const VIEW_ALIGNMENT: usize = 4;

/// **A byte range of a buffer**, checked when it is made: `offset + length` within the buffer's
/// requested length, the offset a multiple of [`VIEW_ALIGNMENT`], the length nonzero. A kernel
/// bound to a view sees its first byte at index zero, so a plane inside one arena buffer is
/// addressed exactly as a buffer of its own.
#[derive(Clone, Copy)]
pub struct MetalView<'a> {
    buffer: &'a MetalBuffer,
    offset: usize,
    length: usize,
}

/// A writable byte range of a buffer, checked as [`MetalView`] is; it borrows the whole buffer
/// exclusively, so no other view of it can be bound in the same dispatch list.
pub struct MetalViewMut<'a> {
    buffer: &'a mut MetalBuffer,
    offset: usize,
    length: usize,
}

fn admit_view(buffer_len: usize, offset: usize, length: usize) -> Result<(), MetalError> {
    let end = offset.checked_add(length);
    if length == 0
        || !offset.is_multiple_of(VIEW_ALIGNMENT)
        || end.is_none_or(|end| end > buffer_len)
    {
        return Err(MetalError::InvalidView {
            offset,
            length,
            buffer: buffer_len,
        });
    }
    Ok(())
}

impl<'a> MetalView<'a> {
    pub fn new(buffer: &'a MetalBuffer, offset: usize, length: usize) -> Result<Self, MetalError> {
        admit_view(buffer.byte_len(), offset, length)?;
        Ok(Self {
            buffer,
            offset,
            length,
        })
    }

    pub const fn offset(&self) -> usize {
        self.offset
    }

    pub const fn byte_len(&self) -> usize {
        self.length
    }

    /// The view's bytes, read on the host.
    pub fn as_bytes(&self) -> &'a [u8] {
        let buffer: &'a MetalBuffer = self.buffer;
        &buffer.as_bytes()[self.offset..self.offset + self.length]
    }
}

impl<'a> MetalViewMut<'a> {
    pub fn new(
        buffer: &'a mut MetalBuffer,
        offset: usize,
        length: usize,
    ) -> Result<Self, MetalError> {
        admit_view(buffer.byte_len(), offset, length)?;
        Ok(Self {
            buffer,
            offset,
            length,
        })
    }

    pub const fn offset(&self) -> usize {
        self.offset
    }

    pub const fn byte_len(&self) -> usize {
        self.length
    }
}

/// **Something a kernel reads**: a whole buffer or a checked view of one. The kernel constructors
/// of [`crate::kernels::KernelSet`] take either, check its length against the shape, and bind it.
pub trait KernelInput<'a> {
    /// The bytes the kernel may read.
    fn byte_len(&self) -> usize;
    /// The same bytes, on the host (shared storage).
    fn host_bytes(&self) -> &[u8];
    fn bind(self) -> MetalBinding<'a>;
}

/// **Something a kernel writes**: a whole buffer or a checked view of one.
pub trait KernelOutput<'a> {
    /// The bytes the kernel may write.
    fn byte_len(&self) -> usize;
    fn bind(self) -> MetalBinding<'a>;
}

impl<'a> KernelInput<'a> for &'a MetalBuffer {
    fn byte_len(&self) -> usize {
        MetalBuffer::byte_len(self)
    }

    fn host_bytes(&self) -> &[u8] {
        self.as_bytes()
    }

    fn bind(self) -> MetalBinding<'a> {
        MetalBinding::Read(self)
    }
}

impl<'a> KernelInput<'a> for MetalView<'a> {
    fn byte_len(&self) -> usize {
        self.length
    }

    fn host_bytes(&self) -> &[u8] {
        self.as_bytes()
    }

    fn bind(self) -> MetalBinding<'a> {
        MetalBinding::ReadAt(self)
    }
}

impl<'a> KernelOutput<'a> for &'a mut MetalBuffer {
    fn byte_len(&self) -> usize {
        MetalBuffer::byte_len(self)
    }

    fn bind(self) -> MetalBinding<'a> {
        MetalBinding::Write(self)
    }
}

impl<'a> KernelOutput<'a> for MetalViewMut<'a> {
    fn byte_len(&self) -> usize {
        self.length
    }

    fn bind(self) -> MetalBinding<'a> {
        MetalBinding::WriteAt(self)
    }
}

/// One kernel launch.
///
/// Its fields are private because what a kernel touches is a property of its source, which the
/// encoder cannot see: a kernel can write a buffer bound as [`MetalBinding::Read`], or index past a
/// buffer its parameters overstate. So a dispatch is made either by a constructor of
/// [`crate::kernels::KernelSet`], which knows its own kernels and checks every buffer against the
/// shape, or by [`MetalDispatch::unchecked`], whose caller takes that obligation over.
pub struct MetalDispatch<'a> {
    pipeline: &'a MetalPipeline,
    bindings: Vec<MetalBinding<'a>>,
    threadgroups: [usize; 3],
    /// The grid the device wrote, in place of `threadgroups` ([`MetalDispatch::counted`]).
    grid: Option<(&'a MetalBuffer, usize)>,
    threads_per_threadgroup: [usize; 3],
    /// Made by a `KernelSet` constructor: its inline parameter blocks are held to the sizes the
    /// compiler reflected for them.
    checked: bool,
}

impl<'a> MetalDispatch<'a> {
    /// A dispatch of one of this crate's kernels, whose constructor has checked the bindings
    /// against what the kernel reads and writes.
    pub(crate) fn checked(
        pipeline: &'a MetalPipeline,
        bindings: Vec<MetalBinding<'a>>,
        threadgroups: [usize; 3],
        threads_per_threadgroup: [usize; 3],
    ) -> Self {
        Self {
            pipeline,
            bindings,
            threadgroups,
            grid: None,
            threads_per_threadgroup,
            checked: true,
        }
    }

    /// [`Self::checked`] over **a grid an earlier dispatch wrote**: three `u32`s of threadgroups at byte `at` of `grid`,
    /// read as the dispatch starts. A grid of none runs nothing. Its constructor has checked the bindings against the
    /// largest grid the writer makes.
    ///
    /// # Errors
    ///
    /// Words that lie outside the buffer or on no boundary of four.
    pub(crate) fn counted(
        pipeline: &'a MetalPipeline,
        bindings: Vec<MetalBinding<'a>>,
        (grid, at): (&'a MetalBuffer, usize),
        threads_per_threadgroup: [usize; 3],
    ) -> Result<Self, MetalError> {
        admit_view(grid.byte_len(), at, 12)?;
        Ok(Self {
            grid: Some((grid, at)),
            ..Self::checked(pipeline, bindings, [1; 3], threads_per_threadgroup)
        })
    }

    /// A dispatch of any pipeline, for a program compiled at run time.
    ///
    /// The encoder still refuses what it can see — argument count, inline length, threadgroup
    /// size, an empty grid — but not what only the kernel source knows.
    ///
    /// # Safety
    ///
    /// For the threadgroups and parameters of this dispatch, the kernel:
    ///
    /// - writes only buffers bound as [`MetalBinding::Write`];
    /// - reads and writes only within the requested length of every buffer it is given;
    /// - accesses no buffer index this dispatch does not bind, because every dispatch of one
    ///   [`MetalDevice::run`] shares one encoder and an unbound index still holds the buffer an
    ///   earlier dispatch bound there;
    /// - reads no more inline bytes than the dispatch gives;
    ///
    /// and `pipeline` was made by the device that runs it.
    #[allow(unsafe_code)]
    pub unsafe fn unchecked(
        pipeline: &'a MetalPipeline,
        bindings: Vec<MetalBinding<'a>>,
        threadgroups: [usize; 3],
        threads_per_threadgroup: [usize; 3],
    ) -> Self {
        Self {
            pipeline,
            bindings,
            threadgroups,
            grid: None,
            threads_per_threadgroup,
            checked: false,
        }
    }
}

impl MetalDispatch<'_> {
    fn encode(&self) -> Result<ffi::Encoded<'_>, MetalError> {
        if self.bindings.len() > MAX_ARGUMENTS {
            return Err(MetalError::TooManyArguments {
                count: self.bindings.len(),
                maximum: MAX_ARGUMENTS,
            });
        }
        let threads = self
            .threads_per_threadgroup
            .iter()
            .try_fold(1usize, |product, extent| product.checked_mul(*extent))
            .unwrap_or(usize::MAX);
        let maximum = self.pipeline.max_threads;
        if threads == 0 || threads > maximum {
            return Err(MetalError::InvalidThreadgroup {
                requested: threads,
                maximum,
            });
        }
        if self.threadgroups.contains(&0) {
            return Err(MetalError::EmptyGrid);
        }
        let mut arguments = Vec::with_capacity(self.bindings.len());
        for (index, binding) in self.bindings.iter().enumerate() {
            // **A parameter block is its kernel's struct exactly** (TF-P02-077, design §11): a
            // shorter one leaves the kernel reading past the bytes it was given, a longer one says
            // the host and the source disagree on the fields. Held to the size the compiler
            // reflected, for this crate's own kernels.
            // **Fail closed**: a checked dispatch whose parameter block the compiler reported no size
            // for is refused too, rather than encoded unchecked (TF-P02-077 review).
            if let (true, MetalBinding::Inline(bytes) | MetalBinding::Places(bytes, _)) =
                (self.checked, binding)
            {
                let Some(expected) = self.pipeline.buffer_data_size(index) else {
                    return Err(MetalError::ParameterUnreflected {
                        function: self.pipeline.function.clone(),
                        index,
                    });
                };
                if expected != bytes.len() {
                    return Err(MetalError::ParameterSize {
                        function: self.pipeline.function.clone(),
                        index,
                        given: bytes.len(),
                        expected,
                    });
                }
            }
            arguments.push(match binding {
                MetalBinding::Read(buffer) => ffi::Argument::Buffer(&buffer.buffer, 0),
                MetalBinding::Write(buffer) => ffi::Argument::Buffer(&buffer.buffer, 0),
                MetalBinding::ReadAt(view) => {
                    ffi::Argument::Buffer(&view.buffer.buffer, view.offset)
                }
                MetalBinding::WriteAt(view) => {
                    ffi::Argument::Buffer(&view.buffer.buffer, view.offset)
                }
                MetalBinding::Inline(bytes) | MetalBinding::Places(bytes, _) => {
                    if bytes.is_empty() || bytes.len() > MAX_INLINE_BYTES {
                        return Err(MetalError::InvalidInlineBytes { bytes: bytes.len() });
                    }
                    ffi::Argument::Bytes(bytes)
                }
            });
        }
        let size = |[width, height, depth]: [usize; 3]| ffi::MtlSize {
            width,
            height,
            depth,
        };
        let used = self
            .bindings
            .iter()
            .flat_map(|binding| match binding {
                MetalBinding::Places(_, places) => places
                    .iter()
                    .map(|place| (&place.buffer, true))
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            })
            .collect();
        Ok(ffi::Encoded {
            pipeline: &self.pipeline.pipeline,
            arguments,
            used,
            threadgroups: size(self.threadgroups),
            grid: self.grid.map(|(grid, at)| (&grid.buffer, at)),
            threads_per_threadgroup: size(self.threads_per_threadgroup),
        })
    }
}

/// What one completed command buffer reports.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunReport {
    /// `GPUEndTime - GPUStartTime`: the device's own span for the command buffer.
    pub gpu_seconds: f64,
}

/// **Tests: the device refusing maps** on this thread (another process taking the memory, the
/// memory plan's 3.5): while a [`refusals::Refusing`] lives, every allocation of at least its
/// `from` bytes fails `AllocationFailed`, and [`MetalDevice::free_bytes`] answers its `free`.
#[cfg(test)]
pub(crate) mod refusals {
    use std::cell::Cell;

    thread_local! {
        static REFUSING: Cell<Option<(usize, u64)>> = const { Cell::new(None) };
    }

    /// Refusals on, until it is dropped.
    pub(crate) struct Refusing;

    impl Drop for Refusing {
        fn drop(&mut self) {
            REFUSING.with(|cell| cell.set(None));
        }
    }

    /// Every allocation of at least `from` bytes refused, and `free` the device's free read.
    pub(crate) fn refuse_from(from: usize, free: u64) -> Refusing {
        REFUSING.with(|cell| cell.set(Some((from, free))));
        Refusing
    }

    pub(super) fn refuses(bytes: usize) -> bool {
        REFUSING.with(|cell| cell.get().is_some_and(|(from, _)| bytes >= from))
    }

    pub(super) fn reported_free() -> Option<u64> {
        REFUSING.with(|cell| cell.get().map(|(_, free)| free))
    }
}
