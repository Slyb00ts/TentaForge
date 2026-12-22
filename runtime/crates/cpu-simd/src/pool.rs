// =============================================================================
// File: pool.rs
// Description: The bounded shared CPU worker pool: workers created once and sized to the physical cores, per-request leases of at most eight participants within one L3 domain that shrink to the caller alone under load, spin-then-park waiting, panic propagation and caller-funded scratch, with no allocation per lease or run.
// Example: let mut lease = WorkerPool::global().lease(8); lease.run(tasks, &|task| work(task));
// =============================================================================

//! **The model.** A request (a graph run, an image decode) takes a [`Lease`]: the caller's own
//! thread plus up to seven idle workers, all from one L3 domain. The lease then runs any number of
//! parallel steps ([`Lease::run`], [`Lease::run_with_scratch`]); each step returns only after every
//! participant finished, which is what lets a step borrow the request's data. Dropping the lease
//! returns its workers. A request whose parallel work comes after serial work takes `lease(1)` when
//! it starts (it is then in flight, holding no worker), [`Lease::widen`]s it for its parallel phase
//! and [`Lease::return_helpers`] after it. Workers spin briefly after a step (the next node
//! usually follows within microseconds; a worker a lease holds spins [`LEASED_SPIN`], a free one [`PoolConfig::spin`]) and then park, so an idle pool costs nothing.
//!
//! **Adaptive.** A lease never takes a worker another lease holds, takes at most its fair share of
//! the idle workers (`idle / top-level leases in flight`), and, with [`LoadSignal::System`], no
//! more than the cores the rest of the machine leaves this process. At saturation every request
//! runs on its own thread alone, which the readiness measurements showed is the best throughput
//! (no barrier cost).
//!
//! **The system load policy** ([`LoadSignal::System`], Linux). The process's capacity is its
//! allowed physical cores (the topology reads `Cpus_allowed_list`, which is the
//! `sched_getaffinity` mask, so `taskset` and a cgroup cpuset are respected), capped by the
//! tightest cgroup v2 `cpu.max` quota on the path from the process's cgroup to the root, rounded up
//! to whole CPUs; both are read once, when the pool is created. A lease never takes more helpers
//! than that capacity less the helpers other leases hold and every lease's caller. Only cgroup v2
//! `cpu.max` is read; a cgroup v1 quota (`cpu.cfs_quota_us`) is not.
//!
//! **Per L3 domain** (when the topology names its CPUs). A lease's helpers come from one domain, so
//! the outside load that matters is that domain's: another process saturating the other CCD must
//! not shrink a grant whose own cores are idle. `/proc/stat`'s per-CPU counters are sampled at
//! most every [`DOMAIN_WINDOW`] by one lease (the others use the last sample; no lease waits for a
//! sample and none reads the file twice in a window). A domain's busy CPUs over the window (the
//! sum, over its allowed CPUs, of each CPU's busy share: user, nice, system, irq, softirq and
//! steal against those plus idle and iowait) less this pool's own workers of that domain (the time
//! they were not parked, measured by the workers themselves over the same window) less the leases'
//! callers (which run anywhere, so they are taken off every domain, as the machine-wide count did)
//! is the domain's outside load, rounded to whole CPUs. The domain's free cores are its allowed
//! physical cores less that load (SMT-conservative: a busy logical CPU uses a whole core). The
//! lease takes the domain where the most helpers can be granted. The counters are in clock ticks
//! (10 ms), so a window of 50 ms resolves a CPU's busy share to a fifth and the domain's sum to a
//! fraction of a CPU; the load is an average over the time since the previous sample.
//!
//! **Fallback.** Without CPU identities (another operating system, an unreadable sysfs) or before
//! the second sample, the outside load is `/proc/loadavg`'s running count (sampled at most every
//! 10 ms) less this pool's own non-parked workers and callers, scaled by `allowed / online` CPUs
//! when the process may use only part of the machine (assuming the outside load spreads evenly).
//!
//! **Fork.** The pool's workers are threads of the process that created it; a forked child has
//! none of them (and may inherit their locks held). A pool remembers its creator's pid and compares
//! it (one `getpid`) only off the per-step fast path: when a lease asks for helpers, when a step
//! would wake a parked worker, and when a caller's wait has spun out and would park. In a child a
//! lease grants the caller alone; a step on a lease taken before the fork wakes no worker and its
//! wait stops at the first park (the caller's own share drained every task); a caller that forks
//! from inside its own share gets [`StepAbandonedByFork`] in the child if a helper had already
//! begun its share in the parent (that work is not in the child); dropping the pool leaks its
//! handles instead of waking or joining threads. So a forked child never waits for a worker.
//! Limit: the check is a pid comparison, so a child whose pid equals its creator's number — only
//! possible across pid namespaces (`CLONE_NEWPID`: the child is pid 1 of a new namespace, and the
//! creator may have been pid 1 of its own) — is not recognised as a child.
//!
//! **Nesting.** A lease taken on a thread that is already inside a step (a worker, or a caller
//! running its own share) gets no helpers: it runs inline and cannot wait for a worker that is
//! waiting for it. It is not counted in flight either, so it never shrinks a sibling's fair share.
//! The flag is per thread, not per pool: a worker of one pool that takes a lease on another pool
//! also runs it inline. The same lease cannot be re-entered from inside its own step: `run` borrows it
//! mutably and a step body is a shared `Fn`.
//!
//! **Memory.** Everything is allocated when the pool is created: the worker slots, the threads and
//! their fixed stacks ([`WorkerPool::held_bytes`] is what a ledger charges). A lease is a fixed
//! array; a step's control block lives on the caller's stack. A panic payload is the only
//! allocation, and it is the panicking code's own.
//!
//! **The one `unsafe`.** A worker reads the step's control block through a raw pointer to the
//! caller's stack. That is sound for the same reason `std::thread::scope` is: the caller does not
//! return — not even by unwinding — until every worker it handed the pointer to has signalled that
//! it no longer touches it. Both halves are drop guards, so no panic anywhere can skip them: the
//! caller's wait (`WaitForHelpers`) is armed before the pointer is first stored, and a worker's
//! signal (`Finished`) is armed as soon as it reads the pointer. A second panic's payload is
//! discarded without unwinding (dropped under `catch_unwind`, leaked if its drop panics too).

use std::any::Any;
use std::cell::Cell;
use std::fs::File;
use std::io::Read;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

use crate::affinity;
use crate::topology::CpuTopology;

/// The most participants one request may use: the caller and seven workers (owner decision
/// 2026-10-12: up to eight workers per request).
pub const MAX_PARTICIPANTS: usize = 8;

/// The most participants a [`WorkerPool::lease_spanning`] lease may have: the caller and up to 63
/// workers, from every L3 domain. For a request whose work is bounded by the machine rather than
/// by one domain's cache (a model whose weights stream from memory, a compute-bound prompt pass),
/// as measured (TF-P02-104: a 7950X reads 62.9 GB/s from one of its two domains and 72.7 GB/s
/// from both, and computes twice as much on both).
pub const MAX_SPANNING_PARTICIPANTS: usize = 64;

/// The most workers a pool creates, whatever the machine reports.
pub const MAX_WORKERS: usize = 256;

/// The shortest interval between two samples of the per-CPU counters (the per-domain load).
pub const DOMAIN_WINDOW: Duration = Duration::from_millis(50);

/// How long a worker that a lease holds spins for the next step before it parks (a free worker spins [`PoolConfig::spin`]).
/// Measured on the Supertonic estimator (1,114 nodes, about 400 of them cut over 19 participants): at 30 µs every helper parked
/// between two cut nodes and was woken again (17 parks a step), 150 µs left a quarter of them parking, and 400 µs to 1 ms
/// kept them all spinning; the run fell from 173 to 117 ms.
pub const LEASED_SPIN: Duration = Duration::from_micros(400);

/// A worker's `active_since` while it is parked.
const PARKED: u64 = u64::MAX;

/// How the pool sees load from outside itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadSignal {
    /// Ignore it: only the pool's own idle workers bound a lease.
    Ignore,
    /// Per-L3-domain busy CPUs from `/proc/stat` (else `/proc/loadavg`'s running count) against
    /// the process's cpuset and cgroup v2 quota (Linux; ignored elsewhere); see the module's
    /// system load policy.
    System,
    /// A fixed count of busy threads outside the pool (tests and diagnostics).
    Fixed(usize),
}

/// How a pool is built.
#[derive(Clone, Debug)]
pub struct PoolConfig {
    /// Worker threads; `None` sizes the pool to the physical cores the process may use, or — when
    /// `max_participants` is below [`MAX_PARTICIPANTS`] — to the `max_participants − 1` helpers a
    /// lease can ever be granted (at most the cores), filling the largest domain first, then the
    /// next. A lease draws its helpers from one domain, so one lease takes them all only when the
    /// largest domain has at least `max_participants − 1` cores; with two four-core domains and a
    /// cap of seven, six workers are spawned (four and two) and one lease gets five participants.
    pub workers: Option<usize>,
    /// The most participants per lease, the caller included; clamped to `1..=MAX_PARTICIPANTS`.
    /// With default sizing the cap is also process-wide: the pool then has only
    /// `max_participants − 1` workers, which concurrent leases share.
    pub max_participants: usize,
    /// How long a worker spins for the next step before it parks, and how long a caller spins for
    /// its workers before it parks.
    pub spin: Duration,
    /// How long a worker that a lease holds spins for the next step before it parks: the lease's request is running, so its next
    /// step usually follows within a node or two, and a parked worker costs a wake-up (tens of microseconds) at the next step.
    pub leased_spin: Duration,
    /// Each worker's stack. Kernels keep their scratch in caller-funded memory, not on it.
    pub stack_bytes: usize,
    /// Pin each worker to its L3 domain's CPUs (when the topology is known).
    pub pin_to_domains: bool,
    /// Outside load.
    pub load: LoadSignal,
    /// The topology to size and place by; `None` detects it.
    pub topology: Option<CpuTopology>,
    /// The logical CPUs to treat as performance-class (the rest of a domain are efficiency cores): `None` reads the kernel's capacities and frequencies
    /// ([`crate::topology::performance_split`]). Tests and diagnostics name them.
    pub performance_cpus: Option<Vec<usize>>,
}

/// The flag that lowers the participants per lease of [`WorkerPool::global`] ([`cap_participants`]):
/// `1` to `8`. It never raises the ceiling ([`MAX_PARTICIPANTS`]).
pub const PARTICIPANTS_CAP_FLAG: &str = "--cpu-participants";

/// The flag that chooses the outside load [`WorkerPool::global`] reads ([`load_signal`]): `system`
/// (the default, [`LoadSignal::System`]: the per-L3-domain `/proc/stat` signal, with
/// `/proc/loadavg` as its fallback) or `ignore` ([`LoadSignal::Ignore`], for a machine whose `/proc`
/// counters do not describe this process's CPUs, such as a container that sees the host's, and for
/// measurement on reserved cores).
pub const LOAD_SIGNAL_FLAG: &str = "--cpu-load";

/// The operator's participants cap ([`cap_participants`]), read when the global pool is made.
static PARTICIPANTS_CAP: OnceLock<String> = OnceLock::new();

/// The operator's load signal ([`load_signal`]), read when the global pool is made.
static LOAD_SIGNAL: OnceLock<String> = OnceLock::new();

/// Keeps `written` in `cell` for [`WorkerPool::global`], refused when the pool already exists or
/// the flag was written twice.
fn keep_for_global(cell: &OnceLock<String>, flag: &str, written: &str) -> Result<(), String> {
    let _startup = lock(&STARTUP);
    if GLOBAL.get().is_some() {
        return Err(format!(
            "{flag} is set before the CPU pool starts; the pool already runs"
        ));
    }
    cell.set(written.to_owned())
        .map_err(|_| format!("{flag} is named once"))
}

/// **Lowers the participants per lease of the process-wide pool** (`tenta --cpu-participants <n>`),
/// before the pool starts: `1` to [`MAX_PARTICIPANTS`].
///
/// # Errors
///
/// A value outside `1` to [`MAX_PARTICIPANTS`], a second value, or one written after the pool
/// started.
pub fn cap_participants(written: &str) -> Result<(), String> {
    if let [Some(refusal), _] = PoolConfig::from_written(Some(written), None).1 {
        return Err(refusal);
    }
    keep_for_global(&PARTICIPANTS_CAP, PARTICIPANTS_CAP_FLAG, written)
}

/// **Chooses the outside load the process-wide pool reads** (`tenta --cpu-load <system|ignore>`),
/// before the pool starts.
///
/// # Errors
///
/// A value that is not `system` or `ignore`, a second value, or one written after the pool started.
pub fn load_signal(written: &str) -> Result<(), String> {
    if let [_, Some(refusal)] = PoolConfig::from_written(None, Some(written)).1 {
        return Err(refusal);
    }
    keep_for_global(&LOAD_SIGNAL, LOAD_SIGNAL_FLAG, written)
}

impl PoolConfig {
    /// [`PoolConfig::default`] with the values of [`PARTICIPANTS_CAP_FLAG`] and
    /// [`LOAD_SIGNAL_FLAG`] applied, and a warning for each value that is not recognised (that
    /// value is then ignored). Pure, so [`WorkerPool::global`]'s rule is tested.
    #[must_use]
    pub fn from_written(
        participants: Option<&str>,
        load: Option<&str>,
    ) -> (PoolConfig, [Option<String>; 2]) {
        let mut config = PoolConfig::default();
        let mut warnings = [None, None];
        if let Some(value) = participants {
            match value.trim().parse::<usize>() {
                Ok(cap) if (1..=MAX_PARTICIPANTS).contains(&cap) => {
                    config.max_participants = cap;
                }
                _ => {
                    warnings[0] = Some(format!(
                        "{PARTICIPANTS_CAP_FLAG} {value:?} is not 1 to {MAX_PARTICIPANTS}; \
                         the pool keeps {MAX_PARTICIPANTS} participants per lease"
                    ));
                }
            }
        }
        if let Some(value) = load {
            match value.trim().to_ascii_lowercase().as_str() {
                "system" => config.load = LoadSignal::System,
                "ignore" => config.load = LoadSignal::Ignore,
                _ => {
                    warnings[1] = Some(format!(
                        "{LOAD_SIGNAL_FLAG} {value:?} is not `system` or `ignore`; \
                         the pool reads the system load"
                    ));
                }
            }
        }
        (config, warnings)
    }
}

impl Default for PoolConfig {
    fn default() -> PoolConfig {
        PoolConfig {
            workers: None,
            max_participants: MAX_PARTICIPANTS,
            spin: Duration::from_micros(30),
            leased_spin: LEASED_SPIN,
            stack_bytes: 256 * 1024,
            pin_to_domains: true,
            load: LoadSignal::System,
            topology: None,
            performance_cpus: None,
        }
    }
}

/// The performance and efficiency CPUs of `cpus`: the named ones, or what the kernel says.
fn core_classes(named: Option<&[usize]>, cpus: &[usize]) -> Option<(Vec<usize>, Vec<usize>)> {
    match named {
        None => crate::topology::performance_split(cpus),
        Some(fast) => {
            let (fast, slow): (Vec<usize>, Vec<usize>) =
                cpus.iter().partition(|cpu| fast.contains(cpu));
            (!fast.is_empty() && !slow.is_empty()).then_some((fast, slow))
        }
    }
}

/// Counters for diagnostics and evidence. Monotonic since the pool was created, but for
/// `workers`, `pinned_workers`, `domains` and `held_workers`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Worker threads running.
    pub workers: usize,
    /// Workers whose affinity the kernel accepted.
    pub pinned_workers: usize,
    /// L3 domains the workers are grouped into.
    pub domains: usize,
    /// Leases granted (including inline ones).
    pub leases: u64,
    /// Leases that got no helper because the thread was already inside a step.
    pub nested_inline: u64,
    /// Helpers granted across all leases.
    pub helpers_granted: u64,
    /// Steps that dispatched to at least one helper.
    pub parallel_steps: u64,
    /// Times a worker parked after its spin window.
    pub worker_parks: u64,
    /// Times a caller parked waiting for its helpers.
    pub caller_parks: u64,
    /// Workers held by leases now (not monotonic).
    pub held_workers: usize,
}

/// A caller passed fewer scratch slots than a step needs (at least one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchShortfall {
    /// Slots needed: the lease's participants for the step.
    pub needed: usize,
    /// Slots given.
    pub available: usize,
}

thread_local! {
    /// Set on pool workers for their whole life, and on a caller while it runs a step.
    static INSIDE_STEP: Cell<bool> = const { Cell::new(false) };
}

/// One step's control block. It lives on the caller's stack for the duration of the step.
struct Step<'a> {
    /// The body each participant runs once, with its participant index.
    body: &'a (dyn Fn(usize) + Sync),
    /// Helpers that have not yet finished with this block.
    pending: AtomicUsize,
    /// Helpers that have started running `body`. Read only in a forked child, to tell whether a
    /// helper's share of the step happened in the parent and is lost here.
    started: AtomicUsize,
    /// Set by the caller's wait when it found itself in a forked child, where the helpers do not
    /// exist and `pending` can never reach zero.
    abandoned: AtomicBool,
    /// The first panic of any participant.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Set once `panic` holds a payload, so a step that did not panic never locks the mutex: on
    /// platforms whose `Mutex` allocates its lock at first use (macOS) a lock would allocate once
    /// per step.
    panicked: AtomicBool,
    /// Woken by the helper that finishes last.
    caller: Thread,
}

impl Step<'_> {
    /// Keeps the first panic and discards any later one. Never unwinds: a discarded payload is
    /// dropped under `catch_unwind`, and if its drop panics in turn, that second payload is
    /// leaked with `mem::forget` (as `std::thread::scope` treats a result whose drop panics as
    /// unrecoverable; leaking is the sound choice that keeps the process alive).
    fn record_panic(&self, payload: Box<dyn Any + Send>) {
        let discarded = {
            let mut slot = lock(&self.panic);
            if slot.is_none() {
                *slot = Some(payload);
                self.panicked.store(true, Ordering::Release);
                None
            } else {
                Some(payload)
            }
        };
        if let Some(payload) = discarded
            && let Err(again) = panic::catch_unwind(AssertUnwindSafe(move || drop(payload)))
        {
            std::mem::forget(again);
        }
    }
}

/// Armed by `Lease::step` before the first helper sees the step's address, so every way out of
/// `step` — return or unwind, from any line after arming — first waits until no helper touches the
/// `Step` any more. Its `drop` only spins, parks and reads atomics, none of which can panic.
///
/// **Fork.** Only when the spin window has passed and it would park does the wait ask whether this
/// is still the creating process (one `getpid`, off the fast path). In a forked child no helper
/// exists, so nothing can touch the `Step` and leaving is sound; it marks the step `abandoned`.
struct WaitForHelpers<'s, 'b> {
    step: &'s Step<'b>,
    pool: &'s Shared,
}

impl Drop for WaitForHelpers<'_, '_> {
    fn drop(&mut self) {
        let started = Instant::now();
        let mut spins: u32 = 0;
        while self.step.pending.load(Ordering::Acquire) != 0 {
            spins = spins.wrapping_add(1);
            if !spins.is_multiple_of(64) || started.elapsed() < self.pool.spin {
                std::hint::spin_loop();
            } else {
                if self.pool.forked() {
                    self.step.abandoned.store(true, Ordering::Relaxed);
                    return;
                }
                self.pool.stats_caller_parks.fetch_add(1, Ordering::Relaxed);
                thread::park_timeout(Duration::from_millis(1));
            }
        }
    }
}

/// The panic a step raises in a forked child when a helper had already started its share of the
/// step in the parent before the fork (the caller forked from inside its own share): that work
/// happened in the parent's memory only, so the child's step is incomplete. Zero-sized, so raising
/// it allocates nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepAbandonedByFork;

/// Held by a worker while it runs a step: its drop is the worker's last access to the `Step`
/// (the `pending` decrement), so the decrement happens on every way out of the step, unwinding
/// included, and a worker can never leave a caller waiting.
struct Finished<'s, 'b> {
    step: &'s Step<'b>,
    caller: Thread,
}

impl Drop for Finished<'_, '_> {
    fn drop(&mut self) {
        // The last access to the `Step`: after the decrement the caller may return and free it,
        // so only the owned `caller` handle is used afterwards.
        if self.step.pending.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.caller.unpark();
        }
    }
}

/// One worker's mailbox.
struct WorkerSlot {
    /// Held by a lease.
    leased: AtomicBool,
    /// The worker thread is running its loop.
    alive: AtomicBool,
    /// Bumped once per command; the worker runs a command when it sees a new value.
    command: AtomicU64,
    /// The step to run, valid while the dispatching caller waits for it.
    step: AtomicPtr<Step<'static>>,
    /// The participant index for that step.
    participant: AtomicUsize,
    /// The worker is parked (or about to park) on `wake`.
    sleeping: AtomicBool,
    /// Nanoseconds since the pool's epoch at which the worker last left its park (or started), or
    /// [`PARKED`]: what the per-domain load subtracts as this pool's own.
    active_since: AtomicU64,
    lock: Mutex<()>,
    wake: Condvar,
    /// Index into `Shared::domains`.
    domain: usize,
}

struct DomainSlots {
    /// Worker slot indices of this domain.
    start: usize,
    end: usize,
    /// The CPUs its workers are pinned to (empty: not pinned).
    cpus: Vec<usize>,
    /// How many of its first workers are pinned to performance cores (zero on a uniform machine or an unpinned pool): a spanning lease takes these first.
    fast: usize,
    /// The domain's allowed CPUs (empty when the topology does not name them) and physical cores,
    /// for the per-domain load.
    load_cpus: Vec<usize>,
    cores: usize,
    /// Nanoseconds its workers spent not parked, summed at each park.
    active_ns: AtomicU64,
    /// Its outside load in thousandths of a CPU, from the last two samples.
    outside_milli: AtomicU64,
}

struct Shared {
    /// The CPUs named performance-class by the configuration, if any.
    performance_cpus: Option<Vec<usize>>,
    slots: Box<[WorkerSlot]>,
    domains: Box<[DomainSlots]>,
    max_participants: usize,
    spin: Duration,
    leased_spin: Duration,
    load: LoadSignal,
    physical_cores: usize,
    /// What `LoadSignal::System` measures against, read once at creation.
    share: SystemShare,
    /// The pid of the process that created the pool (and its workers).
    creator_pid: AtomicU32,
    shutdown: AtomicBool,
    active_leases: AtomicUsize,
    /// Workers currently not parked (spinning or running).
    running_workers: AtomicUsize,
    epoch: Instant,
    load_sampled_at_ns: AtomicU64,
    load_running: AtomicUsize,
    /// The per-CPU sampler (taken with `try_lock` by at most one lease at a time), when the
    /// topology names the CPUs and the load signal is the system's.
    sampler: Option<Mutex<StatSampler>>,
    /// When the per-domain loads were last computed (ns since `epoch`), or `u64::MAX` before the
    /// second sample.
    domain_sampled_at_ns: AtomicU64,
    pinned: AtomicUsize,
    /// Workers that have entered their loop (their thread start-up, and its allocations, done).
    started: AtomicUsize,
    stats_leases: AtomicU64,
    stats_nested: AtomicU64,
    stats_helpers: AtomicU64,
    stats_parallel: AtomicU64,
    stats_worker_parks: AtomicU64,
    stats_caller_parks: AtomicU64,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The bounded worker pool. One process-wide instance ([`WorkerPool::global`]) serves every
/// consumer; tests build their own and drop them.
pub struct WorkerPool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    held_bytes: usize,
}

impl std::fmt::Debug for WorkerPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerPool")
            .field("stats", &self.stats())
            .field("held_bytes", &self.held_bytes)
            .finish()
    }
}

/// The process-wide pool behind [`WorkerPool::global`].
static GLOBAL: OnceLock<WorkerPool> = OnceLock::new();
/// Settings and cold starts share a critical section. An accepted setting
/// must precede the snapshot used to construct the pool.
static STARTUP: Mutex<()> = Mutex::new(());

impl WorkerPool {
    /// Whether [`WorkerPool::global`] has already created the process-wide pool.
    #[must_use]
    pub fn global_started() -> bool {
        GLOBAL.get().is_some()
    }

    /// The current process pool charge or the price of starting every
    /// configured worker on the current topology. No worker starts here.
    /// Use [`Self::global_under`] to enforce the quote at acquisition.
    #[must_use]
    pub fn global_reservation_bytes() -> usize {
        GLOBAL
            .get()
            .map_or_else(|| Self::planned_global().1, Self::held_bytes)
    }

    /// Initialize or borrow the shared pool only within the supplied budget.
    ///
    /// # Errors
    ///
    /// Returns the required charge when the current topology, settings or a
    /// pool initialized by another caller requires more than the reservation.
    pub fn global_under(limit: usize) -> Result<&'static Self, usize> {
        let checked = |pool: &'static Self| {
            let bytes = pool.held_bytes();
            if bytes > limit { Err(bytes) } else { Ok(pool) }
        };
        if let Some(pool) = GLOBAL.get() {
            return checked(pool);
        }
        let _startup = lock(&STARTUP);
        if let Some(pool) = GLOBAL.get() {
            return checked(pool);
        }
        let (config, bytes) = Self::planned_global();
        if bytes > limit {
            return Err(bytes);
        }
        checked(GLOBAL.get_or_init(|| Self::new(config)))
    }

    fn planned_global() -> (PoolConfig, usize) {
        let (mut config, _) = PoolConfig::from_written(
            PARTICIPANTS_CAP.get().map(String::as_str),
            LOAD_SIGNAL.get().map(String::as_str),
        );
        let topology = CpuTopology::detect();
        let workers = Self::worker_count(&config, topology.physical_cores());
        let bytes = Self::worker_bytes(workers, workers, config.stack_bytes);
        config.topology = Some(topology);
        (config, bytes)
    }

    fn worker_count(config: &PoolConfig, physical_cores: usize) -> usize {
        let max_participants = config.max_participants.clamp(1, MAX_PARTICIPANTS);
        // Capped by default sizing: only the helpers one lease can be granted, packed into the
        // largest domains (a lease takes its helpers from one domain).
        let packed = config.workers.is_none() && max_participants < MAX_PARTICIPANTS;
        if packed {
            (max_participants - 1).min(physical_cores)
        } else {
            config.workers.unwrap_or(physical_cores)
        }
        .min(MAX_WORKERS)
    }

    fn worker_bytes(threads: usize, slots: usize, stack: usize) -> usize {
        threads * stack.max(64 * 1024)
            + slots * std::mem::size_of::<WorkerSlot>()
            + std::mem::size_of::<Shared>()
    }

    /// The process-wide pool, created on first use and never dropped: [`PoolConfig::default`] with
    /// the operator's [`cap_participants`] and [`load_signal`] applied ([`PoolConfig::from_written`];
    /// both were refused when written, so no warning is expected here).
    pub fn global() -> &'static WorkerPool {
        if let Some(pool) = GLOBAL.get() {
            return pool;
        }
        let _startup = lock(&STARTUP);
        GLOBAL.get_or_init(|| {
            let (config, warnings) = PoolConfig::from_written(
                PARTICIPANTS_CAP.get().map(String::as_str),
                LOAD_SIGNAL.get().map(String::as_str),
            );
            for warning in warnings.iter().flatten() {
                eprintln!("warning: {warning}");
            }
            WorkerPool::new(config)
        })
    }

    /// The most participants one lease of this pool can have, the caller included: the configured
    /// ceiling, at most [`MAX_PARTICIPANTS`].
    #[must_use]
    pub fn max_participants(&self) -> usize {
        self.shared.max_participants
    }

    /// Creates a pool and its workers. A worker whose thread cannot be spawned is left out; the
    /// pool works with the rest (with none, every lease runs on the caller alone).
    #[must_use]
    pub fn new(config: PoolConfig) -> WorkerPool {
        WorkerPool::with_share(config, None)
    }

    /// [`WorkerPool::new`], with the system share given instead of read (the unit tests' machine).
    fn with_share(config: PoolConfig, share: Option<SystemShare>) -> WorkerPool {
        let topology = config.topology.clone().unwrap_or_else(CpuTopology::detect);
        let physical_cores = topology.physical_cores();
        let max_participants = config.max_participants.clamp(1, MAX_PARTICIPANTS);
        let packed = config.workers.is_none() && max_participants < MAX_PARTICIPANTS;
        let workers = Self::worker_count(&config, physical_cores);

        // Distribute the workers over the domains in proportion to their cores, largest first,
        // so each domain gets as many workers as it has cores when sized by the default.
        let mut domains = Vec::new();
        let mut slots = Vec::with_capacity(workers);
        let mut remaining = workers;
        let domain_list = topology.domains();
        for (index, domain) in domain_list.iter().enumerate() {
            let share = if packed {
                remaining.min(domain.physical_cores)
            } else if index + 1 == domain_list.len() {
                remaining
            } else {
                (workers * domain.physical_cores)
                    .div_ceil(physical_cores)
                    .min(remaining)
            };
            let start = slots.len();
            for _ in 0..share {
                slots.push(WorkerSlot {
                    leased: AtomicBool::new(false),
                    alive: AtomicBool::new(false),
                    command: AtomicU64::new(0),
                    step: AtomicPtr::new(std::ptr::null_mut()),
                    participant: AtomicUsize::new(0),
                    sleeping: AtomicBool::new(false),
                    active_since: AtomicU64::new(PARKED),
                    lock: Mutex::new(()),
                    wake: Condvar::new(),
                    domain: domains.len(),
                });
            }
            remaining -= share;
            let fast = if topology.is_known() && config.pin_to_domains {
                core_classes(config.performance_cpus.as_deref(), &domain.cpus)
                    .map_or(0, |(fast, _)| fast.len().min(share))
            } else {
                0
            };
            domains.push(DomainSlots {
                start,
                end: slots.len(),
                fast,
                cpus: if topology.is_known() && config.pin_to_domains {
                    domain.cpus.clone()
                } else {
                    Vec::new()
                },
                load_cpus: if topology.is_known() {
                    domain.cpus.clone()
                } else {
                    Vec::new()
                },
                cores: domain.physical_cores,
                active_ns: AtomicU64::new(0),
                outside_milli: AtomicU64::new(0),
            });
        }
        let sampler = (config.load == LoadSignal::System
            && domains.iter().all(|domain| !domain.load_cpus.is_empty()))
        .then(|| Mutex::new(StatSampler::new(&domains, StatSource::Proc)));

        let shared = Arc::new(Shared {
            performance_cpus: config.performance_cpus.clone(),
            slots: slots.into_boxed_slice(),
            domains: domains.into_boxed_slice(),
            max_participants,
            spin: config.spin,
            leased_spin: config.leased_spin.max(config.spin),
            load: config.load,
            physical_cores,
            share: share.unwrap_or_else(|| SystemShare::read(&topology, physical_cores)),
            creator_pid: AtomicU32::new(std::process::id()),
            shutdown: AtomicBool::new(false),
            active_leases: AtomicUsize::new(0),
            running_workers: AtomicUsize::new(0),
            epoch: Instant::now(),
            load_sampled_at_ns: AtomicU64::new(u64::MAX),
            load_running: AtomicUsize::new(0),
            sampler,
            domain_sampled_at_ns: AtomicU64::new(u64::MAX),
            pinned: AtomicUsize::new(0),
            started: AtomicUsize::new(0),
            stats_leases: AtomicU64::new(0),
            stats_nested: AtomicU64::new(0),
            stats_helpers: AtomicU64::new(0),
            stats_parallel: AtomicU64::new(0),
            stats_worker_parks: AtomicU64::new(0),
            stats_caller_parks: AtomicU64::new(0),
        });

        // Everything is allocated when the pool is created, the locks included: where a `std`
        // `Mutex` or `Condvar` allocates its system object at first use (macOS) a later first
        // lock would allocate inside a lease, and a refused allocation there aborts the process.
        for slot in &shared.slots {
            drop(lock(&slot.lock));
            slot.wake.notify_all();
        }
        if let Some(sampler) = &shared.sampler {
            drop(lock(sampler));
        }

        let mut threads = Vec::with_capacity(shared.slots.len());
        let stack_bytes = config.stack_bytes.max(64 * 1024);
        for index in 0..shared.slots.len() {
            let worker_shared = Arc::clone(&shared);
            let spawned = thread::Builder::new()
                .name(format!("tenta-cpu-{index}"))
                .stack_size(stack_bytes)
                .spawn(move || worker_main(&worker_shared, index));
            match spawned {
                Ok(handle) => {
                    if let Some(slot) = shared.slots.get(index) {
                        slot.alive.store(true, Ordering::Release);
                    }
                    threads.push(handle);
                }
                Err(_) => {
                    // Never leased: the slot stays out of every grant.
                    if let Some(slot) = shared.slots.get(index) {
                        slot.leased.store(true, Ordering::Release);
                    }
                }
            }
        }
        // Return only once every worker has started: a thread's own start-up (its name, its
        // stack-overflow handler) allocates, and that belongs to creating the pool, not to the
        // first request that happens to wake the worker.
        while shared.started.load(Ordering::Acquire) < threads.len() {
            thread::sleep(Duration::from_micros(50));
        }
        // The first per-CPU sample: the next one, a window later, gives the domains' loads.
        if let Some(sampler) = &shared.sampler {
            lock(sampler).sample(&shared, shared.now_ns());
        }
        let held_bytes = Self::worker_bytes(threads.len(), shared.slots.len(), stack_bytes);
        WorkerPool {
            shared,
            threads,
            held_bytes,
        }
    }

    /// Bytes this pool holds for its lifetime: worker stacks (reserved address space, committed as
    /// touched) and the slot table. What a device ledger charges once as process-held memory.
    #[must_use]
    pub const fn held_bytes(&self) -> usize {
        self.held_bytes
    }

    /// Diagnostics.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        let s = &self.shared;
        PoolStats {
            workers: self.threads.len(),
            pinned_workers: s.pinned.load(Ordering::Relaxed),
            domains: s.domains.len(),
            leases: s.stats_leases.load(Ordering::Relaxed),
            nested_inline: s.stats_nested.load(Ordering::Relaxed),
            helpers_granted: s.stats_helpers.load(Ordering::Relaxed),
            parallel_steps: s.stats_parallel.load(Ordering::Relaxed),
            worker_parks: s.stats_worker_parks.load(Ordering::Relaxed),
            caller_parks: s.stats_caller_parks.load(Ordering::Relaxed),
            held_workers: s
                .slots
                .iter()
                .filter(|slot| {
                    slot.alive.load(Ordering::Acquire) && slot.leased.load(Ordering::Acquire)
                })
                .count(),
        }
    }

    /// Takes up to `max_participants` participants (the caller included) for one request.
    ///
    /// The grant is `1 + helpers`, where the helpers are idle workers of one L3 domain, bounded by
    /// the pool's per-lease ceiling and this lease's fair share of the idle workers. Under
    /// [`LoadSignal::System`] they are also bounded by the cores the machine leaves free: per
    /// domain when the topology names its CPUs (the domain is then the one where the most helpers
    /// can be granted), else machine-wide; and by the process's capacity less its other leases'
    /// helpers and callers. Otherwise the domain is the one with the most idle workers. It never
    /// waits: a busy pool grants the caller alone.
    #[must_use]
    pub fn lease(&self, max_participants: usize) -> Lease<'_> {
        let s = &*self.shared;
        s.stats_leases.fetch_add(1, Ordering::Relaxed);
        let inline = Lease {
            pool: s,
            helpers: [0; MAX_SPANNING_PARTICIPANTS - 1],
            count: 0,
            counted: false,
        };
        if INSIDE_STEP.get() {
            // Nested: inline and not in flight, so it never shrinks a sibling's fair share.
            s.stats_nested.fetch_add(1, Ordering::Relaxed);
            return inline;
        }
        let wanted = max_participants.clamp(1, s.max_participants) - 1;
        // Once per request that asks for helpers (one `getpid`): a forked child has no workers.
        if wanted > 0 && s.forked() {
            return inline;
        }
        let in_flight = s.active_leases.fetch_add(1, Ordering::AcqRel) + 1;
        let mut lease = Lease {
            counted: true,
            ..inline
        };
        if wanted > 0 {
            s.grant(&mut lease, wanted, in_flight);
        }
        lease
    }

    /// **Takes up to `max_participants` participants from every L3 domain** (the caller included,
    /// at most [`MAX_SPANNING_PARTICIPANTS`]): [`WorkerPool::lease`]'s policy — never a worker
    /// another lease holds, at most this lease's fair share of the idle workers, under
    /// [`LoadSignal::System`] no more than the cores the machine leaves free in each domain and
    /// the process's capacity less its other leases — with the helpers taken from the domain where
    /// the most can be granted first (it holds the caller's share), then from the next, and so on.
    /// It shrinks under load as `lease` does and never waits. A pool configured to fewer
    /// participants per lease than [`MAX_PARTICIPANTS`] ([`PARTICIPANTS_CAP_FLAG`]) keeps that
    /// cap here too.
    #[must_use]
    pub fn lease_spanning(&self, max_participants: usize) -> Lease<'_> {
        let s = &*self.shared;
        s.stats_leases.fetch_add(1, Ordering::Relaxed);
        let inline = Lease {
            pool: s,
            helpers: [0; MAX_SPANNING_PARTICIPANTS - 1],
            count: 0,
            counted: false,
        };
        if INSIDE_STEP.get() {
            s.stats_nested.fetch_add(1, Ordering::Relaxed);
            return inline;
        }
        let ceiling = if s.max_participants < MAX_PARTICIPANTS {
            s.max_participants
        } else {
            MAX_SPANNING_PARTICIPANTS
        };
        let wanted = max_participants.clamp(1, ceiling) - 1;
        if wanted > 0 && s.forked() {
            return inline;
        }
        let in_flight = s.active_leases.fetch_add(1, Ordering::AcqRel) + 1;
        let mut lease = Lease {
            counted: true,
            ..inline
        };
        if wanted > 0 {
            s.grant_spanning(&mut lease, wanted, in_flight);
        }
        lease
    }
}

impl Shared {
    /// Grants `lease` up to `wanted` helpers, `in_flight` top-level leases being in flight (this
    /// one included): the policy of [`WorkerPool::lease`].
    fn grant(&self, lease: &mut Lease<'_>, wanted: usize, in_flight: usize) {
        let s = self;
        let in_flight = in_flight.max(1);
        let idle = |slot: &WorkerSlot| {
            slot.alive.load(Ordering::Acquire) && !slot.leased.load(Ordering::Acquire)
        };
        let idle_in = |domain: &DomainSlots| {
            s.slots
                .get(domain.start..domain.end)
                .map_or(0, |slots| slots.iter().filter(|slot| idle(slot)).count())
        };
        let idle_total = s.slots.iter().filter(|slot| idle(slot)).count();
        let mut budget = wanted.min(idle_total / in_flight);
        // With the per-domain load: the callers to take off each domain's outside load, and the
        // process's own cap (its capacity less the helpers other leases hold and every caller).
        let per_domain = s.load == LoadSignal::System && s.domain_loads();
        if per_domain {
            let alive = s
                .slots
                .iter()
                .filter(|slot| slot.alive.load(Ordering::Acquire))
                .count();
            let own = alive.saturating_sub(idle_total) + in_flight;
            budget = budget.min(s.share.capacity.saturating_sub(own));
        }
        let domain_caps = per_domain.then_some(in_flight);
        if domain_caps.is_none()
            && let Some(free) = s.free_cores(in_flight)
        {
            budget = budget.min(free.saturating_sub(1));
        }
        if budget == 0 {
            return;
        }
        // The domain where the most helpers can be granted (its idle workers, bounded by its free
        // cores less the caller when the per-domain load is known); ties go to the first (the
        // largest domain).
        let grantable = |domain: &DomainSlots| {
            let idle = idle_in(domain);
            match domain_caps {
                Some(callers) => idle.min(domain_free_cores(domain, callers).saturating_sub(1)),
                None => idle,
            }
        };
        let best = s
            .domains
            .iter()
            .map(grantable)
            .enumerate()
            .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
            .filter(|(_, helpers)| *helpers > 0)
            .map(|(index, helpers)| {
                budget = budget.min(helpers);
                index
            });
        let Some(domain) = best.and_then(|index| s.domains.get(index)) else {
            return;
        };
        // **A lease inside a domain of performance and efficiency cores takes only the performance workers** (the first `fast` of the domain): a barrier waits for its slowest
        // participant, and an efficiency core in a small pass made a short request 2.7x slower on a GB10. A pass that wants the whole machine leases across domains
        // ([`WorkerPool::lease_spanning`]).
        if domain.fast > 0 {
            budget = budget.min(domain.fast);
        }
        for index in domain.start..domain.end {
            if lease.count == budget {
                break;
            }
            let Some(slot) = s.slots.get(index) else {
                break;
            };
            if slot.alive.load(Ordering::Acquire)
                && slot
                    .leased
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                if let (Some(entry), Ok(index)) =
                    (lease.helpers.get_mut(lease.count), u16::try_from(index))
                {
                    *entry = index;
                    lease.count += 1;
                } else {
                    slot.leased.store(false, Ordering::Release);
                    break;
                }
            }
        }
        s.stats_helpers
            .fetch_add(lease.count as u64, Ordering::Relaxed);
    }
}

impl Shared {
    /// Grants `lease` up to `wanted` helpers from every domain: [`WorkerPool::lease_spanning`]'s
    /// policy, [`Shared::grant`]'s bounds taken domain by domain.
    fn grant_spanning(&self, lease: &mut Lease<'_>, wanted: usize, in_flight: usize) {
        let s = self;
        let in_flight = in_flight.max(1);
        let idle = |slot: &WorkerSlot| {
            slot.alive.load(Ordering::Acquire) && !slot.leased.load(Ordering::Acquire)
        };
        let idle_in = |domain: &DomainSlots| {
            s.slots
                .get(domain.start..domain.end)
                .map_or(0, |slots| slots.iter().filter(|slot| idle(slot)).count())
        };
        let idle_total = s.slots.iter().filter(|slot| idle(slot)).count();
        let mut budget = wanted.min(idle_total / in_flight);
        let per_domain = s.load == LoadSignal::System && s.domain_loads();
        if per_domain {
            let alive = s
                .slots
                .iter()
                .filter(|slot| slot.alive.load(Ordering::Acquire))
                .count();
            let own = alive.saturating_sub(idle_total) + in_flight;
            budget = budget.min(s.share.capacity.saturating_sub(own));
        } else if let Some(free) = s.free_cores(in_flight) {
            budget = budget.min(free.saturating_sub(1));
        }
        // never more threads than cores: every lease's caller holds one
        budget = budget.min(s.physical_cores.saturating_sub(in_flight));
        if budget == 0 {
            return;
        }
        // Each domain's grantable helpers: its idle workers, bounded by its free cores when the
        // per-domain load is known; the caller's core is taken off the first (best) domain.
        let mut order: [(usize, usize); 64] = [(0, 0); 64];
        let domains = s.domains.len().min(order.len());
        for ((index, domain), slot) in s.domains.iter().enumerate().zip(order.iter_mut()) {
            let grantable = if per_domain {
                idle_in(domain).min(domain_free_cores(domain, in_flight))
            } else {
                idle_in(domain)
            };
            *slot = (index, grantable);
        }
        let order = order.get_mut(..domains).unwrap_or_default();
        // the most grantable first; ties to the first (the largest domain)
        order.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        if let Some(first) = order.first_mut()
            && per_domain
        {
            first.1 = first.1.saturating_sub(1);
        }
        // Two passes over the domains: the performance cores of every domain first, then the efficiency cores (a uniform machine's domain is all "first").
        let mut taken = [0_usize; 64];
        for pass in 0..2 {
            for &(index, grantable) in order.iter() {
                let Some(domain) = s.domains.get(index) else {
                    continue;
                };
                let first_end = if domain.fast > 0 {
                    domain.start + domain.fast
                } else {
                    domain.end
                };
                let range = if pass == 0 {
                    domain.start..first_end
                } else {
                    first_end..domain.end
                };
                for slot_index in range {
                    if lease.count == budget || taken.get(index).is_none_or(|&t| t >= grantable) {
                        break;
                    }
                    let Some(slot) = s.slots.get(slot_index) else {
                        break;
                    };
                    if slot.alive.load(Ordering::Acquire)
                        && slot
                            .leased
                            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                            .is_ok()
                    {
                        if let (Some(entry), Ok(slot_index)) = (
                            lease.helpers.get_mut(lease.count),
                            u16::try_from(slot_index),
                        ) {
                            *entry = slot_index;
                            lease.count += 1;
                            if let Some(t) = taken.get_mut(index) {
                                *t += 1;
                            }
                        } else {
                            slot.leased.store(false, Ordering::Release);
                            break;
                        }
                    }
                }
                if lease.count == budget {
                    break;
                }
            }
            if lease.count == budget {
                break;
            }
        }
        s.stats_helpers
            .fetch_add(lease.count as u64, Ordering::Relaxed);
    }

    /// Whether this is not the process that created the pool (a forked child): its workers do not
    /// exist here.
    fn forked(&self) -> bool {
        std::process::id() != self.creator_pid.load(Ordering::Relaxed)
    }

    /// Nanoseconds since the pool's epoch.
    fn now_ns(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX - 1)
    }

    /// Whether the per-domain outside loads are known, after refreshing them when the last sample
    /// is at least [`DOMAIN_WINDOW`] old and no other lease is sampling (one `/proc/stat` read
    /// per window; a lease never waits for one).
    fn domain_loads(&self) -> bool {
        let Some(sampler) = &self.sampler else {
            return false;
        };
        let now = self.now_ns();
        let sampled = self.domain_sampled_at_ns.load(Ordering::Acquire);
        let window = u64::try_from(DOMAIN_WINDOW.as_nanos()).unwrap_or(u64::MAX);
        let stale = sampled == u64::MAX || now.saturating_sub(sampled) >= window;
        if stale && let Ok(mut sampler) = sampler.try_lock() {
            sampler.sample(self, now);
        }
        self.domain_sampled_at_ns.load(Ordering::Acquire) != u64::MAX
    }

    /// Nanoseconds the workers of `domain` have spent not parked, up to `now`.
    fn own_active_ns(&self, domain: &DomainSlots, now: u64) -> u64 {
        let running: u64 = self
            .slots
            .get(domain.start..domain.end)
            .unwrap_or_default()
            .iter()
            .map(|slot| match slot.active_since.load(Ordering::Acquire) {
                PARKED => 0,
                since => now.saturating_sub(since),
            })
            .sum();
        domain
            .active_ns
            .load(Ordering::Acquire)
            .saturating_add(running)
    }

    /// Cores the rest of the machine leaves this process, or `None` when load is ignored.
    fn free_cores(&self, in_flight: usize) -> Option<usize> {
        match self.load {
            LoadSignal::Ignore => None,
            LoadSignal::Fixed(busy) => Some(self.physical_cores.saturating_sub(busy)),
            LoadSignal::System => {
                // The running count includes this pool's own non-parked workers and every lease's
                // caller.
                let own = self.running_workers.load(Ordering::Relaxed) + in_flight;
                Some(self.share.free_cores(self.system_running()?, own))
            }
        }
    }

    /// `/proc/loadavg`'s running count, cached for 10 ms. No allocation: the path is short enough
    /// for the standard library's stack buffer and the read uses a fixed array.
    fn system_running(&self) -> Option<usize> {
        // Only Linux has the file. Elsewhere `File::open` converts the path (an allocation on Windows) and fails on every lease, so the outside load is unknown.
        if !cfg!(target_os = "linux") {
            return None;
        }
        let now = u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let sampled = self.load_sampled_at_ns.load(Ordering::Relaxed);
        if sampled != u64::MAX && now.saturating_sub(sampled) < 10_000_000 {
            return Some(self.load_running.load(Ordering::Relaxed));
        }
        let mut buffer = [0_u8; 128];
        let read = File::open("/proc/loadavg")
            .and_then(|mut file| file.read(&mut buffer))
            .ok()?;
        let running = parse_loadavg_running(buffer.get(..read)?)?;
        self.load_running.store(running, Ordering::Relaxed);
        self.load_sampled_at_ns.store(now, Ordering::Relaxed);
        Some(running)
    }
}

/// A domain's free cores: its allowed physical cores less its outside load (rounded to whole
/// CPUs) once `callers` (this pool's leases' callers, which run anywhere) are taken off it.
fn domain_free_cores(domain: &DomainSlots, callers: usize) -> usize {
    let outside = domain.outside_milli.load(Ordering::Acquire);
    let callers = u64::try_from(callers)
        .unwrap_or(u64::MAX)
        .saturating_mul(1000);
    let outside = outside.saturating_sub(callers).saturating_add(500) / 1000;
    domain
        .cores
        .saturating_sub(usize::try_from(outside).unwrap_or(usize::MAX))
}

/// Where the per-CPU counters come from.
enum StatSource {
    /// `/proc/stat`.
    Proc,
    /// A text a test sets (the simulated machine). Not `#[cfg(test)]`: the crate's unsafe guard
    /// reads the source up to its first `#[cfg(test)]` line.
    #[cfg_attr(not(test), allow(dead_code))]
    Text(Arc<Mutex<String>>),
}

/// The per-CPU busy and total ticks of the previous sample, and its buffers, all allocated when
/// the pool is created: a sample reads into `buffer` and parses in place.
struct StatSampler {
    source: StatSource,
    buffer: Vec<u8>,
    /// Per CPU number: `(busy, total)` ticks at the previous sample, and at this one.
    previous: Vec<(u64, u64)>,
    current: Vec<(u64, u64)>,
    /// Per domain: its workers' active nanoseconds at the previous sample.
    own: Vec<u64>,
    /// When the previous sample was taken (ns since the epoch), or `u64::MAX` before the first.
    at: u64,
}

impl StatSampler {
    fn new(domains: &[DomainSlots], source: StatSource) -> StatSampler {
        let cpus = domains
            .iter()
            .flat_map(|domain| domain.load_cpus.iter())
            .max()
            .map_or(0, |cpu| cpu + 1)
            .min(1 << 16);
        StatSampler {
            source,
            // The aggregate `cpu` line and one line per CPU up to the highest allowed, each at
            // most ten 20-digit counters; the file's later lines are not read.
            buffer: vec![0; 256 * (cpus + 2)],
            previous: vec![(0, 0); cpus],
            current: vec![(0, 0); cpus],
            own: vec![0; domains.len()],
            at: u64::MAX,
        }
    }

    /// Reads the counters and, when there is a previous sample, stores each domain's outside load
    /// and the sample time in `shared`.
    fn sample(&mut self, shared: &Shared, now: u64) {
        let window = u64::try_from(DOMAIN_WINDOW.as_nanos()).unwrap_or(u64::MAX);
        if self.at != u64::MAX && now.saturating_sub(self.at) < window {
            // Too soon after the previous sample for the counters' ticks to resolve a share.
            return;
        }
        let Some(read) = self.read() else {
            return;
        };
        self.current.fill((0, 0));
        if !parse_proc_stat(
            self.buffer.get(..read).unwrap_or_default(),
            &mut self.current,
        ) {
            return;
        }
        let elapsed = now.saturating_sub(self.at);
        for (domain, own_before) in shared.domains.iter().zip(self.own.iter_mut()) {
            let own_now = shared.own_active_ns(domain, now);
            if self.at != u64::MAX && elapsed > 0 {
                let busy = busy_milli(&domain.load_cpus, &self.previous, &self.current);
                let own = own_now.saturating_sub(*own_before).saturating_mul(1000) / elapsed;
                domain
                    .outside_milli
                    .store(busy.saturating_sub(own), Ordering::Release);
            }
            *own_before = own_now;
        }
        if self.at != u64::MAX {
            shared.domain_sampled_at_ns.store(now, Ordering::Release);
        }
        core::mem::swap(&mut self.previous, &mut self.current);
        self.at = now;
    }

    /// Fills the buffer from the source; the bytes read.
    fn read(&mut self) -> Option<usize> {
        match &self.source {
            StatSource::Proc => {
                if !cfg!(target_os = "linux") {
                    return None;
                }
                let mut file = File::open("/proc/stat").ok()?;
                let mut filled = 0;
                while let Some(rest) = self.buffer.get_mut(filled..)
                    && !rest.is_empty()
                {
                    match file.read(rest) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => filled += n,
                    }
                }
                Some(filled)
            }
            StatSource::Text(text) => {
                let text = lock(text);
                let bytes = text.as_bytes();
                let n = bytes.len().min(self.buffer.len());
                self.buffer.get_mut(..n)?.copy_from_slice(bytes.get(..n)?);
                Some(n)
            }
        }
    }
}

/// The busy CPUs of `cpus` between two samples, in thousandths: each CPU's busy share of its
/// ticks, summed. A CPU missing from either sample, or whose counters did not advance, adds
/// nothing.
fn busy_milli(cpus: &[usize], previous: &[(u64, u64)], current: &[(u64, u64)]) -> u64 {
    cpus.iter()
        .filter_map(|cpu| {
            let (busy0, total0) = previous.get(*cpu)?;
            let (busy1, total1) = current.get(*cpu)?;
            let total = total1.checked_sub(*total0).filter(|t| *t > 0)?;
            let busy = busy1.saturating_sub(*busy0).min(total);
            Some(busy * 1000 / total)
        })
        .sum()
}

/// Parses the complete `cpuN` lines of a `/proc/stat` text into `out[N] = (busy, total)` ticks:
/// busy is user + nice + system + irq + softirq + steal, total adds idle and iowait (guest time
/// is already in user and nice). Lines after the CPU lines, a line cut off by the buffer, and CPUs
/// beyond `out` are ignored. Whether any CPU line was read.
fn parse_proc_stat(text: &[u8], out: &mut [(u64, u64)]) -> bool {
    let mut any = false;
    let mut rest = text;
    while let Some(end) = rest.iter().position(|byte| *byte == b'\n') {
        let (line, after) = rest.split_at(end);
        rest = after.get(1..).unwrap_or_default();
        let Some(line) = line.strip_prefix(b"cpu") else {
            break;
        };
        let Ok(line) = std::str::from_utf8(line) else {
            break;
        };
        let mut fields = line.split_ascii_whitespace();
        let Some(Ok(cpu)) = fields.next().map(str::parse::<usize>) else {
            // The aggregate `cpu` line.
            continue;
        };
        let mut ticks = [0_u64; 8];
        let mut complete = true;
        for tick in &mut ticks {
            match fields.next().map(str::parse::<u64>) {
                Some(Ok(value)) => *tick = value,
                _ => complete = false,
            }
        }
        let [user, nice, system, idle, iowait, irq, softirq, steal] = ticks;
        let busy = user
            .saturating_add(nice)
            .saturating_add(system)
            .saturating_add(irq)
            .saturating_add(softirq)
            .saturating_add(steal);
        if complete && let Some(slot) = out.get_mut(cpu) {
            *slot = (busy, busy.saturating_add(idle).saturating_add(iowait));
            any = true;
        }
    }
    any
}

/// The running count (`R` of the fourth field `R/T`) of a `/proc/loadavg` line.
fn parse_loadavg_running(line: &[u8]) -> Option<usize> {
    let text = std::str::from_utf8(line).ok()?;
    let field = text.split_ascii_whitespace().nth(3)?;
    field.split_once('/')?.0.parse().ok()
}

/// What [`LoadSignal::System`] measures against (the module's system load policy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SystemShare {
    /// Cores this process may keep busy: its allowed physical cores, capped by the tightest
    /// cgroup v2 `cpu.max` quota (rounded up to whole CPUs).
    capacity: usize,
    /// Logical CPUs this process may use, when known.
    allowed_cpus: Option<usize>,
    /// Logical CPUs online, when known.
    online_cpus: Option<usize>,
}

impl SystemShare {
    /// Reads the cgroup v2 quota and the online CPU count (Linux); elsewhere, or when unreadable,
    /// the capacity is the allowed physical cores and the outside load is not scaled.
    fn read(topology: &CpuTopology, physical_cores: usize) -> SystemShare {
        let allowed_cpus = topology.is_known().then(|| {
            topology
                .domains()
                .iter()
                .map(|domain| domain.cpus.len())
                .sum()
        });
        let online_cpus = std::fs::read_to_string("/sys/devices/system/cpu/online")
            .ok()
            .and_then(|text| crate::topology::parse_cpu_list(&text))
            .map(|cpus| cpus.len())
            .filter(|count| *count > 0);
        let quota = std::fs::read_to_string("/proc/self/cgroup")
            .ok()
            .and_then(|text| cgroup_v2_path(&text).map(str::to_owned))
            .and_then(|path| cgroup_quota_cpus(&path));
        SystemShare {
            capacity: quota
                .map_or(physical_cores, |cpus| cpus.min(physical_cores))
                .max(1),
            allowed_cpus,
            online_cpus,
        }
    }

    /// Free cores given the machine-wide running count and this pool's own share of it.
    fn free_cores(&self, running: usize, own: usize) -> usize {
        let outside = running.saturating_sub(own);
        let outside = match (self.allowed_cpus, self.online_cpus) {
            (Some(allowed), Some(online)) if allowed > 0 && allowed < online => {
                outside.saturating_mul(allowed).div_ceil(online)
            }
            _ => outside,
        };
        self.capacity.saturating_sub(outside)
    }
}

/// The cgroup v2 path of a `/proc/self/cgroup` text (its `0::<path>` line).
fn cgroup_v2_path(text: &str) -> Option<&str> {
    text.lines()
        .find_map(|line| line.strip_prefix("0::"))
        .map(str::trim)
        .filter(|path| path.starts_with('/'))
}

/// A cgroup v2 `cpu.max` value as whole CPUs, rounded up: `None` for `max` (no quota) or a
/// malformed value.
fn parse_cpu_max(text: &str) -> Option<usize> {
    let mut fields = text.split_ascii_whitespace();
    let quota: u64 = fields.next()?.parse().ok()?;
    let period: u64 = fields.next().map_or(Some(100_000), |p| p.parse().ok())?;
    if period == 0 {
        return None;
    }
    usize::try_from(quota.div_ceil(period).max(1)).ok()
}

/// The tightest `cpu.max` quota from the cgroup at `path` up to the mounted root, in whole CPUs.
fn cgroup_quota_cpus(path: &str) -> Option<usize> {
    let mut tightest: Option<usize> = None;
    let mut current = path.trim_end_matches('/');
    loop {
        let file = format!("/sys/fs/cgroup{current}/cpu.max");
        if let Some(cpus) = std::fs::read_to_string(file)
            .ok()
            .and_then(|text| parse_cpu_max(&text))
        {
            tightest = Some(tightest.map_or(cpus, |t| t.min(cpus)));
        }
        if current.is_empty() {
            break;
        }
        current = current.rsplit_once('/').map_or("", |(parent, _)| parent);
    }
    tightest
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        let s = &*self.shared;
        if s.forked() {
            // A forked child: the workers are not threads of this process and their locks may
            // have been held at the fork. Neither wake nor join; leak the handles.
            for handle in self.threads.drain(..) {
                std::mem::forget(handle);
            }
            return;
        }
        s.shutdown.store(true, Ordering::SeqCst);
        for slot in &*s.slots {
            slot.command.fetch_add(1, Ordering::SeqCst);
            let _guard = lock(&slot.lock);
            slot.wake.notify_one();
        }
        for handle in self.threads.drain(..) {
            // A worker never unwinds out of its loop (steps are caught), so a join error would be
            // a bug in this module; there is nothing to recover at drop either way.
            let _ = handle.join();
        }
    }
}

/// A request's participants: the calling thread and up to seven workers. Drop returns the workers.
pub struct Lease<'p> {
    pool: &'p Shared,
    helpers: [u16; MAX_SPANNING_PARTICIPANTS - 1],
    count: usize,
    /// Counted in `active_leases` (a top-level lease in the creating process).
    counted: bool,
}

impl std::fmt::Debug for Lease<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lease")
            .field("participants", &self.participants())
            .finish()
    }
}

impl Lease<'_> {
    /// Participants a step runs on: the caller and the granted workers.
    #[must_use]
    pub const fn participants(&self) -> usize {
        self.count + 1
    }

    /// **Widens a lease that holds no helper** to up to `max_participants` (the caller included),
    /// by the same policy as [`WorkerPool::lease`], counting this lease among those in flight as it
    /// already is. A request takes `lease(1)` when it starts — it is then in flight, so it narrows
    /// every other lease's fair share for as long as it runs, while holding no worker — and widens
    /// it only for its parallel phase, then [`Lease::return_helpers`]. Does nothing to a lease that
    /// holds helpers, a nested lease (taken inside a step) or one taken in a forked child.
    pub fn widen(&mut self, max_participants: usize) {
        let s = self.pool;
        if !self.counted || self.count > 0 || INSIDE_STEP.get() {
            return;
        }
        let wanted = max_participants.clamp(1, s.max_participants) - 1;
        if wanted == 0 || s.forked() {
            return;
        }
        s.grant(self, wanted, s.active_leases.load(Ordering::Acquire));
    }

    /// **Returns the lease's helpers to the pool**; the lease stays in flight and may be widened
    /// again.
    pub fn return_helpers(&mut self) {
        for index in self.helpers.iter().take(self.count) {
            if let Some(slot) = self.pool.slots.get(usize::from(*index)) {
                slot.leased.store(false, Ordering::Release);
            }
        }
        self.count = 0;
    }

    /// Runs `task(0..tasks)` over the participants, each task exactly once, and returns when all
    /// have finished. Tasks are taken in order from a shared counter. If a task panics, tasks not
    /// yet started are skipped and the first panic is resumed here after every participant
    /// stopped.
    pub fn run(&mut self, tasks: usize, task: &(dyn Fn(usize) + Sync)) {
        if tasks == 0 {
            return;
        }
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let body = |_participant: usize| drain(&next, &stop, tasks, &mut |index| task(index));
        self.step(tasks.min(self.participants()), &body);
    }

    /// As [`Lease::run`], with one caller-funded scratch value per participant: participant `p`
    /// gets `&mut scratch[p]` for every task it runs. The step uses
    /// `min(participants, scratch.len(), tasks)` participants, so fewer slots than participants
    /// only narrows it; no slot at all is a [`ScratchShortfall`].
    pub fn run_with_scratch<S: Send>(
        &mut self,
        tasks: usize,
        scratch: &mut [S],
        task: &(dyn Fn(usize, &mut S) + Sync),
    ) -> Result<(), ScratchShortfall> {
        if tasks == 0 {
            return Ok(());
        }
        if scratch.is_empty() {
            return Err(ScratchShortfall {
                needed: 1,
                available: 0,
            });
        }
        let participants = self.participants().min(scratch.len()).min(tasks);
        // Each participant claims its own element once; no lock, no allocation.
        let slots = crate::scratch::ScratchSlots::new(scratch);
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let body = |participant: usize| {
            let Some(value) = slots.claim(participant) else {
                return;
            };
            drain(&next, &stop, tasks, &mut |index| task(index, &mut *value));
        };
        self.step(participants, &body);
        Ok(())
    }

    /// Runs `body(p)` for `p` in `0..participants` (the caller is participant 0), waits for all,
    /// and resumes the first panic.
    fn step(&mut self, participants: usize, body: &(dyn Fn(usize) + Sync)) {
        // No fork check here (it is a system call): a lease taken before a fork dispatches to
        // workers that do not exist in the child, and the wait's slow path finds that out.
        let helpers = participants.saturating_sub(1).min(self.count);
        if helpers == 0 {
            let previous = INSIDE_STEP.replace(true);
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| body(0)));
            INSIDE_STEP.set(previous);
            if let Err(payload) = outcome {
                panic::resume_unwind(payload);
            }
            return;
        }
        let pool = self.pool;
        pool.stats_parallel.fetch_add(1, Ordering::Relaxed);
        let step = Step {
            body,
            // Counted up per helper as it is dispatched, so the wait below never waits for a
            // helper that was not handed the step.
            pending: AtomicUsize::new(0),
            started: AtomicUsize::new(0),
            abandoned: AtomicBool::new(false),
            panic: Mutex::new(None),
            panicked: AtomicBool::new(false),
            caller: thread::current(),
        };
        // Armed before the step's address leaves this frame: from here on, every return or unwind
        // out of `step` first waits for every dispatched helper. This is the condition the erased
        // pointer relies on (see `worker_main`).
        let wait = WaitForHelpers { step: &step, pool };
        // A raw pointer with its lifetime erased; see `worker_main` for why reading it is sound.
        let pointer = std::ptr::from_ref(&step).cast_mut().cast::<Step<'static>>();
        for (participant, index) in self.helpers.iter().take(helpers).enumerate() {
            let Some(slot) = pool.slots.get(usize::from(*index)) else {
                // Unreachable: a lease holds only indices it read from `slots`.
                continue;
            };
            step.pending.fetch_add(1, Ordering::AcqRel);
            slot.step.store(pointer, Ordering::Relaxed);
            slot.participant.store(participant + 1, Ordering::Relaxed);
            slot.command.fetch_add(1, Ordering::SeqCst);
            // Waking a parked worker is the slow path; only there is it worth a `getpid`. In a
            // forked child the worker does not exist and its lock may have been held at the fork.
            if slot.sleeping.load(Ordering::SeqCst) && !pool.forked() {
                let _guard = lock(&slot.lock);
                slot.sleeping.store(false, Ordering::Relaxed);
                slot.wake.notify_one();
            }
        }

        let previous = INSIDE_STEP.replace(true);
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| body(0)));
        INSIDE_STEP.set(previous);
        if let Err(payload) = outcome {
            step.record_panic(payload);
        }

        // Wait until no helper touches `step` any more, then resume the first panic.
        drop(wait);
        if step.abandoned.load(Ordering::Relaxed) && step.started.load(Ordering::SeqCst) != 0 {
            // A forked child, and a helper had begun its share in the parent: that share is not
            // in this process. The panic slot and its lock may have been in use by that helper at
            // the fork, so neither is touched (the block is leaked, not dropped).
            std::mem::forget(step);
            panic::resume_unwind(Box::new(StepAbandonedByFork));
        }
        // Otherwise no helper ever touched the block (in a child: a lease taken before the fork,
        // whose caller's own share drained every task), so the panic slot is safe to read.
        let payload = if step.panicked.load(Ordering::Acquire) {
            lock(&step.panic).take()
        } else {
            None
        };
        if let Some(payload) = payload {
            panic::resume_unwind(payload);
        }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.return_helpers();
        if self.counted {
            self.pool.active_leases.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Takes tasks from `next` until they run out or a participant panicked.
fn drain(next: &AtomicUsize, stop: &AtomicBool, tasks: usize, task: &mut dyn FnMut(usize)) {
    /// Stops the other participants if this one unwinds out of a task.
    struct StopOnUnwind<'a>(&'a AtomicBool);
    impl Drop for StopOnUnwind<'_> {
        fn drop(&mut self) {
            if thread::panicking() {
                self.0.store(true, Ordering::Relaxed);
            }
        }
    }
    let _guard = StopOnUnwind(stop);
    while !stop.load(Ordering::Relaxed) {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= tasks {
            break;
        }
        task(index);
    }
}

/// Marks a worker slot dead if its thread ever leaves the loop, so no lease takes it.
struct AliveGuard<'a>(&'a WorkerSlot);
impl Drop for AliveGuard<'_> {
    fn drop(&mut self) {
        self.0.alive.store(false, Ordering::Release);
    }
}

/// The CPUs worker `index` of `domain` is pinned to: on a machine of performance and efficiency cores the first workers (the ones a lease takes first) stay on the
/// performance cores, as many as there are, and the rest on the efficiency cores; a uniform machine pins every worker to the whole domain.
fn worker_cpus(domain: &DomainSlots, index: usize, named: Option<&[usize]>) -> Vec<usize> {
    match core_classes(named, &domain.cpus) {
        Some((fast, slow)) => {
            if index - domain.start < fast.len() {
                fast
            } else {
                slow
            }
        }
        None => domain.cpus.clone(),
    }
}

fn worker_main(shared: &Shared, index: usize) {
    let Some(slot) = shared.slots.get(index) else {
        return;
    };
    let _alive = AliveGuard(slot);
    INSIDE_STEP.set(true);
    if let Some(domain) = shared.domains.get(slot.domain)
        && !domain.cpus.is_empty()
        && affinity::pin_current_thread(&worker_cpus(
            domain,
            index,
            shared.performance_cpus.as_deref(),
        ))
    {
        shared.pinned.fetch_add(1, Ordering::Relaxed);
    } else {
        // an unpinned worker runs where the process may, never on the set of the thread that
        // created the pool (a decoder narrowed to the fast cores, `crate::FastCoreTurn`)
        affinity::widen_to_the_process_set();
    }
    shared.running_workers.fetch_add(1, Ordering::Relaxed);
    slot.active_since.store(shared.now_ns(), Ordering::Release);
    shared.started.fetch_add(1, Ordering::Release);
    let mut seen = 0_u64;
    // A worker leaves only at shutdown. Every step is caught and accounted inside `serve`, and
    // nothing else in the loop panics; should a future change make it, the worker restarts its
    // loop instead of dying while a lease may still hold it (a dead leased worker would leave its
    // next caller waiting forever).
    while panic::catch_unwind(AssertUnwindSafe(|| serve(shared, slot, &mut seen))).is_err()
        && !shared.shutdown.load(Ordering::SeqCst)
    {}
    shared.running_workers.fetch_sub(1, Ordering::Relaxed);
    record_park(shared, slot);
}

/// The worker loop: runs commands until shutdown.
fn serve(shared: &Shared, slot: &WorkerSlot, seen: &mut u64) {
    loop {
        *seen = wait_for_command(shared, slot, *seen);
        if shared.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let pointer = slot.step.load(Ordering::Relaxed);
        if pointer.is_null() {
            continue;
        }
        let participant = slot.participant.load(Ordering::Relaxed);
        // The lifetime erasure of the pool. `pointer` was stored by `Lease::step` from a `Step` on
        // that caller's stack, after it incremented `pending` for this worker and before the
        // `SeqCst` command bump this worker observed in `wait_for_command` (so the stores and the
        // block's initialisation happen-before this read). `Lease::step` armed its
        // `WaitForHelpers` guard before storing the pointer, so the frame holding the `Step`
        // cannot be left — by return or by any unwind — until `pending` is zero.
        // SAFETY: this worker's `pending` decrement is the drop of `Finished`, which runs after
        // its last use of `step` on every way out of the step (`record_panic` never unwinds), so
        // the block is alive and unmoved for every access through this reference; it is only
        // read (`body` is `Sync`; `pending` and `panic` are synchronised).
        let step: &Step<'_> = unsafe { &*pointer };
        // Before anything else touches the block, so a forked child can tell whether a helper's
        // share began in the parent.
        step.started.fetch_add(1, Ordering::SeqCst);
        let _finished = Finished {
            step,
            caller: step.caller.clone(),
        };
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| (step.body)(participant)));
        if let Err(payload) = outcome {
            step.record_panic(payload);
        }
    }
}

/// Spins for the pool's spin window, then parks, until `command` moves past `seen`.
fn wait_for_command(shared: &Shared, slot: &WorkerSlot, seen: u64) -> u64 {
    let started = Instant::now();
    let mut spins: u32 = 0;
    loop {
        let command = slot.command.load(Ordering::SeqCst);
        if command != seen {
            return command;
        }
        spins = spins.wrapping_add(1);
        if spins.is_multiple_of(64) {
            let elapsed = started.elapsed();
            let window = if slot.leased.load(Ordering::Relaxed) {
                shared.leased_spin
            } else {
                shared.spin
            };
            if elapsed >= window {
                break;
            }
            if elapsed >= shared.spin {
                // past the plain window only a leased worker is still here: let other threads of the machine run
                thread::yield_now();
            }
        }
        std::hint::spin_loop();
    }
    shared.stats_worker_parks.fetch_add(1, Ordering::Relaxed);
    shared.running_workers.fetch_sub(1, Ordering::Relaxed);
    record_park(shared, slot);
    let mut guard = lock(&slot.lock);
    let command = loop {
        // Announce the park, then re-check: a dispatcher bumps `command` before it reads
        // `sleeping` (both `SeqCst`), so either this load sees the new command or the dispatcher
        // sees `sleeping` and notifies under the lock this thread holds until `wait` releases it.
        slot.sleeping.store(true, Ordering::SeqCst);
        let command = slot.command.load(Ordering::SeqCst);
        if command != seen {
            slot.sleeping.store(false, Ordering::Relaxed);
            break command;
        }
        guard = slot
            .wake
            .wait(guard)
            .unwrap_or_else(PoisonError::into_inner);
    };
    drop(guard);
    shared.running_workers.fetch_add(1, Ordering::Relaxed);
    slot.active_since.store(shared.now_ns(), Ordering::Release);
    command
}

/// Adds the worker's time since it last left its park to its domain's active time, and marks it
/// parked.
fn record_park(shared: &Shared, slot: &WorkerSlot) {
    let since = slot.active_since.swap(PARKED, Ordering::AcqRel);
    if since != PARKED
        && let Some(domain) = shared.domains.get(slot.domain)
    {
        domain
            .active_ns
            .fetch_add(shared.now_ns().saturating_sub(since), Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::CacheDomain;

    fn two_domain_topology(cores: usize) -> CpuTopology {
        CpuTopology::from_domains(
            vec![
                CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: cores,
                },
                CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: cores,
                },
            ],
            false,
        )
    }

    fn pool(workers: usize, load: LoadSignal) -> WorkerPool {
        WorkerPool::new(PoolConfig {
            workers: Some(workers),
            load,
            pin_to_domains: false,
            topology: Some(two_domain_topology(workers.div_ceil(2).max(1))),
            ..PoolConfig::default()
        })
    }

    #[test]
    fn loadavg_parses_the_running_field() {
        assert_eq!(
            parse_loadavg_running(b"4.69 4.51 5.14 2/805 838824\n"),
            Some(2)
        );
        assert_eq!(parse_loadavg_running(b"0.00 0.00 0.00 17/1 1"), Some(17));
        assert_eq!(parse_loadavg_running(b"garbage"), None);
    }

    #[test]
    fn cgroup_quota_and_path_parse_like_the_kernel_writes_them() {
        assert_eq!(parse_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cpu_max("200000 100000\n"), Some(2));
        assert_eq!(parse_cpu_max("150000 100000"), Some(2));
        assert_eq!(parse_cpu_max("50000 100000"), Some(1));
        assert_eq!(parse_cpu_max("1000 0"), None);
        assert_eq!(parse_cpu_max("garbage"), None);
        assert_eq!(
            cgroup_v2_path("0::/user.slice/app.scope\n"),
            Some("/user.slice/app.scope")
        );
        assert_eq!(cgroup_v2_path("12:cpu,cpuacct:/x\n0::/\n"), Some("/"));
        assert_eq!(cgroup_v2_path("4:memory:/x\n"), None);
    }

    #[test]
    fn system_load_respects_the_quota_and_the_cpuset() {
        // 16 allowed cores of 32 online CPUs, no quota: 10 running outside the pool count as 5
        // inside the process's half of the machine.
        let half = SystemShare {
            capacity: 16,
            allowed_cpus: Some(16),
            online_cpus: Some(32),
        };
        assert_eq!(half.free_cores(12, 2), 11);
        // The whole machine: the outside count is taken as it is.
        let whole = SystemShare {
            capacity: 16,
            allowed_cpus: Some(32),
            online_cpus: Some(32),
        };
        assert_eq!(whole.free_cores(12, 2), 6);
        // A two-CPU quota bounds the grant however idle the machine is.
        let quota = SystemShare {
            capacity: 2,
            allowed_cpus: None,
            online_cpus: None,
        };
        assert_eq!(quota.free_cores(1, 1), 2);
        assert_eq!(quota.free_cores(9, 1), 0);
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(8),
            load: LoadSignal::System,
            pin_to_domains: false,
            topology: Some(two_domain_topology(4)),
            ..PoolConfig::default()
        });
        assert!(pool.shared.share.capacity >= 1 && pool.shared.share.capacity <= 8);
    }

    /// Ends every worker thread of `pool` and joins it, as a fork leaves them in the child: not
    /// there. The slots stay (marked dead), so a lease taken before still names them.
    fn end_workers(pool: &mut WorkerPool) {
        let s = &*pool.shared;
        s.shutdown.store(true, Ordering::SeqCst);
        for slot in &*s.slots {
            slot.command.fetch_add(1, Ordering::SeqCst);
            let _guard = lock(&slot.lock);
            slot.wake.notify_one();
        }
        for handle in pool.threads.drain(..) {
            handle.join().expect("a worker leaves at shutdown");
        }
    }

    #[test]
    fn proc_stat_parses_the_cpu_lines_only() {
        let text = b"cpu  100 0 50 1000 10 0 0 0 0 0\n\
cpu0 10 1 5 100 2 3 4 5 7 0\n\
cpu2 1 2 3 4 5 6 7 8 9 10\n\
cpu9 1 1 1 1 1 1 1 1 0 0\n\
intr 12345 0 1 2\n\
cpu1 9 9 9 9 9 9 9 9 9 9\n";
        let mut out = [(0, 0); 4];
        assert!(parse_proc_stat(text, &mut out));
        // busy = user + nice + system + irq + softirq + steal; total adds idle and iowait.
        assert_eq!(out[0], (10 + 1 + 5 + 3 + 4 + 5, 28 + 100 + 2));
        assert_eq!(out[2], (1 + 2 + 3 + 6 + 7 + 8, 27 + 4 + 5));
        // Nothing after the CPU lines, nothing beyond `out`.
        assert_eq!(out[1], (0, 0));
        assert_eq!(out[3], (0, 0));
        // A line cut off by the buffer is not read.
        let mut cut = [(0, 0); 1];
        assert!(!parse_proc_stat(b"cpu  1 2 3 4\ncpu0 1 2 3", &mut cut));
        assert_eq!(cut[0], (0, 0));
        assert!(!parse_proc_stat(b"garbage\n", &mut cut));
    }

    #[test]
    fn busy_shares_sum_over_the_domain() {
        let previous = [(0, 0), (10, 100), (50, 100), (0, 0)];
        let current = [(5, 10), (60, 200), (50, 200), (0, 0)];
        // CPU 0: 5 of 10; CPU 1: 50 of 100; CPU 2: none of 100; CPU 3 did not advance.
        assert_eq!(busy_milli(&[0, 1, 2, 3], &previous, &current), 500 + 500);
        assert_eq!(busy_milli(&[1], &previous, &current), 500);
        assert_eq!(busy_milli(&[7], &previous, &current), 0);
    }

    /// A machine of two L3 domains, CPUs 0-3 and 4-7 (four cores each, no SMT), whose
    /// `/proc/stat` the test writes.
    fn split_machine(capacity: usize) -> (WorkerPool, Arc<Mutex<String>>) {
        let share = SystemShare {
            capacity,
            allowed_cpus: Some(8),
            online_cpus: Some(8),
        };
        let pool = WorkerPool::with_share(
            PoolConfig {
                workers: Some(8),
                load: LoadSignal::System,
                pin_to_domains: false,
                topology: Some(CpuTopology::from_domains(
                    vec![
                        CacheDomain {
                            cpus: vec![0, 1, 2, 3],
                            physical_cores: 4,
                        },
                        CacheDomain {
                            cpus: vec![4, 5, 6, 7],
                            physical_cores: 4,
                        },
                    ],
                    true,
                )),
                ..PoolConfig::default()
            },
            Some(share),
        );
        let text = Arc::new(Mutex::new(String::new()));
        let sampler = pool
            .shared
            .sampler
            .as_ref()
            .expect("a known topology samples");
        lock(sampler).source = StatSource::Text(Arc::clone(&text));
        // The workers' own time is subtracted; let them park so the test's figures are the
        // outside load alone.
        let deadline = Instant::now() + Duration::from_secs(5);
        while pool.shared.running_workers.load(Ordering::SeqCst) != 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        (pool, text)
    }

    /// `/proc/stat` with every CPU at `busy` of `total` ticks.
    fn stat(busy: [u64; 8], total: u64) -> String {
        let mut text = String::from("cpu  0 0 0 0 0 0 0 0 0 0\n");
        for (cpu, busy) in busy.iter().enumerate() {
            text += &format!("cpu{cpu} {busy} 0 0 {} 0 0 0 0 0 0\n", total - busy);
        }
        text + "intr 0\n"
    }

    /// Two samples a window apart (at simulated times far after the pool's real clock, so no
    /// lease finds them stale, each call later than the last): every CPU idle, then `busy` ticks
    /// of 10 on each.
    fn simulate(pool: &WorkerPool, text: &Arc<Mutex<String>>, busy: [u64; 8]) {
        let sampler = pool.shared.sampler.as_ref().expect("sampler");
        // After the previous simulated sample, a window on.
        // `u64::MAX` is the sampler's "no sample yet" mark (a machine whose pool took none while
        // it was built): the first simulated sample then starts at the floor.
        let at = lock(sampler).at;
        let t0 = if at == u64::MAX {
            1 << 60
        } else {
            at.saturating_add(100_000_000).max(1 << 60)
        };
        *lock(text) = stat([0; 8], 1000);
        lock(sampler).sample(&pool.shared, t0);
        *lock(text) = stat(busy, 1010);
        lock(sampler).sample(&pool.shared, t0 + 100_000_000);
    }

    /// **Another process saturating one L3 domain does not shrink a lease's grant in the other**:
    /// the helpers come from the idle domain, as many as its cores leave beside the caller (and
    /// the process's capacity, read from this machine's cgroup); with both saturated the caller
    /// runs alone; with every CPU idle the grant is the domain's.
    ///
    /// **Mutations.** Take the load machine-wide (scaled by allowed/online), not per domain; do not
    /// take the callers off; pick the domain by idle workers alone: an assertion fails.
    #[test]
    fn a_saturated_domain_leaves_the_other_domain_its_grant() {
        let (pool, text) = split_machine(16);
        let expect = |helpers: usize| 1 + helpers;
        // Domain 1 (CPUs 4-7) saturated by another process.
        simulate(&pool, &text, [0, 0, 0, 0, 10, 10, 10, 10]);
        let lease = pool.lease(8);
        assert_eq!(lease.participants(), expect(3));
        assert!(
            lease.helpers[..lease.count]
                .iter()
                .all(|i| pool.shared.slots[usize::from(*i)].domain == 0)
        );
        drop(lease);
        // Domain 0 saturated: the helpers come from domain 1.
        simulate(&pool, &text, [10, 10, 10, 10, 0, 0, 0, 0]);
        let lease = pool.lease(8);
        assert_eq!(lease.participants(), expect(3));
        assert!(
            lease.helpers[..lease.count]
                .iter()
                .all(|i| pool.shared.slots[usize::from(*i)].domain == 1)
        );
        drop(lease);
        // Both saturated: the caller alone.
        simulate(&pool, &text, [10; 8]);
        assert_eq!(pool.lease(8).participants(), 1);
        // Two CPUs of domain 0 busy and one of domain 1, besides one caller somewhere: domain 1
        // has the most room (4 cores, outside load 0 once the caller is taken off).
        simulate(&pool, &text, [10, 10, 0, 0, 10, 0, 0, 0]);
        let lease = pool.lease(8);
        assert_eq!(lease.participants(), expect(3));
        assert_eq!(pool.shared.slots[usize::from(lease.helpers[0])].domain, 1);
        drop(lease);
        // Idle: the domain's cores less the caller.
        simulate(&pool, &text, [0; 8]);
        assert_eq!(pool.lease(8).participants(), expect(3));
    }

    /// **The process's capacity bounds its leases together**: with a capacity of four CPUs (a
    /// cgroup quota), a lease of three helpers leaves the next lease none, whatever the second
    /// domain's idle cores; once it is returned the next lease gets three again.
    #[test]
    fn the_capacity_bounds_the_leases_together() {
        let (pool, text) = split_machine(4);
        simulate(&pool, &text, [0; 8]);
        let first = pool.lease(8);
        assert_eq!(first.participants(), 4);
        assert_eq!(pool.lease(8).participants(), 1);
        drop(first);
        assert_eq!(pool.lease(8).participants(), 4);
    }

    /// **A request in flight without workers narrows the others' share, and widens for its
    /// parallel phase**: `lease(1)` holds no worker but counts in flight; widening it grants its
    /// fair share then; returning its helpers frees them and keeps it in flight; a lease that holds
    /// helpers, or a nested one, does not widen.
    ///
    /// **Mutations.** Count a widened lease in flight twice, or not keep it in flight after its
    /// helpers return: a grant differs.
    #[test]
    fn a_lease_widens_for_its_parallel_phase_and_stays_in_flight() {
        let pool = pool(8, LoadSignal::Ignore);
        let mut first = pool.lease(1);
        let mut second = pool.lease(1);
        assert_eq!((first.participants(), second.participants()), (1, 1));
        assert_eq!(pool.shared.active_leases.load(Ordering::SeqCst), 2);
        // Two in flight: the fair share of eight idle workers is four, and a domain has four.
        first.widen(8);
        assert_eq!(first.participants(), 5);
        let held = first.participants() - 1;
        // Widening again does nothing.
        first.widen(8);
        assert_eq!(first.participants(), 1 + held);
        second.widen(8);
        assert!(second.participants() - 1 <= (8 - held) / 2, "{second:?}");
        first.return_helpers();
        assert_eq!(first.participants(), 1);
        assert_eq!(pool.shared.active_leases.load(Ordering::SeqCst), 2);
        second.return_helpers();
        // A nested lease does not widen.
        let mut outer = pool.lease(1);
        outer.widen(2);
        let inner = AtomicUsize::new(0);
        outer.run(2, &|_| {
            let mut nested = pool.lease(1);
            nested.widen(8);
            inner.fetch_max(nested.participants(), Ordering::SeqCst);
        });
        assert_eq!(inner.load(Ordering::SeqCst), 1);
        drop((first, second, outer));
        assert_eq!(pool.shared.active_leases.load(Ordering::SeqCst), 0);
        assert!(
            pool.shared
                .slots
                .iter()
                .all(|s| !s.leased.load(Ordering::SeqCst))
        );
    }

    /// **The pool's own workers are not outside load.** Domain 0 fully busy for the window, all of
    /// it this pool's workers' (measured): the grant is whole.
    #[test]
    fn the_pools_own_workers_are_not_outside_load() {
        let (pool, text) = split_machine(16);
        // The workers of domain 0 were active for the whole simulated window.
        let domain = &pool.shared.domains[0];
        let t0 = 1_u64 << 60;
        let sampler = pool.shared.sampler.as_ref().expect("sampler");
        *lock(&text) = stat([0; 8], 1000);
        lock(sampler).sample(&pool.shared, t0);
        domain
            .active_ns
            .fetch_add(4 * 100_000_000, Ordering::SeqCst);
        *lock(&text) = stat([10, 10, 10, 10, 0, 0, 0, 0], 1010);
        lock(sampler).sample(&pool.shared, t0 + 100_000_000);
        assert_eq!(domain.outside_milli.load(Ordering::SeqCst), 0);
        assert_eq!(pool.lease(8).participants(), 4);
    }

    /// **One sample per window**: a lease within [`DOMAIN_WINDOW`] of the last per-domain figures
    /// does not read the counters, a lease after it does, and the sampler itself refuses a sample
    /// less than a window after its previous one.
    #[test]
    fn a_lease_within_the_window_reuses_the_sample() {
        let (pool, text) = split_machine(16);
        let sampler = pool.shared.sampler.as_ref().expect("sampler");
        *lock(&text) = stat([0; 8], 1000);
        // Old enough for the times below to lie after the pool's epoch.
        thread::sleep(Duration::from_millis(150));
        let now = pool.shared.now_ns();
        // The sampler's previous sample a window and more ago; the figures fresh (dated ahead, so
        // that no scheduling delay of this test makes them a window old before the lease).
        lock(sampler).at = now.saturating_sub(100_000_000);
        pool.shared
            .domain_sampled_at_ns
            .store(now + 10_000_000_000, Ordering::SeqCst);
        drop(pool.lease(8));
        assert_eq!(lock(sampler).at, now.saturating_sub(100_000_000));
        // The figures a window old: the next lease samples.
        pool.shared
            .domain_sampled_at_ns
            .store(now.saturating_sub(60_000_000), Ordering::SeqCst);
        drop(pool.lease(8));
        let at = lock(sampler).at;
        assert!(at >= now, "{at} {now}");
        // The sampler refuses a sample 10 ms after its previous one.
        *lock(&text) = stat([10; 8], 1010);
        lock(sampler).sample(&pool.shared, at + 10_000_000);
        assert_eq!(lock(sampler).at, at);
    }

    /// **A simulated child (another pid) never waits for a worker.** The workers are ended first,
    /// because a forked child has none: an earlier version kept them alive, and a live worker that
    /// took up the step after the caller's wait had abandoned it made the step raise
    /// [`StepAbandonedByFork`] (3 of 200 runs on CPUs shared with 16 busy loops) — a state no real
    /// child can reach. `tests/pool_fork.rs` forks for real.
    #[test]
    fn a_forked_child_never_waits_for_a_worker() {
        let mut pool = pool(6, LoadSignal::Ignore);
        assert_eq!(pool.lease(4).participants(), 4);
        // The lease's three slots are taken here; a lease cannot outlive `end_workers`'s `&mut`,
        // so the child's pre-fork lease is rebuilt over the same slots below.
        let held: Vec<u16> = {
            let lease = pool.lease(4);
            let held = lease.helpers[..lease.count].to_vec();
            std::mem::forget(lease);
            held
        };
        end_workers(&mut pool);
        // What a child sees: a pid that is not the creator's.
        let creator = pool.shared.creator_pid.load(Ordering::Relaxed);
        pool.shared
            .creator_pid
            .store(creator.wrapping_add(1), Ordering::Relaxed);
        assert_eq!(pool.lease(4).participants(), 1);
        // A lease taken before the fork still runs every task exactly once, on the caller alone,
        // and its wait stops at the first park.
        let mut before_fork = Lease {
            pool: &pool.shared,
            helpers: [0; MAX_SPANNING_PARTICIPANTS - 1],
            count: held.len(),
            counted: true,
        };
        before_fork.helpers[..held.len()].copy_from_slice(&held);
        assert_eq!(before_fork.participants(), 4);
        let sum = AtomicUsize::new(0);
        before_fork.run(32, &|task| {
            sum.fetch_add(task + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 32 * 33 / 2);
        drop(before_fork);
        pool.shared.creator_pid.store(creator, Ordering::Relaxed);
        assert_eq!(pool.shared.active_leases.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_dropped_pool_in_a_forked_child_neither_wakes_nor_joins() {
        let pool = pool(2, LoadSignal::Ignore);
        let shared = Arc::clone(&pool.shared);
        let creator = shared.creator_pid.load(Ordering::Relaxed);
        shared
            .creator_pid
            .store(creator.wrapping_add(1), Ordering::Relaxed);
        drop(pool);
        assert!(!shared.shutdown.load(Ordering::SeqCst));
        // Clean up the real workers of this (the creating) process.
        shared.creator_pid.store(creator, Ordering::Relaxed);
        shared.shutdown.store(true, Ordering::SeqCst);
        for slot in &*shared.slots {
            slot.command.fetch_add(1, Ordering::SeqCst);
            let _guard = lock(&slot.lock);
            slot.wake.notify_one();
        }
    }

    #[test]
    fn a_nested_lease_is_not_in_flight() {
        let pool = pool(4, LoadSignal::Ignore);
        let mut outer = pool.lease(4);
        let seen = AtomicUsize::new(usize::MAX);
        outer.run(1, &|_| {
            let _inner = pool.lease(8);
            seen.store(
                pool.shared.active_leases.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
        });
        assert_eq!(seen.load(Ordering::SeqCst), 1);
        drop(outer);
        assert_eq!(pool.shared.active_leases.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_lease_grants_from_one_domain_and_at_most_seven_helpers() {
        let pool = pool(16, LoadSignal::Ignore);
        let lease = pool.lease(64);
        assert_eq!(lease.participants(), 8);
        let domains: Vec<usize> = lease.helpers[..lease.count]
            .iter()
            .map(|i| pool.shared.slots[usize::from(*i)].domain)
            .collect();
        assert!(domains.windows(2).all(|w| w[0] == w[1]), "{domains:?}");
        drop(lease);
        assert_eq!(pool.lease(1).participants(), 1);
        assert_eq!(pool.lease(3).participants(), 3);
    }

    #[test]
    fn concurrent_leases_share_and_never_overlap() {
        let pool = pool(8, LoadSignal::Ignore);
        let first = pool.lease(8);
        let second = pool.lease(8);
        let a: Vec<u16> = first.helpers[..first.count].to_vec();
        let b: Vec<u16> = second.helpers[..second.count].to_vec();
        assert!(a.iter().all(|i| !b.contains(i)));
        // Fair share: the second lease saw two leases in flight.
        assert!(second.participants() <= 1 + (8 - first.count) / 2);
        drop(first);
        drop(second);
        assert_eq!(pool.shared.active_leases.load(Ordering::Relaxed), 0);
        assert!(
            pool.shared
                .slots
                .iter()
                .all(|s| !s.leased.load(Ordering::Relaxed))
        );
    }

    #[test]
    fn a_lease_never_takes_a_worker_another_lease_holds() {
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(4),
            load: LoadSignal::Ignore,
            pin_to_domains: false,
            topology: Some(CpuTopology::from_domains(
                vec![CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: 4,
                }],
                false,
            )),
            ..PoolConfig::default()
        });
        let first = pool.lease(3);
        assert_eq!(first.participants(), 3);
        let second = pool.lease(8);
        let third = pool.lease(8);
        let held = |lease: &Lease<'_>| lease.helpers[..lease.count].to_vec();
        let (a, b, c) = (held(&first), held(&second), held(&third));
        assert!(
            b.iter().chain(&c).all(|i| !a.contains(i)),
            "{a:?} {b:?} {c:?}"
        );
        assert!(c.iter().all(|i| !b.contains(i)), "{b:?} {c:?}");
        assert!(a.len() + b.len() + c.len() <= 4);
    }

    #[test]
    fn outside_load_shrinks_the_grant_to_the_caller() {
        let busy = pool(8, LoadSignal::Fixed(8));
        assert_eq!(busy.lease(8).participants(), 1);
        let half = pool(8, LoadSignal::Fixed(5));
        // Physical cores here are 2 × 4 = 8; three are free, so the caller and two helpers.
        assert_eq!(half.lease(8).participants(), 3);
    }

    #[test]
    fn every_task_runs_exactly_once() {
        let pool = pool(8, LoadSignal::Ignore);
        let mut lease = pool.lease(8);
        for tasks in [0, 1, 2, 7, 8, 9, 1000] {
            let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            lease.run(tasks, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "{tasks}"
            );
        }
    }

    #[test]
    fn scratch_is_exclusive_per_participant() {
        let pool = pool(4, LoadSignal::Ignore);
        let mut lease = pool.lease(4);
        let mut scratch = vec![Vec::<usize>::new(); lease.participants()];
        lease
            .run_with_scratch(100, &mut scratch, &|task, mine| mine.push(task))
            .unwrap();
        let mut all: Vec<usize> = scratch.concat();
        all.sort_unstable();
        assert_eq!(all, (0..100).collect::<Vec<_>>());
        let mut none: Vec<u8> = Vec::new();
        assert_eq!(
            lease.run_with_scratch(1, &mut none, &|_, _| {}),
            Err(ScratchShortfall {
                needed: 1,
                available: 0
            })
        );
    }

    #[test]
    fn a_panicking_task_reaches_the_caller_and_the_lease_still_works() {
        let pool = pool(4, LoadSignal::Ignore);
        let mut lease = pool.lease(4);
        for panicking in [0, 50, 99] {
            let caught = panic::catch_unwind(AssertUnwindSafe(|| {
                lease.run(100, &|i| {
                    if i == panicking {
                        panic!("task {i}");
                    }
                });
            }));
            let payload = caught.unwrap_err();
            assert_eq!(
                payload.downcast_ref::<String>().unwrap(),
                &format!("task {panicking}")
            );
        }
        let count = AtomicUsize::new(0);
        lease.run(64, &|_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn a_nested_lease_runs_inline() {
        let pool = pool(4, LoadSignal::Ignore);
        let mut outer = pool.lease(4);
        let inner_participants: Vec<AtomicUsize> = (0..8).map(|_| AtomicUsize::new(0)).collect();
        outer.run(8, &|i| {
            let mut inner = pool.lease(8);
            inner_participants[i].store(inner.participants(), Ordering::Relaxed);
            let sum = AtomicUsize::new(0);
            inner.run(10, &|j| {
                sum.fetch_add(j, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), 45);
        });
        assert!(
            inner_participants
                .iter()
                .all(|p| p.load(Ordering::Relaxed) == 1)
        );
        assert!(pool.stats().nested_inline >= 8);
    }

    #[test]
    fn idle_workers_park() {
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(2),
            spin: Duration::from_micros(10),
            load: LoadSignal::Ignore,
            pin_to_domains: false,
            topology: Some(two_domain_topology(1)),
            ..PoolConfig::default()
        });
        let mut lease = pool.lease(2);
        lease.run(2, &|_| {});
        drop(lease);
        let deadline = Instant::now() + Duration::from_secs(5);
        while pool.shared.running_workers.load(Ordering::Relaxed) != 0 && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(pool.shared.running_workers.load(Ordering::Relaxed), 0);
        assert!(pool.stats().worker_parks >= 2);
        // A parked worker still wakes for the next step.
        let mut lease = pool.lease(2);
        let count = AtomicUsize::new(0);
        lease.run(10, &|_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn the_flags_lower_participants_and_choose_the_load_signal() {
        let (config, warnings) = PoolConfig::from_written(None, None);
        assert_eq!(config.max_participants, MAX_PARTICIPANTS);
        assert_eq!(config.load, LoadSignal::System);
        assert_eq!(warnings, [None, None]);
        for (value, cap) in [("1", 1), ("3", 3), (" 8 ", 8)] {
            let (config, warnings) = PoolConfig::from_written(Some(value), Some("IGNORE"));
            assert_eq!(config.max_participants, cap, "{value}");
            assert_eq!(config.load, LoadSignal::Ignore);
            assert_eq!(warnings, [None, None]);
        }
        for value in ["0", "9", "16", "eight", ""] {
            let (config, warnings) = PoolConfig::from_written(Some(value), Some("loud"));
            assert_eq!(
                config.max_participants, MAX_PARTICIPANTS,
                "never raised: {value}"
            );
            assert_eq!(config.load, LoadSignal::System);
            assert!(
                warnings[0]
                    .as_deref()
                    .is_some_and(|w| w.contains(PARTICIPANTS_CAP_FLAG))
            );
            assert!(
                warnings[1]
                    .as_deref()
                    .is_some_and(|w| w.contains(LOAD_SIGNAL_FLAG))
            );
        }
        use crate::topology::{CacheDomain, CpuTopology};
        let pool = WorkerPool::new(PoolConfig {
            workers: Some(4),
            topology: Some(CpuTopology::from_domains(
                vec![CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: 4,
                }],
                false,
            )),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::from_written(Some("3"), None).0
        });
        assert_eq!(pool.max_participants(), 3);
        assert_eq!(pool.lease(8).participants(), 3);
    }

    /// **A malformed flag is refused by name when it is written**, before the pool could keep it.
    #[test]
    fn a_malformed_flag_is_refused_when_written() {
        for wrong in ["0", "9", "eight"] {
            let refused = cap_participants(wrong).expect_err(wrong);
            assert!(refused.contains(PARTICIPANTS_CAP_FLAG), "{refused}");
        }
        let refused = load_signal("loud").expect_err("not a signal");
        assert!(refused.contains(LOAD_SIGNAL_FLAG), "{refused}");
    }

    /// **A cap above the largest domain's cores: one lease cannot take every worker.** Two
    /// four-core domains and a cap of seven spawn six workers, four in the first domain and two in
    /// the second; a lease draws from one domain, so it gets five participants, and the two other
    /// workers can only go to concurrent leases: the cap is process-wide.
    ///
    /// **A lease inside a domain of two core classes takes only the performance workers** (the GB10's 5 X925 + 5 A725 per domain: an efficiency core in a small pass made a short request 2.7x
    /// slower, the barrier waiting for it). A domain of ten workers with the last five named efficiency cores: a plain lease for eight takes the caller and the five performance workers; the same
    /// pool without the class split takes seven helpers; a lease across domains is not held to the performance workers.
    ///
    /// **Mutation caught:** a cap that counts the efficiency workers, a cap applied to a domain without classes, a spanning lease held to the performance workers.
    #[test]
    fn a_lease_in_a_domain_of_two_core_classes_takes_only_the_performance_workers() {
        use crate::topology::{CacheDomain, CpuTopology};
        let topology = || {
            CpuTopology::from_domains(
                vec![CacheDomain {
                    cpus: (0..10).collect(),
                    physical_cores: 10,
                }],
                true,
            )
        };
        let classed = WorkerPool::new(PoolConfig {
            topology: Some(topology()),
            pin_to_domains: true,
            load: LoadSignal::Ignore,
            performance_cpus: Some((5..10).collect()),
            ..PoolConfig::default()
        });
        assert_eq!(classed.stats().workers, 10);
        {
            let lease = classed.lease(8);
            assert_eq!(
                lease.participants(),
                6,
                "the caller and the five performance workers"
            );
        }
        {
            let wide = classed.lease_spanning(64);
            assert!(
                wide.participants() > 6,
                "a lease across domains is not held to them"
            );
        }
        let uniform = WorkerPool::new(PoolConfig {
            topology: Some(topology()),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::default()
        });
        assert_eq!(uniform.lease(8).participants(), 8, "no class split, no cap");
    }

    /// **A Windows pool knows its machine** (owner-approved Windows topology, 2026-11-05): the default pool sizes its workers to the physical cores the process may use, groups them by the L3 domains
    /// Windows describes, and the system accepts the pinning of every worker. The same `group` and `from_domains` as Linux; only the source of the facts differs.
    ///
    /// **Mutation caught:** a Windows pool that reports one anonymous domain of `available_parallelism` workers (the behaviour before the reader), or one whose workers are not pinned.
    #[cfg(windows)]
    #[test]
    fn a_windows_pool_has_the_machines_domains_and_pins_its_workers() {
        let topology = crate::topology::CpuTopology::detect();
        assert!(topology.is_known());
        let pool = WorkerPool::new(PoolConfig::default());
        let stats = pool.stats();
        assert_eq!(stats.workers, topology.physical_cores().min(MAX_WORKERS));
        assert_eq!(stats.domains, topology.domains().len());
        let deadline = Instant::now() + Duration::from_secs(10);
        while pool.stats().pinned_workers < stats.workers && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(pool.stats().pinned_workers, stats.workers);
    }

    /// **Mutation.** Pack every capped worker into the first domain: it would hold six workers on
    /// four cores and the first lease would get seven.
    #[test]
    fn a_cap_above_the_largest_domain_spreads_its_workers() {
        use crate::topology::{CacheDomain, CpuTopology};
        let domain = || CacheDomain {
            cpus: Vec::new(),
            physical_cores: 4,
        };
        let pool = WorkerPool::new(PoolConfig {
            workers: None,
            topology: Some(CpuTopology::from_domains(vec![domain(), domain()], false)),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::from_written(Some("7"), None).0
        });
        assert_eq!(pool.stats().workers, 6);
        let per_domain: Vec<usize> = pool
            .shared
            .domains
            .iter()
            .map(|d| d.end - d.start)
            .collect();
        assert_eq!(per_domain, [4, 2]);
        let first = pool.lease(8);
        assert_eq!(first.participants(), 5, "one domain's four workers");
        // Two in flight share the two idle workers left: one helper (the fair share).
        let second = pool.lease(8);
        assert_eq!(second.participants(), 2);
        let third = pool.lease(8);
        let helpers = first.participants() + second.participants() + third.participants() - 3;
        assert!(helpers <= 6, "the cap is process-wide: {helpers} helpers");
        drop((first, second, third));
        // With the first lease back, its domain's four workers are a lease's again.
        assert_eq!(pool.lease(8).participants(), 5);
    }

    /// **A participant cap spawns only the helpers a lease can be granted**, packed into the
    /// largest domain, and the pool's held bytes are those workers' stacks.
    #[test]
    fn a_participant_cap_spawns_only_the_grantable_workers() {
        use crate::topology::{CacheDomain, CpuTopology};
        let two_domains = CpuTopology::from_domains(
            vec![
                CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: 8,
                },
                CacheDomain {
                    cpus: Vec::new(),
                    physical_cores: 8,
                },
            ],
            false,
        );
        let config = |cap: usize, workers: Option<usize>| PoolConfig {
            workers,
            topology: Some(two_domains.clone()),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::from_written(Some(&cap.to_string()), None).0
        };
        for cap in 1..MAX_PARTICIPANTS {
            let capped = WorkerPool::new(config(cap, None));
            assert_eq!(capped.stats().workers, cap - 1, "cap {cap}");
            assert_eq!(
                capped.lease(8).participants(),
                cap,
                "cap {cap}: one lease takes them all (the largest domain has eight cores)"
            );
            let same = WorkerPool::new(config(cap, Some(cap - 1)));
            assert_eq!(capped.held_bytes(), same.held_bytes(), "cap {cap}");
        }
        let uncapped = WorkerPool::new(PoolConfig {
            workers: None,
            topology: Some(two_domains),
            pin_to_domains: false,
            load: LoadSignal::Ignore,
            ..PoolConfig::default()
        });
        assert_eq!(uncapped.stats().workers, 16, "no cap: every physical core");
    }
}
