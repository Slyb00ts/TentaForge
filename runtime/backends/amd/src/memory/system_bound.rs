// =============================================================================
// File: system_bound.rs
// Description: The bound KFD puts on the system memory its objects hold (registered user pages and GTT allocations), derived from MemTotal, less what this process holds over every card: what a store chunk or a group 44 region may still register, and what get_transfer_async_limits answers.
// Example: let room = crate::memory::system_bound::registrable(); // None where MemTotal cannot be read
// =============================================================================

//! **What KFD lets this process still register of system memory.**
//!
//! # The derivation
//!
//! KFD keeps one account of the system memory its objects hold, `kfd_mem_limit.system_mem_used`
//! in `amdgpu_amdkfd_gpuvm.c`: every `USERPTR` object (registered user pages) adds its size at
//! ALLOC, every GTT object too, and FREE takes it back. An ALLOC that would take the account past
//! `max_system_mem_limit` is refused `ENOMEM` (`amdgpu_amdkfd_reserve_mem_limit`). The limit is set
//! once, when the driver loads, from the machine's RAM (`si_meminfo`'s `totalram`, which
//! `/proc/meminfo` prints as `MemTotal`), and the driver's own comment states it as **15/16 of
//! system RAM**. So the bound is
//!
//! ```text
//! bound = MemTotal x 15 / 16
//! registrable = bound - held
//! ```
//!
//! where `held` is what KFD admitted of this process's host-side objects over every open card and
//! has not freed ([`crate::submit::kfd_host_memory_over_every_card`]: an object enters at the ALLOC
//! that returned a handle and leaves at the FREE that returned, as the kernel's account does; a
//! refused ALLOC never enters, so a refused retry is no phantom charge). A region a model registers
//! on each of its cards is one object a card, so it costs its bytes once a card; a region the backend
//! lends (ABI 76) is one `GTT` object on its first card, mapped into the others, so it costs its bytes
//! once.
//!
//! # What a refusal teaches
//!
//! Where KFD refuses an ALLOC of system memory (`ENOMEM`) that this bound admitted, the bound is
//! lowered to what KFD held of this process at that refusal ([`learn_from_refusal`], named once a
//! figure): the kernel's real limit (or another process's share of it) is then the bound, on any
//! kernel and any amount of RAM. It is also the back-off: no registration enters KFD again until
//! what is held falls below it (a FREE), so a store chunk refused once is not asked again every
//! word.
//!
//! # What it does not see
//!
//! The kernel's account is one for the machine: another process's KFD objects count in it too,
//! and this process cannot read them (the counter is not exported). So the bound is an upper
//! bound of what may still register; a registration under it can still be refused, and is then
//! answered with the kernel's own refusal, named, and the bound learns from it.
//!
//! **Measured** (`memory::host_pages_device_tests::kfd_refuses_registered_pages_past_the_derived_bound`,
//! 2026-11-18, `MemTotal` 66,508,922,880 B, so a derived bound of 62,352,115,200 B): one 256 MiB run
//! of pages registered again and again, KFD admitted 233 registrations (62,545,461,248 B) and
//! refused the 234th `ENOMEM`, on card 0 alone and on both cards in turn alike, so its account is
//! one for every device and a region costs its bytes once a card. The derived bound lies 193 MB
//! under the last total KFD admitted (`63/64 x MemTotal - 1.5 GiB`, 63,859,108,224 B, would have
//! stated 1.05 GB KFD refuses).
//!
//! No driver, kernel or firmware version selects anything here (ADR-0030): the bound is read off
//! the machine's RAM alone.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// **The bound a KFD refusal taught** ([`learn_from_refusal`]): what KFD held of this process when
/// it refused an ALLOC the derived bound admitted; `u64::MAX` before any refusal.
static LEARNED: AtomicU64 = AtomicU64::new(u64::MAX);

/// **The fraction of RAM KFD's objects may hold together**: 15/16 (see the module's derivation).
const BOUND_NUMERATOR: u64 = 15;
const BOUND_DENOMINATOR: u64 = 16;

/// **`MemTotal` in bytes**, read once from `/proc/meminfo` (`None` where it cannot be read: no
/// bound is then stated, and KFD's own refusal is the only one).
fn mem_total() -> Option<u64> {
    static TOTAL: OnceLock<Option<u64>> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        mem_total_of(&meminfo)
    })
}

/// `MemTotal`'s bytes in a `/proc/meminfo` text (its figure is kibibytes).
fn mem_total_of(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
    let mut words = line.split_whitespace().skip(1);
    let kib: u64 = words.next()?.parse().ok()?;
    match words.next() {
        Some("kB") | None => kib.checked_mul(1024),
        Some(_) => None,
    }
}

/// **The bound of every KFD object's system memory on this machine**: 15/16 of `MemTotal`.
#[must_use]
pub(crate) fn bound() -> Option<u64> {
    bound_from(mem_total().map(bound_of), LEARNED.load(Ordering::Relaxed))
}

/// The bound of a `derived` figure and a `learned` one (`u64::MAX`: nothing learned): the lower.
fn bound_from(derived: Option<u64>, learned: u64) -> Option<u64> {
    match derived {
        Some(derived) => Some(derived.min(learned)),
        None => (learned != u64::MAX).then_some(learned),
    }
}

/// **Learns the bound from a KFD refusal of system memory** (`ENOMEM` for an ALLOC this bound
/// admitted): the bound becomes what KFD holds of this process now, if lower, and the new figure is
/// named once. No registration enters KFD again until a FREE brings what is held below it.
pub(crate) fn learn_from_refusal() {
    let held = held();
    let before = LEARNED.fetch_min(held, Ordering::Relaxed);
    if held < before {
        eprintln!(
            "tenta-backend-amd kfd_system_bound learned={held} (KFD refused an ALLOC of system \
             memory with {held} B held over every card; derived bound {})",
            mem_total().map_or(0, bound_of)
        );
    }
}

/// **The host move pools promised and not yet registered**, over every model of the process (ADR-0050
/// role 20 `move-pool`): each load's pool, one lent allocation a chunk (ABI 76), from the load's cut
/// until `lend_region` lends it or the model goes ([`MovePoolPromise`]). A store reserved at load keeps
/// all of it back, whichever order the host reserves its pools in (each right after its own model's
/// load, or every one after every load).
static PROMISED: AtomicU64 = AtomicU64::new(0);

/// **The move pools' bytes promised and not yet registered**, over every model of the process.
#[must_use]
pub(crate) fn promised() -> u64 {
    PROMISED.load(Ordering::Relaxed)
}

/// **One model's move pool, promised to KFD's bound until it registers** (ADR-0050 role 20): made at
/// the load's cut with the pool's bytes, taken off as `lend_region` lends its regions (or
/// `register_region` registers them; never past what is left), and what is left given back when the
/// model goes.
#[derive(Debug)]
pub(crate) struct MovePoolPromise {
    left: u64,
}

impl MovePoolPromise {
    /// A promise of `bytes`, counted at once.
    pub(crate) fn new(bytes: u64) -> Self {
        PROMISED.fetch_add(bytes, Ordering::Relaxed);
        Self { left: bytes }
    }

    /// **Takes `bytes` a registration of the model's pool used off the promise**, at most what is
    /// left.
    pub(crate) fn redeem(&mut self, bytes: u64) {
        let taken = self.left.min(bytes);
        self.left -= taken;
        PROMISED.fetch_sub(taken, Ordering::Relaxed);
    }

    /// The bytes still promised.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn left(&self) -> u64 {
        self.left
    }
}

impl Drop for MovePoolPromise {
    fn drop(&mut self) {
        PROMISED.fetch_sub(self.left, Ordering::Relaxed);
    }
}

/// `EAGAIN`, what KFD answers an ALLOC of registered user pages whose page walk raced the pages'
/// interval notifier (see [`retry_eagain`]).
pub(crate) const EAGAIN: i32 = 11;

/// **The time a registration of `bytes` of user pages may spend on `EAGAIN` retries**: one second a
/// 64 MiB of the piece, one second at least: the budget the kernel's own walk took before it left the
/// retry to its caller (`amdgpu_hmm_range_get_pages`: "Assuming 64MB takes maximum 1 second to fault
/// page address", `max(bytes >> 26, 1) x HMM_RANGE_DEFAULT_TIMEOUT`).
#[must_use]
pub(crate) fn userptr_retry_budget(bytes: u64) -> std::time::Duration {
    std::time::Duration::from_secs((bytes >> 26).max(1))
}

/// The first wait between two tries of a registration, doubled after each try up to
/// [`LONGEST_RETRY_WAIT`].
const FIRST_RETRY_WAIT: std::time::Duration = std::time::Duration::from_millis(1);
const LONGEST_RETRY_WAIT: std::time::Duration = std::time::Duration::from_millis(32);

/// **The clock a retry runs on**: the wall clock in production ([`WallClock`]), a scripted one in
/// the tests.
pub(crate) trait RetryClock {
    /// The time since the first try began.
    fn elapsed(&self) -> std::time::Duration;
    /// Waits `wait`.
    fn sleep(&mut self, wait: std::time::Duration);
}

/// The wall clock, started at the first try.
pub(crate) struct WallClock(std::time::Instant);

impl WallClock {
    pub(crate) fn started() -> Self {
        Self(std::time::Instant::now())
    }
}

impl RetryClock for WallClock {
    fn elapsed(&self) -> std::time::Duration {
        self.0.elapsed()
    }

    fn sleep(&mut self, wait: std::time::Duration) {
        std::thread::sleep(wait);
    }
}

/// **What a retried registration answered**: the last try's answer, the tries after the first, and
/// the time from the first try to the last answer (zero where the first try answered).
#[derive(Debug)]
pub(crate) struct Retried<T> {
    pub(crate) answer: T,
    pub(crate) retries: u32,
    pub(crate) spent: std::time::Duration,
}

/// **Tries a registration of `bytes` of user pages again while it answers `EAGAIN` and its budget
/// lasts** ([`userptr_retry_budget`], counted from the first try): `populate` runs before every try
/// after the first (the pages faulted in again, `MADV_POPULATE_WRITE`), a wait of 1 ms doubling to
/// 32 ms between tries, never past the budget. Any other answer is the last.
///
/// **Why a retry is safe here, and only here** (ADR-0032 amendment of 2026-11-22): KFD's ALLOC of
/// `USERPTR` answers `-EAGAIN` when the pages' MMU interval notifier moved during
/// `hmm_range_fault`'s walk, and the kernel unwinds that ALLOC wholly before it returns (the BO, the
/// notifier, the limit's reservation), so an `EAGAIN` try is a proven no-effect refusal and leaves no
/// record. Every other errno stays fail-closed.
pub(crate) fn retry_eagain<T>(
    bytes: u64,
    clock: &mut impl RetryClock,
    mut populate: impl FnMut(),
    mut attempt: impl FnMut() -> T,
    eagain: impl Fn(&T) -> bool,
) -> Retried<T> {
    let budget = userptr_retry_budget(bytes);
    let mut answer = attempt();
    let mut retries = 0_u32;
    let mut wait = FIRST_RETRY_WAIT;
    while eagain(&answer) {
        let elapsed = clock.elapsed();
        if elapsed >= budget {
            break;
        }
        clock.sleep(wait.min(budget - elapsed));
        wait = (wait * 2).min(LONGEST_RETRY_WAIT);
        populate();
        answer = attempt();
        retries += 1;
    }
    Retried {
        answer,
        spent: if retries == 0 {
            std::time::Duration::ZERO
        } else {
            clock.elapsed()
        },
        retries,
    }
}

/// **The `EAGAIN` retries of user-page registrations over the process**: the tries after the first,
/// and the nanoseconds from their first tries to their last answers.
static REGISTER_RETRIES: AtomicU64 = AtomicU64::new(0);
static REGISTER_RETRY_NANOS: AtomicU64 = AtomicU64::new(0);

/// Counts what one registration's retries were.
pub(crate) fn count_retries<T>(retried: &Retried<T>) {
    if retried.retries > 0 {
        REGISTER_RETRIES.fetch_add(u64::from(retried.retries), Ordering::Relaxed);
        let nanos = u64::try_from(retried.spent.as_nanos()).unwrap_or(u64::MAX);
        REGISTER_RETRY_NANOS.fetch_add(nanos, Ordering::Relaxed);
    }
}

/// **The `EAGAIN` retries every user-page registration of the process made so far** (the store's
/// start line prints them, `register_retries=`).
#[must_use]
pub(crate) fn register_retries() -> u64 {
    REGISTER_RETRIES.load(Ordering::Relaxed)
}

/// **The milliseconds those retries took**, from each registration's first try to its last answer
/// (`register_retry_ms=`).
#[must_use]
pub(crate) fn register_retry_ms() -> f64 {
    REGISTER_RETRY_NANOS.load(Ordering::Relaxed) as f64 / 1e6
}

/// Whether `error` is the driver's `ENOMEM` (what KFD answers an ALLOC past its account).
#[must_use]
pub(crate) fn refused_by_kfd(error: &std::io::Error) -> bool {
    const ENOMEM: i32 = 12;
    error.raw_os_error() == Some(ENOMEM)
}

fn bound_of(total: u64) -> u64 {
    total / BOUND_DENOMINATOR * BOUND_NUMERATOR
}

/// **What this process's KFD objects hold of system memory now**, over every open card.
#[must_use]
pub(crate) fn held() -> u64 {
    crate::submit::kfd_host_memory_over_every_card()
}

/// **What may still register now**: the bound less what this process holds (`None`: no bound).
#[must_use]
pub(crate) fn registrable() -> Option<u64> {
    bound().map(|bound| bound.saturating_sub(held()))
}

/// **Admits a registration of `bytes` on each of `cards` cards** under the bound, or answers the
/// refusal that names it (`OutOfMemory`: the bound, what the process holds, what was asked).
///
/// # Errors
///
/// `bytes x cards` past [`registrable`].
pub(crate) fn admit(bytes: u64, cards: usize) -> std::io::Result<()> {
    let Some(bound) = bound() else {
        return Ok(());
    };
    let held = held();
    let asked = bytes.saturating_mul(cards as u64);
    if held.saturating_add(asked) <= bound {
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::OutOfMemory,
        format!(
            "kfd_system_bound: {asked} B more would take this process's KFD system memory past \
             the bound of {bound} B (15/16 of MemTotal, or what a KFD refusal taught), {held} B \
             held over every card"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bound_is_fifteen_sixteenths_of_mem_total() {
        let text = "MemTotal:       64950120 kB\nMemFree:        1000 kB\n";
        let total = mem_total_of(text).expect("a MemTotal");
        assert_eq!(total, 64_950_120 * 1024);
        assert_eq!(bound_of(total), 66_508_922_880 / 16 * 15);
        assert_eq!(mem_total_of("MemFree: 1 kB\n"), None);
        assert_eq!(mem_total_of("MemTotal: 12 MB\n"), None);
    }

    /// **A move pool's promise is counted from its making until it is registered or dropped**: two
    /// models promised back to back count both; a registration takes off what it used, never past what
    /// is left; a model that goes gives the rest back. Only this test makes promises, so the total it
    /// reads is its own.
    #[test]
    fn a_move_pool_promise_is_counted_until_it_registers_or_goes() {
        let before = promised();
        let mut first = MovePoolPromise::new(6 << 30);
        let second = MovePoolPromise::new(4 << 30);
        assert_eq!(promised() - before, 10 << 30);
        first.redeem(2 << 30);
        assert_eq!((first.left(), promised() - before), (4 << 30, 8 << 30));
        first.redeem(8 << 30);
        assert_eq!(
            (first.left(), promised() - before),
            (0, 4 << 30),
            "never past what is left"
        );
        drop(second);
        assert_eq!(promised(), before, "the model gone gives its promise back");
        drop(first);
        assert_eq!(promised(), before);
    }

    /// **A refusal's figure lowers the bound, never raises it**, and stands alone where `MemTotal`
    /// cannot be read; the driver's `ENOMEM` is what teaches it, the bound's own refusal is not.
    #[test]
    fn a_kfd_refusal_lowers_the_bound_to_what_was_held() {
        assert_eq!(bound_from(Some(60), u64::MAX), Some(60));
        assert_eq!(bound_from(Some(60), 42), Some(42));
        assert_eq!(bound_from(Some(30), 42), Some(30));
        assert_eq!(bound_from(None, 42), Some(42));
        assert_eq!(bound_from(None, u64::MAX), None);
        assert!(refused_by_kfd(&std::io::Error::from_raw_os_error(12)));
        assert!(!refused_by_kfd(&std::io::Error::new(
            std::io::ErrorKind::OutOfMemory,
            "kfd_system_bound: the bound's own refusal"
        )));
    }

    /// A scripted clock: time moves by each wait and by what each try costs.
    struct Scripted {
        now: std::time::Duration,
        waits: Vec<std::time::Duration>,
    }

    impl RetryClock for Scripted {
        fn elapsed(&self) -> std::time::Duration {
            self.now
        }

        fn sleep(&mut self, wait: std::time::Duration) {
            self.now += wait;
            self.waits.push(wait);
        }
    }

    fn scripted() -> Scripted {
        Scripted {
            now: std::time::Duration::ZERO,
            waits: Vec::new(),
        }
    }

    const MIB: u64 = 1 << 20;
    const ENOMEM: i32 = 12;
    const EBUSY: i32 = 16;
    const EINTR: i32 = 4;

    /// **The budget is one second a 64 MiB, one second at least**, as the kernel's walk had it.
    ///
    /// **Mutation.** A floor of zero, a shift of 20 or 27, or rounding up: a row fails.
    #[test]
    fn the_retry_budget_is_a_second_a_64_mib_and_a_second_at_least() {
        let seconds = |bytes| userptr_retry_budget(bytes).as_secs();
        assert_eq!(seconds(0), 1);
        assert_eq!(seconds(4096), 1);
        assert_eq!(seconds(64 * MIB), 1);
        assert_eq!(seconds(128 * MIB - 1), 1);
        assert_eq!(seconds(128 * MIB), 2);
        assert_eq!(seconds(256 * MIB), 4);
    }

    /// **`EAGAIN` n times then an answer: the answer, n retries, n populations, the waits doubling**
    /// and the time counted from the first try.
    ///
    /// **Mutation.** Populate before the first try too, or not at all; retry one time fewer; keep the
    /// wait fixed; count the first try as a retry: this fails.
    #[test]
    fn eagain_is_tried_again_until_the_answer_comes() {
        for n in [0_u32, 1, 3, 7] {
            let mut clock = scripted();
            let (mut tries, mut populated) = (0_u32, 0_u32);
            let retried = retry_eagain(
                256 * MIB,
                &mut clock,
                || populated += 1,
                || {
                    tries += 1;
                    if tries <= n { Err(EAGAIN) } else { Ok(tries) }
                },
                |answer| *answer == Err(EAGAIN),
            );
            assert_eq!(retried.answer, Ok(n + 1), "n {n}");
            assert_eq!((retried.retries, populated, tries), (n, n, n + 1), "n {n}");
            let waits: Vec<u64> = clock
                .waits
                .iter()
                .map(|wait| wait.as_millis() as u64)
                .collect();
            let expected: Vec<u64> = (0..n).map(|try_| (1_u64 << try_).min(32)).collect();
            assert_eq!(waits, expected, "n {n}");
            assert_eq!(
                retried.spent,
                if n == 0 {
                    std::time::Duration::ZERO
                } else {
                    clock.now
                }
            );
        }
    }

    /// **`EAGAIN` past the budget is the last answer**: the waits stop exactly at the budget (the last
    /// one cut to it), and a try that takes time counts against the budget too.
    ///
    /// **Mutation.** No budget; a budget past the kernel's; a wait not cut at the budget; the clock
    /// started after the first try: this fails.
    #[test]
    fn eagain_past_the_budget_is_the_last_answer() {
        let mut clock = scripted();
        let retried = retry_eagain(
            64 * MIB,
            &mut clock,
            || {},
            || Err::<(), _>(EAGAIN),
            |answer| *answer == Err(EAGAIN),
        );
        assert_eq!(retried.answer, Err(EAGAIN));
        assert_eq!(
            clock.now,
            std::time::Duration::from_secs(1),
            "the waits end at the budget"
        );
        assert_eq!(
            retried.retries, 36,
            "1+2+4+8+16, thirty waits of 32 ms, then 9 ms"
        );
        assert_eq!(
            clock.waits.last(),
            Some(&std::time::Duration::from_millis(9))
        );

        // a try of 400 ms: tries at 0, 401 and 803 ms, the third ending past the second
        let clock = std::cell::RefCell::new(scripted());
        struct Shared<'a>(&'a std::cell::RefCell<Scripted>);
        impl RetryClock for Shared<'_> {
            fn elapsed(&self) -> std::time::Duration {
                self.0.borrow().elapsed()
            }
            fn sleep(&mut self, wait: std::time::Duration) {
                self.0.borrow_mut().sleep(wait);
            }
        }
        let retried = retry_eagain(
            64 * MIB,
            &mut Shared(&clock),
            || {},
            || {
                clock.borrow_mut().now += std::time::Duration::from_millis(400);
                Err::<(), _>(EAGAIN)
            },
            |answer| *answer == Err(EAGAIN),
        );
        assert_eq!(retried.retries, 2);
        assert_eq!(retried.spent, std::time::Duration::from_millis(1203));
    }

    /// **Every other errno is the first try's answer, never tried again**: `ENOMEM` (KFD's account),
    /// `EBUSY` and `EINTR` stay fail-closed (ADR-0032).
    ///
    /// **Mutation.** Retry every errno, or `EBUSY` too: this fails.
    #[test]
    fn every_other_errno_is_not_tried_again() {
        for errno in [ENOMEM, EBUSY, EINTR] {
            let mut clock = scripted();
            let (mut tries, mut populated) = (0, 0);
            let retried = retry_eagain(
                256 * MIB,
                &mut clock,
                || populated += 1,
                || {
                    tries += 1;
                    Err::<(), _>(errno)
                },
                |answer| *answer == Err(EAGAIN),
            );
            assert_eq!((retried.answer, retried.retries), (Err(errno), 0));
            assert_eq!((tries, populated), (1, 0), "errno {errno}");
            assert!(clock.waits.is_empty());
        }
    }

    /// **The process's tally counts a registration's retries and their time, and nothing for one that
    /// answered at once.** Other tests count too, so only the growth is read.
    #[test]
    fn the_tally_counts_retries_and_their_time() {
        let (retries, ms) = (register_retries(), register_retry_ms());
        count_retries(&Retried {
            answer: (),
            retries: 3,
            spent: std::time::Duration::from_millis(50),
        });
        assert!(register_retries() >= retries + 3);
        assert!(register_retry_ms() >= ms + 50.0);
    }
}
