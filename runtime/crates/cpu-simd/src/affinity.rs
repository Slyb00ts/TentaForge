// =============================================================================
// File: affinity.rs
// Description: Pins the calling thread to a set of logical CPUs with the raw Linux sched_setaffinity system call (x86_64 and aarch64), and gives a decode's thread the machine's performance cores while the decodes in flight fit them (sched_getaffinity); best effort, a no-op elsewhere.
// Example: let pinned = affinity::pin_current_thread(&[8, 9, 10, 11]); let _turn = tenta_cpu_simd::FastCoreTurn::take();
// =============================================================================

//! **Why a raw system call.** The standard library has no affinity API and this crate takes no
//! dependency (no `libc`). Each call is one instruction with a fixed register convention, the
//! same shape as the device crate's reviewed `sysinfo`/`prlimit64` entries. The mask is a
//! caller-owned array the kernel only reads (`sched_setaffinity`) or only writes within its size
//! (`sched_getaffinity`).
//!
//! **Best effort.** A refusal (a cgroup cpuset that excludes the CPUs, a seccomp filter) leaves the
//! thread where it was and returns `false`; the pool then simply runs unpinned.

/// CPUs representable in the mask: 1024, the kernel's default `CONFIG_NR_CPUS` ceiling class.
const MASK_WORDS: usize = 16;

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, PoisonError, RwLock};

/// Pins the calling thread to `cpus` (CPUs at or above 1024 are ignored). Returns whether the
/// kernel accepted the mask.
pub(crate) fn pin_current_thread(cpus: &[usize]) -> bool {
    let mut mask = [0_u64; MASK_WORDS];
    let mut any = false;
    for cpu in cpus {
        if let Some(word) = mask.get_mut(cpu / 64) {
            *word |= 1 << (cpu % 64);
            any = true;
        }
    }
    any && set_affinity(&mask) == 0
}

/// Decodes in flight across the process, counted by every [`FastCoreTurn`] while it lives.
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The class the calling thread was last given by a turn: `Some(true)` the fast cores, `Some(false)` the whole set, `None` not known (never
    /// set, or the last set was refused). A turn that finds its class here makes no system call.
    static HELD: Cell<Option<bool>> = const { Cell::new(None) };
}

/// **A decode's turn on the machine's performance cores** ([`crate::topology::fast_cores`]), taken around each decode or preparation of a request's
/// inputs on a host thread: on a machine of two core classes (the GB10's 3.9 GHz and 2.8 GHz clusters) a decode on a slow core takes about twice as
/// long (a small JPEG's 644 µs against 1,354 µs).
///
/// **Decided per decode, never per thread.** Taking a turn counts one more decode in flight across the process. While the count is at most half the
/// fast cores the process may use (at least one, [`turn_cpus`]), the thread is narrowed to them; past that it is given the whole set the process may
/// use, so a burst of large decodes spreads over every core (ten fast cores alone served a 12.6 MP JPEG at 32 clients 11 % slower than all twenty).
/// Dropping the turn
/// counts the decode out, on every exit, an unwind included; the thread keeps its set until its next turn. A thread already holding the class a
/// turn asks for makes no system call (the class is kept per thread).
///
/// **Never widens the operator's set.** "The whole set" is the process's as the kernel holds it for the thread-group leader (`sched_getaffinity` of
/// the process id, which `taskset` and a cgroup cpuset bound), read again whenever a turn changes its thread's class, so a process the operator
/// re-tasks while it serves is followed at the next change; "the fast cores" are those of it the machine's split names (read once: capacities do
/// not change). A process re-tasked onto one class makes no choice after that, until it is started again. Nothing is
/// done where the machine has one core class, where the process may use none of the fast cores or only fast cores, off Linux, on the thread named
/// `main` (the leader: its set is the process's, which the other threads read), or on any refusal: a turn never fails its caller.
///
/// Never for a thread that runs model compute, nor for the serving loop: threads a turn's thread starts inherit its set, and a long-lived thread
/// started under a narrowed set widens at its start (the pool's workers, [`widen_to_the_process_set`]). A turn is not `Send`: it is dropped on the
/// thread that took it, never carried across a hand-off.
#[derive(Debug)]
#[must_use = "the turn counts the decode in flight until it is dropped"]
pub struct FastCoreTurn {
    in_flight: &'static AtomicUsize,
    /// Keeps the turn on the thread that took it (`!Send`, `!Sync`).
    _thread: PhantomData<*const ()>,
}

/// The process's classes as the last class change read them: `None` where there is no choice to make.
type Kept = RwLock<Option<Classes>>;

/// The machine's fast cores and the leader's set, read now: the classes a turn rebuilds at a class change.
fn read_classes() -> Option<Classes> {
    classes_of(crate::topology::fast_cores()?, process_cpus()?)
}

impl FastCoreTurn {
    /// Counts the decode in and gives the calling thread the class the count asks for.
    pub fn take() -> FastCoreTurn {
        static KEPT: OnceLock<Kept> = OnceLock::new();
        let kept = KEPT.get_or_init(|| RwLock::new(read_classes()));
        let leader = std::thread::current().name() == Some("main");
        FastCoreTurn::take_on(&IN_FLIGHT, (!leader).then_some(kept), read_classes)
    }

    /// [`FastCoreTurn::take`] over `in_flight`, the kept classes and their reader (the tests give their own). The kept classes decide the class;
    /// where it is the class the thread holds nothing more is done, else the classes are read again, kept, and the thread is given what they ask.
    fn take_on(
        in_flight: &'static AtomicUsize,
        kept: Option<&Kept>,
        read: impl FnOnce() -> Option<Classes>,
    ) -> FastCoreTurn {
        let count = in_flight.fetch_add(1, Ordering::AcqRel).saturating_add(1);
        let turn = FastCoreTurn {
            in_flight,
            _thread: PhantomData,
        };
        let Some(kept) = kept else {
            return turn;
        };
        let wanted = kept
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|classes| turn_cpus(count, classes).0);
        let Some(wanted) = wanted else {
            return turn;
        };
        if HELD.with(Cell::get) == Some(wanted) {
            return turn;
        }
        // a class change: the operator may have re-tasked the process since the classes were read
        let fresh = read();
        let held = fresh.as_ref().and_then(|classes| {
            let (fast, cpus) = turn_cpus(count, classes);
            pin_current_thread(cpus).then_some(fast)
        });
        *kept.write().unwrap_or_else(PoisonError::into_inner) = fresh;
        HELD.with(|cell| cell.set(held));
        turn
    }
}

impl Drop for FastCoreTurn {
    fn drop(&mut self) {
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The two sets a turn chooses between: the fast cores the process may use, and the whole set it may use.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Classes {
    fast: Vec<usize>,
    whole: Vec<usize>,
}

/// The classes of a process whose set is `whole` on a machine whose fast cores are `fast`: `None` where the set holds no fast core (the operator's
/// set of slow cores is left alone) or only fast cores (there is nothing to choose). Pure: the tests drive it with literal sets.
fn classes_of(fast: &[usize], mut whole: Vec<usize>) -> Option<Classes> {
    whole.sort_unstable();
    whole.dedup();
    let fast: Vec<usize> = whole
        .iter()
        .copied()
        .filter(|cpu| fast.contains(cpu))
        .collect();
    (!fast.is_empty() && fast != whole).then_some(Classes { fast, whole })
}

/// What a turn gives its thread with `in_flight` decodes counted, its own included: the fast cores while the count is at most half their number (at
/// least one), else the whole set, and whether it is the fast class. Pure.
///
/// **Why half.** Past half the fast cores, the decodes in flight contend for them and narrowing loses to the whole set: on the GB10 (ten fast
/// cores), a 12.6 MP JPEG at 32 clients measured 1.7 to 2.4 % under the unpinned base with the threshold at the full count, and at parity with it
/// at half, while one client keeps the same gain at either threshold (the decodes then run alone on the fast cores).
fn turn_cpus(in_flight: usize, classes: &Classes) -> (bool, &[usize]) {
    if in_flight <= (classes.fast.len() / 2).max(1) {
        (true, &classes.fast)
    } else {
        (false, &classes.whole)
    }
}

/// **Gives the calling thread the process's set** where its own differs: the set the kernel holds for the thread-group leader (`sched_getaffinity` of
/// the process id), which the operator's `taskset` or cpuset bounds. The leader must therefore never be narrowed ([`FastCoreTurn`] leaves the thread
/// named `main` alone). A thread spawned by a thread a turn narrowed inherits the narrowed set, and a long-lived thread such as a pool worker that
/// is not pinned to its domain must not keep it. The leader (the thread named `main`) is never narrowed: [`FastCoreTurn`]'s name check keeps that
/// invariant, and this function and the turn's whole set both rely on it. Nothing is done off Linux or on any refusal.
pub(crate) fn widen_to_the_process_set() {
    if let Some(process) = process_cpus()
        && current_cpus().is_some_and(|current| current != process)
    {
        let _ = pin_current_thread(&process);
    }
}

/// The CPUs the calling thread may run on now, ascending: `None` where the kernel refuses the question (a machine of more CPUs than the mask holds)
/// or off Linux.
fn current_cpus() -> Option<Vec<usize>> {
    cpus_of(0)
}

/// The CPUs the thread-group leader may run on (the process's set), ascending: `None` as [`current_cpus`].
fn process_cpus() -> Option<Vec<usize>> {
    cpus_of(usize::try_from(std::process::id()).ok()?)
}

/// `sched_getaffinity` of thread `tid` (0: the calling thread) as a CPU list, ascending.
fn cpus_of(tid: usize) -> Option<Vec<usize>> {
    let mut mask = [0_u64; MASK_WORDS];
    if get_affinity(tid, &mut mask) <= 0 {
        return None;
    }
    let cpus: Vec<usize> = mask
        .iter()
        .enumerate()
        .flat_map(|(word, bits)| {
            (0..64)
                .filter(move |bit| bits & (1 << bit) != 0)
                .map(move |bit| word * 64 + bit)
        })
        .collect();
    (!cpus.is_empty()).then_some(cpus)
}

/// `sched_getaffinity(tid, sizeof mask, mask)`: the bytes the kernel wrote on success, a negative errno on refusal.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn get_affinity(tid: usize, mask: &mut [u64; MASK_WORDS]) -> isize {
    const SYS_SCHED_GETAFFINITY: isize = 204;
    let result: isize;
    // SAFETY: Linux x86_64 system call ABI: number in rax, arguments in rdi, rsi, rdx; the kernel
    // returns in rax and clobbers rcx and r11 (declared as outputs). The kernel writes at most
    // `size_of_val(mask)` bytes to `mask.as_mut_ptr()`, a live exclusively borrowed array, and
    // touches no stack (`nostack`). `tid` is only read (0 names the calling thread). It has no
    // other effect on this process's memory.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_SCHED_GETAFFINITY => result,
            in("rdi") tid,
            in("rsi") core::mem::size_of_val(mask),
            in("rdx") mask.as_mut_ptr(),
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    result
}

/// `sched_getaffinity(tid, sizeof mask, mask)`: the bytes the kernel wrote on success, a negative errno on refusal.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn get_affinity(tid: usize, mask: &mut [u64; MASK_WORDS]) -> isize {
    const SYS_SCHED_GETAFFINITY: usize = 123;
    let result: isize;
    // SAFETY: Linux aarch64 system call ABI: number in x8, arguments in x0..x2, result in x0,
    // `svc 0`; no other register is clobbered. The kernel writes at most `size_of_val(mask)` bytes
    // to the live exclusively borrowed array; no stack use (`nostack`). `tid` is only read (0 is
    // the calling thread).
    unsafe {
        core::arch::asm!(
            "svc 0",
            in("x8") SYS_SCHED_GETAFFINITY,
            inlateout("x0") tid => result,
            in("x1") core::mem::size_of_val(mask),
            in("x2") mask.as_mut_ptr(),
            options(nostack),
        );
    }
    result
}

/// No affinity is read off Linux: a [`FastCoreTurn`] only counts there.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
fn get_affinity(_tid: usize, _mask: &mut [u64; MASK_WORDS]) -> isize {
    -1
}

/// `sched_setaffinity(0, sizeof mask, mask)`: 0 on success, a negative errno on refusal.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn set_affinity(mask: &[u64; MASK_WORDS]) -> isize {
    const SYS_SCHED_SETAFFINITY: isize = 203;
    let result: isize;
    // SAFETY: Linux x86_64 system call ABI: number in rax, arguments in rdi, rsi, rdx; the kernel
    // returns in rax and clobbers rcx and r11 (declared as outputs). The call only reads
    // `size_of_val(mask)` bytes from `mask.as_ptr()`, a live borrowed array (`readonly`), and
    // touches no stack (`nostack`). pid 0 names the calling thread. It has no other effect on
    // this process's memory.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_SCHED_SETAFFINITY => result,
            in("rdi") 0_usize,
            in("rsi") core::mem::size_of_val(mask),
            in("rdx") mask.as_ptr(),
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack, readonly),
        );
    }
    result
}

/// `sched_setaffinity(0, sizeof mask, mask)`: 0 on success, a negative errno on refusal.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn set_affinity(mask: &[u64; MASK_WORDS]) -> isize {
    const SYS_SCHED_SETAFFINITY: usize = 122;
    let result: isize;
    // SAFETY: Linux aarch64 system call ABI: number in x8, arguments in x0..x2, result in x0,
    // `svc 0`; no other register is clobbered. The kernel only reads `size_of_val(mask)` bytes
    // from the live borrowed array (`readonly`); no stack use (`nostack`). pid 0 is the calling
    // thread.
    unsafe {
        core::arch::asm!(
            "svc 0",
            in("x8") SYS_SCHED_SETAFFINITY,
            inlateout("x0") 0_isize => result,
            in("x1") core::mem::size_of_val(mask),
            in("x2") mask.as_ptr(),
            options(nostack, readonly),
        );
    }
    result
}

/// `SetThreadGroupAffinity` on processor group 0 (the topology reader names group 0 only): 0 on success, -1 on refusal.
#[cfg(windows)]
fn set_affinity(mask: &[u64; MASK_WORDS]) -> isize {
    if crate::win32::pin_current_thread(0, mask[0]) {
        0
    } else {
        -1
    }
}

#[cfg(not(any(
    windows,
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
fn set_affinity(_mask: &[u64; MASK_WORDS]) -> isize {
    -1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_or_out_of_range_set_is_refused_without_a_call() {
        assert!(!pin_current_thread(&[]));
        assert!(!pin_current_thread(&[5000]));
    }

    /// **Windows accepts a processor the process may use and refuses one it may not** (fail closed): a fresh thread, so the test runner's threads keep their affinity.
    #[cfg(windows)]
    #[test]
    fn windows_accepts_an_allowed_processor_and_refuses_one_outside_the_machine() {
        let (accepted, refused) = std::thread::spawn(|| {
            let allowed = crate::win32::process_affinity_mask().expect("the process mask");
            let first = allowed.trailing_zeros() as usize;
            // bit 63 of group 0 names a processor no machine of this class has
            (pin_current_thread(&[first]), pin_current_thread(&[63]))
        })
        .join()
        .unwrap();
        assert!(accepted, "Windows refused an allowed processor");
        assert!(!refused, "Windows accepted a processor that does not exist");
    }

    /// The GB10's fast cores, as its kernel's capacities split them (`cpu_capacity` 997 to 1024 on cores 5 to 9 and 15 to 19, 718 to 731 on the others).
    const GB10_FAST: [usize; 10] = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19];

    /// **The classes are the operator's set and the fast cores inside it, never more**: a whole machine; a `taskset` of one slow and two fast
    /// cores keeps its fast pair; a set of slow cores only, a set of fast cores only, and an empty overlap give nothing to choose. **Mutation
    /// caught:** taking the machine's fast set itself widens a `taskset` of three cores to ten.
    #[test]
    fn the_classes_are_the_operators_set_and_its_fast_cores() {
        let everything: Vec<usize> = (0..20).collect();
        assert_eq!(
            classes_of(&GB10_FAST, everything.clone()),
            Some(Classes {
                fast: GB10_FAST.to_vec(),
                whole: everything.clone(),
            })
        );
        assert_eq!(
            classes_of(&GB10_FAST, vec![16, 3, 7, 3]),
            Some(Classes {
                fast: vec![7, 16],
                whole: vec![3, 7, 16],
            })
        );
        assert_eq!(classes_of(&GB10_FAST, vec![0, 1, 2]), None);
        assert_eq!(classes_of(&GB10_FAST, vec![19, 7, 8]), None);
        assert_eq!(classes_of(&GB10_FAST, Vec::new()), None);
        assert_eq!(classes_of(&[], everything), None);
    }

    /// **The count decides**: up to half the fast cores' number a turn is fast, one past it is the whole set, and an operator's narrower set lowers
    /// the threshold to half the fast cores it holds, never under one. **Mutation caught:** `<` in place of `<=` widens the fifth decode on the
    /// GB10; the full count in place of half narrows the sixth; dropping the floor of one widens the first decode of a set with one fast core.
    #[test]
    fn a_turn_is_fast_while_the_count_fits_the_fast_cores() {
        let machine = classes_of(&GB10_FAST, (0..20).collect()).expect("two classes");
        assert_eq!(turn_cpus(1, &machine), (true, &GB10_FAST[..]));
        assert_eq!(turn_cpus(5, &machine), (true, &GB10_FAST[..]));
        assert!(!turn_cpus(6, &machine).0);
        assert_eq!(turn_cpus(6, &machine).1, &machine.whole[..]);
        assert!(!turn_cpus(10, &machine).0);
        assert!(!turn_cpus(32, &machine).0);
        // an operator's set of four fast cores and two slow ones: two decodes narrow, the third widens
        let four = classes_of(&GB10_FAST, vec![3, 4, 6, 7, 15, 16]).expect("two classes");
        assert_eq!(turn_cpus(2, &four), (true, &[6, 7, 15, 16][..]));
        assert_eq!(turn_cpus(3, &four), (false, &[3, 4, 6, 7, 15, 16][..]));
        // a set with one fast core (or two, half of which is one) still narrows its first decode
        let one = classes_of(&GB10_FAST, vec![3, 16]).expect("two classes");
        assert_eq!(turn_cpus(1, &one), (true, &[16][..]));
        assert_eq!(turn_cpus(2, &one), (false, &[3, 16][..]));
        let pair = classes_of(&GB10_FAST, vec![3, 7, 16]).expect("two classes");
        assert_eq!(turn_cpus(1, &pair), (true, &[7, 16][..]));
        assert_eq!(turn_cpus(2, &pair), (false, &[3, 7, 16][..]));
    }

    /// **Turns past the threshold widen, and a turn back under it narrows again**, on a fresh thread with one fast core named among the process's
    /// set (a threshold of one, the floor); the count comes back to zero. **Mutation caught:** a turn that keeps the narrowed set however many decodes run (the per-thread pin).
    #[cfg(target_os = "linux")]
    #[test]
    fn turns_past_the_fast_cores_widen_and_a_turn_back_under_narrows() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let Some(process) = process_cpus().filter(|cpus| cpus.len() > 1) else {
            return;
        };
        let classes = classes_of(&process[..1], process.clone()).expect("two classes");
        let seen = std::thread::spawn(move || {
            let kept = RwLock::new(Some(classes.clone()));
            let read = || Some(classes.clone());
            let first = FastCoreTurn::take_on(&COUNT, Some(&kept), read);
            let alone = current_cpus().unwrap();
            let second = FastCoreTurn::take_on(&COUNT, Some(&kept), read);
            let past = current_cpus().unwrap();
            drop(second);
            drop(first);
            let back = FastCoreTurn::take_on(&COUNT, Some(&kept), read);
            let under = current_cpus().unwrap();
            drop(back);
            (alone, past, under, classes)
        })
        .join()
        .unwrap();
        assert_eq!(seen.0, seen.3.fast);
        assert_eq!(seen.1, seen.3.whole);
        assert_eq!(seen.2, seen.3.fast);
        assert_eq!(COUNT.load(Ordering::SeqCst), 0);
    }

    /// **A decode that panics inside its turn counts itself out**: the guard's drop runs on the unwind. **Mutation caught:** a decrement written
    /// after the decode instead of in `Drop` leaves the count at one.
    #[test]
    fn a_panicking_decode_counts_itself_out() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let start = COUNT.load(Ordering::SeqCst);
        let unwound = std::panic::catch_unwind(|| {
            let _turn = FastCoreTurn::take_on(&COUNT, None, || None);
            assert_eq!(COUNT.load(Ordering::SeqCst), start + 1);
            panic!("a decoder's panic");
        });
        assert!(unwound.is_err());
        assert_eq!(COUNT.load(Ordering::SeqCst), start);
    }

    /// **A class change reads the process's set again**: an operator who re-tasked the process onto a narrower set (`taskset -a -cp`) after the
    /// classes were kept is followed, never pinned back into the old set. Pure over the rebuild: the classes of the narrower set are that set and
    /// its fast cores. **Mutation caught:** rebuilding from the kept whole set keeps CPUs the operator took away.
    #[test]
    fn a_rebuild_sees_a_narrower_process_set() {
        let kept = classes_of(&GB10_FAST, (0..20).collect()).expect("two classes");
        let narrower = classes_of(&GB10_FAST, (0..10).collect()).expect("two classes");
        assert_eq!(narrower.fast, vec![5, 6, 7, 8, 9]);
        assert_eq!(narrower.whole, (0..10).collect::<Vec<_>>());
        assert_ne!(narrower, kept);
        assert_eq!(turn_cpus(3, &narrower), (false, &narrower.whole[..]));
    }

    /// **A turn whose class changes is given the set read now, and keeps it**: classes kept over the whole process set, then a reader that
    /// answers a narrower one (the operator's re-task); the widening turn pins the narrower set, and the kept classes become it. **Mutation
    /// caught:** pinning from the kept classes puts the thread back on every CPU of the process.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_class_change_follows_a_re_tasked_process() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let Some(process) = process_cpus().filter(|cpus| cpus.len() > 2) else {
            return;
        };
        let old = classes_of(&process[..1], process.clone()).expect("two classes");
        let narrower = classes_of(&process[..1], process[..2].to_vec()).expect("two classes");
        let (alone, past, kept) = std::thread::spawn(move || {
            let kept = RwLock::new(Some(old));
            let read = || Some(narrower.clone());
            let first = FastCoreTurn::take_on(&COUNT, Some(&kept), read);
            let alone = current_cpus().unwrap();
            let second = FastCoreTurn::take_on(&COUNT, Some(&kept), read);
            let past = current_cpus().unwrap();
            drop((second, first));
            (alone, past, kept.into_inner().unwrap())
        })
        .join()
        .unwrap();
        assert_eq!(alone, process[..1]);
        assert_eq!(past, process[..2]);
        assert_eq!(kept.expect("kept").whole, process[..2]);
        assert_eq!(COUNT.load(Ordering::SeqCst), 0);
    }

    /// **The process-wide turn gives a lone decode the fast cores the process holds**, on a machine of two classes, keeps its thread inside the
    /// process's set everywhere, and leaves the count where it found it. (The only test that takes the process-wide turn.)
    #[cfg(target_os = "linux")]
    #[test]
    fn a_process_turn_stays_inside_the_process_set() {
        let process = process_cpus().expect("the process's set");
        let start = IN_FLIGHT.load(Ordering::SeqCst);
        let (held, during) = std::thread::spawn(|| {
            let turn = FastCoreTurn::take();
            let held = current_cpus().unwrap();
            let during = IN_FLIGHT.load(Ordering::SeqCst);
            drop(turn);
            (held, during)
        })
        .join()
        .unwrap();
        assert!(held.iter().all(|cpu| process.contains(cpu)));
        assert_eq!(during, start + 1);
        assert_eq!(IN_FLIGHT.load(Ordering::SeqCst), start);
        if let Some(classes) = read_classes() {
            assert_eq!(held, classes.fast);
        }
    }

    /// **The thread's own set is read back as the kernel holds it** after a pin, on a fresh thread.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_current_set_reads_back_a_pin() {
        let seen = std::thread::spawn(|| {
            let before = current_cpus().expect("the thread's set");
            let first = before[0];
            let pinned = pin_current_thread(&[first]);
            (pinned, first, current_cpus().expect("the thread's set"))
        })
        .join()
        .unwrap();
        assert!(seen.0, "the kernel refused an allowed CPU");
        assert_eq!(seen.2, vec![seen.1]);
    }

    /// **A thread spawned by a narrowed thread inherits its set, and widening gives it the leader's back** (an unpinned pool worker created by a
    /// decoder). **Mutation caught:** a widening that does nothing leaves the child on its parent's one CPU.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_child_of_a_narrowed_thread_widens_to_the_process_set() {
        let process = process_cpus().expect("the leader's set");
        let first = process[0];
        let (inherited, widened) = std::thread::spawn(move || {
            assert!(pin_current_thread(&[first]));
            std::thread::spawn(|| {
                let inherited = current_cpus().unwrap();
                widen_to_the_process_set();
                (inherited, current_cpus().unwrap())
            })
            .join()
            .unwrap()
        })
        .join()
        .unwrap();
        assert_eq!(inherited, vec![first]);
        assert_eq!(widened, process);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinning_a_fresh_thread_to_its_allowed_cpus_is_visible_in_procfs() {
        // A dedicated thread, so the test runner's own threads keep their affinity.
        let allowed = crate::topology::allowed_from_status(
            &std::fs::read_to_string("/proc/self/status").unwrap(),
        )
        .unwrap();
        let first = allowed[0];
        let seen = std::thread::spawn(move || {
            let pinned = pin_current_thread(&[first]);
            let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
            (
                pinned,
                crate::topology::allowed_from_status(&status).unwrap(),
            )
        })
        .join()
        .unwrap();
        assert!(seen.0, "the kernel refused an allowed CPU");
        assert_eq!(seen.1, vec![first]);
    }
}
