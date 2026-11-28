// =============================================================================
// File: affinity.rs
// Description: Pins the calling thread to a set of logical CPUs with the raw Linux sched_setaffinity system call (x86_64 and aarch64); best effort, a no-op elsewhere.
// Example: let pinned = affinity::pin_current_thread(&[8, 9, 10, 11]);
// =============================================================================

//! **Why a raw system call.** The standard library has no affinity API and this crate takes no
//! dependency (no `libc`). The call is one instruction with a fixed register convention, the
//! same shape as the device crate's reviewed `sysinfo`/`prlimit64` entries. The mask is a
//! caller-owned array the kernel only reads.
//!
//! **Best effort.** A refusal (a cgroup cpuset that excludes the CPUs, a seccomp filter) leaves the
//! thread where it was and returns `false`; the pool then simply runs unpinned.

/// CPUs representable in the mask: 1024, the kernel's default `CONFIG_NR_CPUS` ceiling class.
const MASK_WORDS: usize = 16;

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
