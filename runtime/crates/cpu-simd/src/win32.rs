// =============================================================================
// File: win32.rs
// Description: The three Windows calls the pool's topology and pinning need, declared by hand against kernel32 (no crate): the logical-processor map, the process affinity mask and the calling thread's group affinity.
// Example: let map = win32::logical_processor_information(); let pinned = win32::pin_current_thread(0, 0b1111);
// =============================================================================

//! **Why declared by hand.** This crate takes no dependency (TF-P02-092 CG0, owner decision of 2026-10-12), the same reason Linux's `sched_setaffinity` is a raw system call in
//! `affinity.rs`. `kernel32` is linked by the standard library already. Each function is declared exactly as the Windows SDK documents it and wrapped once in a safe function that owns
//! the buffer it passes, so no caller holds a raw pointer.
//!
//! **Fail closed.** Every wrapper answers `None` or `false` on any refusal; the pool then runs as it did before this module existed (one anonymous domain, nothing pinned).

use std::ffi::c_void;

/// `GROUP_AFFINITY`: a mask of the logical processors of one processor group.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    /// `GetLogicalProcessorInformationEx(RelationshipType, Buffer, ReturnedLength)`: nonzero on success.
    fn GetLogicalProcessorInformationEx(
        relationship: u32,
        buffer: *mut c_void,
        returned_length: *mut u32,
    ) -> i32;
    /// `GetProcessAffinityMask(hProcess, lpProcessAffinityMask, lpSystemAffinityMask)`: nonzero on success.
    fn GetProcessAffinityMask(
        process: isize,
        process_mask: *mut usize,
        system_mask: *mut usize,
    ) -> i32;
    /// The pseudo handle of the calling process (no argument, no failure).
    safe fn GetCurrentProcess() -> isize;
    /// The pseudo handle of the calling thread (no argument, no failure).
    safe fn GetCurrentThread() -> isize;
    /// `SetThreadGroupAffinity(hThread, GroupAffinity, PreviousGroupAffinity)`: nonzero on success.
    fn SetThreadGroupAffinity(
        thread: isize,
        group_affinity: *const GroupAffinity,
        previous: *mut GroupAffinity,
    ) -> i32;
}

/// `RelationAll`: every record kind (processor cores, packages, caches, groups).
const RELATION_ALL: u32 = 0xffff;
/// A bound on the record buffer: the largest machines describe themselves in a few hundred kilobytes.
const MAX_INFORMATION_BYTES: u32 = 1 << 24;

/// The machine's `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` records, concatenated as the system writes them; `None` when the call refuses or answers an implausible size.
pub(crate) fn logical_processor_information() -> Option<Vec<u8>> {
    let mut length: u32 = 0;
    // SAFETY: a null buffer of declared length zero; the call stores the size it needs in `length` and fails with `ERROR_INSUFFICIENT_BUFFER`, reading and writing no other memory.
    let probe = unsafe {
        GetLogicalProcessorInformationEx(RELATION_ALL, std::ptr::null_mut(), &raw mut length)
    };
    if probe != 0 || length == 0 || length > MAX_INFORMATION_BYTES {
        return None;
    }
    // eight-byte aligned storage for the records, which hold 64-bit masks
    let mut words = vec![0_u64; (length as usize).div_ceil(8)];
    let capacity = u32::try_from(words.len() * 8).ok()?;
    let mut written = capacity;
    // SAFETY: `words` is live, writable and at least `written` bytes long; the call writes at most `written` bytes into it and stores the byte count it wrote in `written`.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_ALL,
            words.as_mut_ptr().cast::<c_void>(),
            &raw mut written,
        )
    };
    if ok == 0 || written > capacity {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    bytes.get(..written as usize).map(<[u8]>::to_vec)
}

/// The mask of logical processors of group 0 this process may run on, `None` when the call refuses or the mask is empty.
pub(crate) fn process_affinity_mask() -> Option<u64> {
    let (mut process, mut system) = (0_usize, 0_usize);
    // SAFETY: two live, writable `usize` out-parameters for the pseudo handle of this process; the call writes each once.
    let ok =
        unsafe { GetProcessAffinityMask(GetCurrentProcess(), &raw mut process, &raw mut system) };
    (ok != 0 && process != 0).then_some(process as u64)
}

/// Restricts the calling thread to the logical processors of `mask` in processor `group`; `false` when the system refuses (a mask outside the process's affinity, say).
pub(crate) fn pin_current_thread(group: u16, mask: u64) -> bool {
    let wanted = GroupAffinity {
        mask: mask as usize,
        group,
        reserved: [0; 3],
    };
    let mut previous = GroupAffinity::default();
    // SAFETY: the pseudo handle of this thread, a live `GROUP_AFFINITY` read once and a live writable one written once; nothing else is touched.
    let ok =
        unsafe { SetThreadGroupAffinity(GetCurrentThread(), &raw const wanted, &raw mut previous) };
    ok != 0
}
