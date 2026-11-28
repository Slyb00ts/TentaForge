// =============================================================================
// File: ffi.rs
// Description: The callee half of the C boundary: reading an in-parameter and writing an
//              out-parameter. Every `unsafe` in this crate is here and each one says why it holds.
// Example: ffi::write_out(out, handle)
// =============================================================================

//! `tenta-device` owns the *caller* half of this boundary and its `read_in`/`write_out` are
//! `pub(crate)` there — deliberately, and the TF-P02-011 card says so: their signatures look safe
//! and are sound only inside a call that keeps the ABI's pointer contract. A plugin outside that
//! crate therefore has to write its own, which is what this module is and which is recorded as a
//! gap in `evidence/TF-P02-028/abi-gaps.md`: the soundness argument for the callee side of the ABI
//! is currently made once per backend instead of once by the boundary.
//!
//! The contract these two functions rest on is the ABI's, in the two sentences chapter 34 gives it:
//! every `*const T` a plugin receives points to one initialised `T` that is valid for the duration
//! of the call, and every `*mut T` points to space for one `T` the plugin may write, valid for the
//! duration of the call. Both are checked for null and for alignment before anything is
//! dereferenced, because a caller is the least trusted thing in the process and a contract is not
//! a check.

#![allow(unsafe_code)]

/// Reads one value a caller passed in by pointer, or answers `None` for a pointer that cannot be
/// read.
///
/// The value is copied out, so nothing borrowed from the caller survives the call.
pub(crate) fn read_in<T: Copy>(pointer: *const T) -> Option<T> {
    if pointer.is_null() {
        return None;
    }
    if !(pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return None;
    }
    // SAFETY: non-null and aligned for `T`, both checked immediately above. The ABI's contract for
    // every `*const T` is that it points to one initialised `T` valid for the duration of the call,
    // and this function is reachable only from inside such a call. The read copies, so no reference
    // to the caller's memory outlives it.
    Some(unsafe { *pointer })
}

/// Writes one value into an out-parameter a caller passed in.
///
/// Answers `false` for a pointer that cannot be written, which every caller turns into
/// `Status::INVALID` rather than into a silent success.
pub(crate) fn write_out<T>(pointer: *mut T, value: T) -> bool {
    if pointer.is_null() {
        return false;
    }
    if !(pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return false;
    }
    // SAFETY: non-null and aligned for `T`, both checked immediately above. The ABI's contract for
    // every `*mut T` is that it points to space for one `T` the callee may write, valid for the
    // duration of the call. `write` neither reads nor drops what was there, which is required
    // because the caller is allowed to hand over an uninitialised slot.
    unsafe { pointer.write(value) };
    true
}

/// Whether an out-parameter can be written at all, asked before anything is done.
///
/// [`write_out`] asks the same question at the end of a call, and by then the effect it would have
/// to unwind is already published: a `maintenance_commit` that could not answer had already
/// advanced the state's profile and generation, an `append_state` had already grown the object, and
/// an `execute` had already filled the caller's output allocation and recorded the submission — so
/// a retry under the same identity took the deduplication arm and reported `output_bytes_written:
/// 0` for bytes it really had written. Every observable signal said no work happened and device
/// memory said otherwise.
///
/// The check is the same one [`write_out`] makes, in the one place where refusing still costs
/// nothing: at entry, before the executor is called at all.
pub(crate) fn can_write<T>(pointer: *mut T) -> bool {
    !pointer.is_null() && (pointer as usize).is_multiple_of(std::mem::align_of::<T>())
}

/// Lends the caller's out-slice to `body` for the duration of one call.
///
/// The other shape of out-parameter the ABI has: `copy_to_host` is handed a
/// [`MutSliceRepr<u8>`] over memory the *caller* owns and the plugin fills. The slice is built
/// inside this function and handed to a closure rather than returned, so nothing borrowed from the
/// caller can outlive the call — which is the same property [`read_in`] gets by copying.
///
/// Answers `None` for a descriptor that cannot be written, which every caller turns into
/// `Status::INVALID` rather than into a silent success. An empty slice is one of those: a
/// zero-length copy is a caller that meant something else.
pub(crate) fn with_out_slice<R>(
    slice: tenta_device::plugin::repr::MutSliceRepr<u8>,
    body: impl FnOnce(&mut [u8]) -> R,
) -> Option<R> {
    if slice.ptr.is_null() || slice.len == 0 {
        return None;
    }
    if !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<u8>()) {
        return None;
    }
    // SAFETY: non-null, aligned for `u8` and of the length the caller declared, all checked
    // immediately above. The ABI's contract for a `MutSliceRepr<T>` is that it points to `len`
    // writable `T` valid for the duration of the call, and this function is reachable only from
    // inside such a call. The reference is confined to `body` and does not escape it, so nothing
    // borrowed from the caller outlives the call.
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    Some(body(values))
}

/// **A caller-owned destination of `T` values, for the call** (ABI 22 group 24's rows): non-null,
/// non-empty and aligned for `T`, else `None`.
pub(crate) fn with_out_values<T: Copy, R>(
    slice: tenta_device::plugin::repr::MutSliceRepr<T>,
    body: impl FnOnce(&mut [T]) -> R,
) -> Option<R> {
    if slice.ptr.is_null() || slice.len == 0 {
        return None;
    }
    if !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return None;
    }
    // SAFETY: non-null, aligned for `T` and of the length the caller declared, all checked
    // immediately above. The ABI's contract for a `MutSliceRepr<T>` is that it points to `len`
    // writable `T` valid for the duration of the call, and this function is reachable only from
    // inside such a call. The reference is confined to `body` and does not escape it.
    let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    Some(body(values))
}

/// **The rows of a step word as `&mut` slices, for the call** (ABI 13 group 17, ABI 30 group 31):
/// each destination non-null, non-empty, aligned for `f32`, of a byte length that fits `isize`, and
/// no two overlapping — the plugin holds them all at once, and two that aliased would be two live
/// mutable references to one row. `None` for a list that breaks any of these, or an empty one.
pub(crate) fn with_out_rows<R>(
    rows: &[tenta_device::plugin::repr::MutSliceRepr<f32>],
    body: impl FnOnce(&mut [&mut [f32]]) -> R,
) -> Option<R> {
    if rows.is_empty() {
        return None;
    }
    let mut ranges = Vec::with_capacity(rows.len());
    for row in rows {
        if row.ptr.is_null()
            || row.len == 0
            || !(row.ptr as usize).is_multiple_of(std::mem::align_of::<f32>())
        {
            return None;
        }
        let bytes = row
            .len
            .checked_mul(std::mem::size_of::<f32>())
            .filter(|bytes| *bytes <= isize::MAX as usize)?;
        let start = row.ptr as usize;
        let end = start.checked_add(bytes)?;
        if ranges
            .iter()
            .any(|(other, other_end): &(usize, usize)| start < *other_end && *other < end)
        {
            return None;
        }
        ranges.push((start, end));
    }
    let mut borrowed: Vec<&mut [f32]> = Vec::with_capacity(rows.len());
    for row in rows {
        // SAFETY: non-null, aligned for `f32`, of a byte length that fits `isize`, and disjoint from
        // every other destination, all checked above. The ABI's contract for a `MutSliceRepr<T>` is
        // that it points at `len` writable `T` valid for the duration of the call, and this function
        // is reachable only from inside such a call; the references do not escape `body`.
        borrowed.push(unsafe { std::slice::from_raw_parts_mut(row.ptr, row.len) });
    }
    Some(body(&mut borrowed))
}

/// One request of a `run_graph` call as the caller lent it: each input's descriptor and bytes, and
/// each output's descriptor, its capacity and where its answer is written.
pub(crate) struct LentRequest<'a> {
    pub(crate) io: crate::graph::RequestIo<'a>,
    answers: Vec<*mut tenta_device::plugin::repr::GraphOutputRepr>,
}

impl LentRequest<'_> {
    /// Writes each output's `rank`, `shape` and `written` into the caller's descriptor array.
    pub(crate) fn answer(&mut self, answers: &[crate::graph::OutputAnswer]) -> bool {
        if answers.len() != self.answers.len() {
            return false;
        }
        for (slot, (rank, shape, written)) in self.answers.iter().zip(answers) {
            // SAFETY: each pointer is an element of the caller's `MutSliceRepr<GraphOutputRepr>`,
            // checked non-null, aligned and in range when the request was lent, valid for the
            // duration of this call; only the three answer fields are written.
            unsafe {
                (**slot).rank = *rank;
                (**slot).shape = *shape;
                (**slot).written = *written;
            }
        }
        true
    }
}

fn slice_ok<T>(ptr: *const T, len: usize, max: usize) -> bool {
    if len == 0 {
        return true;
    }
    len <= max
        && !ptr.is_null()
        && (ptr as usize).is_multiple_of(std::mem::align_of::<T>())
        && len
            .checked_mul(std::mem::size_of::<T>())
            .is_some_and(|bytes| {
                bytes <= isize::MAX as usize && (ptr as usize).checked_add(bytes).is_some()
            })
}

/// Lends every request of a `run_graph` call to `body` for the duration of the call.
///
/// Answers `None` for a descriptor that cannot be read: a null or misaligned pointer, a length past
/// `max_requests` or [`tenta_device::plugin::graph::GRAPH_MAX_PORTS`], or a struct of the wrong
/// size. Element-width alignment of the tensors' bytes is the host's check and the backend's second
/// line ([`crate::graph::run`] refuses a short or misaligned buffer through its lengths).
pub(crate) fn with_graph_requests<R>(
    requests: tenta_device::plugin::repr::SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    max_requests: usize,
    body: impl FnOnce(&mut [LentRequest<'_>]) -> R,
) -> Option<R> {
    use tenta_device::plugin::graph::GRAPH_MAX_PORTS;
    use tenta_device::plugin::repr::{GraphOutputRepr, GraphRequestRepr, GraphTensorRepr};
    if requests.len == 0 || !slice_ok(requests.ptr, requests.len, max_requests) {
        return None;
    }
    // SAFETY: non-null, aligned and of a checked length; the ABI keeps the caller's request array
    // valid for the duration of the call, and nothing borrowed from it escapes `body`.
    let requests: &[GraphRequestRepr] =
        unsafe { std::slice::from_raw_parts(requests.ptr, requests.len) };
    if !no_output_overlaps(requests) {
        return None;
    }
    let mut lent = Vec::with_capacity(requests.len());
    for request in requests {
        if request.struct_size != std::mem::size_of::<GraphRequestRepr>()
            || !slice_ok(request.inputs.ptr, request.inputs.len, GRAPH_MAX_PORTS)
            || !slice_ok(
                request.outputs.ptr.cast_const(),
                request.outputs.len,
                GRAPH_MAX_PORTS,
            )
        {
            return None;
        }
        let inputs: &[GraphTensorRepr] = if request.inputs.len == 0 {
            &[]
        } else {
            // SAFETY: checked by `slice_ok` above; valid for the call.
            unsafe { std::slice::from_raw_parts(request.inputs.ptr, request.inputs.len) }
        };
        let mut io_inputs = Vec::with_capacity(inputs.len());
        for tensor in inputs {
            if tensor.struct_size != std::mem::size_of::<GraphTensorRepr>()
                || !slice_ok(tensor.bytes.ptr, tensor.bytes.len, usize::MAX)
            {
                return None;
            }
            let bytes: &[u8] = if tensor.bytes.len == 0 {
                &[]
            } else {
                // SAFETY: checked by `slice_ok`; the caller lends the input bytes for the call.
                unsafe { std::slice::from_raw_parts(tensor.bytes.ptr, tensor.bytes.len) }
            };
            io_inputs.push((*tensor, bytes));
        }
        let mut io_outputs = Vec::with_capacity(request.outputs.len);
        let mut answers = Vec::with_capacity(request.outputs.len);
        for index in 0..request.outputs.len {
            // SAFETY: `index < len` of an array `slice_ok` checked; pointer arithmetic in range.
            let slot: *mut GraphOutputRepr = unsafe { request.outputs.ptr.add(index) };
            // SAFETY: the element is initialised by the caller and valid for the call.
            let descriptor: GraphOutputRepr = unsafe { *slot };
            if descriptor.struct_size != std::mem::size_of::<GraphOutputRepr>()
                || !slice_ok(
                    descriptor.bytes.ptr.cast_const(),
                    descriptor.bytes.len,
                    usize::MAX,
                )
            {
                return None;
            }
            let bytes: &mut [u8] = if descriptor.bytes.len == 0 {
                &mut []
            } else {
                // SAFETY: checked by `slice_ok`; the caller lends the capacity for the call, and the
                // host's admission refuses any output that overlaps an input or another output
                // (ADR-0045 "No overlap"), so no two of these borrows alias.
                unsafe {
                    std::slice::from_raw_parts_mut(descriptor.bytes.ptr, descriptor.bytes.len)
                }
            };
            io_outputs.push((descriptor, bytes));
            answers.push(slot);
        }
        lent.push(LentRequest {
            io: crate::graph::RequestIo {
                inputs: io_inputs,
                outputs: io_outputs,
            },
            answers,
        });
    }
    Some(body(&mut lent))
}

/// The second line of ADR-0045's "no overlap" rule (review of the S3 implementation, LOW-2): no
/// output's bytes overlap an input's or another output's, within or across the call's requests.
/// The host refuses an overlap first; this check makes the `&mut [u8]` borrows below sound for a
/// direct caller too. A descriptor that cannot be read answers `false`, and so does an overlap.
fn no_output_overlaps(requests: &[tenta_device::plugin::repr::GraphRequestRepr]) -> bool {
    use tenta_device::plugin::graph::GRAPH_MAX_PORTS;
    // (start, end, is_output) of every non-empty buffer.
    let mut spans: Vec<(usize, usize, bool)> = Vec::new();
    for request in requests {
        if !slice_ok(request.inputs.ptr, request.inputs.len, GRAPH_MAX_PORTS)
            || !slice_ok(
                request.outputs.ptr.cast_const(),
                request.outputs.len,
                GRAPH_MAX_PORTS,
            )
        {
            return false;
        }
        for index in 0..request.inputs.len {
            // SAFETY: `index < len` of an array `slice_ok` checked; the element is the caller's,
            // valid for the call, and only copied.
            let tensor = unsafe { *request.inputs.ptr.add(index) };
            if tensor.bytes.len > 0 {
                let start = tensor.bytes.ptr as usize;
                spans.push((start, start.saturating_add(tensor.bytes.len), false));
            }
        }
        for index in 0..request.outputs.len {
            // SAFETY: as above, for the output array.
            let output = unsafe { *request.outputs.ptr.add(index) };
            if output.bytes.len > 0 {
                let start = output.bytes.ptr as usize;
                spans.push((start, start.saturating_add(output.bytes.len), true));
            }
        }
    }
    spans.sort_unstable();
    let (mut end_any, mut end_output) = (0_usize, 0_usize);
    for (start, end, output) in spans {
        if start < end_output || (output && start < end_any) {
            return false;
        }
        end_any = end_any.max(end);
        if output {
            end_output = end_output.max(end);
        }
    }
    true
}

pub(crate) fn write_f32_row(
    slice: tenta_device::plugin::repr::MutSliceRepr<f32>,
    values: &[f32],
) -> bool {
    if slice.len != values.len()
        || slice.ptr.is_null()
        || !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<f32>())
    {
        return false;
    }
    let Some(bytes) = slice
        .len
        .checked_mul(std::mem::size_of::<f32>())
        .filter(|n| *n <= isize::MAX as usize)
    else {
        return false;
    };
    if (slice.ptr as usize).checked_add(bytes).is_none() {
        return false;
    }
    // SAFETY: the ABI caller keeps this checked writable range valid for the call. The caller of
    // this helper admits disjoint destinations and stages all values before writing any row.
    let into = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
    into.copy_from_slice(values);
    true
}

/// **The operating system's figures on macOS** (TF-P02-096): the kernel publishes them under
/// `sysctl` names instead of the files Linux reads. The same `sysctlbyname` the Apple backend
/// reads its page counters with.
#[cfg(target_os = "macos")]
pub(crate) mod darwin {
    use std::ffi::{CStr, c_char, c_int, c_void};

    // libSystem, linked into every macOS process.
    unsafe extern "C" {
        fn getpagesize() -> c_int;
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_length: *mut usize,
            new: *mut c_void,
            new_length: usize,
        ) -> c_int;
    }

    /// The virtual memory page size of this process, or `None` where it is not positive.
    pub(crate) fn page_bytes() -> Option<u64> {
        // SAFETY: `getpagesize` has no precondition and answers a positive `int`.
        u64::try_from(unsafe { getpagesize() })
            .ok()
            .filter(|page| *page > 0)
    }

    /// A string the kernel publishes under `name`, or `None` where it publishes none or one longer
    /// than 255 bytes or not UTF-8.
    pub(crate) fn sysctl_string(name: &CStr) -> Option<String> {
        let mut bytes = [0_u8; 256];
        let mut length = bytes.len();
        // SAFETY: `name` is NUL-terminated; `bytes` is `length` writable bytes and `length` says so;
        // the kernel writes at most `length` bytes, NUL included, and stores the length it wrote.
        // No new value is set.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr(),
                bytes.as_mut_ptr().cast::<c_void>(),
                &raw mut length,
                std::ptr::null_mut(),
                0,
            )
        };
        if status != 0 {
            return None;
        }
        let written = bytes.get(..length)?;
        let text = written.split(|byte| *byte == 0).next()?;
        String::from_utf8(text.to_vec()).ok()
    }

    /// An unsigned integer the kernel publishes under `name`, or `None` where it publishes none, or
    /// one of a width other than 32 or 64 bits.
    pub(crate) fn sysctl_unsigned(name: &CStr) -> Option<u64> {
        let mut value = 0_u64;
        let mut length = std::mem::size_of::<u64>();
        // SAFETY: `name` is NUL-terminated; `value` is eight writable bytes and `length` says so; the
        // kernel writes at most `length` bytes and stores the length it wrote. No new value is set.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast::<c_void>(),
                &raw mut length,
                std::ptr::null_mut(),
                0,
            )
        };
        // Apple silicon is little-endian: a 32-bit answer lands in the low half of the zeroed word.
        (status == 0 && (length == 4 || length == 8)).then_some(value)
    }
}

/// **The operating system's figures on Windows**: the physical memory counters and the page from `kernel32`, the processor's brand string from `CPUID`, and the
/// system version from `ntdll`, in place of the files Linux reads. Every call is a plain query that takes only a struct this module owns.
#[cfg(target_os = "windows")]
pub(crate) mod windows {
    use std::ffi::c_void;

    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    struct MemoryStatus {
        length: u32,
        memory_load: u32,
        total_physical: u64,
        available_physical: u64,
        total_page_file: u64,
        available_page_file: u64,
        total_virtual: u64,
        available_virtual: u64,
        available_extended_virtual: u64,
    }

    /// `SYSTEM_INFO`.
    #[repr(C)]
    struct SystemInfo {
        architecture: u16,
        reserved: u16,
        page_size: u32,
        minimum_address: *mut c_void,
        maximum_address: *mut c_void,
        active_processor_mask: usize,
        processors: u32,
        processor_type: u32,
        allocation_granularity: u32,
        processor_level: u16,
        processor_revision: u16,
    }

    /// `RTL_OSVERSIONINFOW`.
    #[repr(C)]
    struct VersionInfo {
        length: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        service_pack: [u16; 128],
    }

    // kernel32 and ntdll, linked into every Windows process (the standard library links both).
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        fn GetSystemInfo(info: *mut SystemInfo);
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(info: *mut VersionInfo) -> i32;
    }

    /// Physical memory now: `(total, available)` in bytes, or `None` where the call fails.
    pub(crate) fn memory() -> Option<(u64, u64)> {
        let mut status = MemoryStatus {
            length: u32::try_from(std::mem::size_of::<MemoryStatus>()).ok()?,
            memory_load: 0,
            total_physical: 0,
            available_physical: 0,
            total_page_file: 0,
            available_page_file: 0,
            total_virtual: 0,
            available_virtual: 0,
            available_extended_virtual: 0,
        };
        // SAFETY: `status` is a writable `MEMORYSTATUSEX` whose `dwLength` is set, as the call requires; it writes only that struct.
        let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
        (ok != 0 && status.total_physical > 0)
            .then_some((status.total_physical, status.available_physical))
    }

    /// The virtual memory page, in bytes, or `None` where it is not positive.
    pub(crate) fn page_bytes() -> Option<u64> {
        let mut info = SystemInfo {
            architecture: 0,
            reserved: 0,
            page_size: 0,
            minimum_address: std::ptr::null_mut(),
            maximum_address: std::ptr::null_mut(),
            active_processor_mask: 0,
            processors: 0,
            processor_type: 0,
            allocation_granularity: 0,
            processor_level: 0,
            processor_revision: 0,
        };
        // SAFETY: `info` is a writable `SYSTEM_INFO`; the call writes only that struct and cannot fail.
        unsafe { GetSystemInfo(&raw mut info) };
        Some(u64::from(info.page_size)).filter(|page| *page > 0)
    }

    /// The system version as `windows-major.minor.build`, or `None` where `RtlGetVersion` fails.
    pub(crate) fn version() -> Option<String> {
        let mut info = VersionInfo {
            length: u32::try_from(std::mem::size_of::<VersionInfo>()).ok()?,
            major: 0,
            minor: 0,
            build: 0,
            platform: 0,
            service_pack: [0; 128],
        };
        // SAFETY: `info` is a writable `RTL_OSVERSIONINFOW` whose size field is set; the call writes only that struct.
        let status = unsafe { RtlGetVersion(&raw mut info) };
        (status >= 0).then(|| format!("windows-{}.{}.{}", info.major, info.minor, info.build))
    }

    /// The processor's brand string from `CPUID` leaves `0x80000002..=0x80000004`, or `None` on a processor that does not publish one.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn processor_name() -> Option<String> {
        use std::arch::x86_64::__cpuid;
        // SAFETY: `CPUID` exists on every x86-64 processor; leaf `0x80000000` reports the highest extended leaf, which is checked before the brand leaves are read.
        #[allow(unused_unsafe)]
        let highest = unsafe { __cpuid(0x8000_0000) }.eax;
        if highest < 0x8000_0004 {
            return None;
        }
        let mut bytes = Vec::with_capacity(48);
        for leaf in 0x8000_0002_u32..=0x8000_0004 {
            // SAFETY: the leaf is at most the highest the processor reported above.
            #[allow(unused_unsafe)]
            let regs = unsafe { __cpuid(leaf) };
            for word in [regs.eax, regs.ebx, regs.ecx, regs.edx] {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        let text = bytes.split(|b| *b == 0).next()?;
        let name = String::from_utf8_lossy(text).trim().to_owned();
        (!name.is_empty()).then_some(name)
    }

    /// There is no brand-string instruction off x86-64; the registry would be the source, and this backend does not read it yet.
    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) fn processor_name() -> Option<String> {
        None
    }
}

/// **The lib tests' allocator** (tests only): the system allocator, with every live allocation counted at its page charge
/// (as the CPU's ledger charges an allocation) and the peak of what was allocated past a mark, so a test can hold a sizing
/// figure to what a pass really allocates (`encoder::tests::a_requests_reservation_is_its_allocations`). Here because the
/// crate's one `unsafe` boundary is this module.
#[cfg(test)]
pub(crate) mod allocation_meter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicU64, Ordering};

    /// The page every allocation is charged at (the tests that read the meter hold the machine's page to it).
    pub(crate) const PAGE: u64 = 4096;

    /// What every live allocation of the process is charged, each at its whole pages.
    static LIVE: AtomicU64 = AtomicU64::new(0);
    /// The most `LIVE` has been since the last [`mark`].
    static PEAK: AtomicU64 = AtomicU64::new(0);

    struct Meter;

    const fn charged(size: usize) -> u64 {
        (size as u64).div_ceil(PAGE) * PAGE
    }

    fn counted(pointer: *mut u8, size: usize) -> *mut u8 {
        if !pointer.is_null() {
            let live = LIVE.fetch_add(charged(size), Ordering::Relaxed) + charged(size);
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        pointer
    }

    // Every call is forwarded unchanged to the system allocator; the meter only adds and subtracts atomics.
    unsafe impl GlobalAlloc for Meter {
        // SAFETY: the caller's contract is `GlobalAlloc::alloc`'s, passed on whole to the system allocator.
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: forwarded unchanged to the system allocator under the caller's contract.
            counted(unsafe { System.alloc(layout) }, layout.size())
        }

        // SAFETY: the caller's contract is `GlobalAlloc::alloc_zeroed`'s, passed on whole to the system allocator.
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: forwarded unchanged to the system allocator under the caller's contract.
            counted(unsafe { System.alloc_zeroed(layout) }, layout.size())
        }

        // SAFETY: the caller's contract is `GlobalAlloc::dealloc`'s, passed on whole to the system allocator.
        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            LIVE.fetch_sub(charged(layout.size()), Ordering::Relaxed);
            // SAFETY: `pointer` came from this allocator with `layout`, the caller's contract.
            unsafe { System.dealloc(pointer, layout) }
        }
    }

    #[global_allocator]
    static METER: Meter = Meter;

    /// **Marks now**: what is live, from which [`peak_since`] counts.
    pub(crate) fn mark() -> u64 {
        let live = LIVE.load(Ordering::SeqCst);
        PEAK.store(live, Ordering::SeqCst);
        live
    }

    /// **The most allocated past `mark` at once since it was taken**, every thread's allocations included (a test that
    /// reads it runs alone).
    pub(crate) fn peak_since(mark: u64) -> u64 {
        PEAK.load(Ordering::SeqCst).saturating_sub(mark)
    }
}
