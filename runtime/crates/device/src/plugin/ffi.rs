// =============================================================================
// File: ffi.rs
// Description: The one module that calls through a function pointer and reads an out-parameter.
//              Every `unsafe` in this crate is here, and each one says what makes it sound.
// Example: let handle = ffi::call_out(GroupFunction::Create, |out| (create)(&info, out))?;
// =============================================================================

//! Three rules, and the whole of this crate's `unsafe` is what implements them.
//!
//! **A panic does not cross.** [`call`] wraps every plugin call in `catch_unwind`. A plugin that
//! unwinds into Rust across `extern "C"` is undefined behaviour on some targets and an abort on
//! others; catching on this side turns it into [`crate::plugin::status::Status::PANIC`] and a
//! refusal naming the function. The core keeps running, which is the point: one bad backend is not
//! the process.
//!
//! **An out-parameter is not read unless the call said `Ok`.** [`call_out`] gives the plugin a
//! `MaybeUninit` and reads it only after a status of `OK`. A plugin that answers `OK` and writes
//! nothing is [`crate::plugin::error::PluginRefusal::MissingOutput`] — detected by initialising the
//! slot with a witness value and checking it changed, rather than by trusting the plugin.
//!
//! **A slice descriptor is checked before it is read.** [`read_slice`] refuses a null pointer with
//! a non-zero length, a length that cannot be a byte count, and an unaligned pointer, and it copies
//! rather than borrowing so the plugin's buffer can be freed immediately afterwards.

#![allow(unsafe_code)]

use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::groups::GroupFunction;
use crate::plugin::in_call::InCall;
use crate::plugin::repr::{ArtifactRepr, MutSliceRepr, SliceRepr};
use crate::plugin::status::Status;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Calls a plugin function that answers with a status and nothing else.
///
/// The closure is what performs the call; this function owns the catch and the status decoding, so
/// no call site can forget either.
pub fn call<F>(function: GroupFunction, call: F) -> PluginResult<()>
where
    F: FnOnce() -> Status,
{
    // `AssertUnwindSafe`: the closure borrows the plugin's table and the caller's arguments. If the
    // plugin unwinds, neither is left in a state this side reads afterwards — the refusal is
    // returned and the handles involved are not used again, which is what unwind safety asks for.
    let _noted = InCall::of(function);
    let answer = catch_unwind(AssertUnwindSafe(call))
        .map_err(|_| PluginRefusal::PluginPanicked { function })?;
    answer.into_result(function)
}

/// Returns the actual callback status or unwound payload to its original owner.
pub(crate) fn call_retained<F>(call: F) -> Result<Status, Box<dyn std::any::Any + Send>>
where
    F: FnOnce() -> Status,
{
    catch_unwind(AssertUnwindSafe(call))
}

/// Calls a plugin function with one out-parameter, and returns what it wrote.
///
/// `witness` is a value the plugin cannot plausibly write, used to detect the plugin that answers
/// `OK` without writing. It is not a security property — a plugin can write the witness — it is a
/// correctness one: the common bug is the function that forgets the assignment on one path.
pub fn call_out<T, F>(function: GroupFunction, witness: T, call: F) -> PluginResult<T>
where
    T: Copy + PartialEq,
    F: FnOnce(*mut T) -> Status,
{
    let mut slot = witness;
    let pointer: *mut T = &mut slot;
    // `AssertUnwindSafe` as above; `slot` lives on this side's stack for the whole call and the
    // pointer handed over is valid, aligned and exclusively borrowed for its duration.
    let _noted = InCall::of(function);
    let answer = catch_unwind(AssertUnwindSafe(|| call(pointer)))
        .map_err(|_| PluginRefusal::PluginPanicked { function })?;
    answer.into_result(function)?;
    if slot == witness {
        return Err(PluginRefusal::MissingOutput { function });
    }
    Ok(slot)
}

pub(crate) struct PreservedOut<T> {
    pub(crate) result: PluginResult<T>,
    pub(crate) output: T,
}

pub(crate) fn call_out_preserved_by<T, F, E>(
    function: GroupFunction,
    witness: T,
    equal: E,
    call: F,
) -> PreservedOut<T>
where
    T: Copy,
    E: FnOnce(&T, &T) -> bool,
    F: FnOnce(*mut T) -> Status,
{
    let mut output = witness;
    let pointer: *mut T = &mut output;
    let _noted = InCall::of(function);
    let result = match catch_unwind(AssertUnwindSafe(|| call(pointer))) {
        Ok(status) => match status.into_result(function) {
            Ok(()) if equal(&output, &witness) => Err(PluginRefusal::MissingOutput { function }),
            Ok(()) => Ok(output),
            Err(error) => Err(error),
        },
        Err(_) => Err(PluginRefusal::PluginPanicked { function }),
    };
    PreservedOut { result, output }
}

/// Calls a plugin function with one out-parameter whose written value cannot be witnessed.
///
/// Used where every value of `T` is a legal answer, so "unchanged" proves nothing. The slot still
/// starts at a defined value, so nothing uninitialised is ever read.
pub fn call_out_unwitnessed<T, F>(function: GroupFunction, initial: T, call: F) -> PluginResult<T>
where
    T: Copy,
    F: FnOnce(*mut T) -> Status,
{
    let mut slot = initial;
    let pointer: *mut T = &mut slot;
    let _noted = InCall::of(function);
    let answer = catch_unwind(AssertUnwindSafe(|| call(pointer)))
        .map_err(|_| PluginRefusal::PluginPanicked { function })?;
    answer.into_result(function)?;
    Ok(slot)
}

/// The bytes of a slice of `f32` words, so a copy can land in the words themselves.
///
/// What `ExecutionFront::copy_to_host_f32` hands the plugin: a logits row read back through the ABI
/// goes straight into the caller's float buffer, with no byte vector in between and no conversion
/// pass after it (ADR-0034 Stage 3 S2a).
pub(crate) fn f32_words_as_bytes_mut(words: &mut [f32]) -> &mut [u8] {
    let length = std::mem::size_of_val(words);
    // SAFETY: the pointer and length cover exactly the storage of `words`, which is initialised
    // and exclusively borrowed for the returned lifetime; `u8` has alignment one; and every byte
    // pattern written through the view leaves a valid `f32`, since every bit pattern is one.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), length) }
}

/// **The bytes of a slice of 64-bit words**: storage aligned to eight, which the worker uses for
/// every tensor it decodes or prepares, so a backend sees each tensor aligned to its element width
/// in both hosting modes (ADR-0045 "Aligned storage").
pub(crate) fn u64_words_as_bytes(words: &[u64]) -> &[u8] {
    let length = std::mem::size_of_val(words);
    // SAFETY: the pointer and length cover exactly the storage of `words`, which is initialised
    // and borrowed for the returned lifetime, and `u8` has alignment one.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), length) }
}

/// [`u64_words_as_bytes`], mutable: every byte pattern written leaves valid `u64` words.
pub(crate) fn u64_words_as_bytes_mut(words: &mut [u64]) -> &mut [u8] {
    let length = std::mem::size_of_val(words);
    // SAFETY: as above, with the borrow exclusive; every bit pattern is a valid `u64`.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), length) }
}

/// **The page a transfer region is cut in** (ABI 54): 4 KiB, aligned to itself, so a region of whole pages is page-aligned at
/// its address and its length.
pub const TRANSFER_PAGE_BYTES: usize = 4096;

/// **What a transfer region's address is a multiple of**, on every system: 16 KiB, the largest page of a system the
/// project serves (macOS on Apple silicon), so a backend that registers whole pages of its own system finds the region
/// on one (the Mac's finding of 2026-11-24: its backend states a 16 KiB alignment, and a region aligned to 4 KiB alone
/// was refused before the plugin was asked, so group 44 carried no move there). A backend that asks more is refused by
/// name at the registration.
pub const TRANSFER_REGION_ALIGN: usize = 16 << 10;

/// **Host memory registered for asynchronous transfers** (ABI 54, group 44): whole pages the adapter allocates and holds
/// behind an `Arc`. A reader (the host's memory tier, the disk worker) holds a clone and reads [`Self::bytes`]; the adapter
/// writes only through its own unshared handle and enqueues an export (the device writing) only into a region no one else
/// holds, so no reference to the bytes exists while a device writes them; the memory a device may be writing is never
/// freed under it (a region a live transfer names is leaked, never dropped).
///
/// **On Linux the pages are one anonymous mapping of their own** (the region a backend registers as user pages, AMD's
/// `USERPTR`): advised out of a forked child, and locked where the process's limit allows. Every hint is best effort: a
/// refused one is counted in [`Self::hints_refused`] and never refuses the region. Anonymous pages are zero. **No huge-page
/// advice**: a region registered with a card is mirrored by the kernel's MMU notifier, and `khugepaged` collapsing its pages
/// later moves them under the registration, which invalidates it and makes the driver evict and restore every queue of the
/// process (A1 review M4); so the region is advised away from huge pages (`MADV_NOHUGEPAGE`, a hint too), which keeps a
/// system whose transparent huge pages are `always` from collapsing it. Elsewhere the pages are a heap allocation of aligned pages.
///
/// **A region the backend lent** (ABI 76, group 49, [`Self::backend_memory`]) is the backend's memory at the address its
/// `lend_region` answered: the region never frees or unmaps it, and the adapter gives it back to the backend through
/// `unregister_region` only once nothing but the adapter holds the region, so no reader is left reading memory the
/// backend freed.
pub struct TransferRegion {
    storage: RegionStorage,
    /// **Lent to one writer** ([`RegionWriter`]): set only while the adapter's reference was the region's only one, and
    /// cleared when the writer ends; while it is set the adapter hands the region to no reader and no move.
    writing: std::sync::atomic::AtomicBool,
}

#[cfg(target_os = "linux")]
struct RegionStorage {
    address: std::ptr::NonNull<u8>,
    length: usize,
    /// How many of the mapping's hints (no fork, no huge pages, the lock) the kernel refused.
    hints_refused: u32,
    /// **The backend's memory** (ABI 76): never unmapped here.
    backend: bool,
}

#[cfg(not(target_os = "linux"))]
struct RegionStorage {
    /// One zeroed heap allocation of `length` bytes aligned to [`TRANSFER_REGION_ALIGN`], owned here and given back at
    /// drop, or the backend's memory (`backend`), never given back here.
    address: std::ptr::NonNull<u8>,
    length: usize,
    backend: bool,
}

#[cfg(not(target_os = "linux"))]
impl RegionStorage {
    /// The layout of a region of `length` bytes, `None` for a length no allocation has.
    fn layout(length: usize) -> Option<std::alloc::Layout> {
        std::alloc::Layout::from_size_align(length, TRANSFER_REGION_ALIGN).ok()
    }
}

#[cfg(not(target_os = "linux"))]
impl Drop for RegionStorage {
    fn drop(&mut self) {
        if self.backend {
            return;
        }
        if let Some(layout) = Self::layout(self.length) {
            // SAFETY: the pointer is the allocation `TransferRegion::zeroed` made with this same layout, given back
            // once, with every borrow of its bytes ended with the borrow of the region.
            unsafe { std::alloc::dealloc(self.address.as_ptr(), layout) };
        }
    }
}

// SAFETY: the storage owns its allocation exclusively, as a `Box<[u8]>` owns its heap bytes: the bytes are reached
// only through `TransferRegion`'s borrows and a `RegionWriter`'s exclusive lease.
#[cfg(not(target_os = "linux"))]
unsafe impl Send for RegionStorage {}
// SAFETY: as above; a shared borrow only reads.
#[cfg(not(target_os = "linux"))]
unsafe impl Sync for RegionStorage {}

impl std::fmt::Debug for TransferRegion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TransferRegion")
            .field("len", &self.len())
            .finish()
    }
}

#[cfg(target_os = "linux")]
mod region_pages {
    use std::ffi::c_void;

    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MADV_DONTFORK: i32 = 10;
    const MADV_NOHUGEPAGE: i32 = 15;

    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, length: usize) -> i32;
        fn madvise(address: *mut c_void, length: usize, advice: i32) -> i32;
        fn mlock(address: *const c_void, length: usize) -> i32;
    }

    /// A fresh private anonymous mapping of `length` bytes at an address the kernel chooses, `None` where it gives none.
    fn anonymous(length: usize) -> Option<*mut u8> {
        // SAFETY: a fresh private anonymous mapping at an address the kernel chooses, touching no existing memory.
        let address = unsafe {
            mmap(
                std::ptr::null_mut(),
                length,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        (address as isize != -1 && !address.is_null()).then_some(address.cast::<u8>())
    }

    /// **`length` bytes of fresh anonymous memory** (zero, its address a multiple of [`super::TRANSFER_REGION_ALIGN`]),
    /// and how many of its hints were refused; `None` when the kernel gives no mapping. A mapping the kernel placed off
    /// the alignment (a system of 4 KiB pages) is made again one alignment longer and its ends given back, which are
    /// whole pages there; on a system of larger pages the first mapping is aligned already.
    pub(super) fn map(length: usize) -> Option<(std::ptr::NonNull<u8>, u32)> {
        let align = super::TRANSFER_REGION_ALIGN;
        let first = anonymous(length)?;
        let address = if (first as usize).is_multiple_of(align) {
            first
        } else {
            // SAFETY: the mapping made just above, whole, with no reference to it.
            let _ = unsafe { munmap(first.cast(), length) };
            let longer = length.checked_add(align)?;
            let base = anonymous(longer)?;
            let head = (base as usize).next_multiple_of(align) - base as usize;
            let tail = align - head;
            // SAFETY: `head` bytes at the start and `tail` at the end of the mapping made just above lie inside it and
            // outside the `length` bytes kept between them; no reference to them exists.
            unsafe {
                if head > 0 {
                    let _ = munmap(base.cast(), head);
                }
                if tail > 0 {
                    let _ = munmap(base.add(head + length).cast(), tail);
                }
                base.add(head)
            }
        };
        let address = std::ptr::NonNull::new(address)?;
        let cast = address.as_ptr().cast::<c_void>();
        // SAFETY: the hint names exactly the mapping made above, whole; a refusal changes nothing and is only counted.
        let no_fork = unsafe { madvise(cast, length, MADV_DONTFORK) };
        // SAFETY: as above.
        let small = unsafe { madvise(cast, length, MADV_NOHUGEPAGE) };
        // SAFETY: as above; a lock past the process's limit is refused and counted, never a gate.
        let locked = unsafe { mlock(cast, length) };
        let refused = [no_fork, small, locked]
            .iter()
            .filter(|answer| **answer != 0)
            .count() as u32;
        Some((address, refused))
    }

    /// **Gives the mapping back** (its lock with it).
    ///
    /// # Safety
    ///
    /// `address` and `length` are a mapping [`map`] made, unmapped once, with no reference to its bytes left.
    pub(super) unsafe fn unmap(address: std::ptr::NonNull<u8>, length: usize) {
        // SAFETY: the caller's contract.
        let _ = unsafe { munmap(address.as_ptr().cast(), length) };
    }
}

#[cfg(target_os = "linux")]
impl Drop for RegionStorage {
    fn drop(&mut self) {
        // the backend's memory is the backend's to free, at its unregister
        if self.backend {
            return;
        }
        // SAFETY: the mapping is this storage's own, made by `region_pages::map` with this length, and every borrow of
        // its bytes ended with the borrow of the region.
        unsafe { region_pages::unmap(self.address, self.length) };
    }
}

// SAFETY: the storage owns its mapping exclusively, as a `Box<[u8]>` owns its heap bytes: the bytes are reached only
// through `TransferRegion`'s borrows, which follow the ordinary shared and exclusive rules.
#[cfg(target_os = "linux")]
unsafe impl Send for RegionStorage {}
// SAFETY: as above; a shared borrow only reads.
#[cfg(target_os = "linux")]
unsafe impl Sync for RegionStorage {}

impl TransferRegion {
    /// **[`Self::zeroed`] with every page touched** (a write a page), for worker threads to make before a registration (the
    /// serving host's move pool, reserved at start), so the plugin word that registers it maps pages that are already
    /// resident instead of faulting each one in (AMD's measurement of 2026-11-17).
    pub fn touched(bytes: u64) -> Option<Self> {
        let mut region = Self::zeroed(bytes)?;
        for page in region.bytes_mut().chunks_mut(TRANSFER_PAGE_BYTES) {
            if let Some(first) = page.first_mut() {
                // SAFETY: `first` is a valid, exclusively borrowed byte of the region; a volatile write so the touch is
                // made though the byte is already zero
                unsafe { std::ptr::write_volatile(first, 0) };
            }
        }
        Some(region)
    }

    /// A zeroed region of `bytes` (a whole number of pages), or `None` when the allocator cannot give it.
    pub fn zeroed(bytes: u64) -> Option<Self> {
        let bytes = usize::try_from(bytes).ok()?;
        if bytes == 0 || !bytes.is_multiple_of(TRANSFER_PAGE_BYTES) {
            return None;
        }
        #[cfg(target_os = "linux")]
        {
            let (address, hints_refused) = region_pages::map(bytes)?;
            Some(Self {
                storage: RegionStorage {
                    address,
                    length: bytes,
                    hints_refused,
                    backend: false,
                },
                writing: std::sync::atomic::AtomicBool::new(false),
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let layout = RegionStorage::layout(bytes)?;
            // SAFETY: the layout has a size above zero (checked above) and a valid alignment; a null answer is the
            // allocator's refusal.
            let address = std::ptr::NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) })?;
            Some(Self {
                storage: RegionStorage {
                    address,
                    length: bytes,
                    backend: false,
                },
                writing: std::sync::atomic::AtomicBool::new(false),
            })
        }
    }

    /// **A region over the memory a backend's `lend_region` answered** (ABI 76): `answer.bytes` at `answer.address`,
    /// never freed or unmapped by the region; `None` for a null address or a length past this host's word. The caller
    /// admitted the answer ([`crate::plugin::repr::LentRegionRepr::admit`]).
    ///
    /// **The word's contract is the safety argument**, as every pointer a plugin hands over is: the range is readable,
    /// writable memory of this process, initialised, mapped at that address until the backend's `unregister_region` of
    /// the region answered `OK`, and the adapter asks that unregister only once its own handle is the region's last, so
    /// the region's handles are the only host references to it while it is mapped.
    pub(crate) fn backend_lent(answer: &crate::plugin::repr::LentRegionRepr) -> Option<Self> {
        let address = std::ptr::NonNull::new(usize::try_from(answer.address).ok()? as *mut u8)?;
        let bytes = usize::try_from(answer.bytes).ok()?;
        Some(Self {
            storage: RegionStorage {
                address,
                length: bytes,
                #[cfg(target_os = "linux")]
                hints_refused: 0,
                backend: true,
            },
            writing: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// The host address of the region's first byte.
    pub(crate) fn address(&self) -> u64 {
        self.base() as u64
    }

    /// **Whether the region is the backend's memory** (ABI 76, lent by `lend_region`), given back through
    /// `unregister_region` rather than freed by the host.
    #[must_use]
    pub fn backend_memory(&self) -> bool {
        self.storage.backend
    }

    /// The region's length in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.byte_length() as u64
    }

    /// Whether the region's address is a multiple of `alignment` (a backend's stated page; zero is none's).
    #[must_use]
    pub fn aligned_to(&self, alignment: u64) -> bool {
        usize::try_from(alignment).is_ok_and(|alignment| {
            alignment != 0 && (self.base() as usize).is_multiple_of(alignment)
        })
    }

    fn byte_length(&self) -> usize {
        self.storage.length
    }

    fn base(&self) -> *const u8 {
        self.storage.address.as_ptr()
    }

    fn base_mut(&mut self) -> *mut u8 {
        self.storage.address.as_ptr()
    }

    /// **How many of the region's allocation hints were refused** (Linux: no fork, no huge pages, the lock; none elsewhere),
    /// for a reading: never a refusal of the region.
    #[must_use]
    pub fn hints_refused(&self) -> u32 {
        #[cfg(target_os = "linux")]
        {
            self.storage.hints_refused
        }
        #[cfg(not(target_os = "linux"))]
        {
            0
        }
    }

    /// Whether the region holds no byte (never, for a region [`Self::zeroed`] gave).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.byte_length() == 0
    }

    /// The region's bytes, to read.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        // a region lent to a writer is read by no one until the writer gives it back
        if self.has_writer() {
            return &[];
        }
        // SAFETY: the pointer and length cover exactly the region's storage (its mapping, or its pages), initialised
        // (anonymous pages are zero) and borrowed for the returned lifetime; `u8` has alignment one. No device writes the
        // bytes while this borrow lives: the adapter enqueues an export only into a region it alone holds.
        unsafe { std::slice::from_raw_parts(self.base(), self.byte_length()) }
    }

    /// The region's bytes, to write.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let length = self.byte_length();
        // SAFETY: the pointer and length cover exactly the region's storage, initialised and exclusively borrowed for the
        // returned lifetime; `u8` has alignment one.
        unsafe { std::slice::from_raw_parts_mut(self.base_mut(), length) }
    }

    /// Whether the region is lent to a writer now.
    #[must_use]
    pub fn has_writer(&self) -> bool {
        self.writing.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The region as the plugin sees it: its address and length, valid while the region lives (the storage does not
    /// move when the region does).
    pub(crate) fn repr(&mut self) -> crate::plugin::repr::MutSliceRepr<u8> {
        crate::plugin::repr::MutSliceRepr::of(self.bytes_mut())
    }
}

/// **A reader's handle to a range of a region** (2026-12-26): images smaller than a region share it, each read through a
/// part of its own, and a part names no byte outside its range.
///
/// **The other bytes may be written while a part lives.** Nothing outside the adapter holds a region but through a part or
/// a writer, a part borrows its own range alone, and the adapter enqueues an export only into ranges no live part
/// overlaps; a writer and a borrow of the whole region ask the region's only handle, which a part's own handle denies.
pub struct RegionPart {
    region: std::sync::Arc<TransferRegion>,
    offset: usize,
    length: usize,
}

impl RegionPart {
    /// The whole of a region nobody else holds.
    #[must_use]
    pub fn whole(region: TransferRegion) -> Self {
        Self::of_all(std::sync::Arc::new(region))
    }

    fn of_all(region: std::sync::Arc<TransferRegion>) -> Self {
        let length = region.byte_length();
        Self {
            region,
            offset: 0,
            length,
        }
    }

    /// `length` bytes of `region` from `offset`; `None` for no byte, or a range past the region's end.
    pub(crate) fn of(
        region: &std::sync::Arc<TransferRegion>,
        offset: u64,
        length: u64,
    ) -> Option<Self> {
        let (offset, length) = (usize::try_from(offset).ok()?, usize::try_from(length).ok()?);
        (length > 0 && offset.checked_add(length)? <= region.byte_length()).then(|| Self {
            region: std::sync::Arc::clone(region),
            offset,
            length,
        })
    }

    /// [`Self::of`] with no adapter behind it, for a host test of images that share a region.
    #[cfg(any(test, feature = "fixture"))]
    #[must_use]
    pub fn shared_for_test(
        region: &std::sync::Arc<TransferRegion>,
        offset: u64,
        length: u64,
    ) -> Self {
        Self::of(region, offset, length).unwrap_or_else(|| unreachable!("a range past the region"))
    }

    /// The part's length in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.length as u64
    }

    /// Whether the part holds no byte (never).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// The region the part lies in: a key equal for the parts of one region while any of them lives, and its length.
    #[must_use]
    pub fn home(&self) -> (usize, u64) {
        (
            std::sync::Arc::as_ptr(&self.region).addr(),
            self.region.len(),
        )
    }

    /// Whether the part lies in `region`.
    #[must_use]
    pub fn is_in(&self, region: &std::sync::Weak<TransferRegion>) -> bool {
        std::ptr::eq(region.as_ptr(), std::sync::Arc::as_ptr(&self.region))
    }

    /// Whether `[offset, offset + length)` of the region holds a byte of the part.
    pub(crate) const fn overlaps(&self, offset: u64, length: u64) -> bool {
        (self.offset as u64) < offset.saturating_add(length)
            && offset < self.offset as u64 + self.length as u64
    }

    /// Whether the region is the backend's memory ([`TransferRegion::backend_memory`]).
    #[must_use]
    pub fn backend_memory(&self) -> bool {
        self.region.backend_memory()
    }

    /// The part's bytes, to read.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the range lies inside the region's storage (checked where the part was made), initialised, and lives as
        // long as the region this part holds; `u8` has alignment one. No one writes these bytes while the part lives (the
        // type's doc), and the borrow names no byte outside the range.
        unsafe { std::slice::from_raw_parts(self.region.base().add(self.offset), self.length) }
    }
}

impl std::fmt::Debug for RegionPart {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RegionPart")
            .field("offset", &self.offset)
            .field("len", &self.length)
            .finish()
    }
}

/// **A region lent to one writer** (ABI 54; the disk read-back into a move pool's chunks): the host's disk worker writes a
/// file's bytes into the region on its own thread while the serve loop keeps serving, and gives it back as a reader's
/// handle ([`Self::into_shared`]) or by dropping it.
///
/// **Exclusivity.** A writer is made only by [`Self::lend`], which takes the region only through an exclusive borrow of
/// a handle that is the region's only one, strong or weak (`Arc::get_mut`), so no borrow of its bytes exists then, and sets
/// `writing`; while `writing` is set [`TransferRegion::bytes`] answers no byte through any handle made since, and the adapter
/// names the region in no move. So while a writer lives no other borrow of the bytes exists or can appear, and its
/// `bytes_mut` is the one exclusive borrow of them. `writing` is cleared with a release when the writer ends, so the bytes it
/// wrote are seen by whoever the adapter hands the region to next.
pub struct RegionWriter {
    region: Option<std::sync::Arc<TransferRegion>>,
}

impl RegionWriter {
    /// **Lends `region` to a writer**, or `None` when anything else holds it (another reference, strong or weak, the
    /// uniqueness `Arc::get_mut` asks, under the exclusive borrow that rules out a borrow of its bytes through this one)
    /// or it is lent already. From then on the region's other handles read nothing ([`TransferRegion::bytes`] answers no
    /// byte while it is lent).
    pub fn lend(region: &mut std::sync::Arc<TransferRegion>) -> Option<Self> {
        std::sync::Arc::get_mut(region)?;
        region
            .writing
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .ok()?;
        Some(Self {
            region: Some(std::sync::Arc::clone(region)),
        })
    }

    /// The region's length in bytes.
    #[must_use]
    pub fn len(&self) -> u64 {
        self.region.as_ref().map_or(0, |region| region.len())
    }

    /// Whether the region holds no byte.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The region's bytes, to write.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let Some(region) = self.region.as_ref() else {
            return &mut [];
        };
        let (base, length) = (region.base().cast_mut(), region.byte_length());
        // SAFETY: the pointer and length cover exactly the region's storage, initialised; the pointer comes from the
        // storage's own raw address, never from a reference. While this writer lives no other reference to the bytes
        // exists or can appear (the type's exclusivity argument), and this borrow is tied to `&mut self`, so it is the
        // one borrow of them; `u8` has alignment one.
        unsafe { std::slice::from_raw_parts_mut(base, length) }
    }

    /// **Gives the region back as a reader's handle**: the bytes written are the region's, the lease is ended (`writing`
    /// cleared with a release) and the handle reads them, all of them.
    #[must_use]
    pub fn into_shared(mut self) -> std::sync::Arc<RegionPart> {
        let region = self.region.take();
        if let Some(region) = region.as_ref() {
            region
                .writing
                .store(false, std::sync::atomic::Ordering::Release);
        }
        std::sync::Arc::new(RegionPart::of_all(region.unwrap_or_else(|| {
            unreachable!("a writer always holds its region until it ends")
        })))
    }

    /// The region the writer writes, to name it to a pool that tracks who holds it.
    #[must_use]
    pub fn region(&self) -> Option<&std::sync::Arc<TransferRegion>> {
        self.region.as_ref()
    }
}

impl Drop for RegionWriter {
    fn drop(&mut self) {
        if let Some(region) = self.region.take() {
            region
                .writing
                .store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

impl std::fmt::Debug for RegionWriter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RegionWriter")
            .field("len", &self.len())
            .finish()
    }
}

/// **Two overlapping views of one buffer, for a test that the host refuses them** (ADR-0045 "No
/// overlap"; ABI 18 review MEDIUM-2): `storage[..]` and `storage[split..]`.
///
/// The safe host API cannot alias two outputs, or an output and an input, which is exactly why
/// the overlap check guards only a raw-pointer caller. A witness for that check needs the aliasing
/// the safe API forbids. The views are handed to `run_graph`, whose admission reads only their
/// addresses and lengths and refuses before anything reads or writes through either; nothing else
/// may use them.
#[cfg(test)]
pub(crate) fn overlapping_views_for_refusal_test(
    storage: &mut [u8],
    split: usize,
) -> (&mut [u8], &mut [u8]) {
    let length = storage.len();
    let split = split.min(length);
    let base = storage.as_mut_ptr();
    // SAFETY: both views lie inside `storage`, which is exclusively borrowed for the returned
    // lifetime. They alias each other on purpose; the caller passes them to an admission that
    // inspects only their pointers and lengths and refuses before any access through them, as the
    // doc comment requires.
    unsafe {
        (
            std::slice::from_raw_parts_mut(base, length),
            std::slice::from_raw_parts_mut(base.add(split), length - split),
        )
    }
}

/// Copies a slice a plugin handed over, after checking the descriptor.
///
/// The copy is deliberate: the plugin's buffer is valid only until its `free_*` call, and a core
/// that kept the pointer would be holding a dangling one the moment it obeyed the ownership rule.
pub fn read_slice<T: Copy>(function: GroupFunction, slice: SliceRepr<T>) -> PluginResult<Vec<T>> {
    with_slice_bounded(
        function,
        slice,
        usize::MAX,
        |borrowed| Ok(borrowed.to_vec()),
    )
}

/// Borrows a descriptor only for the duration of a callback after checking its complete range.
///
/// The higher-ranked callback cannot return a reference tied to this borrow, so a host pointer
/// cannot escape the ABI call through the result. `max_elements` lets a caller apply its own
/// admission limit before constructing the slice.
pub fn with_slice_bounded<T, R, F>(
    function: GroupFunction,
    slice: SliceRepr<T>,
    max_elements: usize,
    body: F,
) -> PluginResult<R>
where
    F: for<'a> FnOnce(&'a [T]) -> PluginResult<R>,
{
    if slice.len > max_elements {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    if slice.len == 0 {
        return body(&[]);
    }
    if slice.len > isize::MAX as usize {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    if slice.ptr.is_null() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let size = std::mem::size_of::<T>();
    let byte_len = slice
        .len
        .checked_mul(size)
        .filter(|length| *length <= isize::MAX as usize)
        .ok_or(PluginRefusal::MalformedBuffer { function })?;
    let address = slice.ptr as usize;
    if !address.is_multiple_of(std::mem::align_of::<T>()) || address.checked_add(byte_len).is_none()
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    // SAFETY: the pointer is non-null and aligned, and its checked byte range fits in isize. The
    // ABI owner keeps it valid for this call; the callback result cannot retain this borrow.
    let borrowed = unsafe { std::slice::from_raw_parts(slice.ptr, slice.len) };
    body(borrowed)
}

/// Reads an artifact's delivered bytes, returning an empty slice when length is zero.
pub fn read_artifact_bytes(
    function: GroupFunction,
    artifact: &ArtifactRepr,
) -> PluginResult<&[u8]> {
    if artifact.len == 0 {
        return Ok(&[]);
    }
    if artifact.bytes.is_null() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let len =
        usize::try_from(artifact.len).map_err(|_| PluginRefusal::MalformedBuffer { function })?;
    if len > isize::MAX as usize {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    if (artifact.bytes as usize).checked_add(len).is_none() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    // SAFETY: the pointer is non-null, aligned for u8 (alignment 1), borrowed for the duration
    // of this call, and its size does not exceed isize::MAX.
    Ok(unsafe { std::slice::from_raw_parts(artifact.bytes, len) })
}

/// **What a working-set word was asked beside** (ABI 57 and 58), as [`read_working_set_artifacts`] admitted it: the
/// manifest's bytes, and the resident metadata's bytes and content address where it was given.
pub type WorkingSetArtifacts<'a> = (&'a [u8], Option<(&'a [u8], tenta_core_types::ContentHash)>);

/// **The manifest and the resident metadata a working-set word was asked beside** (ABI 57 and 58:
/// `plan_working_set_bytes` and `plan_stage_working_set`), the callee's half of [`ArtifactRepr`]'s rule: `None` for a
/// [`ArtifactRepr::NULL`] manifest (no bytes, no length: price from the shape), else the manifest's borrowed bytes beside
/// the metadata's and its address, `None` for a `NULL` metadata. Refused, so that the callee answers `INVALID`:
///
/// - a descriptor that is not one (a pointer without a length);
/// - a manifest the host's admission refuses (past 64 MiB, a content address that is not canonical) or whose bytes'
///   digest is not its address's;
/// - metadata beside no manifest;
/// - metadata the host's admission refuses (empty, past the codec's 4 MiB, an address that is not canonical) or whose
///   bytes' digest is not its address's.
///
/// **Whether the manifest names the metadata is not read here**, since this crate does not decode a manifest: every
/// callee holds what this answers to the codec's `tenta_execution_artifact::metadata_named_by` (the manifest decodes, its
/// one resident-metadata section is under the metadata's address and of its length) and answers `INVALID` when it
/// refuses.
pub fn read_working_set_artifacts<'a>(
    function: GroupFunction,
    manifest: &'a ArtifactRepr,
    metadata: &'a ArtifactRepr,
) -> PluginResult<Option<WorkingSetArtifacts<'a>>> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let manifest_bytes = present_artifact_bytes(function, manifest)?;
    let metadata_bytes = present_artifact_bytes(function, metadata)?;
    let Some(manifest_bytes) = manifest_bytes else {
        return if metadata_bytes.is_some() {
            Err(malformed())
        } else {
            Ok(None)
        };
    };
    crate::plugin::hosting::admit_manifest_for(manifest_bytes, manifest.hash, function)?;
    holds_its_digest(function, manifest_bytes, manifest.hash)?;
    let Some(metadata_bytes) = metadata_bytes else {
        return Ok(Some((manifest_bytes, None)));
    };
    crate::plugin::hosting::admit_metadata_for(metadata_bytes, metadata.hash, function)?;
    holds_its_digest(function, metadata_bytes, metadata.hash)?;
    let address = metadata.hash.to_hash().map_err(|_| malformed())?;
    Ok(Some((manifest_bytes, Some((metadata_bytes, address)))))
}

/// [`read_working_set_artifacts`]'s reading of one descriptor: `None` for [`ArtifactRepr::NULL`], the borrowed bytes for
/// a pointer with a length, refused for a pointer without one.
fn present_artifact_bytes(
    function: GroupFunction,
    artifact: &ArtifactRepr,
) -> PluginResult<Option<&[u8]>> {
    if artifact.len == 0 {
        return if artifact.bytes.is_null() {
            Ok(None)
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        };
    }
    read_artifact_bytes(function, artifact).map(Some)
}

/// Refuses bytes whose SHA-256 is not the digest of the address they were handed under ([`ArtifactRepr`]'s rule).
fn holds_its_digest(
    function: GroupFunction,
    bytes: &[u8],
    hash: crate::plugin::repr::ContentHashRepr,
) -> PluginResult<()> {
    use sha2::Digest as _;
    if <[u8; 32]>::from(sha2::Sha256::digest(bytes)) != hash.digest {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// Reads one value a caller passed in by pointer.
///
/// This is the direction the core is the callee: something on the other side of the ABI calling in
/// with a `*const T`. It is exported so that a backend implementing this ABI does not have to write
/// its own copy of the null check, the alignment check and the `SAFETY:` argument — TF-P02-011's
/// card recorded that it would become an `unsafe fn` with the contract written on it "for
/// TF-P02-028", and `evidence/TF-P02-028/abi-gaps.md` G8 records the sixty lines the second backend
/// wrote because it had not.
///
/// # Safety
///
/// `pointer` must satisfy this ABI's contract for every `*const T` it carries: it points to one
/// initialised, properly aligned `T` that stays valid for the whole of the call this function is
/// being made inside. Null and misaligned are *checked here* and refused, so the caller does not
/// have to establish those two; what the caller must establish is initialisation and validity for
/// the duration, which no check can see. Calling this outside such a call — on a pointer kept past
/// the call it arrived in, for instance — is undefined behaviour.
pub unsafe fn read_in<T: Copy>(function: GroupFunction, pointer: *const T) -> PluginResult<T> {
    if pointer.is_null() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    if !(pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    // SAFETY: non-null and aligned, checked above. Initialisation and validity for the duration of
    // the call are the caller's obligation, written on this function. The value is copied out, so
    // no reference to the caller's memory survives.
    Ok(unsafe { *pointer })
}

/// **A step's side rows read from the word a backend was handed** (ABI 78, group 50 `stage_side_rows`): the
/// representation admitted before any of its pointers is read, then its rows and bytes copied out and admitted as one
/// [`crate::plugin::repr::StepSideRows`]. The one reader every backend calls.
///
/// # Safety
///
/// As [`read_in`]: `pointer` points to one initialised `StepSideRowsRepr` valid for the call, and its two slices to
/// initialised memory of their lengths valid for the call (their null and alignment are checked here).
///
/// # Errors
///
/// A null or misaligned pointer, a representation [`crate::plugin::repr::StepSideRowsRepr::admit`] refuses, or rows
/// [`crate::plugin::repr::StepSideRows::from_parts`] refuses (`MalformedBuffer` of `stage_side_rows`).
pub unsafe fn read_step_side_rows(
    pointer: *const crate::plugin::repr::StepSideRowsRepr,
) -> PluginResult<crate::plugin::repr::StepSideRows> {
    let function = GroupFunction::StageSideRows;
    // SAFETY: the caller's obligation, written on this function.
    let repr = unsafe { read_in(function, pointer) }?;
    repr.admit()?;
    let steps = read_slice(function, repr.rows)?;
    let bytes = read_slice(function, repr.bytes)?;
    crate::plugin::repr::StepSideRows::from_parts(&steps, repr.heads, repr.row_bytes, bytes)
}

/// **A speech prompt call's rows read from the word a backend was handed** (ABI 88, group 51 `prefill_speech`): at
/// most [`crate::plugin::repr::SPEECH_STEP_MAX_ROWS`] rows, each row's prompt admitted against the model before any of
/// its pointers is read ([`crate::plugin::repr::SpeechPrefillRepr::admit`]) and its three slices copied out, then the
/// whole call admitted ([`crate::plugin::repr::admit_speech_prefill_rows`]: every prompt, a slot once, the positions
/// together). The one reader every backend calls.
///
/// # Errors
///
/// A row count past the bound, a null or misaligned slice, a row whose reserved word is not zero, or a call the
/// admissions refuse (`MalformedBuffer` of `prefill_speech`).
pub fn read_speech_prefill_rows(
    rows: SliceRepr<crate::plugin::repr::SpeechPrefillRowRepr>,
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
) -> PluginResult<Vec<crate::plugin::repr::SpeechPrefillRow>> {
    let function = GroupFunction::PrefillSpeech;
    let reprs = with_slice_bounded(
        function,
        rows,
        crate::plugin::repr::SPEECH_STEP_MAX_ROWS,
        |borrowed| Ok(borrowed.to_vec()),
    )?;
    let mut read = Vec::with_capacity(reprs.len());
    for row in &reprs {
        if row.reserved != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let repr = row.prompt;
        repr.admit(info)?;
        read.push(crate::plugin::repr::SpeechPrefillRow {
            slot: row.slot,
            prompt: crate::plugin::repr::SpeechPrefill {
                positions: read_slice(function, repr.positions)?,
                latents: read_slice(function, repr.latents)?,
                flow: read_slice(function, repr.flow)?,
                cfg: repr.cfg,
                min_patches: repr.min_patches,
                max_patches: repr.max_patches,
            },
        });
    }
    let inputs: Vec<crate::plugin::repr::SpeechPrefillRowInput<'_>> = read
        .iter()
        .map(crate::plugin::repr::SpeechPrefillRow::input)
        .collect();
    crate::plugin::repr::admit_speech_prefill_rows(info, &inputs)?;
    Ok(read)
}

/// **A speech step's rows read from the word a backend was handed** (ABI 87, group 51 `step_speech_rows`): at most
/// [`crate::plugin::repr::SPEECH_STEP_MAX_ROWS`] rows, each row's noise copied out, bounded by a patch's latents before
/// it is read. The call's whole shape, with its destinations, is then [`crate::plugin::repr::admit_speech_rows`]'s.
///
/// # Errors
///
/// A row count past the bound, a null or misaligned slice, or a noise longer than a patch (`MalformedBuffer` of
/// `step_speech_rows`).
pub fn read_speech_rows(
    rows: SliceRepr<crate::plugin::repr::SpeechStepRowRepr>,
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
) -> PluginResult<Vec<crate::plugin::repr::SpeechStepRow>> {
    let function = GroupFunction::StepSpeechRows;
    let reprs = with_slice_bounded(
        function,
        rows,
        crate::plugin::repr::SPEECH_STEP_MAX_ROWS,
        |borrowed| Ok(borrowed.to_vec()),
    )?;
    reprs
        .iter()
        .map(|row| {
            let noise = with_slice_bounded(function, row.noise, info.patch_floats(), |borrowed| {
                Ok(borrowed.to_vec())
            })?;
            Ok(crate::plugin::repr::SpeechStepRow {
                slot: row.slot,
                patch: row.patch,
                noise,
            })
        })
        .collect()
}

/// Writes one value into an out-parameter a caller passed in.
///
/// The core is the callee here too, and this is exported for the same reason as [`read_in`].
///
/// # Safety
///
/// `pointer` must satisfy this ABI's contract for every `*mut T` it carries: it points to space for
/// one properly aligned `T`, valid to write for the whole of the call this function is being made
/// inside. It does *not* have to be initialised — the write neither reads nor drops what was there,
/// which is what lets a caller hand over an uninitialised slot. Null and misaligned are checked
/// here and refused.
pub unsafe fn write_out<T>(function: GroupFunction, pointer: *mut T, value: T) -> PluginResult<()> {
    if pointer.is_null() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    if !(pointer as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    // SAFETY: non-null and aligned, checked above. Writability for the duration of the call is the
    // caller's obligation, written on this function. `write` does not read or drop what was there,
    // which is required because the slot may be uninitialised.
    unsafe { pointer.write(value) };
    Ok(())
}

/// Copies bytes into a mutable slice descriptor a caller lent for the duration of one call.
///
/// The output half of [`read_slice`], and the reason [`MutSliceRepr`] exists: an ABI whose only
/// slice descriptor was `*const T` had a way to hand a callee an input and no way to receive an
/// answer. The descriptor is checked exactly as an input descriptor is — null with a non-zero
/// length, an overflowing byte count, a misaligned pointer — and then the length is checked against
/// what is being written, because a caller that lent a smaller buffer than the callee has bytes for
/// is a caller who must be told, not a buffer to truncate into.
///
/// # Safety
///
/// `slice` must satisfy this ABI's contract for a `*mut T` descriptor: `ptr` points to space for
/// `len` properly aligned `T`s, valid to write for the whole of the call this function is being
/// made inside.
pub unsafe fn write_slice<T: Copy>(
    function: GroupFunction,
    slice: MutSliceRepr<T>,
    values: &[T],
) -> PluginResult<()> {
    if values.is_empty() {
        return Ok(());
    }
    if slice.ptr.is_null() || slice.len < values.len() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    if slice.len > isize::MAX as usize {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let size = std::mem::size_of::<T>();
    let byte_len = slice
        .len
        .checked_mul(size)
        .filter(|length| *length <= isize::MAX as usize)
        .ok_or(PluginRefusal::MalformedBuffer { function })?;
    let address = slice.ptr as usize;
    if !address.is_multiple_of(std::mem::align_of::<T>()) || address.checked_add(byte_len).is_none()
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    // SAFETY: the pointer is non-null, aligned for `T`, and `len * size_of::<T>()` does not
    // overflow — all three checked immediately above, and `values.len() <= slice.len`. Writability
    // for the duration of the call is the caller's obligation, written on this function. The
    // destination is written, never read, so its previous contents need not be initialised.
    let destination = unsafe { std::slice::from_raw_parts_mut(slice.ptr, values.len()) };
    destination.copy_from_slice(values);
    Ok(())
}

/// **Whether a caller's destination takes exactly `len` values** (ABI 87 and 88's speech answers), asked before any
/// effect so that a destination [`write_slice`] would refuse is refused while refusing still costs nothing: exactly
/// `len` values, a non-null pointer aligned for `T`, a byte length within `isize` and an end that does not pass the
/// address space. The one check every backend and the fixture make.
#[must_use]
pub fn can_write_slice<T>(slice: MutSliceRepr<T>, len: usize) -> bool {
    let address = slice.ptr as usize;
    slice.len == len
        && !slice.ptr.is_null()
        && address.is_multiple_of(std::mem::align_of::<T>())
        && len
            .checked_mul(std::mem::size_of::<T>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .and_then(|bytes| address.checked_add(bytes))
            .is_some()
}

/// [`read_in`], called from inside the call the pointer arrived in.
///
/// The obligation `read_in` writes down — initialised, and valid for the duration of the call — is
/// discharged here, once, rather than at each of this crate's call sites. Every caller is an
/// `extern "C"` entry point of the fixture plugin, so the pointer is by construction the one this
/// ABI's caller passed for exactly that call and is not kept past it.
///
/// This exists so that the crate keeps *one* module allowed to write `unsafe`. The public
/// [`read_in`] is `unsafe fn` because a backend outside this crate has to make that argument for
/// itself; inside it, the argument is the same one every time and is made here.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn read_in_within_call<T: Copy>(
    function: GroupFunction,
    pointer: *const T,
) -> PluginResult<T> {
    // SAFETY: as above — the caller is an `extern "C"` entry point of this ABI and `pointer` is an
    // argument of the call currently executing, so it is initialised and valid for its duration.
    unsafe { read_in(function, pointer) }
}

/// [`read_step_side_rows`], called from inside the `stage_side_rows` call the pointer arrived in (the fixture's word).
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn read_step_side_rows_within_call(
    pointer: *const crate::plugin::repr::StepSideRowsRepr,
) -> PluginResult<crate::plugin::repr::StepSideRows> {
    // SAFETY: as [`read_in_within_call`]: the caller is an `extern "C"` entry point of this ABI and `pointer` is an
    // argument of the call currently executing.
    unsafe { read_step_side_rows(pointer) }
}

/// [`write_out`], called from inside the call the out-parameter arrived in. See
/// [`read_in_within_call`] for why this exists and what it discharges.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn write_out_within_call<T>(
    function: GroupFunction,
    pointer: *mut T,
    value: T,
) -> PluginResult<()> {
    // SAFETY: as on `read_in_within_call` — `pointer` is an out-parameter of the call currently
    // executing, so it is writable for its duration.
    unsafe { write_out(function, pointer, value) }
}

/// [`write_slice`], called from inside the call the descriptor arrived in. See
/// [`read_in_within_call`].
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn write_slice_within_call<T: Copy>(
    function: GroupFunction,
    slice: MutSliceRepr<T>,
    values: &[T],
) -> PluginResult<()> {
    // SAFETY: as on `read_in_within_call` — the descriptor is an argument of the call currently
    // executing, so its buffer is writable for its duration.
    unsafe { write_slice(function, slice, values) }
}

/// Runs a core-side callback body so a panic inside the *core* does not unwind into a plugin.
///
/// The rule has two directions and this is the other one: a callback the core registered runs on
/// the plugin's thread, and a panic there would unwind through the plugin's frames.
pub fn guard<F>(body: F) -> Status
where
    F: FnOnce() -> Status,
{
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(status) => status,
        Err(_) => Status::PANIC,
    }
}

#[repr(C)]
pub(crate) struct BootstrapSysinfo {
    pub(crate) uptime: i64,
    pub(crate) loads: [u64; 3],
    pub(crate) totalram: u64,
    pub(crate) freeram: u64,
    pub(crate) sharedram: u64,
    pub(crate) bufferram: u64,
    pub(crate) totalswap: u64,
    pub(crate) freeswap: u64,
    pub(crate) procs: u16,
    pub(crate) pad: u16,
    pub(crate) before_high: [u8; 4],
    pub(crate) totalhigh: u64,
    pub(crate) freehigh: u64,
    pub(crate) mem_unit: u32,
    pub(crate) tail: [u8; 4],
}

impl BootstrapSysinfo {
    pub(crate) const fn initialized() -> Self {
        Self {
            uptime: 0,
            loads: [0; 3],
            totalram: 0,
            freeram: 0,
            sharedram: 0,
            bufferram: 0,
            totalswap: 0,
            freeswap: 0,
            procs: 0,
            pad: 0,
            before_high: [0; 4],
            totalhigh: 0,
            freehigh: 0,
            mem_unit: 0,
            tail: [0; 4],
        }
    }
}

#[repr(C)]
pub(crate) struct BootstrapRlimit {
    pub(crate) current: u64,
    pub(crate) maximum: u64,
}

impl BootstrapRlimit {
    pub(crate) const fn initialized() -> Self {
        Self {
            current: 0,
            maximum: 0,
        }
    }
}

/// **The Linux system call numbers this file's observations enter by, one table per architecture.**
///
/// x86_64 is the kernel's `arch/x86/entry/syscalls/syscall_64.tbl`; aarch64 is the generic table
/// (`include/uapi/asm-generic/unistd.h`: `__NR_gettid` 178, `__NR_sysinfo` 179, `__NR_prlimit64` 261, read
/// on the Spark's `/usr/include/asm-generic/unistd.h`). The number of a call is a property of the target and
/// of nothing else; a call is entered through exactly one of these names.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) mod linux_nr {
    #[cfg(target_arch = "x86_64")]
    pub(crate) const GETTID: i64 = 186;
    #[cfg(target_arch = "x86_64")]
    pub(crate) const SYSINFO: i64 = 99;
    #[cfg(target_arch = "x86_64")]
    pub(crate) const PRLIMIT64: i64 = 302;
    #[cfg(target_arch = "aarch64")]
    pub(crate) const GETTID: i64 = 178;
    #[cfg(target_arch = "aarch64")]
    pub(crate) const SYSINFO: i64 = 179;
    #[cfg(target_arch = "aarch64")]
    pub(crate) const PRLIMIT64: i64 = 261;
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_bootstrap_sysinfo(slot: &mut BootstrapSysinfo) -> i64 {
    let answer: i64;
    // SAFETY: The initialized native-ABI slot is exclusively borrowed and remains live through entry.
    // SYS_sysinfo writes that full slot; rcx/r11 and memory effects are declared below.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") linux_nr::SYSINFO => answer,
            in("rdi") slot as *mut BootstrapSysinfo,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    answer
}

#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_bootstrap_rlimit(
    slot: &mut BootstrapRlimit,
    ordinal: u8,
    invalid: bool,
) -> i64 {
    let resource: u64 = if invalid {
        u32::MAX.into()
    } else {
        match ordinal {
            1 => 9,
            2 => 2,
            3 => 3,
            _ => return -22,
        }
    };
    let answer: i64;
    // SAFETY: pid zero selects this process. NULL new_limit makes prlimit64 read-only; the original
    // initialized old_limit slot is exclusively borrowed through the kernel's output write.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") linux_nr::PRLIMIT64 => answer,
            in("rdi") 0_u64,
            in("rsi") resource,
            in("rdx") 0_u64,
            in("r10") slot as *mut BootstrapRlimit,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    answer
}

#[cfg(all(
    target_os = "linux",
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_bootstrap_sysinfo(slot: &mut BootstrapSysinfo) -> i64 {
    let answer: i64;
    // SAFETY: The initialized native-ABI slot is exclusively borrowed and remains live through entry.
    // SYS_sysinfo writes that full slot. The aarch64 Linux convention is the syscall number in x8, the
    // arguments in x0.., the reply in x0, and every other register preserved by the kernel; the call
    // neither uses nor changes the user stack.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") linux_nr::SYSINFO,
            inlateout("x0") slot as *mut BootstrapSysinfo => answer,
            options(nostack),
        );
    }
    answer
}

#[cfg(all(
    target_os = "linux",
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_bootstrap_rlimit(
    slot: &mut BootstrapRlimit,
    ordinal: u8,
    invalid: bool,
) -> i64 {
    // The resource numbers are the same on every Linux architecture that uses the generic table:
    // RLIMIT_AS 9, RLIMIT_DATA 2, RLIMIT_STACK 3 (`include/uapi/asm-generic/resource.h`).
    let resource: u64 = if invalid {
        u32::MAX.into()
    } else {
        match ordinal {
            1 => 9,
            2 => 2,
            3 => 3,
            _ => return -22,
        }
    };
    let answer: i64;
    // SAFETY: pid zero selects this process. NULL new_limit makes prlimit64 read-only; the original
    // initialized old_limit slot is exclusively borrowed through the kernel's output write. The aarch64
    // Linux convention is the syscall number in x8, the arguments in x0..x3, the reply in x0, and every
    // other register preserved by the kernel; the call neither uses nor changes the user stack.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") linux_nr::PRLIMIT64,
            inlateout("x0") 0_u64 => answer,
            in("x1") resource,
            in("x2") 0_u64,
            in("x3") slot as *mut BootstrapRlimit,
            options(nostack),
        );
    }
    answer
}

/// **Random bytes from the Windows system generator** (`BCryptGenRandom` with the system-preferred
/// RNG): the Windows form of reading `/dev/urandom`. `Err` carries the `NTSTATUS`.
#[cfg(windows)]
pub(crate) fn os_random_fill(buffer: &mut [u8]) -> Result<(), i32> {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 2;
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            algorithm: *mut core::ffi::c_void,
            buffer: *mut u8,
            length: u32,
            flags: u32,
        ) -> i32;
    }
    let length = u32::try_from(buffer.len()).map_err(|_| -1_i32)?;
    // SAFETY: a null algorithm handle with the system-preferred flag is the documented form; the
    // buffer is exclusively borrowed for `length` bytes and the call keeps no pointer.
    let status = unsafe {
        BCryptGenRandom(
            core::ptr::null_mut(),
            buffer.as_mut_ptr(),
            length,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status == 0 { Ok(()) } else { Err(status) }
}

/// **The Windows observations** (the same three slots as Linux, filled by kernel32): `sysinfo`'s
/// total and free physical memory come from `GlobalMemoryStatusEx` in bytes (`mem_unit` 1), and the
/// three process limits read as unlimited (all ones, as Linux's `RLIM_INFINITY`) because Windows has
/// no `RLIMIT_AS`/`DATA`/`STACK`; the thread identifier is `GetCurrentThreadId`.
#[cfg(all(
    target_os = "windows",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
mod windows_kernel32 {
    #[repr(C)]
    pub(super) struct MemoryStatusEx {
        pub(super) length: u32,
        pub(super) memory_load: u32,
        pub(super) total_phys: u64,
        pub(super) avail_phys: u64,
        pub(super) total_page_file: u64,
        pub(super) avail_page_file: u64,
        pub(super) total_virtual: u64,
        pub(super) avail_virtual: u64,
        pub(super) avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        pub(super) fn GetCurrentThreadId() -> u32;
    }
}

#[cfg(all(
    target_os = "windows",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_bootstrap_sysinfo(slot: &mut BootstrapSysinfo) -> i64 {
    let mut status = windows_kernel32::MemoryStatusEx {
        length: core::mem::size_of::<windows_kernel32::MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `status` is an initialized local of the documented MEMORYSTATUSEX layout with its
    // length field set; the call writes it once and keeps no pointer.
    let ok = unsafe { windows_kernel32::GlobalMemoryStatusEx(&raw mut status) };
    if ok == 0 {
        return -5;
    }
    slot.totalram = status.total_phys;
    slot.freeram = status.avail_phys;
    slot.mem_unit = 1;
    0
}

#[cfg(all(
    target_os = "windows",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_bootstrap_rlimit(
    slot: &mut BootstrapRlimit,
    ordinal: u8,
    invalid: bool,
) -> i64 {
    if invalid || !(1..=3).contains(&ordinal) {
        return -22;
    }
    slot.current = u64::MAX;
    slot.maximum = u64::MAX;
    0
}

#[cfg(all(
    target_os = "windows",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_source_parent_thread(
    slot: &mut super::source_parent_gate::SourceThreadObservation,
) {
    // SAFETY: no arguments and no pointers; the identifier is deposited before anything reads it.
    let raw = unsafe { windows_kernel32::GetCurrentThreadId() };
    slot.deposit_raw(i64::from(raw), true);
}

/// **The Darwin observation slots** (accepted ADR-0035 amendment of 2026-10-05): `hw.memsize`
/// and `hw.pagesize` answer eight bytes each, `vm.page_free_count` four; the limits share
/// [`BootstrapRlimit`], which is Darwin's `struct rlimit` (two `rlim_t`, an unsigned 64-bit type).
#[repr(C)]
pub(crate) struct BootstrapDarwin {
    pub(crate) memsize: u64,
    pub(crate) pagesize: u64,
    pub(crate) free_pages: u32,
    pub(crate) tail: [u8; 4],
}

impl BootstrapDarwin {
    pub(crate) const fn initialized() -> Self {
        Self {
            memsize: 0,
            pagesize: 0,
            free_pages: 0,
            tail: [0; 4],
        }
    }
}

/// The value a process limit reads as when it is unlimited: Linux's `RLIM_INFINITY` is all ones,
/// Darwin's is `i64::MAX` (checked on the M4 against the SDK headers, 2026-10-05).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) const BOOTSTRAP_RLIM_INFINITY: u64 = 0x7fff_ffff_ffff_ffff;
/// See the Darwin definition.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) const BOOTSTRAP_RLIM_INFINITY: u64 = u64::MAX;

/// **A length `sysctlbyname` answered that is not the slot's width**, as the raw reply: offset by
/// 2^32, so the value is never zero (zero is success) and the length is recoverable.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) const DARWIN_LENGTH_MISMATCH: i64 = 1 << 32;

/// **The raw reply of `pthread_threadid_np`, encoded for the source gate** (accepted amendment,
/// decision 3). The gate takes any `raw > 0` for a thread identifier, and the function reports a
/// failure as a positive error number, so a failure is `-ret`; an identifier of zero is zero and
/// one above `i64::MAX` is `i64::MIN`, both refused by the gate. Pure, so it is host-tested.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) fn darwin_thread_raw(ret: i32, id: u64) -> i64 {
    if ret != 0 {
        return -i64::from(ret);
    }
    i64::try_from(id).unwrap_or(i64::MIN)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod darwin {
    use std::ffi::{c_char, c_int, c_void};

    // The `libSystem` symbols the Darwin profile uses; on Darwin `libSystem` is the platform's only
    // supported kernel interface (accepted ADR-0035 amendment of 2026-10-05, "What this overrides").
    unsafe extern "C" {
        pub(super) fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_length: *mut usize,
            new: *mut c_void,
            new_length: usize,
        ) -> c_int;
        pub(super) fn getrlimit(resource: c_int, limit: *mut super::BootstrapRlimit) -> c_int;
        pub(super) fn pthread_threadid_np(thread: *mut c_void, id: *mut u64) -> c_int;
        pub(super) fn __error() -> *mut c_int;
        #[cfg(test)]
        pub(super) fn getpagesize() -> c_int;
    }

    /// `-errno` of the calling thread, read right after a call answered `-1`.
    pub(super) fn negative_errno() -> i64 {
        // SAFETY: `__error` returns the calling thread's errno location, valid for the thread's
        // life; it is read once, immediately after the failing call on the same thread.
        let errno = unsafe { *__error() };
        -i64::from(errno)
    }
}

/// One `sysctlbyname` read into an exclusively borrowed slot of exactly `size_of::<T>()` bytes.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn observe_darwin_sysctl<T: Copy>(name: &std::ffi::CStr, slot: &mut T) -> i64 {
    let width = std::mem::size_of::<T>();
    let mut length = width;
    // SAFETY: `name` is a NUL-terminated C string; `slot` is an exclusively borrowed, initialized
    // `T` of `width` bytes and `length` says so, so the kernel writes at most `width` bytes into it
    // and the new length back into `length`. No new value is set (null, zero).
    let answer = unsafe {
        darwin::sysctlbyname(
            name.as_ptr(),
            std::ptr::from_mut(slot).cast(),
            &raw mut length,
            std::ptr::null_mut(),
            0,
        )
    };
    match answer {
        0 if length == width => 0,
        0 => DARWIN_LENGTH_MISMATCH + i64::try_from(length).unwrap_or(i64::MAX >> 1),
        -1 => darwin::negative_errno(),
        other => i64::from(other),
    }
}

/// The three Darwin `sysctl` observations, by ordinal 0..=2: total physical bytes, the page size,
/// the free-page count.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn observe_bootstrap_darwin(slot: &mut BootstrapDarwin, ordinal: u8) -> i64 {
    match ordinal {
        0 => observe_darwin_sysctl(c"hw.memsize", &mut slot.memsize),
        1 => observe_darwin_sysctl(c"hw.pagesize", &mut slot.pagesize),
        2 => observe_darwin_sysctl(c"vm.page_free_count", &mut slot.free_pages),
        _ => -22,
    }
}

/// **The fixture's wrong-width reading** (the ADR-0035 Darwin amendment's acceptance test):
/// `hw.memsize` read into a slot twice its width, so the kernel's answered length is not the slot's.
/// Compiled with the fixture only, so no production build carries the seam.
#[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn observe_bootstrap_darwin_wrong_width() -> i64 {
    let mut wide = [0_u8; 16];
    observe_darwin_sysctl(c"hw.memsize", &mut wide)
}

/// Darwin's `RLIMIT_AS` (the same constant as `RLIMIT_RSS`), `RLIMIT_DATA` and `RLIMIT_STACK`, from
/// the SDK's `<sys/resource.h>` (read on the M4, 2026-10-05). The calls and the layout control use
/// these, so the control pins the numbers the calls pass.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const DARWIN_RLIMITS: [std::ffi::c_int; 3] = [5, 2, 3];

/// One Darwin `getrlimit`, by ordinal 3..=5: address space (`RLIMIT_AS`, 5), data (2), stack (3).
/// `invalid` names a resource the kernel refuses, for the fixture-only refusal control.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn observe_bootstrap_darwin_rlimit(
    slot: &mut BootstrapRlimit,
    ordinal: u8,
    invalid: bool,
) -> i64 {
    let resource: std::ffi::c_int = if invalid {
        -1
    } else {
        match ordinal
            .checked_sub(3)
            .and_then(|index| DARWIN_RLIMITS.get(usize::from(index)))
        {
            Some(resource) => *resource,
            None => return -22,
        }
    };
    // SAFETY: `slot` is an exclusively borrowed, initialized `BootstrapRlimit`, which has the layout
    // of Darwin's `struct rlimit` (two `rlim_t` = `u64`, pinned by the layout control); getrlimit
    // writes exactly that structure and nothing else.
    let answer = unsafe { darwin::getrlimit(resource, std::ptr::from_mut(slot)) };
    match answer {
        0 => 0,
        -1 => darwin::negative_errno(),
        other => i64::from(other),
    }
}

/// The page size the kernel maps memory in, as `getpagesize` answers it: the oracle the
/// page-size assumption of the Darwin profile is tested against.
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn darwin_page_size_control() -> i64 {
    // SAFETY: `getpagesize` takes no argument and only returns a value.
    i64::from(unsafe { darwin::getpagesize() })
}

/// The Darwin layout control: `struct rlimit`'s size, alignment and field offsets, the three
/// `sysctl` slot widths, and the three resource numbers.
#[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn bootstrap_darwin_layout_control() -> [usize; 10] {
    use std::mem::{align_of, offset_of, size_of};
    let [address_space, data, stack] = DARWIN_RLIMITS;
    [
        size_of::<BootstrapRlimit>(),
        align_of::<BootstrapRlimit>(),
        offset_of!(BootstrapRlimit, current),
        offset_of!(BootstrapRlimit, maximum),
        size_of::<u64>(),
        size_of::<u64>(),
        size_of::<u32>(),
        address_space.unsigned_abs() as usize,
        data.unsigned_abs() as usize,
        stack.unsigned_abs() as usize,
    ]
}

#[cfg(feature = "fixture")]
pub(crate) fn bootstrap_layout_control() -> [usize; 22] {
    use std::mem::{align_of, offset_of, size_of};
    [
        size_of::<BootstrapSysinfo>(),
        align_of::<BootstrapSysinfo>(),
        offset_of!(BootstrapSysinfo, uptime),
        offset_of!(BootstrapSysinfo, loads),
        offset_of!(BootstrapSysinfo, totalram),
        offset_of!(BootstrapSysinfo, freeram),
        offset_of!(BootstrapSysinfo, sharedram),
        offset_of!(BootstrapSysinfo, bufferram),
        offset_of!(BootstrapSysinfo, totalswap),
        offset_of!(BootstrapSysinfo, freeswap),
        offset_of!(BootstrapSysinfo, procs),
        offset_of!(BootstrapSysinfo, pad),
        offset_of!(BootstrapSysinfo, totalhigh),
        offset_of!(BootstrapSysinfo, freehigh),
        offset_of!(BootstrapSysinfo, mem_unit),
        size_of::<BootstrapRlimit>(),
        align_of::<BootstrapRlimit>(),
        offset_of!(BootstrapRlimit, current),
        offset_of!(BootstrapRlimit, maximum),
        9,
        2,
        3,
    ]
}

#[cfg(feature = "fixture")]
pub(crate) fn bootstrap_slot_addresses(
    sysinfo: &BootstrapSysinfo,
    limits: &[BootstrapRlimit; 3],
) -> [usize; 4] {
    [
        sysinfo as *const BootstrapSysinfo as usize,
        &limits[0] as *const BootstrapRlimit as usize,
        &limits[1] as *const BootstrapRlimit as usize,
        &limits[2] as *const BootstrapRlimit as usize,
    ]
}
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_source_parent_thread(
    slot: &mut super::source_parent_gate::SourceThreadObservation,
) {
    let raw: i64;
    // SAFETY: On this Linux x86_64 LP64 target, syscall186 is gettid: no arguments or user pointers.
    // Its rax output and rcx/r11 clobbers are declared; it neither uses nor changes the user stack.
    // No nomem or preserves_flags claim is made, and the raw reply is deposited before interpretation.
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") linux_nr::GETTID => raw,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    slot.deposit_raw(raw, true);
}

#[cfg(all(
    target_os = "linux",
    target_arch = "aarch64",
    target_pointer_width = "64",
    target_endian = "little"
))]
pub(crate) fn observe_source_parent_thread(
    slot: &mut super::source_parent_gate::SourceThreadObservation,
) {
    let raw: i64;
    // SAFETY: On this Linux aarch64 LP64 target, syscall 178 is gettid: no arguments or user pointers.
    // The svc instruction returns in x0, the syscall number is passed in x8, and the kernel preserves
    // every other register; it neither uses nor changes the user stack. No nomem or preserves_flags
    // claim is made, and the raw reply is deposited before interpretation.
    unsafe {
        core::arch::asm!(
            "svc #0",
            in("x8") linux_nr::GETTID,
            lateout("x0") raw,
            options(nostack),
        );
    }
    slot.deposit_raw(raw, true);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn observe_source_parent_thread(
    slot: &mut super::source_parent_gate::SourceThreadObservation,
) {
    let mut id = 0_u64;
    // SAFETY: a null thread selects the calling thread; `id` is an initialized local the function
    // writes once. The return value and the identifier are encoded before anything reads them.
    let ret = unsafe { darwin::pthread_threadid_np(std::ptr::null_mut(), &raw mut id) };
    slot.deposit_raw(darwin_thread_raw(ret, id), true);
}

#[cfg(not(any(
    all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_endian = "little"
    ),
    all(
        target_os = "linux",
        target_arch = "aarch64",
        target_pointer_width = "64",
        target_endian = "little"
    ),
    all(
        target_os = "windows",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_endian = "little"
    ),
    all(target_os = "macos", target_arch = "aarch64")
)))]
pub(crate) fn observe_source_parent_thread(
    slot: &mut super::source_parent_gate::SourceThreadObservation,
) {
    slot.deposit_raw(0, false);
}

/// Dispatches only through a currently borrowed original source actor.
pub(super) extern "C" fn source_parent_callback(
    context: *mut core::ffi::c_void,
    request: *const super::repr::SourceParentRequest,
    reply: *mut super::repr::SourceParentReply,
) -> Status {
    use super::source_parent_gate::{
        SourceOriginBorrow, SourceParentGate, SourceThreadObservation,
    };
    let function = GroupFunction::InstallSourceParent;
    if context.is_null() || !context.cast::<SourceParentGate>().is_aligned() {
        return Status::INVALID;
    }
    // SAFETY: only the internal descriptor producer installs this callback with the retained gate
    // address; the owning registration and native borrow keep that synchronized gate alive through
    // this call. Worker frames never contain or supply this process-local pointer.
    let gate = unsafe { &*context.cast::<SourceParentGate>() };
    // SAFETY: request is the initialized fixed request supplied for this synchronous ABI callback;
    // read_in checks null and alignment and copies it without retaining the foreign pointer.
    let request = match unsafe { read_in(function, request) } {
        Ok(request) => request,
        Err(_) => return Status::INVALID,
    };
    let mut observation = SourceThreadObservation::prepare();
    let origin = match gate.callback_origin(&request, &mut observation) {
        Ok(origin) => origin,
        Err(_) => return Status::INVALID,
    };
    // SAFETY: the caller supplies a complete initialized reply destination for this callback;
    // read_in checks its geometry before the local actor may enter.
    let mut returned = match unsafe { read_in(function, reply.cast_const()) } {
        Ok(reply) => reply,
        Err(_) => return Status::INVALID,
    };
    // SAFETY: callback_origin checked the actual originating thread before loading this pointer.
    // The active guard immutably borrows exactly this SourceOriginBorrow through synchronous native
    // entry and clears the pointer before that borrow ends. Thus its non-Send actor is accessed only
    // on the originating thread, never after retirement or by a worker-provided wire pointer.
    let original = unsafe { &*origin.cast::<SourceOriginBorrow<'_>>() };
    let status = original.transact(gate, &request, &mut returned);
    // SAFETY: reply is the same checked writable ABI destination for this still-active callback.
    // The invocation owner has already deposited the actual returned value and panic/status.
    match unsafe { write_out(function, reply, returned) } {
        Ok(()) => status,
        Err(_) => Status::INVALID,
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn open_original_launch_child(
    directory: &std::fs::File,
    name: &std::ffi::CStr,
    is_directory: bool,
) -> std::io::Result<std::fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd};

    let component = name.to_bytes();
    if component.is_empty() || component.contains(&b'/') || component == b"." || component == b".."
    {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    const NO_FOLLOW: i32 = 0x20000;
    const DIRECTORY: i32 = 0x10000;
    const CLOSE_ON_EXEC: i32 = 0x80000;
    unsafe extern "C" {
        fn openat(directory: i32, path: *const std::ffi::c_char, flags: i32, ...) -> i32;
    }
    const NONBLOCK: i32 = 0x800;
    let flags = NO_FOLLOW | CLOSE_ON_EXEC | if is_directory { DIRECTORY } else { NONBLOCK };
    // SAFETY: Both original borrows remain live during openat; CStr supplies the terminated name.
    let descriptor = unsafe { openat(directory.as_raw_fd(), name.as_ptr(), flags) };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: Successful openat returns a new descriptor owned only by this File, with no intervening fallible operation.
    Ok(unsafe { std::fs::File::from_raw_fd(descriptor) })
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn observe_original_launch_socket(
    socket: &std::fs::File,
    original: &mut super::source_parent::startup::OriginalLaunchSocketObservation,
) {
    use std::os::fd::{AsRawFd, FromRawFd};

    if original.entered || original.first_io.is_some() {
        return;
    }
    original.entered = true;
    unsafe extern "C" {
        fn getsockopt(
            socket: i32,
            level: i32,
            option: i32,
            value: *mut std::ffi::c_void,
            bytes: *mut u32,
        ) -> i32;
    }
    let socket = socket.as_raw_fd();
    // SAFETY: Each output is initialized, aligned, exclusively borrowed and exactly the supplied socklen_t extent.
    let result = unsafe {
        getsockopt(
            socket,
            1,
            3,
            std::ptr::from_mut(&mut original.socket_type).cast(),
            &mut original.socket_type_bytes,
        )
    };
    if result != 0 {
        original.first_io = Some(std::io::Error::last_os_error());
        original.returned = true;
        return;
    }
    // SAFETY: The initialized i32 destination and socklen_t stay live during the kernel copy.
    let result = unsafe {
        getsockopt(
            socket,
            1,
            39,
            std::ptr::from_mut(&mut original.socket_domain).cast(),
            &mut original.socket_domain_bytes,
        )
    };
    if result != 0 {
        original.first_io = Some(std::io::Error::last_os_error());
        original.returned = true;
        return;
    }
    // SAFETY: The repr(C) credential destination is initialized and writable for the full Linux ucred extent.
    let result = unsafe {
        getsockopt(
            socket,
            1,
            17,
            std::ptr::from_mut(&mut original.peer).cast(),
            &mut original.peer_bytes,
        )
    };
    if result != 0 {
        original.first_io = Some(std::io::Error::last_os_error());
        original.returned = true;
        return;
    }
    // SAFETY: The initialized descriptor witness and length are valid outputs for the retained socket's SO_PEERPIDFD request.
    let result = unsafe {
        getsockopt(
            socket,
            1,
            77,
            std::ptr::from_mut(&mut original.raw_peer_pidfd).cast(),
            &mut original.peer_pidfd_bytes,
        )
    };
    if result != 0 {
        original.first_io = Some(std::io::Error::last_os_error());
        original.returned = true;
        return;
    }
    if original.raw_peer_pidfd >= 0 {
        // SAFETY: Successful SO_PEERPIDFD installed this new descriptor; ownership is deposited before semantic validation.
        original.peer_pidfd = Some(unsafe { std::fs::File::from_raw_fd(original.raw_peer_pidfd) });
    }
    original.returned = true;
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[repr(C)]
struct OriginalIoVector {
    base: *mut std::ffi::c_void,
    length: usize,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[repr(C)]
struct OriginalMessageHeader {
    name: *mut std::ffi::c_void,
    name_length: u32,
    vectors: *mut OriginalIoVector,
    vector_count: usize,
    control: *mut std::ffi::c_void,
    control_length: usize,
    flags: i32,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn receive_original_launch_reply(
    channel: &std::fs::File,
    original: &mut super::source_parent::startup::OriginalLaunchBootstrapReply,
) {
    use std::os::fd::{AsRawFd, FromRawFd};

    unsafe extern "C" {
        fn recvmsg(descriptor: i32, message: *mut OriginalMessageHeader, flags: i32) -> isize;
    }

    original.entered = true;
    let mut vector = OriginalIoVector {
        base: original.payload.as_mut_ptr().cast(),
        length: original.payload.len(),
    };
    let mut message = OriginalMessageHeader {
        name: std::ptr::null_mut(),
        name_length: 0,
        vectors: &mut vector,
        vector_count: 1,
        control: original.control.as_mut_ptr().cast(),
        control_length: original.control.len(),
        flags: 0,
    };
    let received = loop {
        // SAFETY: the borrowed File remains live, and the initialized message/vector describe
        // exclusive writable buffers in the retained original reply for this complete call.
        let received = unsafe { recvmsg(channel.as_raw_fd(), &mut message, 0x40000000 | 0x40) };
        if received >= 0 {
            break received as usize;
        }
        let cause = std::io::Error::last_os_error();
        if cause.kind() == std::io::ErrorKind::Interrupted {
            if original.interrupted_io.is_none() {
                original.interrupted_io = Some(cause);
            }
            continue;
        }
        original.first_io = Some(cause);
        return;
    };
    original.payload_bytes = received;
    original.control_bytes = message.control_length;
    original.flags = message.flags;
    original.returned = true;
    if message.control_length > original.control.len() {
        original.malformed_control = true;
    }
    let available = message.control_length.min(original.control.len());
    let mut offset = 0_usize;
    while offset < available {
        let Some(header) = original.control.get(offset..offset.saturating_add(16)) else {
            original.malformed_control = true;
            break;
        };
        if offset + 16 > available {
            original.malformed_control = true;
            break;
        }
        let Some((length, rest)) = header.split_first_chunk::<8>() else {
            original.malformed_control = true;
            break;
        };
        let Some((level, rest)) = rest.split_first_chunk::<4>() else {
            original.malformed_control = true;
            break;
        };
        let Some(kind) = rest.first_chunk::<4>() else {
            original.malformed_control = true;
            break;
        };
        let (level, kind) = (*level, *kind);
        let length = usize::from_ne_bytes(*length);
        let Some(end) = offset.checked_add(length).filter(|end| *end <= available) else {
            original.malformed_control = true;
            break;
        };
        if length < 16 {
            original.malformed_control = true;
            break;
        }
        let Some(payload) = original.control.get(offset + 16..end) else {
            original.malformed_control = true;
            break;
        };
        if i32::from_ne_bytes(level) == 1 && i32::from_ne_bytes(kind) == 1 {
            if payload.len() % 4 != 0 {
                original.malformed_control = true;
            }
            for word in payload.as_chunks::<4>().0 {
                let mut raw = [0_u8; 4];
                raw.copy_from_slice(word);
                let descriptor = i32::from_ne_bytes(raw);
                if descriptor < 0 {
                    original.malformed_control = true;
                    continue;
                }
                let Some(slot) = original.descriptors.iter_mut().find(|slot| slot.is_none()) else {
                    original.malformed_control = true;
                    break;
                };
                // SAFETY: recvmsg installed this fresh descriptor in a validated SCM_RIGHTS
                // payload. It has not been given another Rust owner and is deposited immediately.
                *slot = Some(unsafe { std::fs::File::from_raw_fd(descriptor) });
                original.descriptor_count += 1;
            }
        } else {
            original.malformed_control = true;
        }
        let Some(next) = end.checked_add(7).map(|end| end & !7) else {
            original.malformed_control = true;
            break;
        };
        if next <= offset {
            original.malformed_control = true;
            break;
        }
        offset = next;
    }
}

#[cfg(all(feature = "fixture", target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn original_launch_fixture_socketpair() -> std::io::Result<(std::fs::File, std::fs::File)>
{
    use std::os::fd::FromRawFd;
    unsafe extern "C" {
        fn socketpair(domain: i32, kind: i32, protocol: i32, descriptors: *mut i32) -> i32;
    }
    let mut descriptors = [-1_i32; 2];
    // SAFETY: the initialized two-element destination is exclusively writable throughout the
    // syscall. A successful socketpair installs exactly two fresh descriptors in it.
    if unsafe { socketpair(1, 5 | 0x80000, 0, descriptors.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: successful socketpair supplied two distinct fresh descriptors with no Rust owner.
    let first = unsafe { std::fs::File::from_raw_fd(descriptors[0]) };
    // SAFETY: this is the other fresh descriptor from the same successful socketpair, not first.
    let second = unsafe { std::fs::File::from_raw_fd(descriptors[1]) };
    Ok((first, second))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn observe_original_namespace_kind(file: &std::fs::File) -> std::io::Result<i32> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn ioctl(descriptor: i32, request: std::ffi::c_ulong, ...) -> i32;
    }
    // SAFETY: NS_GET_NSTYPE reads the borrowed namespace descriptor and returns its type;
    // this request takes no pointer argument and installs no descriptor or memory owner.
    let kind = unsafe { ioctl(file.as_raw_fd(), 0xb703) };
    if kind < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(kind)
    }
}

/// The manager-side sender of one launch packet. Only the fixture peer of the bootstrap
/// transport sends today; the approved manager that would own this half is not built.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    any(test, feature = "fixture")
))]
pub(crate) fn send_original_launch_packet(
    channel: &std::fs::File,
    payload: &[u8],
    descriptors: &[&std::fs::File],
) -> std::io::Result<usize> {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn sendmsg(descriptor: i32, message: *const OriginalMessageHeader, flags: i32) -> isize;
    }
    if descriptors.len() > 4 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "too many original descriptors",
        ));
    }
    let mut control = [0_u8; 32];
    let length = 16 + descriptors.len() * 4;
    if !descriptors.is_empty() {
        control[..8].copy_from_slice(&length.to_ne_bytes());
        control[8..12].copy_from_slice(&1_i32.to_ne_bytes());
        control[12..16].copy_from_slice(&1_i32.to_ne_bytes());
        if let Some(words) = control.get_mut(16..) {
            for (word, descriptor) in words
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(descriptors.iter())
            {
                word.copy_from_slice(&descriptor.as_raw_fd().to_ne_bytes());
            }
        }
    }
    let mut vector = OriginalIoVector {
        base: payload.as_ptr().cast_mut().cast(),
        length: payload.len(),
    };
    let message = OriginalMessageHeader {
        name: std::ptr::null_mut(),
        name_length: 0,
        vectors: &mut vector,
        vector_count: 1,
        control: control.as_mut_ptr().cast(),
        control_length: if descriptors.is_empty() {
            0
        } else {
            (length + 7) & !7
        },
        flags: 0,
    };
    // SAFETY: the borrowed socket, readable payload, initialized native layout and control bytes
    // remain live through sendmsg. Every SCM_RIGHTS descriptor is borrowed, never transferred here.
    let sent = unsafe { sendmsg(channel.as_raw_fd(), &message, 0x4000) };
    if sent < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(sent as usize)
    }
}

#[cfg(all(
    feature = "original-static-entry",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
#[unsafe(no_mangle)]
static TF_ORIGINAL_ENTRY_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(all(
    feature = "original-static-entry",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
static mut ORIGINAL_ENTRY_CHANNEL: super::source_parent::startup::ProcessEntryChannelOutcome =
    super::source_parent::startup::ProcessEntryChannelOutcome::holding();

#[cfg(all(
    feature = "original-static-entry",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
std::arch::global_asm!(
    ".global tf_original_process_entry",
    ".type tf_original_process_entry,@function",
    "tf_original_process_entry:",
    "push rdx",
    "mov eax, 72",
    "mov edi, 3",
    "mov esi, 1",
    "xor edx, edx",
    "syscall",
    "mov rdi, rax",
    "sub rsp, 8",
    "call tf_original_process_capture",
    "add rsp, 8",
    "pop rdx",
    "jmp _start",
    ".size tf_original_process_entry, .-tf_original_process_entry",
);

#[cfg(all(
    feature = "original-static-entry",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
#[unsafe(no_mangle)]
extern "C" fn tf_original_process_capture(raw_result: i64) {
    use super::source_parent::startup::{ProcessEntryChannelCause, ProcessEntryChannelOutcome};
    use std::os::fd::FromRawFd;
    use std::sync::atomic::Ordering;

    if TF_ORIGINAL_ENTRY_STATE.load(Ordering::Relaxed) != 0 {
        return;
    }
    TF_ORIGINAL_ENTRY_STATE.store(1, Ordering::Relaxed);
    let mut original = ProcessEntryChannelOutcome::holding();
    original.entered = true;
    original.raw_result = Some(raw_result);
    if raw_result >= 0 {
        // SAFETY: the approved machine entry runs before CRT or any Rust owner. Its successful
        // raw F_GETFD observed the manager's unique inherited descriptor, which is owned here once.
        original.channel = Some(unsafe { std::fs::File::from_raw_fd(3) });
    } else {
        original.first_cause = Some(if raw_result == -9 {
            ProcessEntryChannelCause::MissingDescriptor
        } else {
            ProcessEntryChannelCause::Syscall
        });
    }
    original.returned = true;
    // SAFETY: this sole entry write precedes threads/runtime. Safe extraction cannot access the
    // initialized cell until the release publication below and never writes it concurrently.
    unsafe { std::ptr::addr_of_mut!(ORIGINAL_ENTRY_CHANNEL).write(original) };
    TF_ORIGINAL_ENTRY_STATE.store(2, Ordering::Release);
}

pub fn take_process_entry_channel(
    destination: &mut Option<super::source_parent::startup::ProcessEntryChannelOutcome>,
) -> Result<(), super::source_parent::startup::ProcessEntryChannelCause> {
    use super::source_parent::startup::{ProcessEntryChannelCause, ProcessEntryChannelOutcome};
    if destination.is_some() {
        return Err(ProcessEntryChannelCause::Reentry);
    }
    #[cfg(all(
        feature = "original-static-entry",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    {
        use std::sync::atomic::Ordering;
        match TF_ORIGINAL_ENTRY_STATE.compare_exchange(2, 3, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                // SAFETY: acquire observes the complete sole entry write. The successful unique
                // state transition grants this extraction exclusive access; replacement clears
                // the old ownership slot without dropping or duplicating the original File.
                *destination = Some(unsafe {
                    std::ptr::addr_of_mut!(ORIGINAL_ENTRY_CHANNEL)
                        .replace(ProcessEntryChannelOutcome::holding())
                });
                Ok(())
            }
            Err(3) => Err(ProcessEntryChannelCause::Reentry),
            // The image carries the profile but its entry never ran or never finished: it must
            // refuse, never pass for an image without the launch profile.
            Err(_) => {
                let mut original = ProcessEntryChannelOutcome::holding();
                original.first_cause = Some(ProcessEntryChannelCause::EntryNotRun);
                *destination = Some(original);
                Ok(())
            }
        }
    }
    #[cfg(not(all(
        feature = "original-static-entry",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )))]
    {
        let mut original = ProcessEntryChannelOutcome::holding();
        original.first_cause = Some(ProcessEntryChannelCause::Unsupported);
        *destination = Some(original);
        Ok(())
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn observe_original_launch_directory(
    directory: &std::fs::File,
    original: &mut super::source_parent::startup::OriginalDirectoryCensusObservation,
) {
    use super::source_parent::startup::OriginalDirectoryCensusCause;
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
        fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    let fd = directory.as_raw_fd();
    for index in 0..2 {
        let previous_after = original.offsets_after.first().copied().flatten();
        let (Some(offset_before), Some(buffer), Some(raw_result), Some(prefix), Some(offset_after)) = (
            original.offsets_before.get_mut(index),
            original.buffers.get_mut(index),
            original.raw_results.get_mut(index),
            original.prefixes.get_mut(index),
            original.offsets_after.get_mut(index),
        ) else {
            original.first_cause = Some(OriginalDirectoryCensusCause::Overflow);
            return;
        };
        // SAFETY: The borrowed original descriptor remains live; SEEK_CUR with zero does not reset its cursor.
        let before = unsafe { lseek(fd, 0, 1) };
        *offset_before = Some(before);
        if before < 0 {
            original.first_io = Some(std::io::Error::last_os_error());
            original.first_cause = Some(OriginalDirectoryCensusCause::Io);
            return;
        }
        if index == 0 && before != 0 {
            original.first_cause = Some(OriginalDirectoryCensusCause::InitialOffset);
            return;
        }
        if index == 1 && Some(before) != previous_after {
            original.first_cause = Some(OriginalDirectoryCensusCause::ChangedOffset);
            return;
        }
        // SAFETY: Linux x86_64 syscall 217 writes at most the supplied 4096 bytes into this exclusively borrowed initialized buffer.
        let result = unsafe {
            syscall(
                217,
                std::ffi::c_long::from(fd),
                buffer.as_mut_ptr(),
                4096usize,
            )
        };
        *raw_result = Some(result);
        if result < 0 {
            original.first_io = Some(std::io::Error::last_os_error());
            original.first_cause = Some(OriginalDirectoryCensusCause::Io);
            return;
        }
        if result as u64 > 4096 {
            original.first_cause = Some(OriginalDirectoryCensusCause::Overreported);
            return;
        }
        *prefix = result as usize;
        // SAFETY: This observes the same still-borrowed descriptor cursor after the deposited read, without seeking elsewhere.
        let after = unsafe { lseek(fd, 0, 1) };
        *offset_after = Some(after);
        if after < 0 {
            original.first_io = Some(std::io::Error::last_os_error());
            original.first_cause = Some(OriginalDirectoryCensusCause::Io);
            return;
        }
        if result == 0 {
            original.eof = true;
            return;
        }
        if index == 1 {
            original.first_cause = Some(OriginalDirectoryCensusCause::Overflow);
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn original_executable_page_size() -> i32 {
    unsafe extern "C" {
        fn getpagesize() -> std::ffi::c_int;
    }
    // SAFETY: getpagesize accepts no pointers and returns the process kernel page-size observation.
    unsafe { getpagesize() }
}

/// **A value carried to the thread that runs it, though it is not `Send`** (TF-P02-117).
///
/// Only [`crate::plugin::overlap::overlapping`] makes one: it carries a host body to its thread and
/// the body's answer back. The value is reached on that thread and on the thread that joins it, and
/// never on two at once; everything the body touches while it runs is touched under the overlap
/// baton, whose lock orders every access on one thread before the next on another, and nothing the
/// body reaches is touched while the baton is put down except by the plugin's C function, which is
/// given only buffers the crossing word's caller lent it.
pub(crate) struct ThreadBound<T>(T);

impl<T> ThreadBound<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self(value)
    }

    pub(crate) fn into_inner(self) -> T {
        self.0
    }
}

// SAFETY: see the type's documentation. A `ThreadBound` is built by `overlap::overlapping` alone,
// moved once to the thread that runs its body (and once back with the answer), and the host state
// the body reaches is accessed only while that thread holds the process's one overlap baton.
unsafe impl<T> Send for ThreadBound<T> {}

/// **A host call lent to the thread that started an overlap** (`overlap::on_the_lender`): a body of
/// [`crate::plugin::overlap::overlapping`] whose call must run on the calling thread (a model word the
/// source parent admits only there) hands it over and waits, its baton put down.
///
/// It points into the stack of [`lend`], which does not return while the call can still run: it
/// waits until the call's `done` sender is gone, whether the call ran or was dropped unrun. The call
/// and its answer need not be `Send`: the thread that runs it holds the overlap baton, as
/// [`ThreadBound`]'s bodies do, and the asking body waits with its own baton put down.
pub(crate) struct LentCall {
    slot: *mut (),
    run: unsafe fn(*mut ()),
    done: std::sync::mpsc::SyncSender<()>,
}

// SAFETY: a `LentCall` is built by `lend` alone and moved once, to the thread that runs it. What it
// points at is reached on that thread only while `lend`'s thread waits for its `done` sender to go,
// and everything the call touches is touched under the overlap baton (see the type's documentation).
unsafe impl Send for LentCall {}

impl LentCall {
    /// Runs the lent call, a panic kept as its answer, and tells the lender's asker it ran.
    pub(crate) fn run(self) {
        // SAFETY: `slot` is the `LentSlot<F, T>` that `lend` built for `run` on its own stack, and
        // `lend` neither returns nor touches the slot until this call's `done` sender is dropped,
        // which is after this line.
        unsafe { (self.run)(self.slot) };
        let _told = self.done.send(());
    }
}

/// The call a [`LentCall`] runs and the answer it leaves, on [`lend`]'s stack.
struct LentSlot<F, T> {
    call: Option<F>,
    answer: Option<std::thread::Result<T>>,
}

/// Runs the call in `slot` once, keeping a panic as its answer.
///
/// # Safety
///
/// `slot` points at a live `LentSlot<F, T>` that nothing else touches during the call.
unsafe fn run_lent_slot<F: FnOnce() -> T, T>(slot: *mut ()) {
    // SAFETY: the caller's contract: `slot` is `lend`'s live `LentSlot<F, T>`, touched by no one else.
    let slot = unsafe { &mut *slot.cast::<LentSlot<F, T>>() };
    if let Some(call) = slot.call.take() {
        slot.answer = Some(catch_unwind(AssertUnwindSafe(call)));
    }
}

/// **Lends `call` to another thread and waits for it**: `hand` gives the [`LentCall`] away (to be run
/// once, or dropped unrun), and `put_down` waits on its `done` receiver however the caller waits
/// (the overlap's baton put down). Whatever `put_down` does, this answers only once the lent call is
/// gone: its answer (a panic kept as one), or the call itself where it was dropped unrun.
pub(crate) fn lend<F: FnOnce() -> T, T>(
    call: F,
    hand: impl FnOnce(LentCall),
    put_down: impl FnOnce(&std::sync::mpsc::Receiver<()>),
) -> Result<std::thread::Result<T>, F> {
    let mut slot = LentSlot {
        call: Some(call),
        answer: None,
    };
    let (done, finished) = std::sync::mpsc::sync_channel(1);
    hand(LentCall {
        slot: std::ptr::addr_of_mut!(slot).cast(),
        run: run_lent_slot::<F, T>,
        done,
    });
    put_down(&finished);
    // the call is gone only once its `done` sender is
    while finished.recv().is_ok() {}
    match (slot.answer, slot.call) {
        (Some(answer), _) => Ok(answer),
        (None, Some(call)) => Err(call),
        (None, None) => {
            let lost: Box<dyn std::any::Any + Send> =
                Box::new("a lent call was taken and left no answer".to_owned());
            Ok(Err(lost))
        }
    }
}

/// **Gives `SIGINT` and `SIGTERM` their default action again, for a process that inherited them
/// ignored or blocked** (`tenta serve` shutdown hang, 2026-11-12).
///
/// A shell that starts a job in the background without job control (`tenta serve ... &` in a
/// script) hands it `SIGINT` set to ignore, and a parent may also hand it a blocked mask; both
/// survive `exec`. The server installs no handler of its own, so `kill -INT` then did nothing at
/// all: the main thread waited on the doorway and the acceptor in `accept`, for ever, with the
/// devices open, and only `SIGTERM` (never ignored there) ended it. A default action ends the
/// process at once and the kernel closes the device descriptors, which is exactly what `SIGTERM`
/// already does, so the two signals now agree. Call it first thing in `main`, before any thread
/// exists: a thread inherits the mask of the thread that creates it.
///
/// Off Unix there is nothing to restore and the call does nothing.
#[cfg(unix)]
pub fn restore_default_stop_signals() {
    use std::ffi::c_int;

    const SIGINT: c_int = 2;
    const SIGTERM: c_int = 15;
    const SIG_DFL: usize = 0;
    #[cfg(target_os = "macos")]
    const SIG_UNBLOCK: c_int = 2;
    #[cfg(not(target_os = "macos"))]
    const SIG_UNBLOCK: c_int = 1;
    /// Larger than any platform's `sigset_t` (128 bytes on glibc and musl, 4 on Darwin); the set
    /// is only ever filled and read by the C library.
    type SignalSet = [u64; 32];

    unsafe extern "C" {
        fn signal(signal: c_int, handler: usize) -> usize;
        fn sigemptyset(set: *mut SignalSet) -> c_int;
        fn sigaddset(set: *mut SignalSet, signal: c_int) -> c_int;
        fn pthread_sigmask(how: c_int, set: *const SignalSet, old: *mut SignalSet) -> c_int;
    }

    let mut set: SignalSet = [0; 32];
    // SAFETY: `set` is a live, exclusively borrowed buffer larger than any `sigset_t`; the two
    // signal numbers are valid on every Unix target, and `pthread_sigmask` reads that set and
    // writes no old set (null). `signal` takes a number and `SIG_DFL`, no pointer.
    unsafe {
        sigemptyset(&raw mut set);
        sigaddset(&raw mut set, SIGINT);
        sigaddset(&raw mut set, SIGTERM);
        pthread_sigmask(SIG_UNBLOCK, &raw const set, std::ptr::null_mut());
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
    }
}

/// Windows delivers Ctrl+C to the process with its default action; nothing to restore.
#[cfg(not(unix))]
pub fn restore_default_stop_signals() {}

/// **Puts `file` where the process's `output` is** (1 the standard output, 2 the error output): everything printed from here on, by this program or
/// by a library in it, goes there.
///
/// # Errors
///
/// The system's own refusal, and any other number than the two.
#[cfg(unix)]
pub fn put_output_on(output: i32, file: std::os::fd::BorrowedFd<'_>) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn dup2(from: std::ffi::c_int, to: std::ffi::c_int) -> std::ffi::c_int;
    }
    if !(1..=2).contains(&output) {
        return Err(std::io::Error::other(
            "no output of a process has this number",
        ));
    }
    // SAFETY: `dup2` takes two numbers: `file` is an open descriptor for as long as it is borrowed, and the two outputs are owned by nobody, so no
    // owner's descriptor is closed under it.
    if unsafe { dup2(file.as_raw_fd(), output) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Where [`tell_stop_signals`]' handler writes, below zero none.
#[cfg(unix)]
static STOP_SIGNALS_GO_TO: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// **From here on the first `SIGINT` or `SIGTERM` is written to `stop`, as one byte of its number**, and ends nothing by itself: a thread that reads the
/// other end does what an end needs and calls [`end_by_signal`]. A second signal of the kind ends the process at once, so an end that takes too long
/// can always be cut short. `stop` stays open for as long as the process lives.
#[cfg(unix)]
pub fn tell_stop_signals(stop: std::os::fd::OwnedFd) {
    use std::ffi::{c_int, c_void};
    use std::os::fd::IntoRawFd;
    use std::sync::atomic::Ordering;

    unsafe extern "C" {
        fn signal(signal: c_int, handler: usize) -> usize;
        fn write(file: c_int, bytes: *const c_void, count: usize) -> isize;
    }

    extern "C" fn told(number: c_int) {
        let byte = number.to_le_bytes()[0];
        // SAFETY: both calls may be made in a signal's handler. `signal` takes a number and `SIG_DFL` (0); `write` reads the one byte that lives on
        // this frame, into a descriptor that is never closed.
        unsafe {
            signal(number, 0);
            write(
                STOP_SIGNALS_GO_TO.load(Ordering::Relaxed),
                (&raw const byte).cast::<c_void>(),
                1,
            );
        }
    }

    STOP_SIGNALS_GO_TO.store(stop.into_raw_fd(), Ordering::Relaxed);
    let handler: extern "C" fn(c_int) = told;
    for number in [2, 15] {
        // SAFETY: `handler` is a function of the type `signal` calls, it lives as long as the program, and it makes only calls allowed in a handler.
        unsafe { signal(number, handler as usize) };
    }
}

/// **Ends the process as `number`'s default action would have**, so whoever started it reads the signal it sent.
#[cfg(unix)]
pub fn end_by_signal(number: i32) -> ! {
    unsafe extern "C" {
        fn signal(signal: std::ffi::c_int, handler: usize) -> usize;
        fn raise(signal: std::ffi::c_int) -> std::ffi::c_int;
    }
    // SAFETY: both calls take numbers alone; 0 is `SIG_DFL`.
    unsafe {
        signal(number, 0);
        raise(number);
    }
    // a number whose default action ends nothing
    end_process_at_once(128 + number)
}

/// **Ends the process at once, with `status`, and runs nothing on the way out**: for a process one of whose threads is
/// inside a plugin call that does not come back. The ordinary exit runs the handlers a vendor's driver registered, and
/// they wait for the locks that thread holds. The kernel closes the devices, the files and the sockets, as it does
/// behind `SIGTERM`.
pub fn end_process_at_once(status: i32) -> ! {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn _exit(status: std::ffi::c_int) -> !;
        }
        // SAFETY: `_exit` takes a number, touches no memory of this process and does not return.
        unsafe { _exit(status) }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn TerminateProcess(process: isize, status: u32) -> i32;
        }
        // SAFETY: the pseudo handle of this process is always valid and needs no closing; both calls take numbers alone.
        unsafe {
            TerminateProcess(GetCurrentProcess(), status.cast_unsigned());
        }
        std::process::abort()
    }
    #[cfg(not(any(unix, windows)))]
    std::process::exit(status)
}

/// **Zeroed pages the fixture plugin lends as a region** (ABI 76, the fixture's `lend_region`): one allocation of
/// `layout`, its address, or zero where the allocator gives none. Given back by [`fixture_free_lent_pages`] alone.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn fixture_lent_pages(layout: std::alloc::Layout) -> usize {
    if layout.size() == 0 {
        return 0;
    }
    // SAFETY: a layout of nonzero size (checked above) with a valid alignment; a null answer is the allocator's refusal.
    unsafe { std::alloc::alloc_zeroed(layout) as usize }
}

/// **Gives back pages [`fixture_lent_pages`] allocated with `layout` at `address`**, at the fixture's unregister of the
/// region: the adapter asks it only once its own handle is the region's last, so no reference to the bytes is left.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn fixture_free_lent_pages(address: usize, layout: std::alloc::Layout) {
    if address == 0 {
        return;
    }
    // SAFETY: `address` is an allocation `fixture_lent_pages` made with this same layout, given back once (the fixture
    // drops its record with it), with no reference to its bytes left (the lent region's unregister rule).
    unsafe { std::alloc::dealloc(address as *mut u8, layout) };
}

/// **A file mapped read-only, whole** (Unix): the bytes of a model's file read in place through the system's file cache
/// by a copy, where a positional read costs a system call a piece (the n-gram table's side rows, `tenta_serving`'s
/// `side_rows`: Qwen4-35B-A3B's 8,192-token prompt reads 393,216 row parts of 8 to 64 bytes). A page is mapped into the
/// process at its first touch and stays mapped; file-backed pages are no part of the process's own memory (`RssAnon`,
/// the physical footprint).
///
/// **The admitted length.** A file is mapped at the length it was admitted at (a release's shard as its header was read)
/// and refused where it no longer has it, so a file rewritten in place between the admission and the mapping is never
/// read; [`Self::unchanged`] holds it to that length afterwards.
///
/// **A file truncated under the mapping** faults the process at the next copy past its new end (`SIGBUS`): the reader
/// checks the length once a batch of copies ([`Self::unchanged`], and before each window of a warm-up) and refuses a
/// changed file there, so only a truncation between that check and the copy reaches the fault. That window is the
/// exception every mapped weight file already takes: an admitted release's bytes are immutable while it is served
/// (`ReleaseFiles`' admitted lengths, the Apple GPU's weights wrapped in place by `wrap_mapped`, the process-lifetime
/// spill exception of ADR-0016 and ADR-0040), and a file changed under a running server is outside it.
pub struct FileMapping {
    address: std::ptr::NonNull<u8>,
    length: usize,
    /// The system's page, a power of two.
    page: usize,
    file: std::fs::File,
}

// SAFETY: the mapping is read-only and owned here; it is only read, by copies, from any thread.
unsafe impl Send for FileMapping {}
// SAFETY: as above.
unsafe impl Sync for FileMapping {}

impl std::fmt::Debug for FileMapping {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FileMapping")
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

#[cfg(unix)]
mod file_pages {
    use std::ffi::c_void;

    pub(super) const PROT_READ: i32 = 1;
    pub(super) const MAP_SHARED: i32 = 1;
    pub(super) const MADV_WILLNEED: i32 = 3;

    unsafe extern "C" {
        pub(super) fn mmap(
            address: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub(super) fn munmap(address: *mut c_void, length: usize) -> i32;
        pub(super) fn madvise(address: *mut c_void, length: usize, advice: i32) -> i32;
        pub(super) fn getpagesize() -> i32;
    }
}

impl FileMapping {
    /// **`file` mapped whole, read-only, at its `admitted` length** (its own descriptor, duplicated); an error for a file
    /// that is no longer `admitted` bytes long, an empty file, a length past the address space, a mapping the system
    /// refuses, or a platform without one (Windows: the caller reads in place).
    ///
    /// # Errors
    ///
    /// As above.
    pub fn of(file: &std::fs::File, admitted: u64) -> std::io::Result<Self> {
        let file = file.try_clone()?;
        let now = file.metadata()?.len();
        if now != admitted {
            return Err(std::io::Error::other(format!(
                "a file is {now} bytes, {admitted} when it was admitted"
            )));
        }
        let length = usize::try_from(admitted)
            .map_err(|_| std::io::Error::other("a file past the address space"))?;
        if length == 0 {
            return Err(std::io::Error::other("an empty file maps nothing"));
        }
        Self::map(file, length)
    }

    #[cfg(unix)]
    fn map(file: std::fs::File, length: usize) -> std::io::Result<Self> {
        use std::os::fd::AsRawFd;
        // SAFETY: a fresh shared read-only mapping of a file this value owns a descriptor of, at an address the kernel
        // chooses, touching no existing memory; it is unmapped once, at drop.
        let address = unsafe {
            file_pages::mmap(
                std::ptr::null_mut(),
                length,
                file_pages::PROT_READ,
                file_pages::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if address as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        let Some(address) = std::ptr::NonNull::new(address.cast::<u8>()) else {
            // SAFETY: the mapping just made, `length` bytes, unmapped once and never read.
            unsafe { file_pages::munmap(address, length) };
            return Err(std::io::Error::other("a mapping at address zero"));
        };
        // SAFETY: takes no argument and only returns a value.
        let page = unsafe { file_pages::getpagesize() };
        Ok(Self {
            address,
            length,
            page: usize::try_from(page).unwrap_or(1).max(1),
            file,
        })
    }

    #[cfg(not(unix))]
    fn map(_file: std::fs::File, _length: usize) -> std::io::Result<Self> {
        Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
    }

    /// The mapped length in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.length
    }

    /// Whether the mapping holds no byte (never: an empty file is refused).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// **Whether the file is still the length it was admitted and mapped at** (one `fstat`): a reader asks it once a
    /// batch of copies and refuses a changed file.
    ///
    /// # Errors
    ///
    /// The `fstat`'s own.
    pub fn unchanged(&self) -> std::io::Result<bool> {
        Ok(self.file.metadata()?.len() == self.length as u64)
    }

    /// **Starts bringing `length` bytes from byte `at` into the system's file cache, without waiting for them**: pieces
    /// that lie apart are on their way from the disk at once, where copying them would wait for one page after the other.
    /// Only a hint: a range past the mapping asks for nothing, and what the system does not bring in comes at its copy.
    pub fn will_read(&self, at: u64, length: usize) {
        let Some(start) = usize::try_from(at).ok().filter(|start| {
            start
                .checked_add(length)
                .is_some_and(|end| end <= self.length)
        }) else {
            return;
        };
        let first = start - start % self.page;
        #[cfg(unix)]
        // SAFETY: `first .. start + length` lies within the live mapping (checked above) and begins on a page of it; the
        // advice reads and writes no byte of it.
        unsafe {
            let _only_a_hint = file_pages::madvise(
                self.address.as_ptr().add(first).cast(),
                start + length - first,
                file_pages::MADV_WILLNEED,
            );
        }
        #[cfg(not(unix))]
        let _ = first;
    }

    /// **`into.len()` bytes from byte `at`**, copied out of the mapping.
    ///
    /// # Errors
    ///
    /// A range past the mapping.
    pub fn read(&self, into: &mut [u8], at: u64) -> std::io::Result<()> {
        let start = usize::try_from(at)
            .ok()
            .filter(|start| {
                start
                    .checked_add(into.len())
                    .is_some_and(|end| end <= self.length)
            })
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::UnexpectedEof))?;
        // SAFETY: `start .. start + into.len()` lies within the live mapping (checked above), which nothing writes; the
        // destination is an exclusive borrow that cannot overlap a read-only mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.address.as_ptr().add(start),
                into.as_mut_ptr(),
                into.len(),
            );
        }
        Ok(())
    }
}

impl Drop for FileMapping {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: the mapping `map` made, unmapped once; every copy out of it ended with its borrow of `self`.
        unsafe {
            file_pages::munmap(self.address.as_ptr().cast(), self.length);
        }
    }
}

/// **Bring every page of this process's own memory that was swapped out back into memory, and keep it there**: its private
/// anonymous mappings as they stand now are locked where the process's limit allows, and those that hold something in swap
/// are read back whole. Only hints: what the kernel refuses comes back at its first use, as without this. A page that was
/// never touched takes no memory for it. Memory that the process gives back by unmapping it loses its lock with it. Linux
/// alone; elsewhere it does nothing.
pub fn keep_own_pages() {
    #[cfg(target_os = "linux")]
    {
        let Ok(maps) = std::fs::read_to_string("/proc/self/smaps") else {
            return;
        };
        let own = own_pages(&maps);
        let advise = |range: &OwnPages, advice| {
            // SAFETY: neither advice that is given here changes a byte or a mapping. A range no longer mapped is refused.
            let _only_a_hint = unsafe {
                file_pages::madvise(
                    std::ptr::with_exposed_provenance_mut(range.start),
                    range.length,
                    advice,
                )
            };
        };
        // the reads of all of them are on their way before the first is waited for
        for range in own.iter().filter(|range| range.swapped) {
            advise(range, file_pages::MADV_WILLNEED);
        }
        for range in &own {
            // SAFETY: a lock changes no byte and no mapping, and a range no longer mapped is refused.
            let _only_a_hint = unsafe {
                mlock2(
                    std::ptr::with_exposed_provenance(range.start),
                    range.length,
                    MLOCK_ONFAULT,
                )
            };
            // (a mapping with nothing in swap is left alone: reading it would build page tables for what nobody touched)
            if range.swapped {
                advise(range, MADV_POPULATE_READ);
            }
        }
    }
}

/// `MADV_POPULATE_READ` (Linux 5.14): fault the pages in as reads do, and wait for them.
#[cfg(target_os = "linux")]
const MADV_POPULATE_READ: i32 = 22;
/// `MLOCK_ONFAULT` (Linux 4.4): lock what is in memory now, and the rest as it comes.
#[cfg(target_os = "linux")]
const MLOCK_ONFAULT: i32 = 1;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mlock2(address: *const std::ffi::c_void, length: usize, flags: i32) -> i32;
}

/// A mapping of the process's own memory.
#[cfg(any(target_os = "linux", test))]
#[derive(Debug, PartialEq, Eq)]
struct OwnPages {
    start: usize,
    length: usize,
    /// Whether any page of it is in swap.
    swapped: bool,
}

/// The mappings of a `/proc/<pid>/smaps` text that are private, readable, writable and of no file.
#[cfg(any(target_os = "linux", test))]
fn own_pages(maps: &str) -> Vec<OwnPages> {
    // the head of a mapping: `Some(None)` for one that is not the process's own, `None` for a line that is no head
    let head = |line: &str| {
        let mut words = line.split_ascii_whitespace();
        let (start, end) = words.next()?.split_once('-')?;
        let (kind, _offset, _device, inode) =
            (words.next()?, words.next()?, words.next()?, words.next()?);
        let [start, end] = [start, end].map(|word| usize::from_str_radix(word, 16));
        let (start, end) = (start.ok()?, end.ok()?);
        let own = kind.starts_with("rw") && kind.ends_with('p') && inode == "0" && end > start;
        Some(own.then(|| OwnPages {
            start,
            length: end - start,
            swapped: false,
        }))
    };
    let mut own = Vec::new();
    let mut now = None;
    for line in maps.lines() {
        if let Some(next) = head(line) {
            own.extend(std::mem::replace(&mut now, next));
        } else if let (Some(now), Some(swap)) = (&mut now, line.strip_prefix("Swap:")) {
            now.swapped = swap.trim() != "0 kB";
        }
    }
    own.extend(now);
    own
}

#[cfg(test)]
mod own_page_tests {
    use super::{OwnPages, keep_own_pages, own_pages};

    /// **A process's own pages are its private writable mappings of no file**, each with whether any of it is in swap. A
    /// device's window, a file's and a reserved range are not.
    ///
    /// **Mutation.** Leave out the test of the inode or of the kind: its line is among them. Read `SwapPss:` for `Swap:`, or
    /// give a mapping the figure of the one behind it: the marks move.
    #[test]
    fn own_pages_are_private_writable_and_of_no_file() {
        let maps = "\
aaaae0000000-aaaae3800000 r-xp 00000000 103:02 1234                 /opt/tenta
Swap:                 12 kB
aaaae3a00000-aaaae3b00000 rw-p 03800000 103:02 1234                 /opt/tenta
Swap:                 12 kB
aaaaf0000000-aaaaf0021000 rw-p 00000000 00:00 0                     [heap]
Size:                132 kB
Rss:                 100 kB
Swap:                 32 kB
SwapPss:               0 kB
VmFlags: rd wr mr mw me ac
e00000000000-e10000000000 ---p 00000000 00:00 0
Swap:                  0 kB
f00000000000-f00000400000 rw-p 00000000 00:00 0
Swap:                  0 kB
SwapPss:               4 kB
f10000000000-f10000400000 rw-s 00000000 00:05 77                    /dev/nvidiactl
Swap:                  8 kB
not a line
";
        let own = |start, length, swapped| OwnPages {
            start,
            length,
            swapped,
        };
        let expected = [
            own(0xaaaa_f000_0000, 0x2_1000, true),
            own(0xf000_0000_0000, 0x40_0000, false),
        ];
        assert_eq!(own_pages(maps), expected);
    }

    /// No byte of the process changes.
    #[test]
    fn pages_that_are_kept_have_their_bytes() {
        let bytes: Vec<u8> = (0..1 << 22).map(|at| (at % 251) as u8).collect();
        keep_own_pages();
        let same = |(at, byte): (usize, &u8)| *byte == (at % 251) as u8;
        assert!(bytes.iter().enumerate().all(same));
    }
}
