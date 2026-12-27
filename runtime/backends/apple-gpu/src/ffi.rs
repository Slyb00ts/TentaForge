// =============================================================================
// File: ffi.rs
// Description: The crate's only unsafe boundary: typed Objective-C messages to Metal and Foundation,
//              and the callee half of the Plugin ABI's C boundary.
// Example: let device = ffi::Device::system_default().ok_or(MetalError::NoDevice)?
// =============================================================================
//! Every Objective-C message this crate sends is written once, here, as a safe function with the
//! exact C signature of the method it names. Nothing outside this module sees a raw pointer.
//!
//! **Why no binding crate.** The surface is about forty messages. Declaring the public symbols of
//! `libobjc`, Foundation and Metal costs less review than a dependency tree, and matches how the
//! AMD backend reaches KFD: public interfaces, exact layouts, one reviewed boundary.
//!
//! **Ownership.** [`Object`] holds exactly one retain. Methods whose name begins with `new`, and
//! `MTLCreateSystemDefaultDevice`, return an object the caller owns (+1), taken with
//! [`Object::owned`]. Every other returned object is autoreleased or borrowed, so it is retained
//! with [`Object::retained`] and every function that receives one runs inside a [`Pool`]. Every
//! function that creates a Metal object pushes a pool too, so what Metal autoreleases internally
//! drains here and not in a long-lived worker thread's implicit pool.
//!
//! **Exceptions.** A message an object does not answer raises an Objective-C exception, which
//! cannot unwind through these `extern "C"` frames and aborts the process. Messages newer than the
//! oldest supported systems are therefore asked with `respondsToSelector:` first. Metal's
//! validation layer (`MTL_DEBUG_LAYER=1`, or a run under Xcode) also reports misuse by raising, so
//! under it a defect here aborts instead of returning an error.
//!
//! **Three sections, one boundary.** [`metal`] holds the Objective-C messages and exists only where
//! Metal does (an `aarch64` Apple target with the `apple-gpu` feature). [`plugin_abi`] is the
//! callee half of the Plugin ABI — reading an in-parameter, writing an out-parameter — and compiles
//! everywhere, because the plugin layer does. [`host_pages`] is the server's process allocator
//! ([`crate::host_alloc`]), mapping large blocks on macOS and the system allocator's elsewhere.
#![allow(unsafe_code)]

pub use host_pages::HostAllocator;
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) use metal::*;
pub(crate) use plugin_abi::{
    HostRegion, can_write, read_in, with_graph_requests, with_out_rows, with_out_slice,
    with_out_tokens, with_out_values, write_answers, write_out,
};

/// Typed Objective-C messages to Metal and Foundation.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod metal {

    use std::ffi::{CStr, c_char, c_void};
    use std::ptr::{self, NonNull};

    type RawId = *mut c_void;
    type RawSel = *const c_void;

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> RawId;
        fn sel_registerName(name: *const c_char) -> RawSel;
        fn objc_msgSend();
        fn objc_retain(object: RawId) -> RawId;
        fn objc_release(object: RawId);
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    // libSystem, linked into every macOS process.
    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            length: usize,
            protection: std::ffi::c_int,
            flags: std::ffi::c_int,
            fd: std::ffi::c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, length: usize) -> std::ffi::c_int;
        fn getpagesize() -> std::ffi::c_int;
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_length: *mut usize,
            new: *mut c_void,
            new_length: usize,
        ) -> std::ffi::c_int;
        fn sysctlnametomib(
            name: *const c_char,
            mib: *mut std::ffi::c_int,
            length: *mut usize,
        ) -> std::ffi::c_int;
        fn sysctl(
            mib: *const std::ffi::c_int,
            mib_length: std::ffi::c_uint,
            old: *mut c_void,
            old_length: *mut usize,
            new: *mut c_void,
            new_length: usize,
        ) -> std::ffi::c_int;
        /// This task's port (`mach_task_self()` is a macro over it).
        static mach_task_self_: std::ffi::c_uint;
        fn task_info(
            task: std::ffi::c_uint,
            flavor: std::ffi::c_uint,
            info: *mut std::ffi::c_int,
            count: *mut std::ffi::c_uint,
        ) -> std::ffi::c_int;
        /// A send right to the host's port, which the caller gives back.
        fn mach_host_self() -> std::ffi::c_uint;
        fn mach_port_deallocate(task: std::ffi::c_uint, name: std::ffi::c_uint) -> std::ffi::c_int;
        fn host_statistics64(
            host: std::ffi::c_uint,
            flavor: std::ffi::c_int,
            info: *mut std::ffi::c_int,
            count: *mut std::ffi::c_uint,
        ) -> std::ffi::c_int;
    }

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> RawId;
    }

    // Foundation supplies `NSString`; linking it is what makes `objc_getClass("NSString")` resolve.
    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}

    /// `MTLSize`: three `NSUInteger`s, passed by value.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MtlSize {
        pub(crate) width: usize,
        pub(crate) height: usize,
        pub(crate) depth: usize,
    }

    /// `NSUTF8StringEncoding`.
    const UTF8_ENCODING: usize = 4;
    /// `MTLMathModeSafe`: no reassociation, IEEE semantics for NaN and infinity. `setMathMode:` exists
    /// from macOS 15 and iOS 18; before them the same request is `setFastMathEnabled:NO`.
    const MATH_MODE_SAFE: isize = 0;
    /// `MTLMathFloatingPointFunctionsPrecise`. Since macOS 15 the precision of `exp`, `sin` and the
    /// other library functions is a second option, separate from the math mode, and it defaults to
    /// fast: under the safe mode alone `exp` matched `fast::exp` bit for bit and was up to 29 ULP from
    /// the CPU (TF-P02-074 review). Systems without the option compile precise functions whenever fast
    /// math is off, so asking for it keeps every supported system computing the same functions.
    const FLOATING_POINT_FUNCTIONS_PRECISE: isize = 1;
    /// `MTLResourceStorageModeShared`, default CPU cache mode, default hazard tracking.
    const STORAGE_SHARED: usize = 0;
    /// `MTLCommandBufferStatusCompleted`.
    const STATUS_COMPLETED: usize = 4;
    /// `MTLPipelineOptionArgumentInfo` (`MTLPipelineOptionBindingInfo` since macOS 15, same value).
    const PIPELINE_OPTION_ARGUMENT_INFO: usize = 1;
    /// `MTLBindingTypeBuffer` and `MTLArgumentTypeBuffer`.
    const BINDING_TYPE_BUFFER: usize = 0;

    /// One message's argument list, sent through `objc_msgSend` cast to its exact C signature.
    ///
    /// # Safety
    ///
    /// The implementor of a call site guarantees that `receiver` responds to `selector` with exactly
    /// the argument types of `Self` and the return type `R`. Arm64 has no `_stret` variants, so one
    /// entry point serves every signature.
    trait Arguments {
        unsafe fn send<R>(self, receiver: RawId, selector: RawSel) -> R;
    }

    macro_rules! arguments {
    ($($kind:ident $value:ident),*) => {
        impl<$($kind: Copy),*> Arguments for ($($kind,)*) {
            unsafe fn send<R>(self, receiver: RawId, selector: RawSel) -> R {
                let ($($value,)*) = self;
                // SAFETY: a function pointer to `objc_msgSend` reinterpreted as the C signature of
                // the method; the caller of `send` vouches for that signature.
                let function: unsafe extern "C" fn(RawId, RawSel $(, $kind)*) -> R = unsafe {
                    std::mem::transmute::<unsafe extern "C" fn(), _>(objc_msgSend)
                };
                // SAFETY: as above.
                unsafe { function(receiver, selector $(, $value)*) }
            }
        }
    };
}

    arguments!();
    arguments!(A a);
    arguments!(A a, B b);
    arguments!(A a, B b, C c);
    arguments!(A a, B b, C c, D d);

    fn selector(name: &CStr) -> RawSel {
        // SAFETY: `name` is NUL-terminated; registering a selector has no other precondition.
        unsafe { sel_registerName(name.as_ptr()) }
    }

    /// Sends `name` to `receiver`.
    ///
    /// # Safety
    ///
    /// `receiver` is a live object that answers `name` with exactly `A` and `R`.
    unsafe fn send<A: Arguments, R>(receiver: RawId, name: &CStr, arguments: A) -> R {
        // SAFETY: forwarded from the caller.
        unsafe { arguments.send(receiver, selector(name)) }
    }

    /// **The selectors a dispatch is encoded with, looked up once a process**: the runtime finds a name in its tables at
    /// every ask, five or more a dispatch, an eighth of the host's time encoding a decode pass.
    struct EncodeSelectors {
        barrier: RawSel,
        pipeline: RawSel,
        buffer: RawSel,
        bytes: RawSel,
        used: RawSel,
        groups: RawSel,
        groups_from: RawSel,
    }

    // SAFETY: a registered selector is an address valid for the life of the process, the same on every thread.
    unsafe impl Send for EncodeSelectors {}
    // SAFETY: as above; nothing is written through it.
    unsafe impl Sync for EncodeSelectors {}

    fn encode_selectors() -> &'static EncodeSelectors {
        static NAMES: std::sync::OnceLock<EncodeSelectors> = std::sync::OnceLock::new();
        NAMES.get_or_init(|| EncodeSelectors {
            barrier: selector(c"memoryBarrierWithScope:"),
            pipeline: selector(c"setComputePipelineState:"),
            buffer: selector(c"setBuffer:offset:atIndex:"),
            bytes: selector(c"setBytes:length:atIndex:"),
            used: selector(c"useResource:usage:"),
            groups: selector(c"dispatchThreadgroups:threadsPerThreadgroup:"),
            groups_from: selector(
                c"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
            ),
        })
    }

    /// An autorelease pool for the duration of one operation.
    pub(crate) struct Pool(*mut c_void);

    impl Pool {
        pub(crate) fn push() -> Self {
            // SAFETY: pushing a pool has no precondition; `Drop` pops the same token on this thread.
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            // SAFETY: the token came from `objc_autoreleasePoolPush` on this thread (`Pool` is
            // neither `Send` nor `Sync`, because of its raw pointer), and pools are popped in reverse
            // order because each is a scope.
            unsafe { objc_autoreleasePoolPop(self.0) }
        }
    }

    /// An Objective-C object holding exactly one retain.
    struct Object(NonNull<c_void>);

    impl Object {
        /// Takes ownership of a +1 reference.
        ///
        /// # Safety
        ///
        /// `raw` is null or an object the caller owns one retain of.
        unsafe fn owned(raw: RawId) -> Option<Self> {
            NonNull::new(raw).map(Self)
        }

        /// Retains an autoreleased or borrowed reference.
        ///
        /// # Safety
        ///
        /// `raw` is null or a live object.
        unsafe fn retained(raw: RawId) -> Option<Self> {
            // SAFETY: forwarded from the caller; `objc_retain` returns its argument.
            NonNull::new(raw)
                .map(|object| Self(unsafe { NonNull::new_unchecked(objc_retain(object.as_ptr())) }))
        }

        fn raw(&self) -> RawId {
            self.0.as_ptr()
        }
    }

    impl Drop for Object {
        fn drop(&mut self) {
            // SAFETY: `self` owns one retain, released exactly once.
            unsafe { objc_release(self.raw()) }
        }
    }

    /// A new `NSString` copied from `text`, owned.
    fn string(text: &str) -> Option<Object> {
        let class = class(c"NSString")?;
        // SAFETY: `+[NSString alloc]` answers an uninitialised instance the caller owns; `-initWithBytes:
        // length:encoding:` consumes it and answers an owned string or nil. `text` outlives the call.
        unsafe {
            let allocated: RawId = send(class, c"alloc", ());
            let initialised: RawId = send(
                allocated,
                c"initWithBytes:length:encoding:",
                (text.as_ptr().cast::<c_void>(), text.len(), UTF8_ENCODING),
            );
            Object::owned(initialised)
        }
    }

    /// The UTF-8 contents of an `NSString`. Called inside a [`Pool`].
    fn read_string(object: RawId) -> String {
        if object.is_null() {
            return String::new();
        }
        // SAFETY: `object` is a live `NSString`; `-UTF8String` answers a NUL-terminated buffer valid
        // until the enclosing pool drains, and it is copied before this function returns.
        unsafe {
            let text: *const c_char = send(object, c"UTF8String", ());
            if text.is_null() {
                String::new()
            } else {
                CStr::from_ptr(text).to_string_lossy().into_owned()
            }
        }
    }

    /// The description of an `NSError`, or a fixed text when Metal gave none. Called inside a [`Pool`].
    fn describe_error(error: RawId, fallback: &str) -> String {
        if error.is_null() {
            return fallback.to_owned();
        }
        // SAFETY: `error` is a live `NSError`; `-localizedDescription` answers an autoreleased string.
        let description: RawId = unsafe { send(error, c"localizedDescription", ()) };
        read_string(description)
    }

    /// Whether `object` answers `name`. `respondsToSelector:` is answered by every `NSObject`.
    fn responds(object: RawId, name: &CStr) -> bool {
        // SAFETY: `-respondsToSelector:` takes a `SEL` and answers `BOOL`.
        unsafe { send(object, c"respondsToSelector:", (selector(name),)) }
    }

    fn class(name: &CStr) -> Option<RawId> {
        // SAFETY: `name` is NUL-terminated; a missing class answers null.
        let class = unsafe { objc_getClass(name.as_ptr()) };
        (!class.is_null()).then_some(class)
    }

    /// **Maps `length` bytes of the file `fd` read-only and shared** (the key/value disk tier read in place), its
    /// address, or `None` where the system refuses.
    pub(crate) fn map_shared_read(fd: std::ffi::c_int, length: usize) -> Option<usize> {
        // SAFETY: a fresh mapping at an address the system picks; PROT_READ = 1, MAP_SHARED = 1.
        let at = unsafe { mmap(ptr::null_mut(), length, 1, 1, fd, 0) };
        (at as isize != -1 && !at.is_null()).then_some(at as usize)
    }

    /// **Fresh zero pages, private and anonymous, readable and writable**: pages of their own, never the heap's (a test
    /// that measures what touching memory costs the process). Unmapped when dropped.
    #[cfg(test)]
    pub(crate) struct AnonymousPages {
        at: usize,
        words: usize,
    }

    #[cfg(test)]
    impl AnonymousPages {
        /// `words` words mapped fresh, or `None` where the system refuses.
        pub(crate) fn map(words: usize) -> Option<Self> {
            // SAFETY: a fresh mapping at an address the system picks; PROT_READ | PROT_WRITE = 3, MAP_PRIVATE |
            // MAP_ANON = 0x1002, no file
            let at = unsafe { mmap(ptr::null_mut(), words * 8, 3, 0x1002, -1, 0) };
            (at as isize != -1 && !at.is_null()).then_some(Self {
                at: at as usize,
                words,
            })
        }

        pub(crate) fn words_mut(&mut self) -> &mut [u64] {
            // SAFETY: the mapping is `words` page-aligned words, writable, and borrowed through `self` alone.
            unsafe { std::slice::from_raw_parts_mut(self.at as *mut u64, self.words) }
        }

        /// The mapping's first byte, as a number (a device buffer made over the pages in place).
        pub(crate) const fn address(&self) -> usize {
            self.at
        }

        /// The mapping's bytes.
        pub(crate) fn bytes(&self) -> &[u8] {
            // SAFETY: the mapping is `words * 8` readable bytes, kept until `self` drops; a shared borrow only reads.
            unsafe { std::slice::from_raw_parts(self.at as *const u8, self.words * 8) }
        }

        pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
            // SAFETY: the mapping is `words * 8` writable bytes, borrowed through `self` alone.
            unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.words * 8) }
        }
    }

    #[cfg(test)]
    impl Drop for AnonymousPages {
        fn drop(&mut self) {
            unmap(self.at, self.words * 8);
        }
    }

    /// **The address space of a buffer that grows**: `length` bytes reserved at once, private and anonymous, in one region
    /// of the process's memory. A page is taken only once it is written or made resident. Unmapped when dropped, so the
    /// holder keeps it past every buffer over it.
    pub(crate) struct Reserved {
        at: usize,
        length: usize,
    }

    impl Reserved {
        /// `length` bytes reserved, or `None` where the system refuses.
        pub(crate) fn of(length: usize) -> Option<Self> {
            // SAFETY: a fresh mapping at an address the system picks; PROT_READ | PROT_WRITE = 3, MAP_PRIVATE |
            // MAP_ANON = 0x1002, no file.
            let at = unsafe { mmap(ptr::null_mut(), length, 3, 0x1002, -1, 0) };
            (at as isize != -1 && !at.is_null()).then_some(Self {
                at: at as usize,
                length,
            })
        }

        pub(crate) const fn address(&self) -> usize {
            self.at
        }

        pub(crate) const fn length(&self) -> usize {
            self.length
        }
    }

    impl Drop for Reserved {
        fn drop(&mut self) {
            unmap(self.at, self.length);
        }
    }

    /// Unmaps what [`map_shared_read`] or [`Reserved::of`] mapped.
    pub(crate) fn unmap(at: usize, length: usize) {
        // SAFETY: `at` and `length` are a mapping this process made and no buffer still names.
        unsafe { munmap(at as *mut c_void, length) };
    }

    /// The virtual memory page size of this process.
    pub(crate) fn page_bytes() -> usize {
        // SAFETY: `getpagesize` has no precondition and answers a positive `int`.
        usize::try_from(unsafe { getpagesize() }).expect("a positive page size")
    }

    /// **A string the kernel publishes under `name`**, such as `kern.osrelease`, or `None` where it
    /// publishes none or one longer than 255 bytes or not UTF-8.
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
                ptr::null_mut(),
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

    /// **This process's physical footprint** (`task_info(TASK_VM_INFO)`'s `phys_footprint`, the figure Activity
    /// Monitor and `footprint` show: its dirty and compressed pages, Metal's buffers among them), or `None` where
    /// the kernel refuses the call or answers a record too short to hold the field.
    pub(crate) fn task_phys_footprint() -> Option<u64> {
        /// `TASK_VM_INFO`.
        const FLAVOR: std::ffi::c_uint = 22;
        /// `phys_footprint` is the nineteenth 64-bit word of `task_vm_info` (after `virtual_size`, the
        /// `region_count`/`page_size` pair and sixteen sizes), so the record must hold nineteen words.
        const FOOTPRINT_WORD: usize = 18;
        // 64-bit words keep the record's fields aligned; the kernel counts it in 32-bit units
        let mut record = [0_u64; 96];
        let mut count = (std::mem::size_of_val(&record) / 4) as std::ffi::c_uint;
        // SAFETY: `record` is `count` writable 32-bit units and `count` says so; the kernel writes at most that
        // many and stores how many it wrote; the task port is this process's own, read from libSystem.
        let status = unsafe {
            task_info(
                mach_task_self_,
                FLAVOR,
                record.as_mut_ptr().cast::<std::ffi::c_int>(),
                &raw mut count,
            )
        };
        (status == 0 && count as usize >= (FOOTPRINT_WORD + 1) * 2)
            .then_some(record[FOOTPRINT_WORD])
    }

    /// **The pages the whole system has wired** (`host_statistics64(HOST_VM_INFO64)`'s `wire_count`; no `sysctl` publishes it),
    /// or `None` where the kernel refuses the call.
    pub(crate) fn wired_pages() -> Option<u64> {
        /// `HOST_VM_INFO64`.
        const FLAVOR: std::ffi::c_int = 4;
        /// `wire_count` is the fourth 32-bit word of `vm_statistics64`, after the free, active and inactive pages.
        const WIRED_WORD: usize = 3;
        // 64-bit words keep the record's fields aligned; the kernel counts it in 32-bit units
        let mut record = [0_u64; 64];
        let mut count = (std::mem::size_of_val(&record) / 4) as std::ffi::c_uint;
        // SAFETY: `record` is `count` writable 32-bit units and `count` says so; the kernel writes at most that many and
        // stores how many it wrote; the right to the host's port is given back once, to this process's own task.
        let status = unsafe {
            let host = mach_host_self();
            let status = host_statistics64(
                host,
                FLAVOR,
                record.as_mut_ptr().cast::<std::ffi::c_int>(),
                &raw mut count,
            );
            mach_port_deallocate(mach_task_self_, host);
            status
        };
        // little-endian: the fourth 32-bit word is the upper half of the second 64-bit one
        (status == 0 && count as usize > WIRED_WORD).then_some(record[WIRED_WORD / 2] >> 32)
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
                ptr::null_mut(),
                0,
            )
        };
        // Apple GPUs run little-endian: a 32-bit answer lands in the low half of the zeroed word.
        (status == 0 && (length == 4 || length == 8)).then_some(value)
    }

    /// **A kernel counter's numeric name**, looked up once: `sysctlbyname` resolves the name at every call, which is
    /// most of its cost, and the device's room is read at every decision of its ledger.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct SysctlName {
        mib: [std::ffi::c_int; 8],
        length: usize,
    }

    impl SysctlName {
        /// The numeric name of `name`, or `None` where the kernel does not publish it.
        pub(crate) fn of(name: &CStr) -> Option<Self> {
            let mut mib = [0; 8];
            let mut length = mib.len();
            // SAFETY: `name` is NUL-terminated; `mib` is eight writable integers and `length` says so; the kernel
            // writes at most `length` of them and stores the count it wrote.
            let status =
                unsafe { sysctlnametomib(name.as_ptr(), mib.as_mut_ptr(), &raw mut length) };
            (status == 0 && length <= mib.len()).then_some(Self { mib, length })
        }

        /// The counter's value now, as [`sysctl_unsigned`] reads it by name.
        pub(crate) fn unsigned(&self) -> Option<u64> {
            let mut value = 0_u64;
            let mut length = std::mem::size_of::<u64>();
            // SAFETY: `mib` holds `self.length` initialised integers; `value` is eight writable bytes and `length`
            // says so; the kernel writes at most `length` bytes and stores the length it wrote. No new value is set.
            let status = unsafe {
                sysctl(
                    self.mib.as_ptr(),
                    self.length as std::ffi::c_uint,
                    (&raw mut value).cast::<c_void>(),
                    &raw mut length,
                    ptr::null_mut(),
                    0,
                )
            };
            // Apple GPUs run little-endian: a 32-bit answer lands in the low half of the zeroed word.
            (status == 0 && (length == 4 || length == 8)).then_some(value)
        }
    }

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
        fn IORegistryEntryCreateCFProperty(
            entry: u32,
            key: *const c_void,
            allocator: *const c_void,
            options: u32,
        ) -> *const c_void;
        fn IOObjectRelease(object: u32) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(
            allocator: *const c_void,
            text: *const c_char,
            encoding: u32,
        ) -> *const c_void;
        fn CFNumberGetValue(number: *const c_void, kind: i32, out: *mut c_void) -> u8;
        fn CFRelease(object: *const c_void);
    }

    /// **The number of GPU cores the registry publishes** for the system's GPU (`gpu-core-count` of
    /// its accelerator service), or `None` where it publishes none. Metal does not say.
    pub(crate) fn gpu_core_count() -> Option<u32> {
        /// `kCFStringEncodingUTF8`.
        const CF_UTF8: u32 = 0x0800_0100;
        /// `kCFNumberSInt32Type`.
        const CF_SINT32: i32 = 3;
        // SAFETY: the service name is NUL-terminated; a missing service answers 0, which is not
        // released; the matching dictionary is consumed by the call. The key is a CF string made and
        // released here; the property, when present, is a CF object this function owns and releases
        // after reading a 32-bit number from it (a non-number answers 0 from `CFNumberGetValue`).
        unsafe {
            let service =
                IOServiceGetMatchingService(0, IOServiceMatching(c"AGXAccelerator".as_ptr()));
            if service == 0 {
                return None;
            }
            let key = CFStringCreateWithCString(ptr::null(), c"gpu-core-count".as_ptr(), CF_UTF8);
            let property = if key.is_null() {
                ptr::null()
            } else {
                IORegistryEntryCreateCFProperty(service, key, ptr::null(), 0)
            };
            let mut count = 0_i32;
            let read = !property.is_null()
                && CFNumberGetValue(property, CF_SINT32, (&raw mut count).cast::<c_void>()) != 0;
            if !property.is_null() {
                CFRelease(property);
            }
            if !key.is_null() {
                CFRelease(key);
            }
            IOObjectRelease(service);
            u32::try_from(count).ok().filter(|count| read && *count > 0)
        }
    }

    /// `id<MTLDevice>`.
    pub(crate) struct MtlDevice(Object);

    // SAFETY: Metal documents `MTLDevice`, `MTLCommandQueue`, `MTLLibrary` and
    // `MTLComputePipelineState` as safe to use from any thread. (`MtlFunction` is neither `Send` nor
    // `Sync`: it lives only while a pipeline is made.)
    unsafe impl Send for MtlDevice {}
    // SAFETY: as above.
    unsafe impl Sync for MtlDevice {}

    impl MtlDevice {
        pub(crate) fn system_default() -> Option<Self> {
            let _pool = Pool::push();
            // SAFETY: the Create rule: the caller owns the answered device, or it is nil.
            unsafe { Object::owned(MTLCreateSystemDefaultDevice()) }.map(Self)
        }

        pub(crate) fn name(&self) -> String {
            let _pool = Pool::push();
            // SAFETY: `-[MTLDevice name]` answers an `NSString` valid inside the pool.
            read_string(unsafe { send(self.0.raw(), c"name", ()) })
        }

        pub(crate) fn registry_id(&self) -> u64 {
            // SAFETY: `-[MTLDevice registryID]` answers `uint64_t`.
            unsafe { send(self.0.raw(), c"registryID", ()) }
        }

        pub(crate) fn has_unified_memory(&self) -> bool {
            // SAFETY: `-[MTLDevice hasUnifiedMemory]` answers `BOOL`, which is C `bool` on arm64.
            unsafe { send(self.0.raw(), c"hasUnifiedMemory", ()) }
        }

        pub(crate) fn recommended_working_set_bytes(&self) -> u64 {
            // SAFETY: `-[MTLDevice recommendedMaxWorkingSetSize]` answers `uint64_t`.
            unsafe { send(self.0.raw(), c"recommendedMaxWorkingSetSize", ()) }
        }

        pub(crate) fn current_allocated_bytes(&self) -> usize {
            // SAFETY: `-[MTLDevice currentAllocatedSize]` answers `NSUInteger`.
            unsafe { send(self.0.raw(), c"currentAllocatedSize", ()) }
        }

        pub(crate) fn max_buffer_bytes(&self) -> usize {
            // SAFETY: `-[MTLDevice maxBufferLength]` answers `NSUInteger`.
            unsafe { send(self.0.raw(), c"maxBufferLength", ()) }
        }

        pub(crate) fn max_threadgroup_memory_bytes(&self) -> usize {
            // SAFETY: `-[MTLDevice maxThreadgroupMemoryLength]` answers `NSUInteger`.
            unsafe { send(self.0.raw(), c"maxThreadgroupMemoryLength", ()) }
        }

        /// `family` is an `MTLGPUFamily` raw value.
        pub(crate) fn supports_family(&self, family: isize) -> bool {
            // SAFETY: `-[MTLDevice supportsFamily:]` takes `NSInteger` and answers `BOOL`.
            unsafe { send(self.0.raw(), c"supportsFamily:", (family,)) }
        }

        pub(crate) fn new_queue(&self) -> Option<MtlQueue> {
            let _pool = Pool::push();
            // SAFETY: a `new` method: the caller owns the answered queue, or it is nil.
            unsafe { Object::owned(send(self.0.raw(), c"newCommandQueue", ())) }.map(MtlQueue)
        }

        /// A shared-storage buffer over `length` bytes at `at` (page-aligned, memory the caller owns and frees after the
        /// buffer: no copy, no deallocator).
        pub(crate) fn new_no_copy_buffer(&self, at: usize, length: usize) -> Option<MtlBuffer> {
            let _pool = Pool::push();
            // SAFETY: `-newBufferWithBytesNoCopy:length:options:deallocator:` takes a pointer, two `NSUInteger`s and a
            // block (nil: the caller frees the memory after the buffer); it answers an owned buffer or nil.
            unsafe {
                Object::owned(send(
                    self.0.raw(),
                    c"newBufferWithBytesNoCopy:length:options:deallocator:",
                    (
                        at as *mut c_void,
                        length,
                        STORAGE_SHARED,
                        ptr::null_mut::<c_void>(),
                    ),
                ))
            }
            .map(MtlBuffer)
        }

        /// A shared-storage buffer of `bytes`, zero-filled by Metal.
        pub(crate) fn new_shared_buffer(&self, bytes: usize) -> Option<MtlBuffer> {
            let _pool = Pool::push();
            // SAFETY: `-newBufferWithLength:options:` takes two `NSUInteger`s and answers an owned
            // buffer or nil.
            unsafe {
                Object::owned(send(
                    self.0.raw(),
                    c"newBufferWithLength:options:",
                    (bytes, STORAGE_SHARED),
                ))
            }
            .map(MtlBuffer)
        }

        /// Compiles Metal Shading Language source with `MTLMathModeSafe` and, where the option exists,
        /// precise library functions; before macOS 15 / iOS 18, with fast math off.
        /// `language` is an `MTLLanguageVersion`; none is the default of the system the binary was linked for.
        pub(crate) fn new_library(
            &self,
            source: &str,
            language: Option<usize>,
        ) -> Result<MtlLibrary, String> {
            let _pool = Pool::push();
            let text =
                string(source).ok_or_else(|| "the source is not a valid NSString".to_owned())?;
            let options_class = class(c"MTLCompileOptions")
                .ok_or_else(|| "MTLCompileOptions is missing".to_owned())?;
            // SAFETY: `+new` answers an owned instance; `-setMathMode:` takes `NSInteger`.
            let options = unsafe { Object::owned(send(options_class, c"new", ())) }
                .ok_or_else(|| "MTLCompileOptions could not be created".to_owned())?;
            if responds(options.raw(), c"setMathMode:") {
                // SAFETY: answered, as just asked; takes `MTLMathMode`, an `NSInteger`.
                unsafe { send::<_, ()>(options.raw(), c"setMathMode:", (MATH_MODE_SAFE,)) };
                if responds(options.raw(), c"setMathFloatingPointFunctions:") {
                    // SAFETY: answered, as just asked; takes `MTLMathFloatingPointFunctions`, an
                    // `NSInteger`.
                    unsafe {
                        send::<_, ()>(
                            options.raw(),
                            c"setMathFloatingPointFunctions:",
                            (FLOATING_POINT_FUNCTIONS_PRECISE,),
                        )
                    };
                }
            } else {
                // SAFETY: `-setFastMathEnabled:` takes `BOOL` on every system that lacks `setMathMode:`.
                unsafe { send::<_, ()>(options.raw(), c"setFastMathEnabled:", (false,)) };
            }
            if let Some(language) = language {
                // SAFETY: `-setLanguageVersion:` takes an `NSUInteger`, on every system this backend opens. The compiler
                // refuses a version it does not know, in the error below.
                unsafe { send::<_, ()>(options.raw(), c"setLanguageVersion:", (language,)) };
            }
            let mut error: RawId = ptr::null_mut();
            // SAFETY: `-newLibraryWithSource:options:error:` answers an owned library or nil and, on
            // nil, an autoreleased `NSError` through the out pointer, read inside this pool.
            let library = unsafe {
                Object::owned(send(
                    self.0.raw(),
                    c"newLibraryWithSource:options:error:",
                    (text.raw(), options.raw(), &raw mut error),
                ))
            };
            library
                .map(MtlLibrary)
                .ok_or_else(|| describe_error(error, "the library did not compile"))
        }

        /// A pipeline for `function`, and the data size of every buffer argument it declares, by
        /// index, read from the compiler's reflection: what lets a dispatch be refused when the
        /// parameter bytes it copies are not its kernel's parameter struct exactly.
        pub(crate) fn new_pipeline(
            &self,
            function: &MtlFunction,
        ) -> Result<(MtlPipeline, Vec<(usize, usize)>), String> {
            let _pool = Pool::push();
            let mut error: RawId = ptr::null_mut();
            let mut reflection: RawId = ptr::null_mut();
            // SAFETY: `-newComputePipelineStateWithFunction:options:reflection:error:` takes the
            // function, an `MTLPipelineOption` (`NSUInteger`; argument information is 1) and two
            // out-pointers; it answers an owned pipeline or nil, with an autoreleased reflection and
            // error read inside this pool.
            let pipeline = unsafe {
                Object::owned(send(
                    self.0.raw(),
                    c"newComputePipelineStateWithFunction:options:reflection:error:",
                    (
                        function.0.raw(),
                        PIPELINE_OPTION_ARGUMENT_INFO,
                        &raw mut reflection,
                        &raw mut error,
                    ),
                ))
            }
            .map(MtlPipeline)
            .ok_or_else(|| describe_error(error, "the pipeline was not created"))?;
            let mut buffers = Vec::new();
            if !reflection.is_null() {
                // `bindings` from macOS 13 / iOS 16, `arguments` before; both are arrays of objects
                // answering `type`, `index` and, for a buffer, `bufferDataSize`.
                let list_name = if responds(reflection, c"bindings") {
                    c"bindings"
                } else {
                    c"arguments"
                };
                // SAFETY: the reflection answers the chosen accessor with an `NSArray`; `count`
                // answers `NSUInteger` and `objectAtIndex:` an element for every index below it.
                // Each element answers `type` (an `NSInteger`/`NSUInteger` enumeration whose buffer
                // case is 0), `index` (`NSUInteger`) and, for a buffer, `bufferDataSize`
                // (`NSUInteger`).
                unsafe {
                    let list: RawId = send(reflection, list_name, ());
                    if !list.is_null() {
                        let count: usize = send(list, c"count", ());
                        for at in 0..count {
                            let binding: RawId = send(list, c"objectAtIndex:", (at,));
                            let kind: usize = send(binding, c"type", ());
                            if kind == BINDING_TYPE_BUFFER {
                                let index: usize = send(binding, c"index", ());
                                let size: usize = send(binding, c"bufferDataSize", ());
                                buffers.push((index, size));
                            }
                        }
                    }
                }
            }
            Ok((pipeline, buffers))
        }
    }

    /// `id<MTLCommandQueue>`.
    pub(crate) struct MtlQueue(Object);

    /// **`id<MTLSharedEvent>`**: a value the host sets and a command buffer waits for ([`MtlBatch::flush_behind`]). A
    /// command buffer that waits on it does not retain it: its owner keeps it until every such buffer completed.
    pub(crate) struct MtlSharedEvent(Object);

    // SAFETY: a shared event is made to be signalled from any thread; the handle is owned, its messages take no lock.
    unsafe impl Send for MtlSharedEvent {}
    // SAFETY: as above; `signaledValue` and its setter are thread-safe by the event's contract.
    unsafe impl Sync for MtlSharedEvent {}

    impl MtlSharedEvent {
        /// Sets the event's value: every command buffer waiting for at most `value` goes on.
        pub(crate) fn signal(&self, value: u64) {
            // SAFETY: a shared event's `signaledValue` setter takes a `uint64_t` and answers nothing.
            unsafe { send::<_, ()>(self.0.raw(), c"setSignaledValue:", (value,)) };
        }

        /// The event's value now.
        pub(crate) fn signaled(&self) -> u64 {
            // SAFETY: the getter takes no argument and answers a `uint64_t`.
            unsafe { send(self.0.raw(), c"signaledValue", ()) }
        }
    }

    // SAFETY: see `Device`.
    unsafe impl Send for MtlQueue {}
    // SAFETY: see `Device`.
    unsafe impl Sync for MtlQueue {}

    /// **`id<MTLResidencySet>`: the device's buffers kept resident between passes** (macOS 15 / iOS 18), as MLX's
    /// allocator keeps its own (`mlx/backend/metal/resident.cpp`): every buffer is added as it is made and removed as it
    /// drops, both committed together (`Self::commit_pending`) before the next command buffer opens, before the next
    /// buffer is made (so a dropped buffer's pages leave the device's count before the room is read) and as the device's
    /// opening closes, its residency requested again after an addition, and the
    /// set attached to every queue of the device ([`MtlQueue::add_residency_set`]). Without it the first command buffer
    /// after the device rested maps the whole footprint again (`evidence/TF-P02-140/apple-gpu-keep-warm-20261212.md`).
    /// The set holds at most `capacity` bytes (the device's recommended working set); a buffer past it is left out.
    pub(crate) struct MtlResidencySet {
        set: Object,
        capacity: u64,
        /// What is not yet committed and the bytes the set holds; every message to the set is sent under it.
        held: std::sync::Mutex<Held>,
    }

    /// A [`MtlResidencySet`]'s changes not yet committed, the bytes it holds and the device's live openings.
    #[derive(Default)]
    struct Held {
        added: bool,
        /// The retains of the allocations removed since the last commit: kept until the commit that carries their
        /// removal, so the set never names a freed buffer (whether or not the set retains what it holds).
        leaving: Vec<Object>,
        bytes: u64,
        /// The openings of the device that use the set ([`MtlResidencySet::opened`]); with none, a removal is committed
        /// at once, since no command buffer or allocation will commit it.
        openings: usize,
    }

    // SAFETY: the set is changed only under `held`, which orders every message to it; Metal's residency set is safe to
    // commit and attach from any thread.
    unsafe impl Send for MtlResidencySet {}
    // SAFETY: as above.
    unsafe impl Sync for MtlResidencySet {}

    /// One buffer's place in a [`MtlResidencySet`]: removed when it drops, the removal committed with the set's next
    /// changes ([`MtlResidencySet::commit_pending`]). It holds its own retain of the buffer, so the buffer outlives its
    /// place in the set whatever order the two drop in.
    pub(crate) struct ResidentEntry {
        set: std::sync::Arc<MtlResidencySet>,
        /// `None` only once dropped (the retain moved to the set's [`Held::leaving`]).
        allocation: Option<Object>,
        bytes: u64,
    }

    // SAFETY: the entry's only message, its removal, is sent under the set's lock; the retain it holds is of a buffer,
    // which is thread-safe (`MtlBuffer`).
    unsafe impl Send for ResidentEntry {}
    // SAFETY: as above; a shared entry answers nothing.
    unsafe impl Sync for ResidentEntry {}

    /// The allocations `MTLResidencySetDescriptor`'s initial capacity names: what a served model's buffers come to.
    const RESIDENCY_INITIAL_ALLOCATIONS: usize = 1024;

    impl MtlDevice {
        /// A residency set of this device holding at most `capacity` bytes, or `None` where the system has none.
        pub(crate) fn new_residency_set(&self, capacity: u64) -> Option<MtlResidencySet> {
            let _pool = Pool::push();
            if !responds(self.0.raw(), c"newResidencySetWithDescriptor:error:") {
                return None;
            }
            let descriptor_class = class(c"MTLResidencySetDescriptor")?;
            // SAFETY: `+new` answers an owned descriptor; `-setInitialCapacity:` takes `NSUInteger`.
            let descriptor = unsafe { Object::owned(send(descriptor_class, c"new", ())) }?;
            // SAFETY: as above.
            unsafe {
                send::<_, ()>(
                    descriptor.raw(),
                    c"setInitialCapacity:",
                    (RESIDENCY_INITIAL_ALLOCATIONS,),
                );
            }
            let mut error: RawId = ptr::null_mut();
            // SAFETY: answered, as just asked; takes the descriptor and an error out-pointer and answers an owned set or
            // nil (the autoreleased error then drains with the pool).
            let set = unsafe {
                Object::owned(send(
                    self.0.raw(),
                    c"newResidencySetWithDescriptor:error:",
                    (descriptor.raw(), &raw mut error),
                ))
            }?;
            Some(MtlResidencySet {
                set,
                capacity,
                held: std::sync::Mutex::new(Held::default()),
            })
        }
    }

    impl MtlQueue {
        /// **Attaches `set` to the queue**: every command buffer of the queue keeps the set's allocations resident.
        /// Answers whether the queue took it (a system without residency sets does not).
        pub(crate) fn add_residency_set(&self, set: &MtlResidencySet) -> bool {
            if !responds(self.0.raw(), c"addResidencySet:") {
                return false;
            }
            let _held = set.held();
            // SAFETY: answered, as just asked; takes an `id<MTLResidencySet>` and answers nothing. Sent under the set's
            // lock, as every message that reaches the set.
            unsafe { send::<_, ()>(self.0.raw(), c"addResidencySet:", (set.set.raw(),)) };
            true
        }
    }

    impl MtlResidencySet {
        fn held(&self) -> std::sync::MutexGuard<'_, Held> {
            self.held
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        /// **Adds `buffer` to the set** (committed at the next [`Self::commit_pending`]); `None`, and nothing added,
        /// where the set would pass its capacity.
        pub(crate) fn add(
            self: &std::sync::Arc<Self>,
            buffer: &MtlBuffer,
        ) -> Option<ResidentEntry> {
            let bytes = buffer.allocated_bytes() as u64;
            let mut held = self.held();
            if held.bytes.saturating_add(bytes) > self.capacity {
                return None;
            }
            // SAFETY: the buffer is live; this takes one more retain of it, released by the entry.
            let allocation = unsafe { Object::retained(buffer.0.raw()) }?;
            // SAFETY: `-addAllocation:` takes an `id<MTLAllocation>` (a buffer is one) and answers nothing.
            unsafe { send::<_, ()>(self.set.raw(), c"addAllocation:", (allocation.raw(),)) };
            held.added = true;
            held.bytes += bytes;
            Some(ResidentEntry {
                set: std::sync::Arc::clone(self),
                allocation: Some(allocation),
                bytes,
            })
        }

        /// **Commits the additions and removals since the last commit, and requests the set's residency again after an
        /// addition**; nothing where none is pending. Called before a command buffer opens and as an opening of the device
        /// closes ([`Self::closed`]).
        pub(crate) fn commit_pending(&self) {
            let leaving = {
                let mut held = self.held();
                if !held.added && held.leaving.is_empty() {
                    return;
                }
                let request = held.added;
                self.commit_locked(&mut held, request)
            };
            drop(leaving);
        }

        /// **Commits the set's changes where a removal is among them**, its residency requested at the next
        /// [`Self::commit_pending`]: before a buffer is made, so a dropped buffer's pages leave the device's count
        /// before the room is read, while a burst of new buffers commits nothing.
        pub(crate) fn commit_removals(&self) {
            let leaving = {
                let mut held = self.held();
                if held.leaving.is_empty() {
                    return;
                }
                self.commit_locked(&mut held, false)
            };
            drop(leaving);
        }

        /// The set committed (its residency requested where `request`), under its lock: answers the retains of the
        /// removed allocations the commit carried, released by the caller once the lock is left.
        fn commit_locked(&self, held: &mut Held, request: bool) -> Vec<Object> {
            let _pool = Pool::push();
            // SAFETY: `-commit` and `-requestResidency` take no arguments and answer nothing.
            unsafe {
                send::<_, ()>(self.set.raw(), c"commit", ());
                if request {
                    send::<_, ()>(self.set.raw(), c"requestResidency", ());
                }
            }
            if request {
                held.added = false;
            }
            std::mem::take(&mut held.leaving)
        }

        /// **An opening of the device that uses the set begins**: while one is open, a removal waits for the set's next
        /// commit.
        pub(crate) fn opened(&self) {
            self.held().openings += 1;
        }

        /// **An opening of the device closes**: what it left pending is committed, and with no opening left a later
        /// removal commits at once.
        pub(crate) fn closed(&self) {
            {
                let mut held = self.held();
                held.openings = held.openings.saturating_sub(1);
            }
            self.commit_pending();
        }

        /// **Requests the set's residency again** (the keep-warm's tick, `crate::keep_warm`): what the system let go while
        /// the device rested is made resident before the next real work.
        pub(crate) fn request_residency(&self) {
            let _held = self.held();
            let _pool = Pool::push();
            // SAFETY: `-requestResidency` takes no arguments and answers nothing.
            unsafe { send::<_, ()>(self.set.raw(), c"requestResidency", ()) };
        }
    }

    impl Drop for ResidentEntry {
        fn drop(&mut self) {
            let Some(allocation) = self.allocation.take() else {
                return;
            };
            let leaving = {
                let mut held = self.set.held();
                let _pool = Pool::push();
                // SAFETY: `-removeAllocation:` takes an allocation of the set and answers nothing. The removal is
                // committed with the set's next changes, not one commit a buffer, and the entry's retain is kept until
                // then.
                unsafe {
                    send::<_, ()>(
                        self.set.set.raw(),
                        c"removeAllocation:",
                        (allocation.raw(),),
                    );
                }
                held.leaving.push(allocation);
                held.bytes = held.bytes.saturating_sub(self.bytes);
                // no opening left to commit it: now
                (held.openings == 0).then(|| self.set.commit_locked(&mut held, false))
            };
            drop(leaving);
        }
    }

    /// `id<MTLBuffer>` in shared storage.
    pub(crate) struct MtlBuffer(Object);

    // SAFETY: the object is thread-safe (`Device`); its contents are reached only through the safe
    // layer's `&`/`&mut` borrows, which Rust already orders across threads.
    unsafe impl Send for MtlBuffer {}
    // SAFETY: as above.
    unsafe impl Sync for MtlBuffer {}

    impl MtlBuffer {
        pub(crate) fn length(&self) -> usize {
            // SAFETY: `-[MTLBuffer length]` answers `NSUInteger`.
            unsafe { send(self.0.raw(), c"length", ()) }
        }

        pub(crate) fn allocated_bytes(&self) -> usize {
            // SAFETY: `-[MTLResource allocatedSize]` answers `NSUInteger`.
            unsafe { send(self.0.raw(), c"allocatedSize", ()) }
        }

        /// **The buffer's address on the device** (`-[MTLBuffer gpuAddress]`, Metal 3), or `None` on a system that has
        /// none: what a kernel reading a table of the pass's places takes for this buffer.
        pub(crate) fn gpu_address(&self) -> Option<u64> {
            if !responds(self.0.raw(), c"gpuAddress") {
                return None;
            }
            // SAFETY: answered, as just asked; `-[MTLBuffer gpuAddress]` answers `uint64_t`.
            Some(unsafe { send::<_, u64>(self.0.raw(), c"gpuAddress", ()) })
        }

        pub(crate) fn contents(&self) -> &[u8] {
            // SAFETY: a shared-storage buffer's contents are `length` bytes valid for the buffer's
            // lifetime. A kernel writes them only while the safe layer holds `&mut` of the owner, so
            // no `&[u8]` exists while the device writes.
            unsafe { std::slice::from_raw_parts(self.base(), self.length()) }
        }

        pub(crate) fn contents_mut(&mut self) -> &mut [u8] {
            // SAFETY: as above, and `&mut self` excludes every other view.
            unsafe { std::slice::from_raw_parts_mut(self.base(), self.length()) }
        }

        fn base(&self) -> *mut u8 {
            // SAFETY: `-[MTLBuffer contents]` answers the CPU address of shared storage, non-null for
            // a buffer whose length is nonzero, which the safe layer requires.
            unsafe { send::<_, *mut c_void>(self.0.raw(), c"contents", ()) }.cast()
        }

        /// **A second retain of this buffer's shared storage, `len` bytes of it**, for the pool's host copy
        /// thread (`crate::pool_copies`): it keeps the memory alive while the thread holds it.
        pub(crate) fn shared_memory(&self, len: usize) -> SharedMemory {
            // SAFETY: `self` is a live buffer, so a retain of it is.
            let object = unsafe { Object::retained(self.0.raw()) }
                .unwrap_or_else(|| unreachable!("a live buffer is not nil"));
            let buffer = Self(object);
            SharedMemory {
                len: len.min(buffer.length()),
                buffer,
            }
        }
    }

    /// **A shared-storage buffer as the pool's host copy thread reaches it** (`crate::pool_copies`): a retain of the
    /// buffer and the bytes of it the pool reads. Every access names a range and is bounds-checked here.
    ///
    /// **The rule that makes the raw access sound** (the pool's job table, `tenta_pool_runtime::CardJobs`): a job's
    /// copies name card blocks no pass writes and no other job touches while the job is pending (a spill reads blocks
    /// below the asking seat's keep tail, a fill writes blocks no row names until its commit), and every re-cut, map or
    /// unmap of the buffers waits for every job touching them first (`order_before_block_moves`). So no other `&`/`&mut`
    /// of the bytes a range names exists while the thread holds it.
    ///
    /// A load's arena is reached the same way (`crate::load_check`): a write fills a range no write named before, and only then
    /// hands it to the threads that read it; nothing else reads or writes the arena until they are joined.
    pub(crate) struct SharedMemory {
        buffer: MtlBuffer,
        len: usize,
    }

    impl SharedMemory {
        /// The bytes reached.
        pub(crate) const fn len(&self) -> usize {
            self.len
        }

        /// `bytes` from `offset`, or `None` past the end.
        fn range(&self, offset: usize, bytes: usize) -> Option<*mut u8> {
            let end = offset.checked_add(bytes)?;
            // SAFETY: `offset <= end <= len <= length`, inside the buffer's contents.
            (end <= self.len).then(|| unsafe { self.buffer.base().add(offset) })
        }

        /// **Copies `bytes` from `src` at `from` to this memory at `to`** (a `memmove`: the two may be one buffer and
        /// overlap); `false` with nothing copied for a range past either end.
        pub(crate) fn copy_from(&self, to: usize, src: &Self, from: usize, bytes: usize) -> bool {
            let (Some(dst), Some(source)) = (self.range(to, bytes), src.range(from, bytes)) else {
                return false;
            };
            // SAFETY: both ranges are inside live shared storage (checked above) and no other view of them exists
            // while a job holds them (the type's rule); `copy` is a `memmove`.
            unsafe { std::ptr::copy(source, dst, bytes) };
            true
        }

        /// **Lends `bytes` from `offset` to `read`**; `None` for a range past the end.
        pub(crate) fn read_with<T>(
            &self,
            offset: usize,
            bytes: usize,
            read: impl FnOnce(&[u8]) -> T,
        ) -> Option<T> {
            let at = self.range(offset, bytes)?;
            // SAFETY: inside live shared storage; nothing writes the range while a job holds it (the type's rule).
            Some(read(unsafe { std::slice::from_raw_parts(at, bytes) }))
        }

        /// **Lends `bytes` from `offset` to `write`**; `None` for a range past the end.
        pub(crate) fn write_with<T>(
            &self,
            offset: usize,
            bytes: usize,
            write: impl FnOnce(&mut [u8]) -> T,
        ) -> Option<T> {
            let at = self.range(offset, bytes)?;
            // SAFETY: inside live shared storage; no other view of the range exists while a job holds it (the type's
            // rule).
            Some(write(unsafe { std::slice::from_raw_parts_mut(at, bytes) }))
        }
    }

    impl crate::load_check::ArenaBytes for SharedMemory {
        fn lend(&self, at: usize, length: usize, read: &mut dyn FnMut(&[u8])) -> bool {
            self.read_with(at, length, read).is_some()
        }

        fn fill(&self, at: usize, length: usize, write: &mut dyn FnMut(&mut [u8])) -> bool {
            self.write_with(at, length, write).is_some()
        }
    }

    /// `id<MTLLibrary>`.
    pub(crate) struct MtlLibrary(Object);

    // SAFETY: see `Device`.
    unsafe impl Send for MtlLibrary {}
    // SAFETY: see `Device`.
    unsafe impl Sync for MtlLibrary {}

    impl MtlLibrary {
        pub(crate) fn function(&self, name: &str) -> Option<MtlFunction> {
            let _pool = Pool::push();
            let name = string(name)?;
            // SAFETY: `-newFunctionWithName:` answers an owned function or nil.
            unsafe { Object::owned(send(self.0.raw(), c"newFunctionWithName:", (name.raw(),))) }
                .map(MtlFunction)
        }
    }

    /// `MTLDataTypeUInt`.
    const DATA_TYPE_UINT: usize = 33;

    impl MtlLibrary {
        /// `name` with its function constants set, constant `k` to `constants[k]` (each a `uint`):
        /// the compiler builds the function for those values.
        pub(crate) fn function_with(
            &self,
            name: &str,
            constants: &[u32],
        ) -> Result<MtlFunction, String> {
            let _pool = Pool::push();
            let text = string(name).ok_or_else(|| "the name is not a valid NSString".to_owned())?;
            let values_class = class(c"MTLFunctionConstantValues")
                .ok_or_else(|| "MTLFunctionConstantValues is missing".to_owned())?;
            // SAFETY: `+new` answers an owned instance.
            let values = unsafe { Object::owned(send(values_class, c"new", ())) }
                .ok_or_else(|| "MTLFunctionConstantValues could not be created".to_owned())?;
            for (index, value) in constants.iter().enumerate() {
                // SAFETY: `-setConstantValue:type:atIndex:` takes a pointer to the value, which it
                // copies during the call, an `MTLDataType` and an index, both `NSUInteger`.
                unsafe {
                    send::<_, ()>(
                        values.raw(),
                        c"setConstantValue:type:atIndex:",
                        (ptr::from_ref(value).cast::<c_void>(), DATA_TYPE_UINT, index),
                    )
                };
            }
            let mut error: RawId = ptr::null_mut();
            // SAFETY: `-newFunctionWithName:constantValues:error:` answers an owned function or nil
            // and, on nil, an autoreleased `NSError` through the out pointer, read inside this pool.
            let function = unsafe {
                Object::owned(send(
                    self.0.raw(),
                    c"newFunctionWithName:constantValues:error:",
                    (text.raw(), values.raw(), &raw mut error),
                ))
            };
            function
                .map(MtlFunction)
                .ok_or_else(|| describe_error(error, "the function was not specialised"))
        }
    }

    /// `id<MTLFunction>`.
    pub(crate) struct MtlFunction(Object);

    impl MtlFunction {
        /// Whether the function declares function constants (`-functionConstantsDictionary` is not empty): such a
        /// function builds a pipeline only once specialised ([`MtlLibrary::function_with`]).
        pub(crate) fn has_constants(&self) -> bool {
            let _pool = Pool::push();
            // SAFETY: `-functionConstantsDictionary` answers an autoreleased `NSDictionary`, read inside this pool.
            let constants: RawId =
                unsafe { send(self.0.raw(), c"functionConstantsDictionary", ()) };
            // SAFETY: `-count` answers `NSUInteger`; a nil dictionary answers zero.
            !constants.is_null() && unsafe { send::<_, usize>(constants, c"count", ()) } > 0
        }
    }

    /// `id<MTLComputePipelineState>`.
    pub(crate) struct MtlPipeline(Object);

    // SAFETY: see `Device`.
    unsafe impl Send for MtlPipeline {}
    // SAFETY: see `Device`.
    unsafe impl Sync for MtlPipeline {}

    impl MtlPipeline {
        pub(crate) fn max_threads_per_threadgroup(&self) -> usize {
            // SAFETY: `-maxTotalThreadsPerThreadgroup` answers `NSUInteger`.
            unsafe { send(self.0.raw(), c"maxTotalThreadsPerThreadgroup", ()) }
        }

        pub(crate) fn thread_execution_width(&self) -> usize {
            // SAFETY: `-threadExecutionWidth` answers `NSUInteger`.
            unsafe { send(self.0.raw(), c"threadExecutionWidth", ()) }
        }
    }

    /// One argument of a dispatch, already validated by the safe layer.
    pub(crate) enum Argument<'a> {
        /// A buffer bound at a byte offset the safe layer checked against its length.
        Buffer(&'a MtlBuffer, usize),
        Bytes(&'a [u8]),
    }

    /// One validated dispatch: a pipeline, its arguments at indices `0..`, and its geometry.
    pub(crate) struct Encoded<'a> {
        pub(crate) pipeline: &'a MtlPipeline,
        pub(crate) arguments: Vec<Argument<'a>>,
        /// **Buffers the kernel reaches by their addresses alone** (a table of the pass's places), each with whether it
        /// writes them: marked used by the dispatch (`useResource:usage:`), so they are resident and ordered.
        pub(crate) used: Vec<(&'a MtlBuffer, bool)>,
        pub(crate) threadgroups: MtlSize,
        /// **A grid the device wrote**: three words at a byte of a buffer, read when the dispatch starts, in place of
        /// `threadgroups`.
        pub(crate) grid: Option<(&'a MtlBuffer, usize)>,
        pub(crate) threads_per_threadgroup: MtlSize,
    }

    /// What a completed command buffer reports.
    pub(crate) struct MtlCompletion {
        pub(crate) gpu_seconds: f64,
        /// The device's own span of each command buffer, in commit order (what a batch's `flush`
        /// cut it into): the stage times a diagnostic reads.
        pub(crate) spans: Vec<f64>,
    }

    impl MtlQueue {
        /// Encodes `dispatches` in order into one serial compute encoder, commits, and waits.
        ///
        /// The command buffer does not retain its resources: every buffer and pipeline is borrowed by
        /// `dispatches` for the whole call, which returns only after the GPU finished with them.
        pub(crate) fn run(&self, dispatches: &[Encoded<'_>]) -> Result<MtlCompletion, String> {
            let mut batch = self.begin(false)?;
            for dispatch in dispatches {
                batch.encode(dispatch, true);
            }
            batch.finish()
        }

        /// A command buffer that does not retain its resources, with one serial compute encoder
        /// open on it. The caller keeps every resource it encodes alive until [`MtlBatch::finish`]
        /// returns or the batch drops, which waits for the GPU.
        pub(crate) fn begin(&self, concurrent: bool) -> Result<MtlBatch, String> {
            let (command, encoder) = self.open_command(concurrent)?;
            Ok(MtlBatch {
                // SAFETY: the queue object is live, borrowed here and retained for the batch.
                queue: unsafe { Object::retained(self.0.raw()) }
                    .ok_or_else(|| "the queue is nil".to_owned())?,
                command,
                encoder,
                concurrent,
                earlier: Vec::new(),
                open: true,
                opened: std::time::Instant::now(),
                committed: None,
                behind: None,
            })
        }

        /// **A shared event of the queue's device** at value zero ([`MtlSharedEvent`]).
        pub(crate) fn shared_event(&self) -> Result<MtlSharedEvent, String> {
            let _pool = Pool::push();
            // SAFETY: a queue's `device` answers its device; `newSharedEvent` answers a +1 event or nil, owned here.
            unsafe {
                let device: RawId = send(self.0.raw(), c"device", ());
                Object::owned(send(device, c"newSharedEvent", ()))
            }
            .map(MtlSharedEvent)
            .ok_or_else(|| "the device gave no shared event".to_owned())
        }

        /// A command buffer with its compute encoder open.
        fn open_command(&self, concurrent: bool) -> Result<(Object, Object), String> {
            open_command_on(self.0.raw(), concurrent)
        }
    }

    /// A command buffer of the queue `queue`, with its compute encoder open.
    fn open_command_on(queue: RawId, concurrent: bool) -> Result<(Object, Object), String> {
        open_command_waiting(queue, concurrent, None)
    }

    /// [`open_command_on`], the command buffer waiting first, where `behind` names one, until the shared event reaches the
    /// value (`encodeWaitForEvent:value:`, encoded before the encoder opens).
    fn open_command_waiting(
        queue: RawId,
        concurrent: bool,
        behind: Option<(RawId, u64)>,
    ) -> Result<(Object, Object), String> {
        {
            let _pool = Pool::push();
            // SAFETY: answers an autoreleased command buffer or nil, retained past this pool.
            let command = unsafe {
                Object::retained(send(queue, c"commandBufferWithUnretainedReferences", ()))
            }
            .ok_or_else(|| "the queue gave no command buffer".to_owned())?;
            #[cfg(test)]
            hold::wait_on(queue, &command);
            if let Some((event, value)) = behind {
                // SAFETY: encoded before the command buffer's encoder is made; takes an `id<MTLEvent>` and a `uint64_t`.
                // The command buffer does not retain the event: its owner keeps it until the buffer completed
                // ([`MtlSharedEvent`]'s contract).
                unsafe {
                    send::<_, ()>(command.raw(), c"encodeWaitForEvent:value:", (event, value));
                }
            }
            // SAFETY: answers an autoreleased compute encoder or nil, retained past this pool. A
            // concurrent one (`MTLDispatchTypeConcurrent`, 1) orders a dispatch after the earlier
            // ones by a buffer barrier unless the caller says it is independent of them; a serial
            // one runs them in order, which costs less when every dispatch depends on the last.
            let encoder = unsafe {
                if concurrent {
                    Object::retained(send(
                        command.raw(),
                        c"computeCommandEncoderWithDispatchType:",
                        (1_usize,),
                    ))
                } else {
                    Object::retained(send(command.raw(), c"computeCommandEncoder", ()))
                }
            }
            .ok_or_else(|| "the command buffer gave no compute encoder".to_owned())?;
            Ok((command, encoder))
        }
    }

    /// One command buffer being encoded: dispatches go into its concurrent encoder in order, each
    /// behind a buffer barrier unless it is encoded unordered, which lets it run beside the
    /// dispatches since the last barrier.
    pub(crate) struct MtlBatch {
        queue: Object,
        /// Command buffers committed before the open one (see [`Self::flush`]).
        earlier: Vec<Object>,
        command: Object,
        encoder: Object,
        concurrent: bool,
        /// Not yet committed: dropping it commits and waits, so the GPU never outlives the borrows
        /// of what was encoded.
        open: bool,
        /// When it was opened and its last commit (`step-clock`).
        opened: std::time::Instant,
        committed: Option<std::time::Instant>,
        /// **The wait every command buffer opened from here carries** ([`Self::flush_behind`]): the event (retained here)
        /// and its value, so no work encoded after the wait can start before it, however the batch is cut after it.
        behind: Option<(Object, u64)>,
    }

    impl MtlBatch {
        /// **A buffer barrier alone**: every dispatch encoded after it starts only once every earlier one has finished
        /// and its writes are visible (what [`Self::encode`] with `barrier` puts before its dispatch).
        pub(crate) fn barrier(&mut self) {
            if self.concurrent {
                // SAFETY: `memoryBarrierWithScope:` takes one `NSUInteger`, MTLBarrierScopeBuffers (1).
                unsafe {
                    send::<_, ()>(self.encoder.raw(), c"memoryBarrierWithScope:", (1_usize,));
                }
            }
        }

        /// Encodes one dispatch. With `barrier` it starts only once every earlier dispatch has
        /// finished and its writes are visible; without, it may run beside the dispatches encoded
        /// since the last barrier, and must read and write nothing they write.
        pub(crate) fn encode(&mut self, dispatch: &Encoded<'_>, barrier: bool) {
            let names = encode_selectors();
            let encoder = self.encoder.raw();
            // SAFETY: every message below matches its documented signature; the safe layer
            // checked argument count, inline byte length and threadgroup size beforehand.
            // `setBytes:length:atIndex:` copies the bytes before it returns.
            unsafe {
                if barrier && self.concurrent {
                    // MTLBarrierScopeBuffers
                    (1_usize,).send::<()>(encoder, names.barrier);
                }
                (dispatch.pipeline.0.raw(),).send::<()>(encoder, names.pipeline);
                for (index, argument) in dispatch.arguments.iter().enumerate() {
                    match argument {
                        Argument::Buffer(buffer, offset) => {
                            (buffer.0.raw(), *offset, index).send::<()>(encoder, names.buffer);
                        }
                        Argument::Bytes(bytes) => {
                            (bytes.as_ptr().cast::<c_void>(), bytes.len(), index)
                                .send::<()>(encoder, names.bytes);
                        }
                    }
                }
                for (buffer, writes) in &dispatch.used {
                    // MTLResourceUsageRead (1), with MTLResourceUsageWrite (2)
                    let usage: usize = if *writes { 3 } else { 1 };
                    (buffer.0.raw(), usage).send::<()>(encoder, names.used);
                }
                match dispatch.grid {
                    None => (dispatch.threadgroups, dispatch.threads_per_threadgroup)
                        .send::<()>(encoder, names.groups),
                    Some((buffer, at)) => (buffer.0.raw(), at, dispatch.threads_per_threadgroup)
                        .send::<()>(encoder, names.groups_from),
                }
            }
        }

        /// Commits what is encoded so far without waiting, so the GPU starts on it while the CPU
        /// goes on encoding into a new command buffer of the same queue (which runs after it).
        pub(crate) fn flush(&mut self) -> Result<(), String> {
            if !self.open {
                return Ok(());
            }
            let (command, encoder) = match &self.behind {
                Some((event, value)) => open_command_waiting(
                    self.queue.raw(),
                    self.concurrent,
                    Some((event.raw(), *value)),
                )?,
                None => open_command_on(self.queue.raw(), self.concurrent)?,
            };
            // SAFETY: ending and committing take no arguments and answer nothing.
            unsafe {
                send::<_, ()>(self.encoder.raw(), c"endEncoding", ());
                send::<_, ()>(self.command.raw(), c"commit", ());
            }
            let committed = std::mem::replace(&mut self.command, command);
            self.encoder = encoder;
            self.earlier.push(committed);
            Ok(())
        }

        /// **[`Self::flush`], the next command buffer, and every one the batch opens after it, waiting on the device until
        /// `event` reaches `value`** (ABI 79: a chained round's pass waits there for the side rows the host stages behind
        /// it). What is encoded so far runs at once; nothing encoded after this runs before the event is signalled, however
        /// the batch is cut after it (`--diagnostics apple-profile` commits each dispatch in its own command buffer).
        pub(crate) fn flush_behind(
            &mut self,
            event: &MtlSharedEvent,
            value: u64,
        ) -> Result<(), String> {
            if !self.open {
                return Ok(());
            }
            // SAFETY: the event is live; the batch takes one more retain of it, for the waits it encodes later.
            let held = unsafe { Object::retained(event.0.raw()) }
                .ok_or_else(|| "the event is nil".to_owned())?;
            self.behind = Some((held, value));
            self.flush()
        }

        /// The command buffers committed so far ([`Self::flush`]): the open one's index among them once it is.
        pub(crate) fn committed(&self) -> usize {
            self.earlier.len()
        }

        /// **Waits for the `index`-th committed command buffer** ([`Self::committed`]), answering one that did not
        /// complete; one not yet committed is refused (the caller flushes first).
        pub(crate) fn wait_committed(&self, index: usize) -> Result<(), String> {
            let Some(command) = self.earlier.get(index) else {
                return Err(format!(
                    "a wait on command buffer {index} of {} committed",
                    self.earlier.len()
                ));
            };
            #[cfg(test)]
            waits::add(0);
            let _pool = Pool::push();
            // SAFETY: waiting takes no arguments and answers nothing; the state queries answer `NSUInteger` and `id`.
            unsafe {
                send::<_, ()>(command.raw(), c"waitUntilCompleted", ());
                let status: usize = send(command.raw(), c"status", ());
                if status != STATUS_COMPLETED {
                    let error: RawId = send(command.raw(), c"error", ());
                    return Err(describe_error(
                        error,
                        &format!("command buffer ended with status {status}"),
                    ));
                }
            }
            Ok(())
        }

        /// **Commits what is encoded so far and waits for it** (ADR-0069 B3: a stream window is staged by the host between
        /// two command buffers, so the work that wrote the pool and the work that read the window before are done first);
        /// encoding goes on into the next command buffer of the same queue. A command buffer that did not complete is
        /// answered here.
        pub(crate) fn flush_wait(&mut self) -> Result<(), String> {
            self.flush()?;
            let Some(last) = self.earlier.last() else {
                return Ok(());
            };
            #[cfg(test)]
            waits::add(0);
            let _pool = Pool::push();
            // SAFETY: waiting takes no arguments and answers nothing; the state queries answer `NSUInteger` and `id`.
            unsafe {
                send::<_, ()>(last.raw(), c"waitUntilCompleted", ());
                let status: usize = send(last.raw(), c"status", ());
                if status != STATUS_COMPLETED {
                    let error: RawId = send(last.raw(), c"error", ());
                    return Err(describe_error(
                        error,
                        &format!("command buffer ended with status {status}"),
                    ));
                }
            }
            Ok(())
        }

        /// Commits what is encoded, waits for the device, and reports the span; see [`MtlInFlight::finish`].
        pub(crate) fn finish(self) -> Result<MtlCompletion, String> {
            // SAFETY: the batch is waited on before this returns, while every buffer its dispatches name is still
            // borrowed by the caller of the batch.
            unsafe { self.detach() }.finish()
        }

        /// **Commits what is encoded and hands the committed command buffers over, without waiting** (ABI 67's graph
        /// calls in flight): the device runs them while the caller does other work, and [`MtlInFlight::finish`] (or the
        /// handle's drop) waits for them.
        ///
        /// # Safety
        ///
        /// The command buffers hold no reference to the buffers their dispatches name (they come from
        /// `commandBufferWithUnretainedReferences`): every one of those buffers must stay allocated, and no host write
        /// may reach what the device reads or writes of them, until the answered handle is finished or dropped.
        pub(crate) unsafe fn detach(mut self) -> MtlInFlight {
            let _pool = Pool::push();
            if self.open {
                self.open = false;
                // SAFETY: ending and committing take no arguments and answer nothing.
                unsafe {
                    send::<_, ()>(self.encoder.raw(), c"endEncoding", ());
                    send::<_, ()>(self.command.raw(), c"commit", ());
                }
                self.committed = Some(std::time::Instant::now());
            }
            let mut commands = std::mem::take(&mut self.earlier);
            // SAFETY: the batch's command buffer is live; the handle takes one more retain of it.
            if let Some(last) = unsafe { Object::retained(self.command.raw()) } {
                commands.push(last);
            }
            MtlInFlight {
                commands,
                opened: self.opened,
                committed: self.committed,
                waited: false,
            }
        }

        fn close(&mut self) {
            if !self.open {
                return;
            }
            self.open = false;
            #[cfg(test)]
            waits::add(1);
            // SAFETY: ending, committing and waiting take no arguments and answer nothing; a
            // queue runs its command buffers in order, so the last one's completion is every one's,
            // and each is waited on all the same.
            unsafe {
                send::<_, ()>(self.encoder.raw(), c"endEncoding", ());
                send::<_, ()>(self.command.raw(), c"commit", ());
                self.committed = Some(std::time::Instant::now());
                send::<_, ()>(self.command.raw(), c"waitUntilCompleted", ());
                for command in &self.earlier {
                    send::<_, ()>(command.raw(), c"waitUntilCompleted", ());
                }
            }
        }
    }

    impl Drop for MtlBatch {
        fn drop(&mut self) {
            self.close();
        }
    }

    /// **Command buffers committed and not yet waited on** ([`MtlBatch::detach`]), in commit order.
    pub(crate) struct MtlInFlight {
        commands: Vec<Object>,
        opened: std::time::Instant,
        committed: Option<std::time::Instant>,
        waited: bool,
    }

    // SAFETY: a command buffer is safe to wait on and query from any thread; the handle is moved, never shared.
    unsafe impl Send for MtlInFlight {}

    impl MtlInFlight {
        /// Where the command buffers stand, with no wait: `None` while any runs, `Some(true)` once every one
        /// completed, `Some(false)` once every one finished and any of them failed.
        pub(crate) fn state(&self) -> Option<bool> {
            let _pool = Pool::push();
            let mut completed = true;
            for command in &self.commands {
                // SAFETY: the state query answers `NSUInteger`.
                let status: usize = unsafe { send(command.raw(), c"status", ()) };
                if status < STATUS_COMPLETED {
                    return None;
                }
                completed &= status == STATUS_COMPLETED;
            }
            Some(completed)
        }

        fn wait(&mut self) -> Option<std::time::Instant> {
            if self.waited {
                return None;
            }
            self.waited = true;
            #[cfg(test)]
            waits::add(self.commands.len());
            let _pool = Pool::push();
            for command in &self.commands {
                // SAFETY: waiting takes no arguments and answers nothing; waiting on a finished buffer returns at once.
                unsafe { send::<_, ()>(command.raw(), c"waitUntilCompleted", ()) };
            }
            Some(std::time::Instant::now())
        }

        /// Waits for the device and reports the span: an error if any command buffer did not complete.
        pub(crate) fn finish(mut self) -> Result<MtlCompletion, String> {
            let returned = self.wait();
            let _pool = Pool::push();
            let Some(last) = self.commands.last() else {
                return Ok(MtlCompletion {
                    gpu_seconds: 0.0,
                    spans: Vec::new(),
                });
            };
            // SAFETY: the state queries answer `NSUInteger`, `id` and `CFTimeInterval`.
            unsafe {
                let mut first_start = None;
                let mut spans = Vec::with_capacity(self.commands.len());
                for command in &self.commands {
                    let status: usize = send(command.raw(), c"status", ());
                    if status != STATUS_COMPLETED {
                        let error: RawId = send(command.raw(), c"error", ());
                        return Err(describe_error(
                            error,
                            &format!("command buffer ended with status {status}"),
                        ));
                    }
                    let start: f64 = send(command.raw(), c"GPUStartTime", ());
                    let stop: f64 = send(command.raw(), c"GPUEndTime", ());
                    spans.push(stop - start);
                    if first_start.is_none() {
                        first_start = Some(start);
                    }
                }
                let end: f64 = send(last.raw(), c"GPUEndTime", ());
                if crate::diagnostics::get().step_clock
                    && let (Some(committed), Some(returned)) = (self.committed, returned)
                {
                    crate::diagnostics::clock_command(&crate::diagnostics::CommandClock {
                        first_start: first_start.unwrap_or(end),
                        end,
                        buffers: spans.len(),
                        busy: spans.iter().sum(),
                        encode: committed
                            .saturating_duration_since(self.opened)
                            .as_secs_f64(),
                        wait: returned.saturating_duration_since(committed).as_secs_f64(),
                        opened: self.opened,
                        returned,
                    });
                }
                Ok(MtlCompletion {
                    gpu_seconds: end - first_start.unwrap_or(end),
                    spans,
                })
            }
        }
    }

    impl Drop for MtlInFlight {
        /// The device never outlives the handle: a handle dropped unfinished is waited on.
        fn drop(&mut self) {
            self.wait();
        }
    }

    /// **What a test's thread waited for**: the command buffers it committed and the times it stood still for them.
    #[cfg(test)]
    pub(crate) mod waits {
        use std::cell::Cell;

        thread_local! {
            static TAKEN: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
        }

        /// One wait, for `buffers` command buffers nobody waited for before.
        pub(super) fn add(buffers: usize) {
            TAKEN.with(|own| own.set((own.get().0 + buffers, own.get().1 + 1)));
        }

        /// The command buffers and the waits since the last call.
        pub(crate) fn taken() -> (usize, usize) {
            TAKEN.with(|own| own.replace((0, 0)))
        }
    }

    /// **A test's hold on the device** (ABI 67's test of a call in flight): while armed, every command buffer opened waits
    /// on one shared event before its work, so the device runs none of it until the test lets go. A test arms it for a
    /// call, disarms it, and lets go once it has done what must happen while that call is still on the device.
    #[cfg(test)]
    pub(crate) mod hold {
        use super::{Object, RawId, send};
        use std::cell::RefCell;

        thread_local! {
            /// Whether new command buffers are held, the event they wait on (value 1 lets them go), and an event already
            /// signalled: an unretained command buffer does not retain the event it waits on, so a signalled event is
            /// kept until the next arm, by when the test has collected every call it held.
            static HOLD: RefCell<(bool, Option<Object>, Option<Object>)> =
                const { RefCell::new((false, None, None)) };
        }

        /// Holds the command buffers this thread opens from now on, until [`release`].
        pub(crate) fn arm() {
            HOLD.with(|hold| {
                let mut hold = hold.borrow_mut();
                hold.0 = true;
                hold.2 = None;
            });
        }

        /// Stops holding new command buffers; those already held wait for [`release`]. Answers whether a command
        /// buffer was held since the [`arm`] (an event was made), so a test knows its hold took.
        pub(crate) fn disarm() -> bool {
            HOLD.with(|hold| {
                let mut hold = hold.borrow_mut();
                hold.0 = false;
                hold.1.is_some()
            })
        }

        /// How long a held command buffer may wait before the watchdog lets it go: a test that fails inside a held call
        /// (a refusal that waits on what it committed) fails instead of hanging.
        const WATCHDOG: std::time::Duration = std::time::Duration::from_secs(60);

        /// Lets every held command buffer run; the event is kept until the next [`arm`].
        pub(crate) fn release() {
            HOLD.with(|hold| {
                let mut hold = hold.borrow_mut();
                hold.0 = false;
                if let Some(event) = hold.1.take() {
                    // SAFETY: a shared event's `signaledValue` setter takes a `uint64_t`.
                    unsafe { send::<_, ()>(event.raw(), c"setSignaledValue:", (1_u64,)) };
                    hold.2 = Some(event);
                }
            });
        }

        /// Makes `command` wait on the hold's event where the hold is armed, the event made on `queue`'s device.
        pub(super) fn wait_on(queue: RawId, command: &Object) {
            HOLD.with(|hold| {
                let mut hold = hold.borrow_mut();
                if !hold.0 {
                    return;
                }
                if hold.1.is_none() {
                    // SAFETY: a queue's `device` answers its device; `newSharedEvent` answers a +1 event, owned here.
                    hold.1 = unsafe {
                        let device: RawId = send(queue, c"device", ());
                        Object::owned(send(device, c"newSharedEvent", ()))
                    };
                    // the watchdog's own retain of the event, carried to its thread as a number and owned there
                    if let Some(event) = &hold.1 {
                        // SAFETY: the event is live; this takes one more retain, released by the watchdog's `Object`.
                        if let Some(extra) = unsafe { Object::retained(event.raw()) } {
                            let raw = extra.raw() as usize;
                            std::mem::forget(extra);
                            std::thread::spawn(move || {
                                std::thread::sleep(WATCHDOG);
                                // SAFETY: `raw` carries the one retain forgotten above; owned once here. Signalling an
                                // event already signalled changes nothing.
                                unsafe {
                                    if let Some(event) = Object::owned(raw as RawId) {
                                        send::<_, ()>(event.raw(), c"setSignaledValue:", (1_u64,));
                                    }
                                }
                            });
                        }
                    }
                }
                if let Some(event) = &hold.1 {
                    // SAFETY: encoded before the command buffer's encoder is made; the event outlives the buffer's wait:
                    // `release` keeps it, signalled, until the next `arm`.
                    unsafe {
                        send::<_, ()>(
                            command.raw(),
                            c"encodeWaitForEvent:value:",
                            (event.raw(), 1_u64),
                        );
                    }
                }
            });
        }
    }
}

mod plugin_abi {
    //! The callee half of the Plugin ABI's C boundary.
    //!
    //! `tenta-device` owns the *caller* half of this boundary and its `read_in`/`write_out` are
    //! `pub(crate)` there — deliberately, and the TF-P02-011 card says so: their signatures look safe
    //! and are sound only inside a call that keeps the ABI's pointer contract. A plugin outside that
    //! crate therefore has to write its own — this module is the same reviewed text as
    //! `backends/cpu/src/ffi.rs` — which is recorded as a
    //! gap in `evidence/TF-P02-028/abi-gaps.md`: the soundness argument for the callee side of the ABI
    //! is currently made once per backend instead of once by the boundary.
    //!
    //! The contract these two functions rest on is the ABI's, in the two sentences chapter 34 gives it:
    //! every `*const T` a plugin receives points to one initialised `T` that is valid for the duration
    //! of the call, and every `*mut T` points to space for one `T` the plugin may write, valid for the
    //! duration of the call. Both are checked for null and for alignment before anything is
    //! dereferenced, because a caller is the least trusted thing in the process and a contract is not
    //! a check.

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

    /// **Copies a call's answers into a destination the caller lent** (`tenta_device::plugin::ffi::write_slice`):
    /// `false` where the destination cannot take them.
    pub(crate) fn write_answers<T: Copy>(
        function: tenta_device::plugin::groups::GroupFunction,
        slice: tenta_device::plugin::repr::MutSliceRepr<T>,
        values: &[T],
    ) -> bool {
        // SAFETY: the ABI's contract for a `MutSliceRepr<T>`: space for `len` properly aligned values, valid to write
        // for the duration of the call; this function is reachable only from inside such a call, and the writer
        // checks null, length, overflow and alignment before it writes.
        unsafe { tenta_device::plugin::ffi::write_slice(function, slice, values) }.is_ok()
    }

    /// Whether an out-parameter can be written at all, asked before anything is done.
    ///
    /// [`write_out`] asks the same question at the end of a call, and by then the effect it would have
    /// to unwind is already published: an `alloc` that could not answer would hold a buffer nobody can
    /// name. The CPU backend learned this from published effects it could not roll back.
    ///
    /// The check is the same one [`write_out`] makes, in the one place where refusing still costs
    /// nothing: at entry, before the executor is called at all.
    pub(crate) fn can_write<T>(pointer: *mut T) -> bool {
        !pointer.is_null() && (pointer as usize).is_multiple_of(std::mem::align_of::<T>())
    }

    /// **A caller's token destination** (ABI 20 `draft`): nonempty, aligned for `u32` and of a byte
    /// length that does not overflow `isize`, each checked rather than assumed.
    pub(crate) fn with_out_tokens<R>(
        slice: tenta_device::plugin::repr::MutSliceRepr<u32>,
        body: impl FnOnce(&mut [u32]) -> R,
    ) -> Option<R> {
        if slice.ptr.is_null()
            || slice.len == 0
            || !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<u32>())
            || slice.len.checked_mul(std::mem::size_of::<u32>())? > isize::MAX as usize
        {
            return None;
        }
        // SAFETY: non-null, aligned for `u32` and of a byte length that does not overflow `isize`,
        // all checked immediately above. The ABI's contract for a `MutSliceRepr<T>` is that it
        // points at `len` writable `T` valid for the duration of the call, and this function is
        // reachable only from inside such a call. The reference is confined to `body` and does not
        // escape it.
        let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
        Some(body(values))
    }

    /// **[`with_out_tokens`] for any plain value the ABI writes a list of** (ABI 22: a plan's answer,
    /// capability rows): the alignment of `T` and a byte length within `isize` checked, as for
    /// tokens.
    pub(crate) fn with_out_values<T: Copy, R>(
        slice: tenta_device::plugin::repr::MutSliceRepr<T>,
        body: impl FnOnce(&mut [T]) -> R,
    ) -> Option<R> {
        if slice.ptr.is_null()
            || slice.len == 0
            || !(slice.ptr as usize).is_multiple_of(std::mem::align_of::<T>())
            || slice.len.checked_mul(std::mem::size_of::<T>())? > isize::MAX as usize
        {
            return None;
        }
        // SAFETY: non-null, aligned for `T` and of a byte length that does not overflow `isize`,
        // all checked immediately above. The ABI's contract for a `MutSliceRepr<T>` is that it
        // points at `len` writable `T` valid for the duration of the call, and this function is
        // reachable only from inside such a call. The reference is confined to `body` and does not
        // escape it.
        let values = unsafe { std::slice::from_raw_parts_mut(slice.ptr, slice.len) };
        Some(body(values))
    }

    /// Admits nonempty, bounded and disjoint f32 destinations before lending mutable rows.
    pub(crate) fn with_out_rows<R>(
        rows: &[tenta_device::plugin::repr::MutSliceRepr<f32>],
        body: impl FnOnce(&mut [&mut [f32]]) -> R,
    ) -> Option<R> {
        if rows.is_empty() {
            return None;
        }
        for (index, row) in rows.iter().enumerate() {
            if row.ptr.is_null() || row.len == 0 {
                return None;
            }
            if !(row.ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                return None;
            }
            let bytes = row.len.checked_mul(std::mem::size_of::<f32>())?;
            if bytes > isize::MAX as usize {
                return None;
            }
            let start = row.ptr as usize;
            let end = start.checked_add(bytes)?;
            for earlier in rows.get(..index)? {
                let other = earlier.ptr as usize;
                let other_end =
                    other.checked_add(earlier.len.checked_mul(std::mem::size_of::<f32>())?)?;
                if start < other_end && other < end {
                    return None;
                }
            }
        }
        let mut borrowed: Vec<&mut [f32]> = Vec::with_capacity(rows.len());
        for row in rows {
            // SAFETY: non-null, aligned for `f32`, of a byte length that does not overflow `isize`, and
            // disjoint from every other destination — all four checked immediately above. The ABI's
            // contract for a `MutSliceRepr<T>` is that it points at `len` writable `T` valid for the
            // duration of the call, and this function is reachable only from inside such a call. The
            // references are confined to `body` and do not escape it.
            borrowed.push(unsafe { std::slice::from_raw_parts_mut(row.ptr, row.len) });
        }
        Some(body(&mut borrowed))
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

    /// One request of a `run_graph` call as the caller lent it: each input's descriptor and bytes, and
    /// each output's descriptor, its capacity and where its answer is written.
    pub(crate) struct MetalLentRequest<'a> {
        pub(crate) io: crate::graph_host::MetalRequestIo<'a>,
        answers: Vec<*mut tenta_device::plugin::repr::GraphOutputRepr>,
    }

    impl MetalLentRequest<'_> {
        /// Writes each output's `rank`, `shape` and `written` into the caller's descriptor array.
        pub(crate) fn answer(&mut self, answers: &[crate::graph_host::MetalOutputAnswer]) -> bool {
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
    /// line ([`crate::graph_host::run`] refuses a short or misaligned buffer through its lengths).
    pub(crate) fn with_graph_requests<R>(
        requests: tenta_device::plugin::repr::SliceRepr<
            tenta_device::plugin::repr::GraphRequestRepr,
        >,
        max_requests: usize,
        body: impl FnOnce(&mut [MetalLentRequest<'_>]) -> R,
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
            lent.push(MetalLentRequest {
                io: crate::graph_host::MetalRequestIo {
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

    /// **A host region group 44's `register_region` names** (ABI 54): the host's own memory, kept past the call. Its
    /// address is held as a number, so the region is `Send` with the backend that keeps it, and its bytes are reached
    /// only through [`Self::bytes_mut`].
    #[derive(Debug, PartialEq, Eq)]
    pub(crate) struct HostRegion {
        address: usize,
        bytes: usize,
    }

    impl HostRegion {
        /// **The region `slice` names, admitted for registration**: non-null, non-empty, and whole `page`-byte pages at
        /// a page boundary; `None` otherwise. Reachable only from the `register_region` word, whose region rule is the
        /// soundness of [`Self::bytes_mut`].
        pub(crate) fn admitted(
            slice: tenta_device::plugin::repr::MutSliceRepr<u8>,
            page: usize,
        ) -> Option<Self> {
            let address = slice.ptr as usize;
            (!slice.ptr.is_null()
                && slice.len > 0
                && page.is_power_of_two()
                && address.is_multiple_of(page)
                && slice.len.is_multiple_of(page)
                && address.checked_add(slice.len).is_some())
            .then_some(Self {
                address,
                bytes: slice.len,
            })
        }

        /// The address of the region's first byte, as a number (never dereferenced by the caller).
        pub(crate) const fn address(&self) -> usize {
            self.address
        }

        /// The region's bytes.
        pub(crate) const fn len(&self) -> usize {
            self.bytes
        }

        /// **The region's `bytes` from `offset`**, `None` past the region. The borrow is the region's own, so two
        /// slices of one region never stand at once.
        pub(crate) fn bytes_mut(&mut self, offset: usize, bytes: usize) -> Option<&mut [u8]> {
            let end = offset.checked_add(bytes)?;
            if end > self.bytes {
                return None;
            }
            // SAFETY: the ABI's region rule (ABI 54 group 44, `register_region`): the host's region is its readable,
            // writable memory, kept mapped and neither freed nor remapped until `unregister_region` answered `OK` for
            // its id, and no Rust reference of the host's reaches it while it is registered. This region is dropped
            // by that unregister before it answers, `[offset, end)` lies inside it (checked above, `address + bytes`
            // checked at admission), and the slice borrows `self` mutably, so no second slice of it stands.
            Some(unsafe {
                std::slice::from_raw_parts_mut((self.address + offset) as *mut u8, bytes)
            })
        }
    }
}

/// **The process allocator of a macOS server** ([`crate::host_alloc`]): a block of
/// [`crate::host_alloc::MAPPED_FROM`] bytes or more is an anonymous mapping of its own, unmapped at
/// its free; every other block is the system allocator's.
mod host_pages {
    use crate::host_alloc::mapped_here;
    use std::alloc::{GlobalAlloc, Layout, System};

    /// **The allocator of a server process on macOS**: see [`crate::host_alloc`].
    #[derive(Clone, Copy, Debug, Default)]
    pub struct HostAllocator;

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    mod pages {
        use std::ffi::{c_int, c_void};

        const PROT_READ: c_int = 0x01;
        const PROT_WRITE: c_int = 0x02;
        const MAP_PRIVATE: c_int = 0x0002;
        const MAP_ANON: c_int = 0x1000;

        // libSystem, linked into every macOS process.
        unsafe extern "C" {
            fn mmap(
                address: *mut c_void,
                length: usize,
                protection: c_int,
                flags: c_int,
                descriptor: c_int,
                offset: i64,
            ) -> *mut c_void;
            fn munmap(address: *mut c_void, length: usize) -> c_int;
        }

        /// Zeroed, page-aligned pages of `length` bytes, or null where the kernel gives none.
        pub(super) fn map(length: usize) -> *mut u8 {
            // SAFETY: an anonymous private mapping at an address the kernel chooses touches no
            // memory of this process; every argument is a value `mmap(2)` documents.
            let address = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    length,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON,
                    -1,
                    0,
                )
            };
            // MAP_FAILED is the all-ones address
            if address as usize == usize::MAX {
                std::ptr::null_mut()
            } else {
                address.cast()
            }
        }

        /// Gives the pages of a [`map`] of `length` bytes back to the kernel.
        ///
        /// # Safety
        ///
        /// `address` is what [`map`] answered for `length`, and nothing reads it after.
        pub(super) unsafe fn unmap(address: *mut u8, length: usize) {
            // SAFETY: the caller's contract; a failure leaves the pages mapped, which only leaks
            // them.
            let _ = unsafe { munmap(address.cast(), length) };
        }
    }

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    mod pages {
        /// No mapping off macOS: `mapped_here` sends every block to the system allocator there.
        pub(super) fn map(_length: usize) -> *mut u8 {
            std::ptr::null_mut()
        }

        /// # Safety
        ///
        /// Never called: [`map`] answers no pages off macOS.
        pub(super) unsafe fn unmap(_address: *mut u8, _length: usize) {}
    }

    // SAFETY: every block is either the system allocator's or a mapping of its own, chosen by its
    // layout alone (`mapped_here`), so `dealloc` and `realloc` give a block back where it came
    // from; a mapping is page-aligned, which covers every alignment `mapped` admits, and zeroed.
    unsafe impl GlobalAlloc for HostAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if mapped_here(layout) {
                pages::map(layout.size())
            } else {
                // SAFETY: the caller's `GlobalAlloc` contract, passed on.
                unsafe { System.alloc(layout) }
            }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if mapped_here(layout) {
                // anonymous pages are zeroed by the kernel
                pages::map(layout.size())
            } else {
                // SAFETY: the caller's `GlobalAlloc` contract, passed on.
                unsafe { System.alloc_zeroed(layout) }
            }
        }

        unsafe fn dealloc(&self, address: *mut u8, layout: Layout) {
            if mapped_here(layout) {
                // SAFETY: a block of this layout was answered by `pages::map` of its size.
                unsafe { pages::unmap(address, layout.size()) }
            } else {
                // SAFETY: a block of this layout was answered by the system allocator.
                unsafe { System.dealloc(address, layout) }
            }
        }

        unsafe fn realloc(&self, address: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // SAFETY: `GlobalAlloc::realloc` promises `new_size`, rounded up to `layout.align()`,
            // does not overflow `isize`, so the layout is valid.
            let grown = unsafe { Layout::from_size_align_unchecked(new_size, layout.align()) };
            if !mapped_here(layout) && !mapped_here(grown) {
                // SAFETY: the caller's `GlobalAlloc` contract, passed on.
                return unsafe { System.realloc(address, layout, new_size) };
            }
            // SAFETY: `grown` is a valid non-zero layout (`new_size` is non-zero by the contract).
            let moved = unsafe { self.alloc(grown) };
            if !moved.is_null() {
                // SAFETY: both blocks are live, distinct, and at least the smaller size long; the
                // old one is freed once, with its own layout.
                unsafe {
                    std::ptr::copy_nonoverlapping(address, moved, layout.size().min(new_size));
                    self.dealloc(address, layout);
                }
            }
            moved
        }
    }

    #[cfg(test)]
    mod tests {
        use super::HostAllocator;
        use crate::host_alloc::MAPPED_FROM;
        use std::alloc::{GlobalAlloc, Layout};

        /// **Every road keeps the bytes and the alignment**: a block grown across
        /// [`MAPPED_FROM`] and shrunk back keeps its prefix, a zeroed mapping reads zero, and each
        /// is freed on its road.
        #[test]
        fn a_block_grown_across_the_mapping_size_keeps_its_bytes() {
            let host = HostAllocator;
            let small = Layout::from_size_align(4096, 64).expect("layout");
            let grown = Layout::from_size_align(MAPPED_FROM + 4096, 64).expect("layout");
            let zeroed = Layout::from_size_align(MAPPED_FROM, 4096).expect("layout");
            // SAFETY: each block is used within its layout and freed once with it.
            unsafe {
                let block = host.alloc(small);
                assert!(!block.is_null());
                for at in 0..4096 {
                    block.add(at).write((at % 251) as u8);
                }
                let large = host.realloc(block, small, MAPPED_FROM + 4096);
                assert!(!large.is_null());
                assert_eq!(large as usize % 64, 0);
                for at in 0..4096 {
                    assert_eq!(large.add(at).read(), (at % 251) as u8);
                }
                large.add(MAPPED_FROM + 4095).write(7);
                let back = host.realloc(large, grown, 100);
                assert!(!back.is_null());
                for at in 0..100 {
                    assert_eq!(back.add(at).read(), (at % 251) as u8);
                }
                host.dealloc(back, Layout::from_size_align(100, 64).expect("layout"));
                let pages = host.alloc_zeroed(zeroed);
                assert!(!pages.is_null());
                assert_eq!(pages as usize % 4096, 0);
                assert!(
                    (0..MAPPED_FROM)
                        .step_by(4093)
                        .all(|at| pages.add(at).read() == 0)
                );
                host.dealloc(pages, zeroed);
            }
        }

        /// **A freed mapping leaves the process at once** (the measured fault: a freed 1.97 GB
        /// block stayed dirty in the process until memory pressure): the process's resident size
        /// falls by the block when it is freed.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        #[test]
        fn a_freed_large_block_leaves_the_resident_set() {
            let resident = || {
                let output = std::process::Command::new("ps")
                    .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                    .output()
                    .expect("ps");
                String::from_utf8_lossy(&output.stdout)
                    .trim()
                    .parse::<u64>()
                    .expect("kilobytes")
                    * 1024
            };
            let host = HostAllocator;
            let bytes = 512 << 20;
            let layout = Layout::from_size_align(bytes, 8).expect("layout");
            // other tests of this binary allocate and free meanwhile (its host tests all run in a few hundredths of
            // a second): one quiet attempt is the proof, the attempts 10 ms apart for up to a second
            let mut falls = Vec::new();
            for _ in 0..100 {
                // SAFETY: the block is written within its layout and freed once with it.
                let touched = unsafe {
                    let block = host.alloc(layout);
                    assert!(!block.is_null());
                    std::ptr::write_bytes(block, 1, bytes);
                    let touched = resident();
                    host.dealloc(block, layout);
                    touched
                };
                let fall = touched.saturating_sub(resident());
                falls.push(fall);
                if fall >= (bytes as u64) * 9 / 10 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert!(
                falls
                    .last()
                    .is_some_and(|fall| *fall >= (bytes as u64) * 9 / 10),
                "the resident set fell by {falls:?} bytes of {bytes}"
            );
        }
    }
}

/// **The side rows `stage_side_rows` names** (ABI 78 group 50), read through the device crate's one reader: `None` for a
/// pointer or a payload it refuses. Everything is copied out, so nothing borrowed from the caller survives the call.
pub(crate) fn read_step_side_rows(
    pointer: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Option<tenta_device::plugin::repr::StepSideRows> {
    // SAFETY: reachable only from inside the `stage_side_rows` call the pointer arrived in; the reader checks the pointer
    // and admits the representation before it reads either slice, and copies both.
    unsafe { tenta_device::plugin::ffi::read_step_side_rows(pointer) }.ok()
}
