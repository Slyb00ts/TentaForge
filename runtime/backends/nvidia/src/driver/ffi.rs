// =============================================================================
// File: ffi.rs
// Description: The one unsafe boundary of the NVIDIA backend: `dlopen` of libcuda, the resolved
//              driver entry points, and the owned handle types built on them. Everything above
//              this module is safe Rust.
// =============================================================================
#![allow(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fmt;
use std::sync::Arc;

#[cfg(unix)]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
    fn flock(fd: c_int, operation: c_int) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
}

/// `mmap`'s `PROT_READ` and `MAP_SHARED` (Linux's, the same on every architecture it runs CUDA on).
#[cfg(target_os = "linux")]
const PROT_READ: c_int = 1;
#[cfg(target_os = "linux")]
const MAP_SHARED: c_int = 1;
/// `mmap`'s `PROT_WRITE`, `MAP_PRIVATE` and `MAP_ANONYMOUS`, and `madvise`'s `MADV_HUGEPAGE` (Linux's).
#[cfg(target_os = "linux")]
const PROT_WRITE: c_int = 2;
#[cfg(target_os = "linux")]
const MAP_PRIVATE: c_int = 2;
#[cfg(target_os = "linux")]
const MAP_ANONYMOUS: c_int = 0x20;
#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: c_int = 14;

#[cfg(unix)]
const RTLD_NOW: c_int = 2;
#[cfg(unix)]
const RTLD_LOCAL: c_int = 0;

/// The same four words over kernel32, so the loader below reads alike on both platforms: the driver
/// is `nvcuda.dll` (installed by the NVIDIA display driver), loaded with `LoadLibraryA`.
#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};

    pub(super) const RTLD_NOW: c_int = 2;
    pub(super) const RTLD_LOCAL: c_int = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(filename: *const c_char) -> *mut c_void;
        fn GetProcAddress(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn FreeLibrary(handle: *mut c_void) -> i32;
    }

    pub(super) unsafe fn dlopen(filename: *const c_char, _flags: c_int) -> *mut c_void {
        // SAFETY: the caller passes a NUL-terminated name.
        unsafe { LoadLibraryA(filename) }
    }
    pub(super) unsafe fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void {
        // SAFETY: the caller passes a live module handle and a NUL-terminated name.
        unsafe { GetProcAddress(handle, symbol) }
    }
    pub(super) unsafe fn dlclose(handle: *mut c_void) -> c_int {
        // SAFETY: the caller passes a live module handle.
        c_int::from(unsafe { FreeLibrary(handle) } == 0)
    }
    pub(super) unsafe fn dlerror() -> *const c_char {
        c"the CUDA driver (nvcuda.dll) could not be loaded: is the NVIDIA display driver installed?"
            .as_ptr()
    }
}
#[cfg(windows)]
use dl::{RTLD_LOCAL, RTLD_NOW, dlclose, dlerror, dlopen, dlsym};

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuEvent = *mut c_void;
type CuGraph = *mut c_void;
type CuGraphExec = *mut c_void;
type CuDevicePtr = u64;

const CU_JIT_INFO_LOG_BUFFER: c_int = 3;
const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
const CU_JIT_ERROR_LOG_BUFFER: c_int = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;

const JIT_LOG_BYTES: usize = 8192;

/// A refused or failed driver call: the call's name, the driver's result code and its name, and
/// for module loads the JIT's error log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverError {
    pub call: &'static str,
    pub code: i32,
    pub name: String,
    pub log: String,
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed: {} ({})", self.call, self.name, self.code)?;
        if !self.log.is_empty() {
            write!(f, ": {}", self.log)?;
        }
        Ok(())
    }
}

impl std::error::Error for DriverError {}

fn refusal(call: &'static str, reason: impl Into<String>) -> DriverError {
    DriverError {
        call,
        code: -1,
        name: reason.into(),
        log: String::new(),
    }
}

/// Function attributes read back from a loaded kernel (`cuFuncGetAttribute`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FunctionAttributes {
    pub registers: u32,
    pub local_bytes: u32,
    pub static_shared_bytes: u32,
    pub const_bytes: u32,
    pub max_threads_per_block: u32,
}

/// Properties of one opened card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardInfo {
    pub ordinal: u32,
    pub name: String,
    pub compute_capability: (u32, u32),
    pub multiprocessors: u32,
    pub total_memory: u64,
    pub pci_domain: u32,
    pub pci_bus: u32,
    pub pci_device: u32,
    /// Whether the card shares the host's memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED`: the GB10).
    pub integrated: bool,
}

/// One kernel argument. Pointer arguments name the device buffer whose address is passed.
#[derive(Clone, Copy)]
pub enum Arg<'a> {
    U32(u32),
    U64(u64),
    Ptr(&'a DeviceBuffer),
    View(&'a DeviceView<'a>),
    /// A tensor map, handed over whole ([`Card::encode_tensor_map_2d`]).
    Map(&'a [u8; 128]),
}

/// `CUmemAllocationProp`: a pinned device allocation on one card (the virtual-memory API's physical memory).
#[repr(C)]
struct MemAllocationProp {
    kind: c_uint,
    requested_handle_types: c_uint,
    location_kind: c_uint,
    location_id: c_int,
    win32_handle_metadata: *mut c_void,
    allocation_flags: [u8; 8],
}

/// `CUmemAccessDesc`: read and write access to a mapped range for one card.
#[repr(C)]
struct MemAccessDesc {
    location_kind: c_uint,
    location_id: c_int,
    flags: c_uint,
}

const MEM_ALLOCATION_TYPE_PINNED: c_uint = 1;
const MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
const MEM_ACCESS_FLAGS_PROT_READWRITE: c_uint = 3;
const MEM_ALLOC_GRANULARITY_MINIMUM: c_uint = 0;

/// `CUDA_MEMCPY2D`: `height` rows of `width_in_bytes` bytes, each row of the source `src_pitch` bytes past the one before
/// and each of the destination `dst_pitch` bytes past it.
#[repr(C)]
struct Memcpy2d {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: c_uint,
    src_host: *const c_void,
    src_device: CuDevicePtr,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: c_uint,
    dst_host: *mut c_void,
    dst_device: CuDevicePtr,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

// the driver reads the descriptor at the C layout's 128 bytes
const _: () = assert!(std::mem::size_of::<Memcpy2d>() == 128);

const MEMORY_TYPE_HOST: c_uint = 1;
const MEMORY_TYPE_DEVICE: c_uint = 2;

macro_rules! entry_points {
    ($($field:ident : $symbol:literal => fn($($arg:ty),*) ;)*) => {
        struct Entries {
            $($field: unsafe extern "C" fn($($arg),*) -> CuResult,)*
        }

        impl Entries {
            /// # Safety
            /// `handle` must be a live `dlopen` handle of libcuda.
            unsafe fn resolve(handle: *mut c_void) -> Result<Self, DriverError> {
                Ok(Self {
                    $($field: {
                        let name = CString::new($symbol).expect("symbol names hold no NUL");
                        // SAFETY: `handle` is live and `name` is NUL-terminated.
                        let address = unsafe { dlsym(handle, name.as_ptr()) };
                        if address.is_null() {
                            return Err(refusal("dlsym", format!("{} is not exported", $symbol)));
                        }
                        // SAFETY: the address is the named driver entry, whose C signature is the
                        // one declared for this field.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CuResult>(address) }
                    },)*
                })
            }
        }
    };
}

entry_points! {
    init: "cuInit" => fn(c_uint);
    driver_version: "cuDriverGetVersion" => fn(*mut c_int);
    device_count: "cuDeviceGetCount" => fn(*mut c_int);
    device_get: "cuDeviceGet" => fn(*mut CuDevice, c_int);
    device_name: "cuDeviceGetName" => fn(*mut c_char, c_int, CuDevice);
    device_total_mem: "cuDeviceTotalMem_v2" => fn(*mut usize, CuDevice);
    device_attribute: "cuDeviceGetAttribute" => fn(*mut c_int, c_int, CuDevice);
    primary_retain: "cuDevicePrimaryCtxRetain" => fn(*mut CuContext, CuDevice);
    primary_release: "cuDevicePrimaryCtxRelease_v2" => fn(CuDevice);
    ctx_set_current: "cuCtxSetCurrent" => fn(CuContext);
    ctx_get_current: "cuCtxGetCurrent" => fn(*mut CuContext);
    mem_alloc: "cuMemAlloc_v2" => fn(*mut CuDevicePtr, usize);
    mem_free: "cuMemFree_v2" => fn(CuDevicePtr);
    vmm_granularity: "cuMemGetAllocationGranularity" => fn(*mut usize, *const MemAllocationProp, c_uint);
    vmm_address_reserve: "cuMemAddressReserve" => fn(*mut CuDevicePtr, usize, usize, CuDevicePtr, u64);
    vmm_address_free: "cuMemAddressFree" => fn(CuDevicePtr, usize);
    vmm_create: "cuMemCreate" => fn(*mut u64, usize, *const MemAllocationProp, u64);
    vmm_release: "cuMemRelease" => fn(u64);
    vmm_map: "cuMemMap" => fn(CuDevicePtr, usize, usize, u64, u64);
    vmm_unmap: "cuMemUnmap" => fn(CuDevicePtr, usize);
    vmm_set_access: "cuMemSetAccess" => fn(CuDevicePtr, usize, *const MemAccessDesc, usize);
    mem_get_info: "cuMemGetInfo_v2" => fn(*mut usize, *mut usize);
    memcpy_htod: "cuMemcpyHtoD_v2" => fn(CuDevicePtr, *const c_void, usize);
    memcpy_dtoh: "cuMemcpyDtoH_v2" => fn(*mut c_void, CuDevicePtr, usize);
    mem_host_register: "cuMemHostRegister_v2" => fn(*mut c_void, usize, c_uint);
    mem_host_unregister: "cuMemHostUnregister" => fn(*mut c_void);
    memcpy_dtoh_async: "cuMemcpyDtoHAsync_v2" => fn(*mut c_void, CuDevicePtr, usize, CuStream);
    memcpy_htod_async: "cuMemcpyHtoDAsync_v2" => fn(CuDevicePtr, *const c_void, usize, CuStream);
    memcpy_dtod_async: "cuMemcpyDtoDAsync_v2" => fn(CuDevicePtr, CuDevicePtr, usize, CuStream);
    memcpy_async: "cuMemcpyAsync" => fn(CuDevicePtr, CuDevicePtr, usize, CuStream);
    memcpy_2d_async: "cuMemcpy2DAsync_v2" => fn(*const Memcpy2d, CuStream);
    pointer_get_attribute: "cuPointerGetAttribute" => fn(*mut c_void, c_uint, CuDevicePtr);
    memset_d8: "cuMemsetD8_v2" => fn(CuDevicePtr, u8, usize);
    memset_d8_async: "cuMemsetD8Async" => fn(CuDevicePtr, u8, usize, CuStream);
    module_load_data_ex: "cuModuleLoadDataEx" => fn(*mut CuModule, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    module_unload: "cuModuleUnload" => fn(CuModule);
    module_get_function: "cuModuleGetFunction" => fn(*mut CuFunction, CuModule, *const c_char);
    func_get_attribute: "cuFuncGetAttribute" => fn(*mut c_int, c_int, CuFunction);
    func_set_attribute: "cuFuncSetAttribute" => fn(CuFunction, c_int, c_int);
    tensor_map_encode_tiled: "cuTensorMapEncodeTiled" => fn(*mut c_void, c_int, c_uint, CuDevicePtr, *const u64, *const u64, *const c_uint, *const c_uint, c_int, c_int, c_int, c_int);
    launch_kernel: "cuLaunchKernel" => fn(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CuStream, *mut *mut c_void, *mut *mut c_void);
    launch_cooperative_kernel: "cuLaunchCooperativeKernel" => fn(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CuStream, *mut *mut c_void);
    stream_create_with_priority: "cuStreamCreateWithPriority" => fn(*mut CuStream, c_uint, c_int);
    ctx_get_stream_priority_range: "cuCtxGetStreamPriorityRange" => fn(*mut c_int, *mut c_int);
    stream_destroy: "cuStreamDestroy_v2" => fn(CuStream);
    stream_synchronize: "cuStreamSynchronize" => fn(CuStream);
    event_create: "cuEventCreate" => fn(*mut CuEvent, c_uint);
    event_destroy: "cuEventDestroy_v2" => fn(CuEvent);
    event_record: "cuEventRecord" => fn(CuEvent, CuStream);
    event_synchronize: "cuEventSynchronize" => fn(CuEvent);
    event_query: "cuEventQuery" => fn(CuEvent);
    event_elapsed: "cuEventElapsedTime" => fn(*mut f32, CuEvent, CuEvent);
    stream_wait_event: "cuStreamWaitEvent" => fn(CuStream, CuEvent, c_uint);
    stream_begin_capture: "cuStreamBeginCapture_v2" => fn(CuStream, c_int);
    stream_end_capture: "cuStreamEndCapture" => fn(CuStream, *mut CuGraph);
    graph_instantiate: "cuGraphInstantiateWithFlags" => fn(*mut CuGraphExec, CuGraph, u64);
    graph_launch: "cuGraphLaunch" => fn(CuGraphExec, CuStream);
    graph_upload: "cuGraphUpload" => fn(CuGraphExec, CuStream);
    graph_exec_destroy: "cuGraphExecDestroy" => fn(CuGraphExec);
    graph_destroy: "cuGraphDestroy" => fn(CuGraph);
    graph_get_nodes: "cuGraphGetNodes" => fn(CuGraph, *mut *mut c_void, *mut usize);
    graph_exec_update: "cuGraphExecUpdate_v2" => fn(CuGraphExec, CuGraph, *mut GraphUpdateInfo);
    can_access_peer: "cuDeviceCanAccessPeer" => fn(*mut c_int, CuDevice, CuDevice);
    enable_peer_access: "cuCtxEnablePeerAccess" => fn(CuContext, c_uint);
    memcpy_peer: "cuMemcpyPeer" => fn(CuDevicePtr, CuContext, CuDevicePtr, CuContext, usize);
    memcpy_peer_async: "cuMemcpyPeerAsync" => fn(CuDevicePtr, CuContext, CuDevicePtr, CuContext, usize, CuStream);
    error_name: "cuGetErrorName" => fn(CuResult, *mut *const c_char);
    error_string: "cuGetErrorString" => fn(CuResult, *mut *const c_char);
    mem_host_alloc: "cuMemHostAlloc" => fn(*mut *mut c_void, usize, c_uint);
    mem_free_host: "cuMemFreeHost" => fn(*mut c_void);
    mem_host_get_device_pointer: "cuMemHostGetDevicePointer_v2" => fn(*mut CuDevicePtr, *mut c_void, c_uint);
    stream_query: "cuStreamQuery" => fn(CuStream);
    stream_wait_value32: "cuStreamWaitValue32_v2" => fn(CuStream, CuDevicePtr, u32, c_uint);
}

/// libcuda, loaded once and shared by every card of the process.
pub struct Driver {
    library: *mut c_void,
    entries: Entries,
}

// SAFETY: the CUDA driver API is thread-safe, the entry table is immutable after loading, and the
// library handle is only closed in `Drop`.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

impl Drop for Driver {
    fn drop(&mut self) {
        // SAFETY: the handle came from `dlopen` and nothing resolved from it outlives the driver.
        unsafe { dlclose(self.library) };
    }
}

fn dl_message() -> String {
    // SAFETY: `dlerror` returns null or a NUL-terminated string valid until the next dl call.
    let message = unsafe { dlerror() };
    if message.is_null() {
        String::from("unknown dlopen error")
    } else {
        // SAFETY: checked non-null above.
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    }
}

fn text_of(pointer: *const c_char) -> Option<String> {
    if pointer.is_null() {
        return None;
    }
    // SAFETY: the driver's name and string tables are NUL-terminated static strings.
    Some(
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned(),
    )
}

impl Driver {
    /// Opens libcuda (`libcuda.so.1`) and runs `cuInit`.
    pub fn load() -> Result<Arc<Self>, DriverError> {
        #[cfg(unix)]
        let library = "libcuda.so.1";
        #[cfg(windows)]
        let library = "nvcuda.dll";
        Self::load_from(library)
    }

    /// Opens the named library; a library that is absent or lacks an entry is a typed refusal.
    pub fn load_from(path: &str) -> Result<Arc<Self>, DriverError> {
        let name = CString::new(path).map_err(|_| refusal("dlopen", "path holds a NUL"))?;
        // SAFETY: `name` is NUL-terminated.
        let library = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if library.is_null() {
            return Err(refusal("dlopen", dl_message()));
        }
        // SAFETY: `library` is live.
        let entries = match unsafe { Entries::resolve(library) } {
            Ok(entries) => entries,
            Err(error) => {
                // SAFETY: nothing was kept from the handle.
                unsafe { dlclose(library) };
                return Err(error);
            }
        };
        let driver = Arc::new(Self { library, entries });
        // SAFETY: `cuInit` takes only flags and is idempotent.
        driver.check("cuInit", unsafe { (driver.entries.init)(0) })?;
        Ok(driver)
    }

    fn check(&self, call: &'static str, code: CuResult) -> Result<(), DriverError> {
        if code == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        let mut text = std::ptr::null();
        // SAFETY: both are valid out-pointers; the calls fill them with static strings or fail.
        unsafe {
            (self.entries.error_name)(code, &mut name);
            (self.entries.error_string)(code, &mut text);
        }
        Err(DriverError {
            call,
            code,
            name: text_of(name).unwrap_or_else(|| format!("CUDA error {code}")),
            log: text_of(text).unwrap_or_default(),
        })
    }

    pub fn driver_version(&self) -> Result<u32, DriverError> {
        let mut version = 0;
        // SAFETY: valid out-pointer.
        self.check("cuDriverGetVersion", unsafe {
            (self.entries.driver_version)(&mut version)
        })?;
        Ok(version as u32)
    }

    pub fn device_count(&self) -> Result<u32, DriverError> {
        let mut count = 0;
        // SAFETY: valid out-pointer.
        self.check("cuDeviceGetCount", unsafe {
            (self.entries.device_count)(&mut count)
        })?;
        Ok(count as u32)
    }

    /// Whether card `from` can address card `to`'s memory directly.
    pub fn can_access_peer(&self, from: u32, to: u32) -> Result<bool, DriverError> {
        let (a, b) = (self.device(from)?, self.device(to)?);
        let mut can = 0;
        // SAFETY: valid out-pointer and device handles.
        self.check("cuDeviceCanAccessPeer", unsafe {
            (self.entries.can_access_peer)(&mut can, a, b)
        })?;
        Ok(can != 0)
    }

    fn device(&self, ordinal: u32) -> Result<CuDevice, DriverError> {
        let mut device = 0;
        // SAFETY: valid out-pointer; the driver validates the ordinal.
        self.check("cuDeviceGet", unsafe {
            (self.entries.device_get)(&mut device, ordinal as c_int)
        })?;
        Ok(device)
    }

    fn attribute(&self, device: CuDevice, attribute: c_int) -> Result<u32, DriverError> {
        let mut value = 0;
        // SAFETY: valid out-pointer and device handle.
        self.check("cuDeviceGetAttribute", unsafe {
            (self.entries.device_attribute)(&mut value, attribute, device)
        })?;
        Ok(value as u32)
    }

    /// Whether card `ordinal` shares the host's memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED`, a unified-memory machine
    /// such as the GB10), read without opening it. A discrete card has memory of its own.
    pub fn integrated(&self, ordinal: u32) -> Result<bool, DriverError> {
        let device = self.device(ordinal)?;
        Ok(self.attribute(device, 18)? != 0)
    }

    /// Card `ordinal`'s total memory in bytes, read without opening it (no context, no card lock).
    pub fn total_memory(&self, ordinal: u32) -> Result<u64, DriverError> {
        let device = self.device(ordinal)?;
        let mut total = 0usize;
        // SAFETY: valid out-pointer.
        self.check("cuDeviceTotalMem", unsafe {
            (self.entries.device_total_mem)(&mut total, device)
        })?;
        Ok(total as u64)
    }

    /// Card `ordinal`'s compute capability, read without opening it (no context is created).
    pub fn compute_capability(&self, ordinal: u32) -> Result<(u32, u32), DriverError> {
        let device = self.device(ordinal)?;
        Ok((self.attribute(device, 75)?, self.attribute(device, 76)?))
    }

    /// **Card `ordinal`'s PCI address** as the system's own directories spell it (`0000:01:00.0`), read without opening it.
    pub fn pci_address(&self, ordinal: u32) -> Result<String, DriverError> {
        let device = self.device(ordinal)?;
        let (domain, bus, slot) = (
            self.attribute(device, 50)?,
            self.attribute(device, 33)?,
            self.attribute(device, 34)?,
        );
        Ok(format!("{domain:04x}:{bus:02x}:{slot:02x}.0"))
    }

    /// Opens card `ordinal` and retains its primary context.
    pub fn open(self: &Arc<Self>, ordinal: u32) -> Result<Arc<Card>, DriverError> {
        let device = self.device(ordinal)?;
        let mut name = [0 as c_char; 256];
        // SAFETY: the buffer is 256 bytes and the length passed is 256.
        self.check("cuDeviceGetName", unsafe {
            (self.entries.device_name)(name.as_mut_ptr(), name.len() as c_int, device)
        })?;
        let mut total = 0usize;
        // SAFETY: valid out-pointer.
        self.check("cuDeviceTotalMem", unsafe {
            (self.entries.device_total_mem)(&mut total, device)
        })?;
        let info = CardInfo {
            ordinal,
            // SAFETY: `cuDeviceGetName` wrote a NUL-terminated name inside the buffer.
            name: unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            compute_capability: (self.attribute(device, 75)?, self.attribute(device, 76)?),
            multiprocessors: self.attribute(device, 16)?,
            total_memory: total as u64,
            pci_domain: self.attribute(device, 50)?,
            pci_bus: self.attribute(device, 33)?,
            pci_device: self.attribute(device, 34)?,
            integrated: self.integrated(ordinal)?,
        };
        let lock = lock_card(&info)?;
        let audited = crate::diagnostics::memory_audit_on()
            .then(|| nvml_free_memory(info.pci_domain, info.pci_bus, info.pci_device))
            .flatten();
        let mut context = std::ptr::null_mut();
        // SAFETY: valid out-pointer and device handle.
        self.check("cuDevicePrimaryCtxRetain", unsafe {
            (self.entries.primary_retain)(&mut context, device)
        })?;
        if let Some(before) = audited
            && let Some(after) = nvml_free_memory(info.pci_domain, info.pci_bus, info.pci_device)
        {
            super::audit::context(info.ordinal, info.total_memory, before, after);
        }
        Ok(Arc::new(Card {
            _lock: lock,
            driver: Arc::clone(self),
            device,
            context,
            info,
            ledger: tenta_cache::device_ledger::DeviceLedger::new(),
            graph_account: std::sync::OnceLock::new(),
            ordinary_account: std::sync::OnceLock::new(),
            process_memory: std::sync::OnceLock::new(),
            host_page_tables: std::sync::OnceLock::new(),
            free_figure: super::free_figure::FreeFigure::default(),
            streams: std::sync::Mutex::new(Vec::new()),
            capture: std::sync::Mutex::new(None),
            capture_ended: std::sync::Condvar::new(),
            copy_batch: std::sync::Mutex::new(super::CopyWindow::default()),
            stream_wait: std::sync::OnceLock::new(),
            steps: super::CardSteps::default(),
            met: std::sync::atomic::AtomicBool::new(false),
        }))
    }
}

/// **The card's live free memory from NVML** (`nvml.dll` on Windows, `libnvidia-ml.so.1` on Linux, installed with the
/// display driver), read with no CUDA context of this process. Under WDDM the card is shared with the desktop and other
/// applications, and the CUDA driver's own figures do not show what they hold; NVML does (it is what `nvidia-smi`
/// prints). The memory audit reads it on Linux too, across the context's creation. `None` when NVML is absent or
/// refuses, so the caller falls back to the card's total.
#[must_use]
pub fn nvml_free_memory(pci_domain: u32, pci_bus: u32, pci_device: u32) -> Option<u64> {
    type Init = unsafe extern "C" fn() -> c_int;
    type ByPci = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
    type Info = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
    type Shutdown = unsafe extern "C" fn() -> c_int;
    let bus_id = CString::new(format!("{pci_domain:08X}:{pci_bus:02X}:{pci_device:02X}.0")).ok()?;
    #[cfg(windows)]
    let name = c"nvml.dll";
    #[cfg(not(windows))]
    let name = c"libnvidia-ml.so.1";
    // SAFETY: the name is NUL-terminated; the module stays loaded until freed below.
    let library = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    if library.is_null() {
        return None;
    }
    let answer = (|| {
        let resolve = |name: &CStr| {
            // SAFETY: `library` is live and `name` is NUL-terminated.
            let address = unsafe { dlsym(library, name.as_ptr()) };
            (!address.is_null()).then_some(address)
        };
        // SAFETY: each address is the NVML export of that name, whose C signature is the type given.
        let (init, by_pci, info, shutdown) = unsafe {
            (
                std::mem::transmute::<*mut c_void, Init>(resolve(c"nvmlInit_v2")?),
                std::mem::transmute::<*mut c_void, ByPci>(resolve(
                    c"nvmlDeviceGetHandleByPciBusId_v2",
                )?),
                std::mem::transmute::<*mut c_void, Info>(resolve(c"nvmlDeviceGetMemoryInfo")?),
                std::mem::transmute::<*mut c_void, Shutdown>(resolve(c"nvmlShutdown")?),
            )
        };
        // SAFETY: NVML's documented sequence; the handle and the out structure are valid locals.
        unsafe {
            if init() != 0 {
                return None;
            }
            let mut handle: *mut c_void = std::ptr::null_mut();
            let mut memory = NvmlMemory::default();
            let ok = by_pci(bus_id.as_ptr(), &mut handle) == 0 && info(handle, &mut memory) == 0;
            shutdown();
            ok.then_some(memory.free)
        }
    })();
    // SAFETY: nothing resolved from the module is used after this point.
    unsafe { dlclose(library) };
    answer
}

/// **How near every two of `cards` are on the PCI tree**, from NVML (`nvmlDeviceGetTopologyCommonAncestor`, what
/// `nvidia-smi topo -m` prints): `levels[a][b]` is NVML's level of the pair's nearest common ancestor (10 one switch,
/// 20 several switches, 30 one host bridge, 40 host bridges of one NUMA node, 50 across nodes; the diagonal zero).
/// `cards` are PCI addresses `(domain, bus, device)`. `None` when NVML is absent, refuses, does not know a card or does
/// not answer a pair: the caller then keeps its own order. A reading of the platform, never a gate.
#[must_use]
pub fn nvml_topology_levels(cards: &[(u32, u32, u32)]) -> Option<Vec<Vec<u32>>> {
    type Init = unsafe extern "C" fn() -> c_int;
    type ByPci = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
    type Ancestor = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_int) -> c_int;
    type Shutdown = unsafe extern "C" fn() -> c_int;
    let bus_ids = cards
        .iter()
        .map(|(domain, bus, device)| {
            CString::new(format!("{domain:08X}:{bus:02X}:{device:02X}.0")).ok()
        })
        .collect::<Option<Vec<CString>>>()?;
    #[cfg(windows)]
    let name = c"nvml.dll";
    #[cfg(not(windows))]
    let name = c"libnvidia-ml.so.1";
    // SAFETY: the name is NUL-terminated; the module stays loaded until freed below.
    let library = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
    if library.is_null() {
        return None;
    }
    let answer = (|| {
        let resolve = |name: &CStr| {
            // SAFETY: `library` is live and `name` is NUL-terminated.
            let address = unsafe { dlsym(library, name.as_ptr()) };
            (!address.is_null()).then_some(address)
        };
        // SAFETY: each address is the NVML export of that name, whose C signature is the type given (the level is the
        // `nvmlGpuTopologyLevel_t` enumeration, an `int`).
        let (init, by_pci, ancestor, shutdown) = unsafe {
            (
                std::mem::transmute::<*mut c_void, Init>(resolve(c"nvmlInit_v2")?),
                std::mem::transmute::<*mut c_void, ByPci>(resolve(
                    c"nvmlDeviceGetHandleByPciBusId_v2",
                )?),
                std::mem::transmute::<*mut c_void, Ancestor>(resolve(
                    c"nvmlDeviceGetTopologyCommonAncestor",
                )?),
                std::mem::transmute::<*mut c_void, Shutdown>(resolve(c"nvmlShutdown")?),
            )
        };
        // SAFETY: NVML's documented sequence; the handles and the level are valid locals.
        unsafe {
            if init() != 0 {
                return None;
            }
            let levels = (|| {
                let mut handles = Vec::with_capacity(bus_ids.len());
                for bus_id in &bus_ids {
                    let mut handle: *mut c_void = std::ptr::null_mut();
                    if by_pci(bus_id.as_ptr(), &mut handle) != 0 {
                        return None;
                    }
                    handles.push(handle);
                }
                let mut levels = vec![vec![0u32; handles.len()]; handles.len()];
                for a in 0..handles.len() {
                    for b in a + 1..handles.len() {
                        let mut level: c_int = 0;
                        if ancestor(handles[a], handles[b], &mut level) != 0 {
                            return None;
                        }
                        let level = u32::try_from(level).ok()?;
                        levels[a][b] = level;
                        levels[b][a] = level;
                    }
                }
                Some(levels)
            })();
            shutdown();
            levels
        }
    })();
    // SAFETY: nothing resolved from the module is used after this point.
    unsafe { dlclose(library) };
    answer
}

/// **NVML's count of the card memory one process holds, kept open** (`nvmlDeviceGetComputeRunningProcesses`, the
/// `usedGpuMemory` of this process's entry: what `nvidia-smi` prints a process). The library is loaded and
/// initialised once and the device's handle kept, so a reading is one call; dropped, it shuts NVML down and unloads
/// it. A reading of the driver, never a gate on its version (ADR-0030).
pub(crate) struct NvmlReader {
    /// The listing's buffer, kept between readings (a reading is asked before each of the host's capacity reads).
    entries: std::sync::Mutex<Vec<NvmlProcess>>,
    library: *mut c_void,
    processes: unsafe extern "C" fn(*mut c_void, *mut u32, *mut NvmlProcess) -> c_int,
    memory: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
    shutdown: unsafe extern "C" fn() -> c_int,
    device: *mut c_void,
}

/// `nvmlMemory_t`: a card's bytes.
#[repr(C)]
#[derive(Default)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

/// One entry of NVML's list of a card's compute processes: `nvmlProcessInfo_v2_t`, which `nvml.h` also names
/// `nvmlProcessInfo_t` (`unsigned int pid; unsigned long long usedGpuMemory; unsigned int gpuInstanceId; unsigned int
/// computeInstanceId`, 24 bytes; read from the header of CUDA 13.0, which is not vendored). Both exports this
/// reader resolves take it: `nvmlDeviceGetComputeRunningProcesses_v3` (`nvmlProcessInfo_t *`) and `_v2`
/// (`nvmlProcessInfo_v2_t *`). The unversioned export takes the 16-byte `nvmlProcessInfo_v1_t` and is never
/// resolved. The header also says `usedGpuMemory` is `NVML_VALUE_NOT_AVAILABLE` under WDDM always.
#[repr(C)]
#[derive(Clone, Copy)]
struct NvmlProcess {
    pid: u32,
    used_gpu_memory: u64,
    gpu_instance: u32,
    compute_instance: u32,
}

impl NvmlProcess {
    /// An entry of nothing: what the listing's buffer holds before NVML writes it.
    const EMPTY: Self = Self {
        pid: 0,
        used_gpu_memory: 0,
        gpu_instance: 0,
        compute_instance: 0,
    };
}

// SAFETY: NVML's entry points are thread-safe once initialised, and the reader holds only the library's handle, two
// of its functions and the device's handle, none of which is tied to a thread.
unsafe impl Send for NvmlReader {}
unsafe impl Sync for NvmlReader {}

impl NvmlReader {
    /// Opens NVML for the card at this PCI address; `None` when NVML is absent, refuses to initialise or does not
    /// know the card.
    #[must_use]
    pub(crate) fn open(pci_domain: u32, pci_bus: u32, pci_device: u32) -> Option<Self> {
        type Init = unsafe extern "C" fn() -> c_int;
        type ByPci = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
        type Processes = unsafe extern "C" fn(*mut c_void, *mut u32, *mut NvmlProcess) -> c_int;
        type Memory = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
        type Shutdown = unsafe extern "C" fn() -> c_int;
        let bus_id =
            CString::new(format!("{pci_domain:08X}:{pci_bus:02X}:{pci_device:02X}.0")).ok()?;
        #[cfg(windows)]
        let name = c"nvml.dll";
        #[cfg(not(windows))]
        let name = c"libnvidia-ml.so.1";
        // SAFETY: the name is NUL-terminated; the module stays loaded until this reader drops or the open fails below.
        let library = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if library.is_null() {
            return None;
        }
        let opened = (|| {
            let resolve = |name: &CStr| {
                // SAFETY: `library` is live and `name` is NUL-terminated.
                let address = unsafe { dlsym(library, name.as_ptr()) };
                (!address.is_null()).then_some(address)
            };
            // SAFETY: each address is the NVML export of that name, whose C signature is the type given (`_v3` and
            // `_v2` take the same entry layout).
            let (init, by_pci, processes, memory, shutdown) = unsafe {
                (
                    std::mem::transmute::<*mut c_void, Init>(resolve(c"nvmlInit_v2")?),
                    std::mem::transmute::<*mut c_void, ByPci>(resolve(
                        c"nvmlDeviceGetHandleByPciBusId_v2",
                    )?),
                    std::mem::transmute::<*mut c_void, Processes>(
                        resolve(c"nvmlDeviceGetComputeRunningProcesses_v3")
                            .or_else(|| resolve(c"nvmlDeviceGetComputeRunningProcesses_v2"))?,
                    ),
                    std::mem::transmute::<*mut c_void, Memory>(resolve(
                        c"nvmlDeviceGetMemoryInfo",
                    )?),
                    std::mem::transmute::<*mut c_void, Shutdown>(resolve(c"nvmlShutdown")?),
                )
            };
            // SAFETY: NVML's documented sequence; the handle is a valid local.
            unsafe {
                if init() != 0 {
                    return None;
                }
                let mut device: *mut c_void = std::ptr::null_mut();
                if by_pci(bus_id.as_ptr(), &mut device) != 0 {
                    shutdown();
                    return None;
                }
                Some(Self {
                    entries: std::sync::Mutex::new(vec![NvmlProcess::EMPTY; 64]),
                    library,
                    processes,
                    memory,
                    shutdown,
                    device,
                })
            }
        })();
        if opened.is_none() {
            // SAFETY: nothing resolved from the module is kept.
            unsafe { dlclose(library) };
        }
        opened
    }

    /// **The card's free bytes as NVML counts them now** (on Linux `cuMemGetInfo`'s figure to the byte, driver 580 on an
    /// RTX 3090), with no lock of a CUDA context; `None` where NVML does not state it (a card that shares the host's
    /// memory).
    fn free(&self) -> Option<u64> {
        let mut memory = NvmlMemory::default();
        // SAFETY: the device handle is NVML's for this reader's life; the out structure is a valid local.
        (unsafe { (self.memory)(self.device, &mut memory) } == 0).then_some(memory.free)
    }

    /// **NVML's listing of this process on the card, now** ([`ProcessListing`]): one call into NVML, about 16 µs on
    /// the GB10, into a buffer kept between readings. A listing longer than the buffer is asked again at the count
    /// NVML answered.
    #[must_use]
    pub(crate) fn read(&self) -> ProcessListing {
        const NVML_ERROR_INSUFFICIENT_SIZE: c_int = 7;
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for _ in 0..3 {
            let mut count = entries.len() as u32;
            // SAFETY: the device handle is NVML's for this reader's life; the count is the entries' length.
            let code = unsafe { (self.processes)(self.device, &mut count, entries.as_mut_ptr()) };
            if code == NVML_ERROR_INSUFFICIENT_SIZE && count as usize > entries.len() {
                // more processes than the buffer holds: NVML answered how many (a few more may start meanwhile)
                entries.resize(count as usize + 16, NvmlProcess::EMPTY);
                continue;
            }
            if code != 0 {
                return ProcessListing::Failed;
            }
            let listed = &entries[..(count as usize).min(entries.len())];
            return own_entry(listed, std::process::id());
        }
        ProcessListing::Failed
    }
}

/// **What NVML's list of a card's compute processes says of this process.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProcessListing {
    /// The card memory NVML counts for this process.
    Entry(u64),
    /// The list holds no entry of this process's id. **Not a zero**: a process whose context is open on the card and
    /// that NVML does not list is one NVML cannot see by this id (in a container with its own PID namespace NVML
    /// lists the host's ids, so no entry ever matches), and believing a zero there would leave a report that never
    /// falls as the backend allocates.
    NoEntry,
    /// The listing failed, or the entry's memory is NVML's "not available" (all ones).
    Failed,
}

/// This process's entry among `listed` ([`ProcessListing`]).
fn own_entry(listed: &[NvmlProcess], own: u32) -> ProcessListing {
    /// `NVML_VALUE_NOT_AVAILABLE` in a 64-bit field.
    const NOT_AVAILABLE: u64 = u64::MAX;
    match listed.iter().find(|entry| entry.pid == own) {
        Some(entry) if entry.used_gpu_memory == NOT_AVAILABLE => ProcessListing::Failed,
        Some(entry) => ProcessListing::Entry(entry.used_gpu_memory),
        None => ProcessListing::NoEntry,
    }
}

impl Drop for NvmlReader {
    fn drop(&mut self) {
        // SAFETY: NVML was initialised by `open`; nothing resolved from the module is used after the unload.
        unsafe {
            (self.shutdown)();
            dlclose(self.library);
        }
    }
}

/// **The card memory this process holds, from NVML**, read once ([`NvmlReader`], opened and dropped): the
/// reading of a card whose free memory is not the process's (an integrated card's moves with the host's page cache).
/// `None` when NVML is absent, refuses, or lists no entry of this process ([`ProcessListing::NoEntry`]).
#[must_use]
pub fn nvml_process_used_memory(pci_domain: u32, pci_bus: u32, pci_device: u32) -> Option<u64> {
    match NvmlReader::open(pci_domain, pci_bus, pci_device)?.read() {
        ProcessListing::Entry(held) => Some(held),
        ProcessListing::NoEntry | ProcessListing::Failed => None,
    }
}

/// **The machine's physical memory on Windows, from `GlobalMemoryStatusEx`**: `(available, total)` in bytes, `None` when the
/// call refuses. Linux does not call this (its host figure is read from `/proc/meminfo` by the host).
#[cfg(windows)]
#[must_use]
pub fn windows_host_memory() -> Option<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `status` is a valid MEMORYSTATUSEX with its length set, as the call requires.
    let answered = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    (answered && status.total_phys > 0).then_some((status.avail_phys, status.total_phys))
}

#[cfg(unix)]
const LOCK_EXCLUSIVE_NONBLOCKING: c_int = 2 | 4;

/// `LockFileEx` over the file's first byte, exclusive and failing at once: the Windows form of the
/// advisory lock, released when the handle closes.
#[cfg(windows)]
fn lock_first_byte(file: &std::fs::File) -> bool {
    use std::os::windows::io::AsRawHandle;
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 1;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 2;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LockFileEx(
            file: *mut c_void,
            flags: u32,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut [u64; 4],
        ) -> i32;
    }
    // The OVERLAPPED structure, all zero: offset zero, no event, synchronous.
    let mut overlapped = [0_u64; 4];
    // SAFETY: the handle is open for as long as `file` is, and `overlapped` outlives the call.
    unsafe {
        LockFileEx(
            file.as_raw_handle(),
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            &raw mut overlapped,
        ) != 0
    }
}

/// Takes the advisory per-card lock (one GPU process per card, keyed by PCI address so the device
/// order does not matter). The lock lives as long as the returned file.
fn lock_card(info: &CardInfo) -> Result<std::fs::File, DriverError> {
    let path = std::env::temp_dir().join(format!(
        "tenta-nvidia-card-{:04x}-{:02x}-{:02x}.lock",
        info.pci_domain, info.pci_bus, info.pci_device
    ));
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|error| refusal("card-lock", format!("{}: {error}", path.display())))?;
    #[cfg(unix)]
    let held = {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is open for as long as `file` is.
        let status = unsafe { flock(file.as_raw_fd(), LOCK_EXCLUSIVE_NONBLOCKING) };
        status == 0
    };
    #[cfg(windows)]
    let held = lock_first_byte(&file);
    if !held {
        return Err(refusal(
            "card-lock",
            format!(
                "card {} is held by another opener ({})",
                info.ordinal,
                path.display()
            ),
        ));
    }
    Ok(file)
}

/// **`length` zeroed bytes of host memory, or `None` where the allocator refuses them**: a zeroed allocation, so the
/// operating system gives its pages as they are first written (a load's staging arena is written chunk by chunk), and
/// a refusal comes back as a value where `vec![0; length]` aborts the process.
#[must_use]
pub fn zeroed_host_bytes(length: usize) -> Option<Vec<u8>> {
    if length == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<u8>(length).ok()?;
    // SAFETY: the layout has a nonzero size. `alloc_zeroed` answers null or a block of `length` bytes, every one
    // initialised to zero, at alignment 1 from the global allocator: exactly what a `Vec<u8>` of length and capacity
    // `length` owns, and it frees the block with this same layout.
    unsafe {
        let pointer = std::alloc::alloc_zeroed(layout);
        if pointer.is_null() {
            return None;
        }
        Some(Vec::from_raw_parts(pointer, length, length))
    }
}

/// The bytes of memory the host reports available (`MemAvailable`, Linux), else `None`: what a card that shares the host's
/// memory ([`CardInfo::integrated`]) has free, page cache the kernel gives back at an allocation included.
#[must_use]
pub fn host_available_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// An opened card: its primary context, retained for as long as the value lives.
pub struct Card {
    _lock: std::fs::File,
    driver: Arc<Driver>,
    device: CuDevice,
    context: CuContext,
    info: CardInfo,
    /// **The card's one byte budget over every workspace loaded on it** (the memory plan's A12): the opened card owns it, so
    /// it dies with the card and a reopened card starts clean.
    ledger: tenta_cache::device_ledger::DeviceLedger,
    /// **The card's graph class and ordinary memory accounts of [`Self::ledger`]** (ADR-0069 step 2a), one of each a card,
    /// opened at their first use.
    graph_account: std::sync::OnceLock<Option<tenta_cache::device_ledger::Account>>,
    ordinary_account: std::sync::OnceLock<Option<tenta_cache::device_ledger::Account>>,
    /// **The driver's count of this process's memory on the card, kept open** ([`Self::process_memory`]): opened at
    /// its first reading, `None` inside where NVML is absent.
    process_memory: std::sync::OnceLock<Option<NvmlReader>>,
    /// Whether the card reads host memory through the host's page tables, read once ([`Self::mark_host_pages_used`]).
    host_page_tables: std::sync::OnceLock<bool>,
    /// **The card's free memory as the serving threads read it** ([`Self::free_memory`]).
    free_figure: super::free_figure::FreeFigure,
    /// **Every stream of the card that is alive, with its kind** ([`Card::create_stream`] adds one, its drop takes it
    /// out after waiting for it): what [`Card::synchronize`] waits, less the non-blocking ones. Held locked across
    /// those waits, so no stream is destroyed while it is waited for.
    streams: std::sync::Mutex<Vec<(usize, StreamKind)>>,
    /// **The card's capture gate**: the thread that holds a graph capture open on one of the card's streams
    /// ([`Stream::begin_capture`] to [`Stream::end_capture`]). [`Card::synchronize`] waits it out and holds the gate
    /// while it waits, because the driver refuses a wait of the legacy stream, from any thread, while a blocking
    /// stream of the context captures.
    capture: std::sync::Mutex<CaptureGate>,
    /// Signalled when [`Self::capture`] is given back.
    capture_ended: std::sync::Condvar,
    /// **The card's one window of copy batches in flight** (the shared `CopyQueue::batches_in_flight` contract: one
    /// count a card that every model's queue on it submits through): the event recorded after each batch any model's
    /// transfer queue submitted on the card and not yet seen complete, by way ([`Self::copy_batch`]). Weak, since the
    /// event holds the card: the queue that submitted a batch holds it until it sees it complete, so a batch whose event
    /// is gone is complete.
    copy_batch: std::sync::Mutex<super::CopyWindow<std::sync::Weak<Event>>>,
    /// **Whether a stream of the card waits on a word the host writes** ([`Card::stream_wait_gate`]): the open-time
    /// known-answer probe's verdict, `Err` its refusal's name.
    stream_wait: std::sync::OnceLock<Result<(), String>>,
    /// **Which served models on this card hold a step in flight** ([`super::CardSteps`]).
    steps: super::CardSteps,
    /// Whether the card's context ever worked with another card's ([`Self::meet`]).
    met: std::sync::atomic::AtomicBool,
}

/// **What each card that shares the host's memory had before this process's backend took anything**
/// ([`Card::report_free`]), by the card's PCI address: the host's available memory at the process's first report of
/// the card plus what the backend held then, **and which figure "held" is** ([`HeldSource`]), fixed with it.
/// **The process's, not an opened card's**: the host reads a card's report
/// through more than one opening of it (a probe that opens and closes the card before the serving session opens it
/// again), and a figure that began again at each opening would differ from the last by whatever the page cache and
/// the host's own allocations moved between them, which is the noise this reading exists to remove. **The
/// consequence**: the figure is what the card had before this process's backend took anything, for the process's
/// life; a card reopened much later still reads from it, and so does the card of a backend destroyed and created
/// again in one process (it is never reset). Other processes' later use is not in it: the one place that sees it is
/// a map's room pre-check ([`Card::free_memory`]: the host's available memory, read live).
static FIRST_FREE: std::sync::Mutex<Vec<FirstFree>> = std::sync::Mutex::new(Vec::new());

/// A card's PCI address: its domain, bus and device.
type PciAddress = (u32, u32, u32);

/// A card's entry of [`FIRST_FREE`].
struct FirstFree {
    address: PciAddress,
    /// What the card had before this process's backend took anything.
    first: u64,
    /// Which figure the card's reports subtract, for the process's life.
    source: HeldSource,
    /// The last figure the source answered: what a report subtracts where the driver's count cannot be read now.
    last_held: u64,
    /// Whether the kept-count sentence was said for this card.
    kept_count_said: bool,
}

/// **Which figure a card's reports subtract as what the backend holds**, fixed at the process's first report of the
/// card and kept: the two figures differ by everything the ledger does not hold yet (the CUDA context, seats-mode
/// pools, lanes, a drafter's load: more than a gigabyte on the 27B), so a report that took one and then the other
/// would jump by that much with nothing allocated or freed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeldSource {
    /// NVML's count of this process on the card ([`Card::process_memory`]).
    Driver,
    /// What the card's ledger backs: NVML is absent, failed at the first report or lists no entry of this process.
    Ledger,
}

/// How often the first report of a card asks NVML for this process's count before it settles for the ledger.
const FIRST_READING_TRIES: usize = 3;

/// **A report of a card that shares the host's memory** ([`Card::report_free`]): the card's first figure in `firsts`
/// less what the backend holds now by the card's source. `driver` reads NVML's count of this process and `backed`
/// the ledger's backed bytes; both are read here, under the lock, so two reports in flight cannot store an older
/// count after a newer one.
///
/// **The first report of a card fixes both**: the source is the driver's count where NVML answers one, asked up
/// to [`FIRST_READING_TRIES`] times a millisecond apart (one failed listing, or a context NVML does not list yet,
/// must not put the process on the ledger for its life), else the ledger, said on stderr; the first figure is the
/// host's available memory now plus that holding, at most the card's total. `None` where they are still to fix and
/// the host's available memory cannot be read.
///
/// **Afterwards the source changes in one case only, where it moves no figure**: a card on the ledger whose ledger
/// still backs nothing is moved to the driver's count the first time NVML answers one, its first figure raised by
/// that count, so the report before and after is the same number (first less nothing; first plus the count less
/// the count), except where the raised figure would pass the card's total: it is held to the total and the report
/// then falls by the excess, once. Card bytes taken outside the ledger between the first report and that
/// move are in the count from then on and were invisible before it. Past that, under [`HeldSource::Driver`] a reading NVML does not answer subtracts the last count it
/// did (said once a card), never the ledger's figure; under [`HeldSource::Ledger`] with anything backed a count
/// NVML answers later is not read.
fn report_of(
    firsts: &std::sync::Mutex<Vec<FirstFree>>,
    address: PciAddress,
    total: u64,
    available: impl FnOnce() -> Option<u64>,
    mut driver: impl FnMut() -> Option<u64>,
    backed: impl Fn() -> u64,
) -> Option<u64> {
    let mut firsts = firsts
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(card) = firsts.iter_mut().find(|card| card.address == address) {
        let held = match card.source {
            HeldSource::Driver => driver().unwrap_or_else(|| {
                if !card.kept_count_said {
                    card.kept_count_said = true;
                    eprintln!(
                        "tenta-backend-nvidia device_free source=driver held=last-known bytes={}: NVML did not \
                         answer this process's card memory; the report keeps the last count it answered",
                        card.last_held
                    );
                }
                card.last_held
            }),
            HeldSource::Ledger => {
                let backed = backed();
                // the driver's count is asked only while the ledger backs nothing: past that it is not read
                let count = if backed == 0 { driver() } else { None };
                match count {
                    Some(count) => {
                        card.first = card.first.saturating_add(count).min(total);
                        card.source = HeldSource::Driver;
                        eprintln!(
                            "tenta-backend-nvidia device_free source=driver (NVML answers now; the ledger backed \
                             nothing yet, so no figure moves) first={} held={count}",
                            card.first
                        );
                        count
                    }
                    None => backed,
                }
            }
        };
        card.last_held = held;
        return Some(card.first.saturating_sub(held));
    }
    let mut count = driver();
    for _ in 1..FIRST_READING_TRIES {
        if count.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
        count = driver();
    }
    let (source, held) = match count {
        Some(held) => (HeldSource::Driver, held),
        None => (HeldSource::Ledger, backed()),
    };
    let first = available()?.saturating_add(held).min(total);
    match source {
        HeldSource::Driver => eprintln!(
            "tenta-backend-nvidia device_free source=driver (NVML's count of this process) first={first} held={held}"
        ),
        HeldSource::Ledger => eprintln!(
            "tenta-backend-nvidia device_free source=ledger first={first} held={held}: NVML does not count this \
             process's card memory (absent, failed, or no entry of this process id: a container's PID namespace), \
             so the report subtracts what the card's ledger backs. The ledger does not hold the CUDA context, \
             seats-mode pools, verify lanes, saved sets or a drafter's load yet, so the report reads free by that \
             much more than is (about 1.2 GB on a 27B with its drafter)"
        ),
    }
    firsts.push(FirstFree {
        address,
        first,
        source,
        last_held: held,
        kept_count_said: false,
    });
    Some(first.saturating_sub(held))
}

/// A card's capture gate: the thread that holds graph captures open on the card's streams, and how many (a thread
/// may nest captures on two of its streams; the gate is given back with the last).
type CaptureGate = Option<(std::thread::ThreadId, usize)>;

/// **The longest a capture waits for the card's gate before it is skipped** ([`Stream::begin_capture`]): the gate is
/// another thread's capture or a wait of the card in progress. A capture is an optimisation (the graph's replay), and
/// nothing has been done when it begins, so past the bound the launches simply run uncaptured. A capture records one
/// decode step's launches and nothing runs: the longest on the GB10's 27B with its drafter is 494 µs
/// (`tenta nvidia decode_graphs .. longest_capture_us=494`), and a wait of the card is a step's length. One second
/// is far past both, so a thread the scheduler holds off a loaded machine is not what skips a capture.
const CAPTURE_WAIT_BOUND: std::time::Duration = std::time::Duration::from_secs(1);

#[cfg(test)]
thread_local! {
    /// A test's switch: this thread's captures are skipped as a gate not taken within the bound skips them.
    pub(crate) static SKIP_CAPTURES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Says once a process that a capture was skipped for the gate.
fn say_capture_skipped() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        eprintln!("tenta-backend-nvidia capture skipped reason=capture-gate-wait-past-bound");
    });
}

/// The longest graph capture of this process, in microseconds ([`longest_capture_us`]).
static LONGEST_CAPTURE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// **The longest graph capture of this process so far**, begin to end: what another thread's wait of the card can be
/// held out for once (`Card::synchronize`'s capture gate).
#[must_use]
pub(crate) fn longest_capture_us() -> u64 {
    LONGEST_CAPTURE_US.load(std::sync::atomic::Ordering::Relaxed)
}

/// **The granule the card's class accounts are charged in**: the driver's allocation granule, an allocation of at least
/// this many bytes taking whole granules.
pub const CLASS_GRANULE: u64 = 2 << 20;

// SAFETY: a context handle is usable from any thread once made current there, and `bind` does that
// before every call.
unsafe impl Send for Card {}
unsafe impl Sync for Card {}

impl Drop for Card {
    /// **A context that worked with another card's stays until the process ends.** The driver (615.78.08) crashed
    /// or never came back inside the release of such a context, behind that of the first of them, in five of ten ends of a tensor
    /// group of Nano on four RTX 3090s, with every stream waited for. Every buffer, stream and event of the
    /// card is gone by now, and a card that is opened again gets the same context. One hold a device keeps it, so what stays of a
    /// process that opens cards many times is what stays of the first time.
    fn drop(&mut self) {
        static HELD: std::sync::Mutex<std::collections::BTreeSet<CuDevice>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let met = *self.met.get_mut();
        let mut held = HELD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if met && held.insert(self.device) {
            // the context's threads run the driver's code, so the library stays as well
            std::mem::forget(Arc::clone(&self.driver));
            return;
        }
        drop(held);
        // SAFETY: the context was retained by `open` and every child value holds an `Arc<Card>`.
        unsafe { (self.driver.entries.primary_release)(self.device) };
    }
}

impl Card {
    pub fn info(&self) -> &CardInfo {
        &self.info
    }

    /// **Whether the card's kernels read pageable host memory where it lies, through the host's page tables**
    /// (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS` and `..._USES_HOST_PAGE_TABLES`, both set on the GB10): a kernel then
    /// reads a mapped file's pages at the mapping's address, coherently with the host's writes, with no registration.
    ///
    /// # Errors
    /// The driver's refusal of the attribute reads.
    pub fn reads_pageable_memory(&self) -> Result<bool, DriverError> {
        Ok(self.driver.attribute(self.device, 88)? != 0
            && self.driver.attribute(self.device, 100)? != 0)
    }

    /// **Mark the host pages of a copy used just before the card copies them**, one byte read a page, on a card that goes
    /// through the host's page tables ([`Self::reads_pageable_memory`]); on every other card nothing. A system short of
    /// memory marks a process's pages unused to see which are used again, registered and locked ones too, and there the
    /// card's first access to each then takes a fault: 47 to 78 ms for the 31.65 MB of a state where the copy takes 0.55
    /// (measured, one GB10, `evidence/TF-P02-142/nvidia-host-pages-marked-unused-20261228.md`). The host's own access sets
    /// the mark without a fault. A hint: marks cleared again before the copy runs cost time and no byte.
    ///
    /// # Safety
    /// `start..start + bytes` is live host memory for the call. A copy in flight may write it meanwhile: what is read here is
    /// dropped.
    unsafe fn mark_host_pages_used(&self, start: *const u8, bytes: usize) {
        if bytes == 0
            || !*self
                .host_page_tables
                .get_or_init(|| self.reads_pageable_memory().unwrap_or(false))
        {
            return;
        }
        // the first byte of the range, then of every page that begins inside it
        let first = HOST_PAGE - start.addr() % HOST_PAGE;
        for at in std::iter::once(0).chain((first..bytes).step_by(HOST_PAGE)) {
            // SAFETY: inside the live range (the caller's promise); a volatile read that nothing is made of.
            unsafe { start.add(at).read_volatile() };
        }
    }

    pub fn driver(&self) -> &Arc<Driver> {
        &self.driver
    }

    /// Makes the card's context current on the calling thread, unless it already is: setting it costs the driver
    /// a lock, which threads of a tensor group stepping their own cards would contend for on every launch.
    fn bind(&self) -> Result<(), DriverError> {
        let mut current: CuContext = std::ptr::null_mut();
        // SAFETY: a valid out-pointer.
        self.driver.check("cuCtxGetCurrent", unsafe {
            (self.driver.entries.ctx_get_current)(&raw mut current)
        })?;
        if current == self.context {
            return Ok(());
        }
        // SAFETY: the context is live while `self` is.
        self.driver.check("cuCtxSetCurrent", unsafe {
            (self.driver.entries.ctx_set_current)(self.context)
        })
    }

    /// **Waits for everything queued on the card but what is on a non-blocking stream**: every blocking stream of
    /// the card ([`StreamKind::blocking`], each by its own `cuStreamSynchronize`), then the legacy default stream.
    /// It is `cuCtxSynchronize` less the non-blocking streams, and while the card has none (no transfer stream
    /// exists before ADR-0069 step 3's NVIDIA 3a) it waits for exactly what `cuCtxSynchronize` waited for: a
    /// stream's drop waits for its own work before it leaves the registry ([`Stream`]'s drop), so nothing queued on
    /// a stream that no longer exists is left out either. **Why not the context's synchronize**: that one "blocks
    /// until the current context has completed all preceding requested tasks", a transfer stream's included, so a
    /// step that ended in it would wait for a whole export.
    ///
    /// **Graph captures.** On the capturing thread the driver refuses this wait
    /// (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`) as it refused the context's synchronize, and invalidates the
    /// capture either way: no caller waits the card inside its own capture. **Another thread's capture is waited
    /// out first**: the card is one for every model of the process and two models may step on two threads, and
    /// while any blocking stream of the context captures the driver refuses both that stream's wait and the
    /// legacy stream's (`CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`: it "would make the legacy stream depend on a
    /// capturing blocking stream"), from any thread, invalidating the capture. Passing the capturing stream over
    /// is therefore not enough (measured on the GB10); the wait and a capture are serialized by the card's capture
    /// gate. **What the gate costs**: a wait of the card is held out for the length of another thread's capture
    /// (one decode step's launches recorded: `tenta nvidia decode_graphs .. longest_capture_us=` prints the longest),
    /// so a step on another model of the card can wait that long once, at a seal or at a width's first lazy
    /// recording; and since the gate is held across this wait, a capture on another thread is held out a whole wait
    /// of the card, a step's length, and is skipped where that passes [`CAPTURE_WAIT_BOUND`] (its launches run
    /// uncaptured). **This wait itself is never bounded** ([`Self::wait_out_another_threads_capture`]): its callers
    /// stand at the end of a word whose kernels are queued, or before a free, and must wait.
    /// **What the gate does not cover**: another thread's synchronous copies, fills and launches with no stream
    /// are still refused by the driver while a stream captures (`..._IMPLICIT`) and invalidate that capture. The
    /// serving loop is one thread a server, so this is not reached today; a second serving thread on one card
    /// needs the gate around those too.
    ///
    /// The registry is held locked across the waits, so a stream is never destroyed under its own wait (a handle
    /// copied out and waited after its stream's destroy would be a wait on a dead handle); a thread that creates or
    /// drops a stream of this card meanwhile waits for them, a step's length.
    ///
    /// # Errors
    /// The driver's first refusal of a wait (an operation queued on that stream failed), answered after every
    /// stream and the legacy stream were waited.
    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.bind()?;
        // no other thread's capture is open while the card is waited, and none opens until the wait is over
        let _no_capture = self.wait_out_another_threads_capture();
        let streams = self
            .streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut first_refusal = Ok(());
        for (handle, kind) in streams.iter() {
            if !kind.is_blocking() {
                continue;
            }
            // SAFETY: the stream is alive (it is in the registry, which is locked) and the context is current.
            let waited = self.driver.check("cuStreamSynchronize", unsafe {
                (self.driver.entries.stream_synchronize)(*handle as CuStream)
            });
            // every stream is waited whatever one of them answers: the callers free memory after this
            if first_refusal.is_ok() {
                first_refusal = waited;
            }
        }
        // SAFETY: the null handle is the legacy default stream of the current context.
        let legacy = self.driver.check("cuStreamSynchronize", unsafe {
            (self.driver.entries.stream_synchronize)(std::ptr::null_mut())
        });
        first_refusal.and(legacy)
    }

    /// **Waits until no other thread holds a graph capture open on this card, and answers the gate held**: while
    /// the answer lives no capture begins ([`Stream::begin_capture`] takes the same gate). A capture of the calling
    /// thread's own does not make it wait (the driver then refuses the wait, as it always did).
    ///
    /// **Not bounded, by decision**: every caller of the card's wait must wait (a step's end, whose kernels are
    /// queued; a free or an unmap, which must not go under running work), so there is nothing truthful a bound could
    /// answer. A capture's guard returns the gate on every return and unwinding, so this ends unless a thread is
    /// stuck for ever inside a capture's launches in the driver, and that thread's own model is hung in the same
    /// call. A fence after some seconds would add a constant with nothing behind it.
    fn wait_out_another_threads_capture(&self) -> std::sync::MutexGuard<'_, CaptureGate> {
        let own = std::thread::current().id();
        let gate = self
            .capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.capture_ended
            .wait_while(gate, |capturing| {
                capturing.is_some_and(|(thread, _)| thread != own)
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// **Takes the card's capture gate for the calling thread within [`CAPTURE_WAIT_BOUND`] of the call, or
    /// answers that it could not**: the gate is another thread's capture, or held by a wait of the card (which holds
    /// it across its stream waits). The bound covers the gate's lock itself: it is tried, never waited on.
    fn take_the_capture_gate(&self) -> bool {
        let own = std::thread::current().id();
        let entered = std::time::Instant::now();
        loop {
            let gate = match self.capture.try_lock() {
                Ok(gate) => Some(gate),
                Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            };
            if let Some(mut gate) = gate
                && gate.is_none_or(|(thread, _)| thread == own)
            {
                let depth = gate.map_or(0, |(_, depth)| depth);
                *gate = Some((own, depth + 1));
                return true;
            }
            if entered.elapsed() >= CAPTURE_WAIT_BOUND {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
    }

    /// How many streams of the card are alive (the registry [`Self::synchronize`] reads).
    #[cfg(test)]
    pub(crate) fn live_streams(&self) -> usize {
        self.streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// **A tensor map** (`CUtensorMap`, 128 bytes) over a two-dimensional `u8` tensor in device memory: `inner_bytes`
    /// contiguous bytes a row, `rows` rows `row_stride_bytes` apart, copied in boxes of `box_inner` bytes by `box_rows`
    /// rows, with the shared-memory swizzle `swizzle` (0 none, 1 32 B, 2 64 B, 3 128 B). The map is what
    /// `cp.async.bulk.tensor` reads: pass it as [`Arg::Map`], or upload it to device memory and pass its address.
    ///
    /// # Errors
    /// Rows past the end of the view, or a driver refusal (a misaligned address or stride, a box past the limits).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tensor_map_2d(
        &self,
        view: &DeviceView<'_>,
        inner_bytes: u64,
        rows: u64,
        row_stride_bytes: u64,
        box_inner: u32,
        box_rows: u32,
        swizzle: u32,
    ) -> Result<[u8; 128], DriverError> {
        #[repr(C, align(64))]
        struct Map([u8; 128]);
        let end = rows.checked_sub(1).and_then(|above| {
            let last = above.checked_mul(row_stride_bytes)?;
            last.checked_add(inner_bytes)
        });
        if end.is_none_or(|end| end > view.len() as u64) {
            return Err(refusal(
                "cuTensorMapEncodeTiled",
                "the rows pass the end of the view",
            ));
        }
        self.bind()?;
        let mut map = Map([0; 128]);
        let dims = [inner_bytes, rows];
        let strides = [row_stride_bytes];
        let boxes = [box_inner, box_rows];
        let element_strides = [1u32, 1];
        // SAFETY: valid out-map, dimension arrays of the stated rank and a live device address; data type 0 is
        // CU_TENSOR_MAP_DATA_TYPE_UINT8, interleave 0 none, L2 promotion 2 (128 B), out-of-bounds fill 0 (zeros).
        self.driver.check("cuTensorMapEncodeTiled", unsafe {
            (self.driver.entries.tensor_map_encode_tiled)(
                std::ptr::addr_of_mut!(map).cast(),
                0,
                2,
                view.address(),
                dims.as_ptr(),
                strides.as_ptr(),
                boxes.as_ptr(),
                element_strides.as_ptr(),
                0,
                swizzle as c_int,
                2,
                0,
            )
        })?;
        Ok(map.0)
    }

    /// **The card's free memory**: what an allocation or a map can still take, with no question to the driver behind the
    /// first one ([`super::free_figure`]: the last reading, moved by this process's own allocations and maps, and read anew
    /// by a thread of its own). A road that must know asks ([`Self::measured_free_memory`]). **On a card that shares the
    /// host's memory** (the GB10) it is the host's available memory, read now and never past the card's total: the driver's
    /// figure leaves out the page cache the kernel gives back at an allocation (57 GB of model files read the 27B's window
    /// maps down to 2.7 GB "free"), so a map the memory holds was refused as a full pool.
    ///
    /// # Errors
    /// A driver refusal of the first question.
    pub fn free_memory(&self) -> Result<u64, DriverError> {
        if let Some(available) = self.shared_memory_free() {
            return Ok(available);
        }
        let (domain, bus, device) = (
            self.info.pci_domain,
            self.info.pci_bus,
            self.info.pci_device,
        );
        self.free_figure.answer(
            // under WDDM NVML counts what the driver's figure leaves out (other applications), so it is no reader for it
            move || {
                if cfg!(windows) {
                    return None;
                }
                let reader = NvmlReader::open(domain, bus, device)?;
                Some(move || reader.free())
            },
            || self.driver_free_memory(),
        )
    }

    /// **The card's free memory asked of the driver now** (on a card that shares the host's memory, the host's available
    /// memory): for a load, a measurement and a map the driver refused, never for a serving round, since the driver may hold
    /// the question for seconds. Under WDDM it does not see what other applications hold.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn measured_free_memory(&self) -> Result<u64, DriverError> {
        match self.shared_memory_free() {
            Some(available) => Ok(available),
            None => self.free_figure.measured(|| self.driver_free_memory()),
        }
    }

    /// The host's available memory where the card shares it, never past the card's total; `None` on a discrete card and
    /// where the host's figure cannot be read.
    fn shared_memory_free(&self) -> Option<u64> {
        self.info
            .integrated
            .then(host_available_memory)
            .flatten()
            .map(|available| available.min(self.info.total_memory))
    }

    /// `cuMemGetInfo`'s free bytes.
    fn driver_free_memory(&self) -> Result<u64, DriverError> {
        self.bind()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: valid out-pointers; the card's context is current.
        self.driver.check("cuMemGetInfo", unsafe {
            (self.driver.entries.mem_get_info)(&mut free, &mut total)
        })?;
        Ok(free as u64)
    }

    /// **The card memory this process holds now, as the driver counts it** (NVML's entry of this process, the reader
    /// kept open for the card's life): every allocation and every mapped granule of the process on this card,
    /// whichever engine made it. `None` where NVML is absent, its listing fails, or it lists no entry of this
    /// process ([`ProcessListing::NoEntry`]: the card's context is open, so that is not a zero).
    #[must_use]
    pub fn process_memory(&self) -> Option<u64> {
        let info = &self.info;
        let reader = self
            .process_memory
            .get_or_init(|| NvmlReader::open(info.pci_domain, info.pci_bus, info.pci_device));
        match reader.as_ref()?.read() {
            ProcessListing::Entry(held) => Some(held),
            ProcessListing::NoEntry | ProcessListing::Failed => None,
        }
    }

    /// **The free memory a placement report states for a card that shares the host's memory** (the GB10): what the
    /// card had before this process's backend took anything, less what the backend holds now ([`report_of`]: the
    /// driver's count of this process, or the ledger's backed bytes, whichever the process's first report of the
    /// card fixed). The first report fixes the former ([`FIRST_FREE`]) as the host's available memory then
    /// plus what the backend held then, so a first report taken after a build equals one taken before it less the
    /// build, and it stands through a close and a reopening of the card. **It moves by what the backend
    /// holds and by nothing else**: not by the page cache, nor by the host process's own allocations, which move the
    /// host's available memory and are the host's to count. It is not a live room: another process's later use is
    /// not in it (see [`FIRST_FREE`]). `None` for a discrete card, whose free
    /// memory is the driver's own figure, and where the host's available memory cannot be read.
    #[must_use]
    pub fn report_free(&self) -> Option<u64> {
        if !self.info.integrated {
            return None;
        }
        let address = (
            self.info.pci_domain,
            self.info.pci_bus,
            self.info.pci_device,
        );
        report_of(
            &FIRST_FREE,
            address,
            self.info.total_memory,
            host_available_memory,
            || self.process_memory(),
            || self.ledger.backed(),
        )
    }

    /// **Which figure this card's reports subtract, and the last one they did** (`"driver"` or `"ledger"`, and the
    /// bytes): `None` before the process's first report of the card. What the backstop line prints where the
    /// driver's count cannot be read now, so a card running on a kept count is visible at its next seal or attach.
    #[must_use]
    pub(crate) fn held_source(&self) -> Option<(&'static str, u64)> {
        let address = (
            self.info.pci_domain,
            self.info.pci_bus,
            self.info.pci_device,
        );
        FIRST_FREE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .find(|card| card.address == address)
            .map(|card| {
                let source = match card.source {
                    HeldSource::Driver => "driver",
                    HeldSource::Ledger => "ledger",
                };
                (source, card.last_held)
            })
    }

    /// **The free memory every report of the card states** (group 18's placement report and, under one byte budget,
    /// the seat capacity report's `card_free`): [`Self::report_free`] on a card that shares the host's memory, the
    /// driver's free memory on a discrete card, asked now ([`Self::measured_free_memory`]): a report closes over what the
    /// driver took for itself. **One definition for the reports**; a map's room pre-check reads [`Self::free_memory`]. The
    /// host's reports ask it at the start alone (`card_free_reported`), never in a round.
    ///
    /// # Errors
    /// The driver's refusal of the free-memory query.
    pub fn reported_free(&self) -> Result<u64, DriverError> {
        match self.report_free() {
            Some(free) => Ok(free),
            None => self.measured_free_memory(),
        }
    }

    /// **The reading the memory audit takes before an allocation, a module load or a graph's instantiation**
    /// (`--diagnostics nvidia-memory-audit` only; no serving road reads it). A discrete card: its free memory, as the
    /// audit has always read it. A card that shares the host's memory (the GB10): the card memory NVML counts for this
    /// process ([`nvml_process_used_memory`], zero before its first entry), because that card's free memory is the
    /// host's available memory ([`Self::free_memory`]), which moves with the host process's own allocations and the
    /// page cache and so measures no allocation.
    pub(crate) fn audit_before(&self) -> Option<u64> {
        if self.info.integrated {
            return Some(self.process_memory().unwrap_or(0));
        }
        self.measured_free_memory().ok()
    }

    /// **What the card took since [`Self::audit_before`] read `before`**: a discrete card's free memory's fall; on a
    /// card that shares the host's memory the rise of this process's card memory as NVML counts it.
    pub(crate) fn audit_fall(&self, before: u64) -> u64 {
        if self.info.integrated {
            return self
                .process_memory()
                .unwrap_or(before)
                .saturating_sub(before);
        }
        before.saturating_sub(self.measured_free_memory().unwrap_or(before))
    }

    #[track_caller]
    pub fn alloc(self: &Arc<Self>, bytes: usize) -> Result<DeviceBuffer, DriverError> {
        if bytes == 0 {
            return Err(refusal("cuMemAlloc", "a zero-byte allocation"));
        }
        self.bind()?;
        let audited = crate::diagnostics::memory_audit_on()
            .then(|| self.audit_before())
            .flatten();
        let mut pointer = 0;
        // SAFETY: valid out-pointer; the card's context is current.
        self.driver.check("cuMemAlloc", unsafe {
            (self.driver.entries.mem_alloc)(&mut pointer, bytes)
        })?;
        self.free_figure.took(bytes);
        if let Some(before) = audited {
            let fall = self.audit_fall(before);
            super::audit::alloc(pointer, bytes as u64, fall, std::panic::Location::caller());
        }
        Ok(DeviceBuffer {
            card: Arc::clone(self),
            pointer,
            bytes,
            owned: true,
            pages: None,
        })
    }

    /// Loads PTX text (NUL-terminated here) and returns the module; the JIT's error log is part of
    /// a refusal.
    pub fn load_ptx(self: &Arc<Self>, ptx: &str) -> Result<Arc<LoadedModule>, DriverError> {
        if ptx.as_bytes().contains(&0) {
            return Err(refusal("cuModuleLoadDataEx", "PTX text holds a NUL"));
        }
        self.bind()?;
        let audited = crate::diagnostics::memory_audit_on()
            .then(|| self.audit_before())
            .flatten();
        let mut image = Vec::with_capacity(ptx.len() + 1);
        image.extend_from_slice(ptx.as_bytes());
        image.push(0);
        let mut info_log = vec![0u8; JIT_LOG_BYTES];
        let mut error_log = vec![0u8; JIT_LOG_BYTES];
        let mut options = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut values: [*mut c_void; 4] = [
            info_log.as_mut_ptr().cast(),
            JIT_LOG_BYTES as *mut c_void,
            error_log.as_mut_ptr().cast(),
            JIT_LOG_BYTES as *mut c_void,
        ];
        let mut handle = std::ptr::null_mut();
        // SAFETY: the image is NUL-terminated; the option and value arrays have equal length and
        // the log buffers outlive the call.
        let code = unsafe {
            (self.driver.entries.module_load_data_ex)(
                &mut handle,
                image.as_ptr().cast(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if let Err(mut error) = self.driver.check("cuModuleLoadDataEx", code) {
            error.log = nul_terminated(&error_log);
            return Err(error);
        }
        if let Some(before) = audited {
            super::audit::module(self.audit_fall(before));
        }
        Ok(Arc::new(LoadedModule {
            card: Arc::clone(self),
            handle,
            info_log: nul_terminated(&info_log),
        }))
    }

    /// Note that the contexts of two cards work with each other, so that neither is released.
    fn meet(&self, peer: &Card) {
        for card in [self, peer] {
            card.met.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Lets this card address `peer`'s memory.
    pub fn enable_peer_access(&self, peer: &Card) -> Result<(), DriverError> {
        self.meet(peer);
        self.bind()?;
        // SAFETY: both contexts are live; flags must be zero.
        let code = unsafe { (self.driver.entries.enable_peer_access)(peer.context, 0) };
        // Already enabled is a success for this call's purpose (error 704).
        if code == 704 {
            return Ok(());
        }
        self.driver.check("cuCtxEnablePeerAccess", code)
    }

    /// Creates a stream of `kind` on the card (the one creator of streams: nothing else calls
    /// `cuStreamCreateWithPriority`).
    pub fn create_stream(self: &Arc<Self>, kind: StreamKind) -> Result<Stream, DriverError> {
        self.bind()?;
        let priority = if kind.urgent {
            let (mut least, mut greatest) = (0, 0);
            // SAFETY: valid out-pointers, current context.
            self.driver.check("cuCtxGetStreamPriorityRange", unsafe {
                (self.driver.entries.ctx_get_stream_priority_range)(&mut least, &mut greatest)
            })?;
            greatest
        } else {
            0
        };
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer; the flags and the priority are the kind's.
        self.driver.check("cuStreamCreateWithPriority", unsafe {
            (self.driver.entries.stream_create_with_priority)(&mut handle, kind.flags(), priority)
        })?;
        self.streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((handle as usize, kind));
        Ok(Stream {
            card: Arc::clone(self),
            handle,
            kind,
        })
    }
}

fn nul_terminated(buffer: &[u8]) -> String {
    let end = buffer
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(buffer.len());
    String::from_utf8_lossy(&buffer[..end]).trim().to_string()
}

/// **Device memory that grows and shrinks inside one address range** (the driver's virtual-memory API): the range is
/// reserved once, so every pointer into it is stable, and physical granules are mapped into it when something needs
/// them and unmapped when it does not, so the bytes return to the card. A kernel reads the range exactly as it reads a
/// [`DeviceBuffer`] ([`Self::buffer`]); a granule that is not mapped is not addressable.
pub struct GrowableBuffer {
    card: Arc<Card>,
    base: CuDevicePtr,
    reserved: usize,
    granule: usize,
    /// The physical allocation mapped at each granule of the range, if any (a run of granules shares one).
    mapped: Vec<Option<u64>>,
    /// **The mapped runs by their first granule**: its granules and the allocation that backs them, unmapped whole.
    runs: std::collections::BTreeMap<usize, (usize, u64)>,
    /// Allocations whose release failed after a failed map or a successful unmap.
    /// They stay charged until a final release attempt on drop.
    unreleased: Vec<(u64, usize)>,
    /// The first granules of the runs the last successful map made, for [`GrowableBuffer::undo_last_map`].
    last_map: Vec<usize>,
    /// **The granules of one extent**: no run crosses an extent boundary, so an unmap past a live top gives back every
    /// extent wholly past it. Derived from the buffer's unit at the reservation ([`Card::reserve_growable`]).
    extent: usize,
    /// **The workspace's account of the card's ledger**, when the buffer's maps are charged to the device's one byte budget:
    /// every map is a grant of it and every unmap gives bytes back.
    account: Option<Arc<tenta_cache::device_ledger::Account>>,
    /// **What the budget lacked at the last map it refused** ([`BUDGET_SHORT`]): the ledger's shortfall, `P`, the room or
    /// the cap, for a caller that tells the budget's refusal from the card's ([`Self::take_budget_shortfall`]).
    budget_shortfall: Option<tenta_cache::one_budget::Shortfall>,
    /// The ordinals of the other cards that reach what later maps give ([`Self::open_to`]).
    peers: Vec<i32>,
}

/// The refusal of a map the card's free memory is less than ([`GrowableBuffer::map_beside`]'s own room bound, which
/// the driver's `cuMemCreate` lacks): its sentence, read by the builds that name their sizes in an out-of-memory
/// refusal (`engine::ran_out_of_memory`).
pub const ROOM_PRECHECK_SHORT: &str =
    "out of device memory (the card's free memory is less than the range asks)";

/// The refusal of a map the device's one byte budget has no room for (the budget, not the card, is what is spent).
pub const BUDGET_SHORT: &str = "the device's one byte budget has no room for the range";

/// **Whether `account` refuses `bytes` more now**, nothing asked of it or granted: its own rule read
/// ([`tenta_cache::device_ledger::Account::bounds_short`]), the bytes a refused map took off its budget given back first
/// where the card has them free again (`free`, read just before).
fn account_refuses(account: &tenta_cache::device_ledger::Account, bytes: u64, free: u64) -> bool {
    if account.pool_shrunk() > 0 {
        account.recovered(free);
    }
    account.bounds_short(bytes).is_some()
}

/// The driver's `CUDA_ERROR_OUT_OF_MEMORY`.
pub const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;

impl DriverError {
    /// Whether this is [`BUDGET_SHORT`]: the budget refused, never the driver.
    #[must_use]
    pub fn is_budget_short(&self) -> bool {
        self.name == BUDGET_SHORT
    }

    /// Whether the driver answered `CUDA_ERROR_OUT_OF_MEMORY`: the card (on a card that shares the host's memory, the host)
    /// had no memory to give, which leaves the card's state as it was.
    #[must_use]
    pub const fn is_out_of_memory(&self) -> bool {
        self.code == CUDA_ERROR_OUT_OF_MEMORY
    }
}

impl Card {
    fn allocation_prop(&self) -> MemAllocationProp {
        MemAllocationProp {
            kind: MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: 0,
            location_kind: MEM_LOCATION_TYPE_DEVICE,
            location_id: i32::try_from(self.info().ordinal).unwrap_or(0),
            win32_handle_metadata: std::ptr::null_mut(),
            allocation_flags: [0; 8],
        }
    }

    /// The bytes of one mapped granule on this card (the driver's minimum allocation granularity).
    ///
    /// # Errors
    /// A driver refusal: a card or platform without virtual memory management.
    pub fn growable_granule(&self) -> Result<usize, DriverError> {
        self.bind()?;
        let prop = self.allocation_prop();
        let mut granule = 0usize;
        // SAFETY: valid in and out pointers; the card's context is current.
        self.driver.check("cuMemGetAllocationGranularity", unsafe {
            (self.driver.entries.vmm_granularity)(
                &mut granule,
                &prop,
                MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        })?;
        if granule == 0 {
            return Err(refusal("cuMemGetAllocationGranularity", "a zero granule"));
        }
        Ok(granule)
    }

    /// Reserves an address range of `bytes` (rounded up to whole granules) with nothing mapped in it, whose maps are cut
    /// into extents of the granules one `unit` takes (at least one): **a map makes one physical allocation a run of
    /// unmapped granules and no run crosses an extent**, so what is given back at once is a unit (a pool's trim step, a
    /// recurrent page, a whole ring record) while a cold prefill still makes a run of several granules an extent.
    ///
    /// # Errors
    /// A driver refusal, or a size of zero.
    #[track_caller]
    pub fn reserve_growable(
        self: &Arc<Self>,
        bytes: usize,
        unit: usize,
    ) -> Result<GrowableBuffer, DriverError> {
        let caller = std::panic::Location::caller();
        if bytes == 0 {
            return Err(refusal("cuMemAddressReserve", "a zero-byte reservation"));
        }
        let granule = self.growable_granule()?;
        let reserved = bytes
            .div_ceil(granule)
            .checked_mul(granule)
            .ok_or_else(|| refusal("cuMemAddressReserve", "a size past the address width"))?;
        let mut base = 0;
        // SAFETY: valid out-pointer; the card's context is current.
        self.driver.check("cuMemAddressReserve", unsafe {
            (self.driver.entries.vmm_address_reserve)(&mut base, reserved, granule, 0, 0)
        })?;
        if crate::diagnostics::memory_audit_on() {
            super::audit::reserve(base, reserved as u64, caller);
        }
        Ok(GrowableBuffer {
            card: Arc::clone(self),
            base,
            reserved,
            granule,
            mapped: vec![None; reserved / granule],
            runs: std::collections::BTreeMap::new(),
            unreleased: Vec::new(),
            last_map: Vec::new(),
            extent: unit.div_ceil(granule).max(1),
            account: None,
            budget_shortfall: None,
            peers: Vec::new(),
        })
    }

    /// **The card's graph class account** (ADR-0069 step 2a, `AccountClass::Graph`): every graph load on the card charges
    /// its weights span and seats' buffers to it under `cap`, the first caller's cap holding for the card's life.
    pub fn graph_account(&self, cap: u64) -> Option<&tenta_cache::device_ledger::Account> {
        self.graph_account
            .get_or_init(|| {
                self.ledger
                    .open(
                        tenta_cache::device_ledger::OwnerKey::UNNAMED,
                        tenta_cache::device_ledger::AccountClass::Graph { cap },
                        CLASS_GRANULE,
                    )
                    .ok()
            })
            .as_ref()
    }

    /// **The card's ordinary memory account** (ADR-0069 step 2a, `AccountClass::Ordinary`): the memory API's allocations,
    /// at most `rows` live of at most `most` bytes each, the first caller's bounds holding for the card's life.
    pub fn ordinary_account(
        &self,
        rows: u32,
        most: u64,
    ) -> Option<&tenta_cache::device_ledger::Account> {
        self.ordinary_account
            .get_or_init(|| {
                self.ledger
                    .open(
                        tenta_cache::device_ledger::OwnerKey::UNNAMED,
                        tenta_cache::device_ledger::AccountClass::Ordinary { rows, most },
                        CLASS_GRANULE,
                    )
                    .ok()
            })
            .as_ref()
    }

    /// **The card's ledger** (the memory plan's A12): one byte budget every workspace on this card draws its maps from.
    #[must_use]
    pub fn ledger(&self) -> &tenta_cache::device_ledger::DeviceLedger {
        &self.ledger
    }

    /// **Which served models on this card hold a step in flight** ([`super::CardSteps`]).
    #[must_use]
    pub(crate) const fn steps(&self) -> &super::CardSteps {
        &self.steps
    }
}

impl GrowableBuffer {
    /// The bytes of one granule: every map and unmap is in whole granules.
    pub fn granule(&self) -> usize {
        self.granule
    }

    /// The bytes of the reserved range.
    pub fn reserved(&self) -> usize {
        self.reserved
    }

    /// The bytes physically mapped now.
    pub fn mapped_bytes(&self) -> usize {
        self.mapped.iter().flatten().count() * self.granule
    }

    /// **Charges this buffer's maps to `account`** from now on, the bytes it holds mapped already included.
    ///
    /// # Errors
    /// [`BUDGET_SHORT`] when the account's budget has no room for the bytes already mapped.
    pub fn attach_account(
        &mut self,
        account: Arc<tenta_cache::device_ledger::Account>,
    ) -> Result<(), DriverError> {
        let held = self.mapped_bytes() as u64;
        if held > 0 {
            let grant = account
                .request(held)
                .map_err(|_| refusal("cuMemCreate", BUDGET_SHORT))?;
            account.mapped(grant);
        }
        self.account = Some(account);
        Ok(())
    }

    /// **Charges this buffer's later maps to `account`**, the bytes it holds mapped now left to the count that holds them
    /// (a step buffer's floor, counted among the step buffers): every later map is a grant and every unmap of it gives back.
    pub fn charge_later_maps(&mut self, account: Arc<tenta_cache::device_ledger::Account>) {
        self.account = Some(account);
    }

    /// **Ends [`Self::charge_later_maps`]' charge**: nothing later is granted or given back through the account (a buffer
    /// whose charged maps are unmapped already, before it drops with bytes another count holds).
    pub fn detach_account(&mut self) {
        self.account = None;
    }

    /// **These cards reach what is mapped from now on**, which a copy between cards needs of a range such as this one: the
    /// contexts' own word for it ([`Card::enable_peer_access`]) leaves reserved ranges out.
    pub fn open_to<'a>(&mut self, peers: impl IntoIterator<Item = &'a Arc<Card>>) {
        let own = self.card.info().ordinal;
        let peers = peers.into_iter().map(|peer| peer.info().ordinal);
        let peers = peers.filter(|&peer| peer != own);
        self.peers = peers.filter_map(|peer| i32::try_from(peer).ok()).collect();
    }

    /// **The bytes of one extent**: no mapped run crosses an extent's boundary, so an unmap of a whole extent gives every run
    /// in it back.
    pub fn extent_bytes(&self) -> usize {
        self.extent * self.granule
    }

    /// **Whether the budget this buffer's maps are charged to refuses `bytes` more now**, read by the account's own rule
    /// without asking ([`tenta_cache::device_ledger::Account::bounds_short`]): a map over several buffers is refused so
    /// before the first of them is mapped. `free` is the card's free memory read just before, nothing mapped since: a
    /// budget a refused map shrank takes back what the card can give again first, as [`Self::map_beside`] does. Never
    /// without an account.
    pub fn budget_refuses(&self, bytes: u64, free: u64) -> bool {
        self.account
            .as_ref()
            .is_some_and(|account| account_refuses(account, bytes, free))
    }

    /// The account of the card's ledger this buffer's maps are charged to, if any.
    pub fn account(&self) -> Option<&Arc<tenta_cache::device_ledger::Account>> {
        self.account.as_ref()
    }

    /// Whether every byte of `offset..offset + len` lies in a mapped granule.
    pub fn is_mapped(&self, offset: usize, len: usize) -> bool {
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        end <= self.reserved
            && (offset / self.granule..end.div_ceil(self.granule)).all(|g| self.mapped[g].is_some())
    }

    /// A non-owning view over the whole reserved range for kernels that take whole buffers; the caller keeps this buffer
    /// alive for as long as the view is used, and a kernel reads only what is mapped.
    pub fn buffer(&self) -> DeviceBuffer {
        DeviceBuffer {
            card: Arc::clone(&self.card),
            pointer: self.base,
            bytes: self.reserved,
            owned: false,
            pages: None,
        }
    }

    /// Maps and zeroes every granule of `offset..offset + len` that is not mapped yet and answers the bytes newly
    /// mapped. All or nothing: a granule the card cannot supply leaves the range as it was. The card's free memory is read
    /// for the bound ([`Self::map_beside`] takes a reading the caller made for several buffers at once).
    ///
    /// # Errors
    /// A range outside the reservation, or the driver's refusal (out of memory included).
    pub fn map(&mut self, offset: usize, len: usize) -> Result<usize, DriverError> {
        let free = self.card.free_memory()?;
        self.map_beside(offset, len, free)
    }

    /// **The ledger's shortfall of the last map the budget refused** ([`BUDGET_SHORT`]), taken: `None` where the last refusal
    /// was not the budget's or was taken already.
    pub fn take_budget_shortfall(&mut self) -> Option<tenta_cache::one_budget::Shortfall> {
        self.budget_shortfall.take()
    }

    /// **[`Self::map`] against a free-memory reading `free` the caller made** (one reading for every pool a pass grows,
    /// not one a pool). **Each run of contiguous unmapped granules is one physical allocation**, created, mapped, given
    /// access and zeroed by one call each (the 4090: 512 two-MiB granules a cold 8K prefill of a 64-pool dense model cost
    /// about 60 ms one at a time); a run is unmapped whole ([`Self::unmap`]).
    ///
    /// # Errors
    /// As [`Self::map`].
    pub fn map_beside(
        &mut self,
        offset: usize,
        len: usize,
        free: u64,
    ) -> Result<usize, DriverError> {
        self.last_map.clear();
        let end = offset
            .checked_add(len)
            .filter(|end| *end <= self.reserved)
            .ok_or_else(|| refusal("cuMemMap", "a range outside the reservation"))?;
        if len == 0 {
            return Ok(0);
        }
        let first = offset / self.granule;
        let last = end.div_ceil(self.granule);
        // the runs of unmapped granules the range asks for
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for g in first..last {
            if self.mapped[g].is_some() {
                continue;
            }
            match runs.last_mut() {
                Some((start, count)) if *start + *count == g && g % self.extent != 0 => *count += 1,
                _ => runs.push((g, 1)),
            }
        }
        let needed = runs.iter().map(|(_, count)| count).sum::<usize>() * self.granule;
        if needed == 0 {
            return Ok(0);
        }
        // **A card's memory is the bound, never the system's**: on Windows the driver's display model lets `cuMemCreate`
        // page device allocations out to host memory instead of refusing (measured on the RTX 4090: 1 GiB past the
        // card's total mapped), which would turn a full pool into a slow one; the free memory `Card::free_memory`
        // answers is what a map may take (on a card that shares the host's memory, the host's available memory: its
        // memory is the host's).
        if needed as u64 > free {
            return Err(refusal("cuMemCreate", ROOM_PRECHECK_SHORT));
        }
        self.card.bind()?;
        let prop = self.card.allocation_prop();
        let access: Vec<_> = std::iter::once(prop.location_id)
            .chain(self.peers.iter().copied())
            .map(|location_id| MemAccessDesc {
                location_kind: MEM_LOCATION_TYPE_DEVICE,
                location_id,
                flags: MEM_ACCESS_FLAGS_PROT_READWRITE,
            })
            .collect();
        // the device's one byte budget grants the bytes before any of them is mapped; a budget a refused map shrank takes
        // back what the card can give again first, read now (a caller's reading serves several pools in turn, and the
        // pools mapped since it would count twice beside the ledger's mapped bytes), as a refusal is told a fresh reading
        // and as the Apple GPU's and the CPU's pools recover before their next map
        let grant = match &self.account {
            Some(account) => {
                if account.pool_shrunk() > 0 {
                    account.recovered(self.card.free_memory()?);
                }
                match account.request(needed as u64) {
                    Ok(grant) => Some(grant),
                    Err(shortfall) => {
                        self.budget_shortfall = Some(shortfall);
                        return Err(refusal("cuMemCreate", BUDGET_SHORT));
                    }
                }
            }
            None => None,
        };
        let mut done: Vec<usize> = Vec::new();
        let pending = self.unreleased.len();
        for (start, count) in &runs {
            let at = self.base + (start * self.granule) as u64;
            match self.map_run(at, count * self.granule, &prop) {
                Ok(handle) => {
                    for slot in &mut self.mapped[*start..start + count] {
                        *slot = Some(handle);
                    }
                    self.runs.insert(*start, (*count, handle));
                    done.push(*start);
                }
                Err(error) => {
                    self.undo_unpublished(&done, pending, grant)?;
                    return Err(error);
                }
            }
        }
        // **access and zeroing go a span of adjacent runs at a time** (one call each over the runs a map made side by side,
        // not one a run: the cut into extents leaves the calls of a cold map as they were)
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for &(start, count) in &runs {
            match spans.last_mut() {
                Some((first, granules)) if *first + *granules == start => *granules += count,
                _ => spans.push((start, count)),
            }
        }
        for &(start, granules) in &spans {
            let at = self.base + (start * self.granule) as u64;
            // SAFETY: every run of the span is mapped; `access` is valid for the call.
            let granted = self.card.driver.check("cuMemSetAccess", unsafe {
                (self.card.driver.entries.vmm_set_access)(
                    at,
                    granules * self.granule,
                    access.as_ptr(),
                    access.len(),
                )
            });
            if let Err(error) = granted {
                self.undo_unpublished(&done, pending, grant)?;
                return Err(error);
            }
        }
        if let (Some(account), Some(grant)) = (&self.account, grant) {
            account.mapped(grant);
        }
        self.last_map = done;
        for &(start, granules) in &spans {
            let at = self.base + (start * self.granule) as u64;
            // SAFETY: the span is mapped and writable by this card.
            let cleared = self.card.driver.check("cuMemsetD8", unsafe {
                (self.card.driver.entries.memset_d8)(at, 0, granules * self.granule)
            });
            if let Err(error) = cleared {
                // Access and the ledger grant already stand. This buffer has not yet
                // joined the caller's successful maps, so undo it here.
                self.undo_last_map()
                    .map_err(|_| refusal("cuMemsetD8", "failed to roll back a new mapping"))?;
                return Err(error);
            }
        }
        Ok(needed)
    }

    /// Roll back before the grant is published. Only complete rollback may
    /// return a shortage. Any bytes the driver kept stay on the ledger.
    fn undo_unpublished(
        &mut self,
        starts: &[usize],
        pending: usize,
        grant: Option<tenta_cache::one_budget::Grant>,
    ) -> Result<(), DriverError> {
        // No work has been launched on these runs. Undo each even if an earlier
        // stream reports a fault. Never reuse this device after such a fault.
        let settled = self.settle();
        let (_, undone) = release_runs(starts.iter().copied().rev(), |start| self.unmap_run(start));
        let mapped = starts
            .iter()
            .filter_map(|start| self.runs.get(start))
            .map(|(count, _)| count * self.granule)
            .sum::<usize>();
        let held = mapped
            + self.unreleased[pending..]
                .iter()
                .map(|(_, bytes)| bytes)
                .sum::<usize>();
        if let (Some(account), Some(grant)) = (&self.account, grant) {
            let free = self.card.measured_free_memory().unwrap_or(0);
            settle_refused_map(account, grant, held as u64, free);
        }
        if held != 0 || undone.is_err() || settled.is_err() {
            return Err(refusal(
                "cuMemUnmap",
                "failed to roll back an unpublished mapping",
            ));
        }
        Ok(())
    }

    /// Creates `bytes` (whole granules) of physical memory and maps it at `at`; the caller gives the card access.
    fn map_run(
        &mut self,
        at: CuDevicePtr,
        bytes: usize,
        prop: &MemAllocationProp,
    ) -> Result<u64, DriverError> {
        let entries = &self.card.driver.entries;
        let mut handle = 0u64;
        // SAFETY: valid out-pointer and property; the card's context is current.
        self.card.driver.check("cuMemCreate", unsafe {
            (entries.vmm_create)(&mut handle, bytes, prop, 0)
        })?;
        self.card.free_figure.took(bytes);
        // SAFETY: `at..at + bytes` lies in this reservation, unmapped; `handle` is a live allocation of `bytes`.
        let mapped = self.card.driver.check("cuMemMap", unsafe {
            (entries.vmm_map)(at, bytes, 0, handle, 0)
        });
        if let Err(error) = mapped {
            self.release(handle, bytes)?;
            return Err(error);
        }
        if crate::diagnostics::memory_audit_on() {
            super::audit::mapped(at, bytes as i64);
        }
        Ok(handle)
    }

    /// **Unmaps exactly the runs the last successful map made** and answers the bytes given back (Spark's review: a rollback
    /// by the asked range kept a new run that began in the granule below its start); nothing after a map that made none.
    ///
    /// # Errors
    /// A driver refusal to make the card's context current.
    pub fn undo_last_map(&mut self) -> Result<usize, DriverError> {
        let runs = self.take_last_map();
        self.undo_map(runs)
    }

    /// Keep a receipt across a search for the largest mappable prefix. A later
    /// failed try must not overwrite the receipt for an earlier successful one.
    pub(crate) fn take_last_map(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.last_map)
    }

    /// Undo exactly the runs of a successful map of this buffer.
    pub(crate) fn undo_map(&mut self, runs: Vec<usize>) -> Result<usize, DriverError> {
        if runs.is_empty() {
            return Ok(0);
        }
        self.card.bind()?;
        self.settle()?;
        self.unmap_charged(runs.into_iter().rev())
    }

    /// Unmaps every mapped run lying wholly inside `offset..offset + len` and answers the bytes given back to the card. A
    /// run only partly inside stays mapped.
    ///
    /// # Errors
    /// A range outside the reservation.
    pub fn unmap(&mut self, offset: usize, len: usize) -> Result<usize, DriverError> {
        let end = offset
            .checked_add(len)
            .filter(|end| *end <= self.reserved)
            .ok_or_else(|| refusal("cuMemUnmap", "a range outside the reservation"))?;
        let Some(std::ops::Range {
            start: low,
            end: high,
        }) = whole_granules(offset, end, self.granule)
        else {
            return Ok(0);
        };
        self.card.bind()?;
        self.settle()?;
        let inside: Vec<usize> = self
            .runs
            .range(low..high)
            .filter(|(start, (count, _))| **start + *count <= high)
            .map(|(start, _)| *start)
            .collect();
        self.unmap_charged(inside)
    }

    /// Waits for every operation queued on the card's blocking streams and its legacy stream ([`Card::synchronize`]): a
    /// memset or a kernel still running over a granule that is unmapped faults the whole context
    /// (`CUDA_ERROR_ILLEGAL_ADDRESS`), so no granule goes before the work that could touch it is done. Not a
    /// non-blocking stream's: a transfer that reads a granule keeps it by the ticket book's holds, never by this wait.
    ///
    /// # Errors
    /// The wait's refusal. It is refused on a thread whose own graph capture is open (the driver refuses a stream
    /// wait there): an unmap asked from inside a capture is then refused, never made unwaited.
    fn settle(&self) -> Result<(), DriverError> {
        self.card.synchronize()
    }

    /// Return only bytes that the driver actually released. A failed undo
    /// fences the group even if its driver status itself said out of memory.
    fn unmap_charged(
        &mut self,
        starts: impl IntoIterator<Item = usize>,
    ) -> Result<usize, DriverError> {
        let (freed, result) = release_runs(starts, |start| self.unmap_run(start));
        if let Some(account) = &self.account {
            account.unmapped(freed as u64);
        }
        result.map(|()| freed)
    }

    fn release(&mut self, handle: u64, bytes: usize) -> Result<(), DriverError> {
        // SAFETY: the allocation is live and no mapping of it remains.
        if let Err(error) = self.card.driver.check("cuMemRelease", unsafe {
            (self.card.driver.entries.vmm_release)(handle)
        }) {
            self.unreleased.push((handle, bytes));
            return Err(error);
        }
        self.card.free_figure.gave(bytes);
        Ok(())
    }

    /// A failed unmap leaves the run in the table for teardown. A failed
    /// release leaves only the handle, so teardown never unmaps a range twice.
    fn unmap_run(&mut self, start: usize) -> Result<usize, DriverError> {
        let Some(&(count, handle)) = self.runs.get(&start) else {
            return Ok(0);
        };
        let at = self.base + (start * self.granule) as u64;
        let bytes = count * self.granule;
        // SAFETY: the live run was mapped by `map_beside` from `handle`.
        self.card.driver.check("cuMemUnmap", unsafe {
            (self.card.driver.entries.vmm_unmap)(at, bytes)
        })?;
        self.runs.remove(&start);
        if crate::diagnostics::memory_audit_on() {
            super::audit::mapped(at, -(bytes as i64));
        }
        self.mapped[start..start + count].fill(None);
        self.release(handle, bytes)?;
        Ok(bytes)
    }
}

/// Try every run, even after a failure. Only complete releases return bytes.
fn release_runs(
    starts: impl IntoIterator<Item = usize>,
    mut release: impl FnMut(usize) -> Result<usize, DriverError>,
) -> (usize, Result<(), DriverError>) {
    let mut freed = 0;
    let mut result = Ok(());
    for start in starts {
        match release(start) {
            Ok(bytes) => freed += bytes,
            Err(error) => result = result.and(Err(error)),
        }
    }
    (freed, result)
}

/// The remaining grant belongs to the failed map, never to the earlier runs.
fn settle_refused_map(
    account: &tenta_cache::device_ledger::Account,
    mut grant: tenta_cache::one_budget::Grant,
    held: u64,
    free: u64,
) {
    if held == 0 {
        let _ = account.refused(grant, free);
    } else if held >= grant.bytes() {
        account.mapped(grant);
    } else if let Some(kept) = grant.split(held) {
        account.mapped(kept);
        account.cancelled(grant);
    } else {
        // A granule mismatch is fatal. Keep the entire charge.
        account.mapped(grant);
    }
}

/// The granules lying wholly inside the bytes `offset..end`, or `None` when no whole granule does (a range shorter than a
/// granule, or one inside a single granule), so a granule only partly inside is never counted.
fn whole_granules(offset: usize, end: usize, granule: usize) -> Option<std::ops::Range<usize>> {
    let (low, high) = (offset.div_ceil(granule), end / granule);
    (low < high).then_some(low..high)
}

impl Drop for GrowableBuffer {
    fn drop(&mut self) {
        if self.card.bind().is_ok() {
            // the buffer goes whatever the wait answers: nothing holds it any more
            let _ = self.settle();
            let starts: Vec<usize> = self.runs.keys().copied().collect();
            let _ = self.unmap_charged(starts);
            for (handle, bytes) in std::mem::take(&mut self.unreleased) {
                if self.release(handle, bytes).is_ok()
                    && let Some(account) = &self.account
                {
                    account.unmapped(bytes as u64);
                }
            }
            if self.runs.is_empty() {
                // SAFETY: the reservation no longer holds any mapped run.
                unsafe { (self.card.driver.entries.vmm_address_free)(self.base, self.reserved) };
            }
        }
    }
}

/// Device memory of one card, freed on drop.
pub struct DeviceBuffer {
    card: Arc<Card>,
    pointer: CuDevicePtr,
    bytes: usize,
    /// Whether this buffer owns its allocation (an [`Self::alias`] does not and frees nothing).
    owned: bool,
    /// **The mapped host pages this view reads** ([`Card::alloc_pinned_mapped_view`]), kept alive by every view of them
    /// (an alias included), so no view outlives its pages.
    pages: Option<Arc<MappedHostPages>>,
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.owned && self.card.bind().is_ok() {
            if crate::diagnostics::memory_audit_on() {
                super::audit::free(self.pointer);
            }
            // SAFETY: the pointer came from `cuMemAlloc` on this card and is freed once.
            unsafe { (self.card.driver.entries.mem_free)(self.pointer) };
            self.card.free_figure.gave(self.bytes);
        }
    }
}

impl DeviceBuffer {
    /// **The page-locked host bytes behind a mapped host view** ([`Card::alloc_pinned_mapped_view`]), zero for card
    /// memory.
    pub fn mapped_host_bytes(&self) -> usize {
        self.pages.as_ref().map_or(0, |pages| pages.held_bytes())
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn card(&self) -> &Arc<Card> {
        &self.card
    }

    pub fn address(&self) -> u64 {
        self.pointer
    }

    pub fn write(&self, host: &[u8]) -> Result<(), DriverError> {
        if host.len() > self.bytes {
            return Err(refusal(
                "cuMemcpyHtoD",
                "the host slice is longer than the buffer",
            ));
        }
        self.card.bind()?;
        // SAFETY: the slice is `host.len()` readable bytes and the buffer holds at least that many.
        self.card.driver.check("cuMemcpyHtoD", unsafe {
            (self.card.driver.entries.memcpy_htod)(self.pointer, host.as_ptr().cast(), host.len())
        })
    }

    pub fn read(&self, host: &mut [u8]) -> Result<(), DriverError> {
        if host.len() > self.bytes {
            return Err(refusal(
                "cuMemcpyDtoH",
                "the host slice is longer than the buffer",
            ));
        }
        self.card.bind()?;
        // SAFETY: the slice is `host.len()` writable bytes and the buffer holds at least that many.
        self.card.driver.check("cuMemcpyDtoH", unsafe {
            (self.card.driver.entries.memcpy_dtoh)(
                host.as_mut_ptr().cast(),
                self.pointer,
                host.len(),
            )
        })
    }

    pub fn fill(&self, byte: u8) -> Result<(), DriverError> {
        self.card.bind()?;
        // SAFETY: the buffer holds `bytes` bytes.
        self.card.driver.check("cuMemsetD8", unsafe {
            (self.card.driver.entries.memset_d8)(self.pointer, byte, self.bytes)
        })
    }

    /// **Queues a copy of `bytes` from `source` (usually another card's) into this buffer on `stream`**, a stream of
    /// either card, and returns without waiting: the copy is ordered with that stream's work alone (unlike
    /// [`Self::copy_from`], which the driver orders after all pending work of both cards), so copies of several pairs on
    /// streams of their own run at once. The caller keeps both buffers allocated until the stream passes the copy:
    /// dropping the buffer of the card that is not the stream's is not ordered after it.
    pub fn copy_from_async(
        &self,
        source: &DeviceBuffer,
        bytes: usize,
        stream: &Stream,
    ) -> Result<(), DriverError> {
        if bytes > self.bytes || bytes > source.bytes {
            return Err(refusal(
                "cuMemcpyPeerAsync",
                "the copy is longer than a buffer",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.card) && !Arc::ptr_eq(&stream.card, &source.card) {
            return Err(refusal(
                "cuMemcpyPeerAsync",
                "the stream is of neither card of the copy",
            ));
        }
        stream.card.bind()?;
        // SAFETY: both ranges lie inside live buffers of live contexts and the stream is live; the caller keeps them
        // allocated until the stream passes the copy.
        self.card.driver.check("cuMemcpyPeerAsync", unsafe {
            (self.card.driver.entries.memcpy_peer_async)(
                self.pointer,
                self.card.context,
                source.pointer,
                source.card.context,
                bytes,
                stream.handle,
            )
        })
    }

    /// Copies `bytes` from `source` (any card) into this buffer; the peer path when the cards differ.
    pub fn copy_from(&self, source: &DeviceBuffer, bytes: usize) -> Result<(), DriverError> {
        if bytes > self.bytes || bytes > source.bytes {
            return Err(refusal("cuMemcpyPeer", "the copy is longer than a buffer"));
        }
        self.card.bind()?;
        // SAFETY: both ranges lie inside live buffers of live contexts.
        self.card.driver.check("cuMemcpyPeer", unsafe {
            (self.card.driver.entries.memcpy_peer)(
                self.pointer,
                self.card.context,
                source.pointer,
                source.card.context,
                bytes,
            )
        })
    }
}

/// A byte range of a device buffer; kernels take its address.
pub struct DeviceView<'a> {
    buffer: &'a DeviceBuffer,
    offset: usize,
    len: usize,
}

impl DeviceBuffer {
    /// A buffer over the range `offset..offset + len` of this one, for code that takes whole buffers. It frees
    /// nothing, so a kernel that reads it after this buffer is dropped reads freed device memory: the caller keeps
    /// this buffer alive for as long as the alias is used.
    pub fn alias(&self, offset: usize, len: usize) -> Result<DeviceBuffer, DriverError> {
        match offset.checked_add(len) {
            Some(end) if end <= self.bytes && len > 0 => Ok(DeviceBuffer {
                card: Arc::clone(&self.card),
                pointer: self.pointer + offset as u64,
                bytes: len,
                owned: false,
                pages: self.pages.clone(),
            }),
            _ => Err(refusal("alias", "the range leaves the buffer")),
        }
    }

    /// The range `offset..offset + len`, refused when it leaves the buffer.
    pub fn view(&self, offset: usize, len: usize) -> Result<DeviceView<'_>, DriverError> {
        match offset.checked_add(len) {
            Some(end) if end <= self.bytes => Ok(DeviceView {
                buffer: self,
                offset,
                len,
            }),
            _ => Err(refusal("view", "the range leaves the buffer")),
        }
    }
}

impl DeviceView<'_> {
    /// Copy another view of as many bytes into this one, ordered with the work of both cards.
    pub(crate) fn copy_from(&self, source: &DeviceView<'_>) -> Result<(), DriverError> {
        self.write_peer(0, &source.buffer.alias(source.offset, source.len)?)
    }

    /// Copy the source into a bounded part of this view, ordered with both cards' work.
    pub(crate) fn write_peer(
        &self,
        offset: usize,
        source: &DeviceBuffer,
    ) -> Result<(), DriverError> {
        if offset
            .checked_add(source.bytes)
            .is_none_or(|end| end > self.len)
        {
            return Err(refusal(
                "cuMemcpyPeer",
                "the copy leaves the destination view",
            ));
        }
        self.buffer
            .alias(self.offset + offset, source.bytes)?
            .copy_from(source, source.bytes)
    }

    pub fn address(&self) -> u64 {
        self.buffer.pointer + self.offset as u64
    }

    /// The range `offset..offset + len` of this view, refused when it leaves the view.
    pub fn part(&self, offset: usize, len: usize) -> Result<DeviceView<'_>, DriverError> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len => self.buffer.view(self.offset + offset, len),
            _ => Err(refusal("part", "the range leaves the view")),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn write(&self, host: &[u8]) -> Result<(), DriverError> {
        if host.len() > self.len {
            return Err(refusal(
                "cuMemcpyHtoD",
                "the host slice is longer than the view",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: the view lies inside the live buffer and the slice is readable.
        self.buffer.card.driver.check("cuMemcpyHtoD", unsafe {
            (self.buffer.card.driver.entries.memcpy_htod)(
                self.address(),
                host.as_ptr().cast(),
                host.len(),
            )
        })
    }

    /// Sets every byte of the view to `byte` on the card (`cuMemsetD8`, ordered on the legacy stream like the
    /// buffer's copies): no host buffer is formed and nothing crosses the bus.
    pub fn fill(&self, byte: u8) -> Result<(), DriverError> {
        self.buffer.card.bind()?;
        // SAFETY: the view lies inside the live buffer.
        self.buffer.card.driver.check("cuMemsetD8", unsafe {
            (self.buffer.card.driver.entries.memset_d8)(self.address(), byte, self.len)
        })
    }

    /// Sets every byte of the view to `byte` on `stream` (`cuMemsetD8Async`): ordered behind what the stream holds, the
    /// host not waiting.
    pub fn fill_async(&self, byte: u8, stream: &Stream) -> Result<(), DriverError> {
        if !Arc::ptr_eq(&stream.card, &self.buffer.card) {
            return Err(refusal(
                "cuMemsetD8Async",
                "the stream belongs to another card than the view",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: the view lies inside the live buffer and the stream is live.
        self.buffer.card.driver.check("cuMemsetD8Async", unsafe {
            (self.buffer.card.driver.entries.memset_d8_async)(
                self.address(),
                byte,
                self.len,
                stream.handle,
            )
        })
    }

    pub fn read(&self, host: &mut [u8]) -> Result<(), DriverError> {
        if host.len() > self.len {
            return Err(refusal(
                "cuMemcpyDtoH",
                "the host slice is longer than the view",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: the view lies inside the live buffer and the slice is writable.
        self.buffer.card.driver.check("cuMemcpyDtoH", unsafe {
            (self.buffer.card.driver.entries.memcpy_dtoh)(
                host.as_mut_ptr().cast(),
                self.address(),
                host.len(),
            )
        })
    }
}

/// A loaded module, unloaded on drop.
pub struct LoadedModule {
    card: Arc<Card>,
    handle: CuModule,
    info_log: String,
}

// SAFETY: a module handle is usable from any thread once its card's context is current there, and
// every call binds the context first.
unsafe impl Send for LoadedModule {}
unsafe impl Sync for LoadedModule {}

// SAFETY: as for the module the function belongs to.
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Drop for LoadedModule {
    fn drop(&mut self) {
        if self.card.bind().is_ok() {
            // SAFETY: the module was loaded on this card and is unloaded once.
            unsafe { (self.card.driver.entries.module_unload)(self.handle) };
        }
    }
}

impl LoadedModule {
    pub fn info_log(&self) -> &str {
        &self.info_log
    }

    pub fn function(self: &Arc<Self>, name: &str) -> Result<Function, DriverError> {
        let symbol =
            CString::new(name).map_err(|_| refusal("cuModuleGetFunction", "name holds a NUL"))?;
        self.card.bind()?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer, live module and NUL-terminated name.
        self.card.driver.check("cuModuleGetFunction", unsafe {
            (self.card.driver.entries.module_get_function)(
                &mut handle,
                self.handle,
                symbol.as_ptr(),
            )
        })?;
        crate::driver::profile::register(handle as usize, name);
        Ok(Function {
            module: Arc::clone(self),
            handle,
            dynamic_allowed: std::sync::atomic::AtomicU32::new(48 * 1024),
        })
    }
}

/// A kernel entry of a loaded module.
pub struct Function {
    module: Arc<LoadedModule>,
    handle: CuFunction,
    /// The dynamic shared memory the function was last allowed to take (a launch above 48 KB raises it first).
    dynamic_allowed: std::sync::atomic::AtomicU32,
}

impl Function {
    fn attribute(&self, attribute: c_int) -> Result<u32, DriverError> {
        let card = &self.module.card;
        card.bind()?;
        let mut value = 0;
        // SAFETY: valid out-pointer and live function.
        card.driver.check("cuFuncGetAttribute", unsafe {
            (card.driver.entries.func_get_attribute)(&mut value, attribute, self.handle)
        })?;
        Ok(value as u32)
    }

    pub fn attributes(&self) -> Result<FunctionAttributes, DriverError> {
        Ok(FunctionAttributes {
            max_threads_per_block: self.attribute(0)?,
            static_shared_bytes: self.attribute(1)?,
            const_bytes: self.attribute(2)?,
            local_bytes: self.attribute(3)?,
            registers: self.attribute(4)?,
        })
    }

    /// The card this function runs on.
    pub(crate) fn card(&self) -> &Arc<Card> {
        &self.module.card
    }

    /// Queues a launch on `stream` (or the default stream) and returns without waiting.
    pub fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: &[Arg<'_>],
        stream: Option<&Stream>,
    ) -> Result<(), DriverError> {
        let card = &self.module.card;
        let foreign_buffer = args.iter().any(|arg| match arg {
            Arg::Ptr(buffer) => !Arc::ptr_eq(&buffer.card, card),
            Arg::View(view) => !Arc::ptr_eq(&view.buffer.card, card),
            _ => false,
        });
        if foreign_buffer {
            return Err(refusal(
                "cuLaunchKernel",
                "a buffer belongs to another card",
            ));
        }
        if stream.is_some_and(|stream| !Arc::ptr_eq(&stream.card, card)) {
            return Err(refusal(
                "cuLaunchKernel",
                "the stream belongs to another card",
            ));
        }
        card.bind()?;
        if shared_bytes
            > self
                .dynamic_allowed
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: a block may take more than 48 KB only when asked
            // SAFETY: live function; the value is a byte count the launch is about to use.
            card.driver.check("cuFuncSetAttribute", unsafe {
                (card.driver.entries.func_set_attribute)(self.handle, 8, shared_bytes as c_int)
            })?;
            self.dynamic_allowed
                .store(shared_bytes, std::sync::atomic::Ordering::Relaxed);
        }
        let timed = crate::driver::profile::start(self, stream)?;
        // One 8-byte slot per argument; a 4-byte value sits in its slot's first four bytes, and a map lies in its own.
        let mut slots: Vec<u64> = args
            .iter()
            .map(|arg| match arg {
                Arg::U32(value) => u64::from(*value),
                Arg::U64(value) => *value,
                Arg::Ptr(buffer) => buffer.pointer,
                Arg::View(view) => view.address(),
                Arg::Map(_) => 0,
            })
            .collect();
        let mut pointers: Vec<*mut c_void> = slots
            .iter_mut()
            .zip(args)
            .map(|(slot, arg)| match arg {
                // the driver copies the parameters while it queues the launch and writes none of them
                Arg::Map(map) => map.as_ptr().cast_mut().cast(),
                _ => (slot as *mut u64).cast(),
            })
            .collect();
        let handle = stream.map_or_else(|| default_lane(card), |stream| stream.handle);
        // SAFETY: each pointer names a live slot that holds its argument (a u32 is little-endian
        // in the slot's first bytes, which is where a 4-byte parameter is read); the function,
        // stream and context are live.
        let launched = card.driver.check("cuLaunchKernel", unsafe {
            (card.driver.entries.launch_kernel)(
                self.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_bytes,
                handle,
                pointers.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        });
        if let Some(started) = timed {
            crate::driver::profile::finish(self.handle as usize, started, stream)?;
        }
        launched
    }
}

impl Function {
    /// **A cooperative launch** (`cuLaunchCooperativeKernel`): every block of `grid` resident at once, or the driver's
    /// refusal, so a grid-wide barrier inside the kernel cannot wait on a block that never ran. Arguments as
    /// [`Self::launch`]'s, of this card's own memory or raw addresses; no dynamic shared memory. A diagnostic's (the
    /// persistent kernel's stage 0, `tp::sync_probe_tests`).
    #[cfg_attr(not(test), allow(dead_code))] // a diagnostic's: `tp::sync_probe_tests` alone launches it
    pub(crate) fn launch_cooperative(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[Arg<'_>],
        stream: &Stream,
    ) -> Result<(), DriverError> {
        let card = &self.module.card;
        if !Arc::ptr_eq(&stream.card, card) {
            return Err(refusal(
                "cuLaunchCooperativeKernel",
                "the stream belongs to another card",
            ));
        }
        card.bind()?;
        let mut slots: Vec<u64> = args
            .iter()
            .map(|arg| match arg {
                Arg::U32(value) => u64::from(*value),
                Arg::U64(value) => *value,
                Arg::Ptr(buffer) => buffer.pointer,
                Arg::View(view) => view.address(),
                Arg::Map(_) => 0,
            })
            .collect();
        let mut pointers: Vec<*mut c_void> = slots
            .iter_mut()
            .zip(args)
            .map(|(slot, arg)| match arg {
                // the driver copies the parameters while it queues the launch and writes none of them
                Arg::Map(map) => map.as_ptr().cast_mut().cast(),
                _ => (slot as *mut u64).cast(),
            })
            .collect();
        // SAFETY: as `launch`: each pointer names a live slot holding its argument; function, stream and context live.
        card.driver.check("cuLaunchCooperativeKernel", unsafe {
            (card.driver.entries.launch_cooperative_kernel)(
                self.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                stream.handle,
                pointers.as_mut_ptr(),
            )
        })
    }
}

/// **How a stream stands to the card's legacy default stream** (`cuStreamCreateWithPriority`'s flags; the documentation's
/// words, Driver API reference 13.5).
///
/// **The rule: every stream a step, a pass or a load queues work on is [`Self::blocking`]; only a transfer stream
/// (and a test's) may be [`Self::non_blocking`].** The engines rely on the legacy stream's implicit ordering: the
/// hybrid engine launches kernels of a pass on the legacy stream between launches on its own stream (a launch with
/// no stream), the encoder runs every launch on the legacy stream, and every synchronous copy, fill and free is a
/// legacy-stream operation. Those are ordered against a stream's work only while that stream is blocking. A
/// non-blocking stream is ordered with nothing but itself: what is queued on it is waited for by its own
/// `cuStreamSynchronize`, by an event recorded on it, or by `cuCtxSynchronize`.
///
/// **What else waits for it is the card's, not the stream kind's, and is measured, not documented** (the permanent
/// card test `what_waits_for_a_transfer_on_a_non_blocking_stream`; the GB10's answer): a blocking stream's wait,
/// the card's wait ([`Card::synchronize`]), a device-to-device copy and a fill do NOT wait for work queued on a
/// non-blocking stream. **A host copy does** (either direction, synchronous or asynchronous, on any stream: the
/// card serves them from one queue), **and so do `cuMemFree` and an unmap of a growable extent**, each for
/// everything the stream has queued; an allocation and a map wait for the piece being copied. So a transfer
/// keeps one bounded piece in the driver at a time, and a step's copy, a buffer's drop or a trim waits for at most
/// that piece. The census `only_the_driver_names_a_non_blocking_stream` keeps the rule.
///
/// **NemoChonk Nano's transfer stream** (`nano_handoff.rs`) carries the router's rows to the host while the default
/// stream goes on. The copy waits for an event of the default stream, and the host waits for this stream alone. The
/// card's wait leaves the copy out, so the owner drops this stream, which waits, before the memory that it reads.
///
/// **The token stream of Nano's prediction head** (`nano_head.rs`) looks up the embeddings of the drafted tokens on the first
/// card of a span while the default stream there runs the layers of other seats. Its launch reads weights that no pass
/// writes and writes memory of its own. The card of the head waits for its event. The owner drops the stream first here too.
///
/// **The stream of Nano's kept rows** (`nano_side.rs`, `SideRoad::apart`) takes the rows that a check kept into the recurrent
/// states while the default stream runs the prediction head, which reads no state. Whoever reads or writes a state lets the
/// default stream wait for the road's event first (`join_kept`). The stage's own wait and its drop wait for this stream too
/// (`settle_kept`), for the card's wait leaves it out.
///
/// **The streams of a group's wide prompt pass** (`nano_group/wide.rs`), two for copies and two for the recurrence on a card,
/// run beside the experts on its default stream. A prompt call waits first for all that the cards were told. Inside a pass every
/// reader waits for an event of the writer, on whichever card and stream it is. A pass that ends, stops or fails waits for all
/// of these streams before it returns (`Wide::rest`), and the drop of the pass's memory waits too, for one that a panic left.
///
/// **The compiler holds the rule past this crate**: the non-blocking kind is made only by
/// [`StreamKind::non_blocking`], which is `pub(crate)`, so no example, integration test or other crate can ask for
/// one; inside the crate the census is the second line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamKind {
    non_blocking: bool,
    /// The card's greatest stream priority (`cuCtxGetStreamPriorityRange`) where set, else the default priority.
    urgent: bool,
}

impl StreamKind {
    /// `CU_STREAM_DEFAULT`: the legacy stream "synchronizes with all other streams in the same CUcontext except for
    /// non-blocking streams": an action on the legacy stream "first waits on all blocking streams, the action is
    /// queued in the legacy stream, and then all blocking streams wait on the legacy stream".
    #[must_use]
    pub const fn blocking() -> Self {
        Self {
            non_blocking: false,
            urgent: false,
        }
    }

    /// `CU_STREAM_NON_BLOCKING`: "work running in the created stream may run concurrently with work in stream 0 (the
    /// NULL stream), and ... the created stream should perform no implicit synchronization with stream 0". A
    /// transfer stream's kind, and a test's; see the rule above.
    #[must_use]
    pub(crate) const fn non_blocking() -> Self {
        Self {
            non_blocking: true,
            urgent: false,
        }
    }

    /// **The kind at the card's greatest priority**: the block scheduler starts a pending block of the stream's work
    /// before a pending block of a lower one's, so a short kernel queued beside a long one runs as soon as a
    /// multiprocessor frees, not after the long one's last block has started (a tensor pair's exchange beside the next
    /// rows' product).
    #[must_use]
    pub const fn urgent(self) -> Self {
        Self {
            urgent: true,
            ..self
        }
    }

    /// Whether the kind is the blocking one.
    #[must_use]
    pub const fn is_blocking(self) -> bool {
        !self.non_blocking
    }

    /// `cuStreamCreateWithPriority`'s flags for the kind.
    fn flags(self) -> c_uint {
        c_uint::from(self.non_blocking)
    }
}

/// A stream of one card, destroyed on drop.
pub struct Stream {
    card: Arc<Card>,
    handle: CuStream,
    kind: StreamKind,
}

// SAFETY: a stream handle is usable from any thread once its card's context is current there, and every call binds
// the context first.
unsafe impl Send for Stream {}

impl Drop for Stream {
    /// **Waits for the stream's work, takes it out of the card's registry, and destroys it.** `cuStreamDestroy`
    /// returns at once and lets queued work finish later; the context's synchronize used to wait for such work,
    /// and [`Card::synchronize`], which waits the streams of the registry, would not once the entry is gone. So the
    /// wait is made here, and a result read after a later `Card::synchronize` is complete as before.
    fn drop(&mut self) {
        let bound = self.card.bind().is_ok();
        if bound {
            // SAFETY: the stream is alive until the destroy below; a refused wait (a failed operation) still lets
            // it be destroyed.
            let _ = unsafe { (self.card.driver.entries.stream_synchronize)(self.handle) };
        }
        self.card
            .streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|(handle, _)| *handle != self.handle as usize);
        if bound {
            // SAFETY: the stream was created on this card and is destroyed once.
            unsafe { (self.card.driver.entries.stream_destroy)(self.handle) };
        }
    }
}

impl Stream {
    /// How the stream stands to the card's legacy default stream.
    #[must_use]
    pub fn kind(&self) -> StreamKind {
        self.kind
    }

    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.card.bind()?;
        // SAFETY: live stream, current context.
        self.card.driver.check("cuStreamSynchronize", unsafe {
            (self.card.driver.entries.stream_synchronize)(self.handle)
        })
    }
}

/// `CU_MEMHOSTREGISTER_PORTABLE`: registered host pages are pinned for every context.
const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 0x01;
/// `CU_MEMHOSTREGISTER_DEVICEMAP`: registered host pages are mapped into the card's address space.
const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;
/// `CU_MEMHOSTALLOC_PORTABLE`: the pages are pinned for every context.
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
/// `CU_MEMHOSTALLOC_DEVICEMAP`: the pages are mapped into the card's address space.
const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
/// `CU_STREAM_WAIT_VALUE_GEQ`: a stream wait releases once the word reads at least the value (wrapping compare).
const CU_STREAM_WAIT_VALUE_GEQ: c_uint = 0x0;
/// How long the probe gives a stream wait to release after its word was written.
const STREAM_WAIT_RELEASE_BOUND: std::time::Duration = std::time::Duration::from_secs(2);

/// The probe's answer for a wait still queued past [`STREAM_WAIT_RELEASE_BOUND`] after the host wrote its word again: the
/// card cannot serve behind it.
pub const STREAM_WAIT_STUCK: &str = "not-released-within-2s";
/// The probe's answer for a wait the first write did not release and the host's second write did: the card serves, its
/// staged pass is not gated by it.
pub const STREAM_WAIT_NOT_RELEASED: &str = "not-released-by-the-device";

/// **The probe's faults a card test asks for** ([`PROBE_FAULT`]): none, the first write writes a value the wait does not
/// take, or that and no releasing write either.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ProbeFault {
    None = 0,
    FirstWriteMissed = 1,
    NoWriteReleases = 2,
}

/// The fault the next probe of this process makes (a card test's hook).
#[cfg(test)]
pub(crate) static PROBE_FAULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
fn probe_fault() -> ProbeFault {
    match PROBE_FAULT.load(std::sync::atomic::Ordering::Acquire) {
        1 => ProbeFault::FirstWriteMissed,
        2 => ProbeFault::NoWriteReleases,
        _ => ProbeFault::None,
    }
}
/// A host page: a registration is whole pages at a page boundary.
pub const HOST_PAGE: usize = 4096;
/// `CUDA_ERROR_NOT_READY`: an event's work still runs.
const CUDA_ERROR_NOT_READY: CuResult = 600;
/// `CU_EVENT_DISABLE_TIMING`: an event that orders and is queried, never timed.
const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
/// `CU_POINTER_ATTRIBUTE_MEMORY_TYPE`, and `CU_MEMORYTYPE_DEVICE`, its answer for device memory.
const CU_POINTER_ATTRIBUTE_MEMORY_TYPE: c_uint = 2;
const CU_MEMORYTYPE_DEVICE: c_uint = 2;
/// `CU_POINTER_ATTRIBUTE_IS_MANAGED`: whether the address is managed memory (a boolean; asked into a nonzero `unsigned
/// int`, so a driver that writes one byte still answers on a little-endian host).
const CU_POINTER_ATTRIBUTE_IS_MANAGED: c_uint = 8;
/// `CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL`: the card whose memory the address is (an `int`).
const CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: c_uint = 9;
/// `CU_POINTER_ATTRIBUTE_RANGE_START_ADDR` and `_RANGE_SIZE`: the allocation or mapping an address lies in.
const CU_POINTER_ATTRIBUTE_RANGE_START_ADDR: c_uint = 11;
const CU_POINTER_ATTRIBUTE_RANGE_SIZE: c_uint = 12;

/// **Every range of host memory this process has page-locked for the cards and not given back** (`[start, end)`):
/// [`Card::alloc_pinned`]'s buffers and [`Card::register_host`]'s registrations, added once registered. Registrations are
/// portable (every context reads them), so the list is the process's. What a copy by address
/// ([`Stream::copy_held_async`]) holds its host side to: the copy holds the list read across its check and its enqueue,
/// and a range leaves the list, written, before its pages are unregistered ([`give_back_held`]), so no copy is queued over
/// pages being given back.
static HOST_HELD: std::sync::RwLock<Vec<(u64, u64)>> = std::sync::RwLock::new(Vec::new());

fn note_host_held(start: u64, bytes: usize) {
    HOST_HELD
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((start, start.saturating_add(bytes as u64)));
}

/// **Takes the range at `start` off [`HOST_HELD`] and runs `unregister` while the list is held**, putting the range back
/// where `unregister` answers that the pages stay registered (`false`); answers `unregister`'s answer.
fn give_back_held(start: u64, unregister: impl FnOnce() -> bool) -> bool {
    let mut held = HOST_HELD
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = held
        .iter()
        .position(|&(from, _)| from == start)
        .map(|at| held.swap_remove(at));
    let given = unregister();
    if !given && let Some(entry) = entry {
        held.push(entry);
    }
    given
}

/// Whether `[start, start + bytes)` lies wholly inside one range of `held`.
fn host_held(held: &[(u64, u64)], start: u64, bytes: u64) -> bool {
    let Some(end) = start.checked_add(bytes) else {
        return false;
    };
    held.iter().any(|&(from, to)| start >= from && end <= to)
}

/// **The page-locked host bytes this process holds now** ([`Card::alloc_pinned`] adds a buffer's, its drop takes them off
/// once the pages are freed): what the working set's `host_held_bytes` prices, read by the card tests that hold it to
/// the price.
static PINNED_LIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The page-locked host bytes this process holds now ([`PINNED_LIVE`]).
#[must_use]
pub fn pinned_live_bytes() -> u64 {
    PINNED_LIVE.load(std::sync::atomic::Ordering::Acquire)
}

/// **A huge page** (2 MiB, x86-64's and aarch64's with 4 KiB base pages): a pinned buffer of one or more is a mapping of
/// its own on Linux, aligned to it and advised huge ([`PinnedPages::zeroed`]).
const HUGE_PAGE: usize = 2 << 20;

/// **The bytes past which a pinned buffer's pages are written on several threads** ([`PinnedPages::zeroed`]); one thread
/// writes a smaller one, as the callers that make pages on several threads at once (`PinnedPageMaker`) make them.
const PINNED_SPLIT_BYTES: usize = 256 << 20;

/// The most threads that write one pinned buffer's pages.
const PINNED_WRITERS: usize = 8;

/// **The host pages a pinned buffer holds**: on Linux a buffer of a [`HUGE_PAGE`] or more is an anonymous mapping of its
/// own, aligned to a huge page and advised huge (`MADV_HUGEPAGE`, a hint: a system whose transparent huge pages are
/// `never` faults small pages), so its pages fault in and pin per 2 MiB; anything smaller, and every buffer elsewhere, is
/// a heap allocation of whole host pages (a page shared with another allocation is never registered). No drop: the pages
/// are freed only once the driver gave their registration back ([`PinnedBuffer`]'s drop).
enum PinnedPages {
    /// A heap allocation of this layout.
    Heap(std::alloc::Layout),
    /// A mapping of this many bytes (whole host pages).
    #[cfg(target_os = "linux")]
    Mapped(usize),
}

impl PinnedPages {
    /// **`bytes` of host pages, zeroed and faulted in**, and their first byte: written on [`PINNED_WRITERS`] threads past
    /// [`PINNED_SPLIT_BYTES`].
    ///
    /// # Errors
    /// A size past the allocator's, or no memory.
    fn zeroed(bytes: usize) -> Result<(*mut u8, Self), DriverError> {
        #[cfg(target_os = "linux")]
        if bytes >= HUGE_PAGE {
            return Self::mapped(bytes);
        }
        let layout = bytes
            .max(1)
            .checked_next_multiple_of(HOST_PAGE)
            .and_then(|size| std::alloc::Layout::from_size_align(size, HOST_PAGE).ok())
            .ok_or_else(|| refusal("cuMemHostRegister", "a pinned buffer too large"))?;
        // SAFETY: a layout of nonzero size.
        let pointer = unsafe { std::alloc::alloc(layout) };
        if pointer.is_null() {
            return Err(refusal("cuMemHostRegister", "host memory exhausted"));
        }
        // SAFETY: `layout.size()` freshly allocated writable bytes this call owns.
        unsafe { write_zeroes(pointer, layout.size()) };
        Ok((pointer, Self::Heap(layout)))
    }

    /// [`Self::zeroed`]'s mapping of its own: `bytes` rounded up to whole host pages, at a huge page's boundary (one huge
    /// page more mapped, then its ends given back), advised huge, then written.
    #[cfg(target_os = "linux")]
    fn mapped(bytes: usize) -> Result<(*mut u8, Self), DriverError> {
        let exhausted = || refusal("cuMemHostRegister", "host memory exhausted");
        let length = bytes
            .checked_next_multiple_of(HOST_PAGE)
            .ok_or_else(exhausted)?;
        let longer = length.checked_add(HUGE_PAGE).ok_or_else(exhausted)?;
        // SAFETY: a fresh private anonymous mapping at an address the kernel chooses, touching no existing memory.
        let base = unsafe {
            mmap(
                std::ptr::null_mut(),
                longer,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base as isize == -1 || base.is_null() {
            return Err(exhausted());
        }
        let head = (base as usize).next_multiple_of(HUGE_PAGE) - base as usize;
        let tail = HUGE_PAGE - head;
        // SAFETY: `head` bytes at the start and `tail` at the end of the mapping made just above lie inside it and outside
        // the `length` bytes kept between them (both whole host pages: the mapping's start is one, so is `length`), and no
        // reference to them exists.
        let pointer = unsafe {
            if head > 0 {
                let _ = munmap(base, head);
            }
            if tail > 0 {
                let _ = munmap(base.cast::<u8>().add(head + length).cast(), tail);
            }
            base.cast::<u8>().add(head)
        };
        // SAFETY: the hint names exactly the mapping kept above; a refusal changes nothing.
        let _ = unsafe { madvise(pointer.cast(), length, MADV_HUGEPAGE) };
        // SAFETY: `length` writable bytes of the mapping this call owns.
        unsafe { write_zeroes(pointer, length) };
        Ok((pointer, Self::Mapped(length)))
    }

    /// The bytes the pages hold (what is registered).
    fn len(&self) -> usize {
        match self {
            Self::Heap(layout) => layout.size(),
            #[cfg(target_os = "linux")]
            Self::Mapped(length) => *length,
        }
    }

    /// **Gives the pages at `pointer` back.**
    ///
    /// # Safety
    /// `pointer` is what [`Self::zeroed`] answered with these pages, no registration names them, and no reference to them
    /// is used after.
    unsafe fn free(&self, pointer: *mut u8) {
        match self {
            // SAFETY: the caller's: allocated with this layout, freed once.
            Self::Heap(layout) => unsafe { std::alloc::dealloc(pointer, *layout) },
            #[cfg(target_os = "linux")]
            // SAFETY: the caller's: the mapping kept at `pointer`, unmapped once.
            Self::Mapped(length) => {
                let _ = unsafe { munmap(pointer.cast(), *length) };
            }
        }
    }
}

/// **Writes zero over `length` bytes at `pointer`**, which faults them in: on [`PINNED_WRITERS`] threads at most (each a
/// run of whole huge pages) past [`PINNED_SPLIT_BYTES`], on this one below it.
///
/// # Safety
/// `pointer..pointer + length` is writable memory the caller owns, and nothing else reads or writes it meanwhile.
unsafe fn write_zeroes(pointer: *mut u8, length: usize) {
    let writers = if length < PINNED_SPLIT_BYTES {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |threads| threads.get().min(PINNED_WRITERS))
    };
    if writers <= 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::write_bytes(pointer, 0, length) };
        return;
    }
    let run = length.div_ceil(writers).next_multiple_of(HUGE_PAGE);
    // the address crosses to the writers as a number: each writes its own run and none outlives the scope
    let start = pointer as usize;
    std::thread::scope(|scope| {
        for at in (0..length).step_by(run) {
            let bytes = run.min(length - at);
            scope.spawn(move || {
                // SAFETY: a run of the caller's range, disjoint from every other writer's.
                unsafe { std::ptr::write_bytes((start + at) as *mut u8, 0, bytes) };
            });
        }
    });
}

/// **Page-locked host memory** (host pages registered with `cuMemHostRegister`, portable): what an asynchronous
/// device-to-host copy of any card's context can target, so the ranks of a tensor group each copy their part of one
/// page into it. Registered through one card's context, zeroed at allocation, unregistered and freed on drop. A copy
/// into it is complete only once the event recorded after it has been waited for; [`Self::as_slice`] is for after
/// that.
pub struct PinnedBuffer {
    card: Arc<Card>,
    pointer: *mut c_void,
    bytes: usize,
    pages: PinnedPages,
}

// SAFETY: the allocation is plain host memory this value owns; the driver API is callable from any thread.
unsafe impl Send for PinnedBuffer {}
// SAFETY: through `&self` the host only reads the allocation (`len`, `as_slice`); a host write takes `&mut self`
// (`copy_in`), which a shared buffer never gives, and the card's copies into it are ordered by the streams and the job
// table that issue them, on whatever thread holds the reference.
unsafe impl Sync for PinnedBuffer {}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        let given = give_back_held(self.pointer as u64, || {
            // SAFETY: the pointer was registered once, by `alloc_pinned`.
            self.card.bind().is_ok()
                && unsafe { (self.card.driver.entries.mem_host_unregister)(self.pointer) } == 0
        });
        if given {
            PINNED_LIVE.fetch_sub(self.pages.len() as u64, std::sync::atomic::Ordering::AcqRel);
            // SAFETY: `PinnedPages::zeroed`'s pages at `pointer`, no longer registered; freed once.
            unsafe { self.pages.free(self.pointer.cast()) };
        }
        // otherwise the driver may still map the pages: they stay allocated
    }
}

/// **Pinned host pages mapped into a card's address space and reached only through it** (the owner behind
/// [`Card::alloc_pinned_mapped_view`]'s buffer and its aliases): it lends the host nothing, so the card's reads and
/// writes of the pages are ordered as any card buffer's are, and [`PinnedBuffer`]'s `Sync` holds (no host slice is ever
/// taken). Dropped with the last view, it waits for every stream of the card before the pages are unregistered, so no
/// kernel still queued reads pages given back.
pub(crate) struct MappedHostPages {
    pages: PinnedBuffer,
}

impl Drop for MappedHostPages {
    fn drop(&mut self) {
        // a failed wait (a lost card) leaves nothing queued that can still read the pages
        let _ = self.pages.card.synchronize();
    }
}

impl MappedHostPages {
    /// The page-locked bytes held (the length rounded to whole pages).
    pub fn held_bytes(&self) -> usize {
        self.pages.pages.len()
    }
}

impl PinnedBuffer {
    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// The bytes. **Only once every copy into the buffer has been waited for** (the event recorded after them).
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `pointer` is `bytes` initialised, live bytes (zeroed at allocation); the caller has waited for
        // any copy that wrote them.
        unsafe { std::slice::from_raw_parts(self.pointer.cast::<u8>(), self.bytes) }
    }

    /// The buffer's bytes to write. **Only while no queued copy reads them**, as [`Self::copy_in`].
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is live, has `self.bytes` bytes that were zeroed or written, and this value owns it
        // exclusively (`&mut self`).
        unsafe { std::slice::from_raw_parts_mut(self.pointer.cast::<u8>(), self.bytes) }
    }

    /// Copies `bytes` into the buffer at `offset`. **Only while no queued copy reads that range** (the event recorded
    /// after the last copy that did has been waited for).
    ///
    /// # Errors
    /// A range that leaves the buffer.
    pub fn copy_in(&mut self, offset: usize, bytes: &[u8]) -> Result<(), DriverError> {
        let end = offset.checked_add(bytes.len());
        if end.is_none_or(|end| end > self.bytes) {
            return Err(refusal("copy_in", "the range leaves the pinned buffer"));
        }
        // SAFETY: the destination range lies inside the live allocation this value owns exclusively (`&mut self`), and
        // the source slice cannot overlap it.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.pointer.cast::<u8>().add(offset),
                bytes.len(),
            );
        }
        Ok(())
    }
}

impl PinnedBuffer {
    /// **Stores `value` in the four bytes at `offset` after every write before it** (a release store: a card that reads
    /// the word at `value` reads every byte the host wrote before it, as [`Stream::wait_word_at_least`] does).
    ///
    /// # Errors
    /// A word that leaves the buffer or is not four-byte aligned.
    pub fn store_word_release(&mut self, offset: usize, value: u32) -> Result<(), DriverError> {
        if offset.checked_add(4).is_none_or(|end| end > self.bytes) || !offset.is_multiple_of(4) {
            return Err(refusal(
                "store_word_release",
                "a word that leaves the pinned buffer or is unaligned",
            ));
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        // the bytes written before it reach the whole system, the card's reads over the link included, before the word:
        // a `SeqCst` fence is `dmb ish` on aarch64, inner-shareable only
        #[cfg(target_arch = "aarch64")]
        // SAFETY: a full-system data barrier: it reads and writes no memory and touches no register.
        unsafe {
            std::arch::asm!("dsb sy", options(nostack, preserves_flags));
        }
        // SAFETY: four aligned bytes inside the live allocation this value owns exclusively (`&mut self`).
        unsafe {
            self.pointer
                .cast::<u8>()
                .add(offset)
                .cast::<u32>()
                .write_volatile(value);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

impl Stream {
    /// **Queues a wait for the mapped host word at device address `word` to read at least `value`**
    /// (`cuStreamWaitValue32`, a wrapping compare): what is queued after it runs once the host stores the word
    /// ([`PinnedBuffer::store_word_release`]). Only on a card whose open-time probe passed ([`Card::stream_wait_gate`]).
    ///
    /// # Errors
    /// A driver refusal (nothing queued).
    pub fn wait_word_at_least(&self, word: u64, value: u32) -> Result<(), DriverError> {
        self.card.bind()?;
        // SAFETY: a live stream and a mapped host word's device address the caller keeps allocated while the wait stands.
        self.card.driver.check("cuStreamWaitValue32", unsafe {
            (self.card.driver.entries.stream_wait_value32)(
                self.handle,
                word,
                value,
                CU_STREAM_WAIT_VALUE_GEQ,
            )
        })
    }
}

/// **Pinned chunks as host memory** (the key/value disk tier's queue over the host store, `engine::deep_store`): the shared copy queue reads (a sink) and writes (a rise): each
/// chunk's first byte with its allocation's write access, and its bytes.
pub(crate) struct PinnedPlaces {
    runs: Vec<(*mut u8, u64)>,
    /// The allocations the runs lie in, owned here: the pages live while these places do, whatever outlives whom.
    _owners: Vec<Arc<PinnedBuffer>>,
}

impl std::fmt::Debug for PinnedPlaces {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PinnedPlaces")
            .field("runs", &self.runs.len())
            .field("bytes", &self.bytes())
            .finish()
    }
}

// SAFETY: the runs are pinned pages of the allocations `_owners` holds (a test's runs are its own memory, outliving the
// value), so they stay allocated as long as these places, on whatever thread they are last dropped (`PinnedBuffer`'s
// drop binds its card; the driver API is callable from any thread); what reads and writes them, and when, is the card's
// one job table's order (`engine::deep_store`'s note).
unsafe impl Send for PinnedPlaces {}
unsafe impl Sync for PinnedPlaces {}

impl PinnedPlaces {
    /// **The places over `buffers`' pages**, each read and written through its allocation's own pointer, the
    /// allocations held as long as the places.
    pub(crate) fn of(buffers: Vec<Arc<PinnedBuffer>>) -> Self {
        Self {
            runs: buffers
                .iter()
                .map(|buffer| (buffer.pointer.cast::<u8>(), buffer.bytes as u64))
                .collect(),
            _owners: buffers,
        }
    }

    /// Places over `runs` of memory a test owns.
    #[cfg(test)]
    pub(crate) fn over(runs: Vec<(*mut u8, u64)>) -> Self {
        Self {
            runs,
            _owners: Vec::new(),
        }
    }

    /// The bytes the runs hold together.
    pub(crate) fn bytes(&self) -> u64 {
        self.runs.iter().map(|(_, bytes)| bytes).sum()
    }

    /// Each run's first byte, in the order the places were made over.
    pub(crate) fn firsts(&self) -> Vec<tenta_pool_runtime::DeviceAddr> {
        self.runs
            .iter()
            .map(|&(base, _)| tenta_pool_runtime::DeviceAddr(base as u64))
            .collect()
    }

    /// The pointer to `bytes` at `at`, lying whole inside one run, derived from that run's own pointer.
    fn at(&self, at: tenta_pool_runtime::DeviceAddr, bytes: u64) -> Option<(*mut u8, usize)> {
        let end = at.0.checked_add(bytes)?;
        let length = usize::try_from(bytes).ok()?;
        self.runs.iter().find_map(|&(base, held)| {
            let start = base as u64;
            (start <= at.0 && end <= start.saturating_add(held)).then(|| {
                // SAFETY: `at - start` lies inside the run (just checked), so the offset pointer stays in its allocation.
                (
                    unsafe { base.add(usize::try_from(at.0 - start).unwrap_or(0)) },
                    length,
                )
            })
        })
    }
}

fn not_held(at: tenta_pool_runtime::DeviceAddr, bytes: u64) -> std::io::Error {
    std::io::Error::other(format!(
        "{bytes} B at {:#x} are not pages of the host store",
        at.0
    ))
}

impl tenta_pool_runtime::host_copy::HostPlaces for PinnedPlaces {
    fn holds(&self, at: tenta_pool_runtime::DeviceAddr, bytes: u64) -> bool {
        self.at(at, bytes).is_some()
    }

    fn copy(
        &self,
        dst: tenta_pool_runtime::DeviceAddr,
        src: tenta_pool_runtime::DeviceAddr,
        bytes: u64,
    ) -> std::io::Result<()> {
        let (to, length) = self.at(dst, bytes).ok_or_else(|| not_held(dst, bytes))?;
        let (from, _) = self.at(src, bytes).ok_or_else(|| not_held(src, bytes))?;
        // SAFETY: both ranges lie whole inside runs of live, writable pinned pages (`at`), and `ptr::copy` allows them
        // to overlap.
        unsafe { std::ptr::copy(from, to, length) };
        Ok(())
    }

    fn read_with(
        &self,
        src: tenta_pool_runtime::DeviceAddr,
        bytes: u64,
        read: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let (from, length) = self.at(src, bytes).ok_or_else(|| not_held(src, bytes))?;
        // SAFETY: the range lies whole inside a run of live pinned pages, and no job writes it while this one reads it
        // (the job table orders every job touching a slot; the drain before a sink waits the card's writes).
        read(unsafe { std::slice::from_raw_parts(from, length) })
    }

    fn write_with(
        &self,
        dst: tenta_pool_runtime::DeviceAddr,
        bytes: u64,
        write: &mut dyn FnMut(&mut [u8]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let (to, length) = self.at(dst, bytes).ok_or_else(|| not_held(dst, bytes))?;
        // SAFETY: the range lies whole inside a run of live, writable pinned pages, and nothing else reads or writes it
        // while this job holds it (the job table's order; no pass maps a slot a rise writes).
        write(unsafe { std::slice::from_raw_parts_mut(to, length) })
    }
}

/// **What allocates page-locked pages of one size through one card**, from any thread: the snapshot pool's fill
/// allocates its budget's pages on several threads with it.
#[derive(Clone)]
pub struct PinnedPageMaker {
    card: Arc<Card>,
    bytes: usize,
}

impl PinnedPageMaker {
    /// One page, as [`Card::alloc_pinned`] allocates it.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn make(&self) -> Result<PinnedBuffer, DriverError> {
        self.card.alloc_pinned(self.bytes)
    }
}

impl Card {
    /// What allocates pages of `bytes` of page-locked memory through this card, from any thread.
    pub fn pinned_page_maker(self: &Arc<Self>, bytes: usize) -> PinnedPageMaker {
        PinnedPageMaker {
            card: Arc::clone(self),
            bytes,
        }
    }

    /// Allocates `bytes` of page-locked host memory, zeroed, pinned for every context (`CU_MEMHOSTREGISTER_PORTABLE`).
    /// The pages are allocated and written (faulted in) first ([`PinnedPages::zeroed`]: huge pages on Linux, written on
    /// several threads past [`PINNED_SPLIT_BYTES`]) and registered after, because registration holds the driver's lock
    /// while it pins them: a 162 MB `cuMemHostAlloc` stalls every other thread's driver call for its whole 140 ms, the
    /// registration of pages already resident for about 18 ms. On the RTX 3090's host (2026-12-07, raw
    /// `evidence/TF-P02-104/raw/nvidia-park-store-20261207/pin-exp/`) 8 GiB written on one thread over 4 KiB pages took
    /// 5.58 s and registered in 1.13 s; over huge pages on eight threads 0.48 s and 0.23 s.
    pub fn alloc_pinned(self: &Arc<Self>, bytes: usize) -> Result<PinnedBuffer, DriverError> {
        self.alloc_pinned_registered(bytes, CU_MEMHOSTREGISTER_PORTABLE)
    }

    /// **[`Self::alloc_pinned`] mapped into the card's address space** (`CU_MEMHOSTREGISTER_DEVICEMAP`): answers the buffer
    /// and the device address its first byte is read at, so a kernel reads the pages over the link where they lie (a host
    /// key/value store read in place).
    ///
    /// # Errors
    /// The allocation's or the registration's refusal, or a card that maps no registered memory.
    pub fn alloc_pinned_mapped(
        self: &Arc<Self>,
        bytes: usize,
    ) -> Result<(PinnedBuffer, u64), DriverError> {
        let buffer = self.alloc_pinned_registered(
            bytes,
            CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP,
        )?;
        let mut device: CuDevicePtr = 0;
        // SAFETY: an out-pointer and the buffer's first byte, registered mapped above.
        self.driver.check("cuMemHostGetDevicePointer", unsafe {
            (self.driver.entries.mem_host_get_device_pointer)(&mut device, buffer.pointer, 0)
        })?;
        Ok((buffer, device))
    }

    /// **[`Self::alloc_pinned_mapped`] as a buffer kernels take**: one [`DeviceBuffer`] over the pages' device address
    /// that owns the pages ([`MappedHostPages`]), so code that reads whole buffers reads them over the link where they lie
    /// (a hybrid model's embedding table kept in host memory). The pages are reached only through the card's address:
    /// the host holds no slice of them, so they are written and read as any card buffer is (a weight fill's copies
    /// included), and they are given back only once the last view of them is dropped and the card is waited.
    ///
    /// # Errors
    /// The allocation's or the registration's refusal, or a card that maps no registered memory.
    pub fn alloc_pinned_mapped_view(
        self: &Arc<Self>,
        bytes: usize,
    ) -> Result<DeviceBuffer, DriverError> {
        let (pages, address) = self.alloc_pinned_mapped(bytes.max(16))?;
        Ok(DeviceBuffer {
            card: Arc::clone(self),
            pointer: address,
            bytes: bytes.max(16),
            owned: false,
            pages: Some(Arc::new(MappedHostPages { pages })),
        })
    }

    /// The body of [`Self::alloc_pinned`] and [`Self::alloc_pinned_mapped`]: the pages registered under `flags`.
    fn alloc_pinned_registered(
        self: &Arc<Self>,
        bytes: usize,
        flags: c_uint,
    ) -> Result<PinnedBuffer, DriverError> {
        self.bind()?;
        let (pointer, pages) = PinnedPages::zeroed(bytes)?;
        // SAFETY: the pages are live, owned and stay allocated while registered.
        let registered = self.driver.check("cuMemHostRegister", unsafe {
            (self.driver.entries.mem_host_register)(pointer.cast(), pages.len(), flags)
        });
        if let Err(error) = registered {
            // SAFETY: made above at `pointer` and never registered.
            unsafe { pages.free(pointer) };
            return Err(error);
        }
        PINNED_LIVE.fetch_add(pages.len() as u64, std::sync::atomic::Ordering::AcqRel);
        note_host_held(pointer as u64, pages.len());
        Ok(PinnedBuffer {
            card: Arc::clone(self),
            pointer: pointer.cast(),
            bytes,
            pages,
        })
    }

    /// **Whether a stream of this card waits on a word the host writes** (`cuStreamWaitValue32` over mapped host memory,
    /// what the key/value disk tier is listed on): the open-time known-answer probe, run once a card and kept. `Err` names the refusal; the
    /// verdict is said once on stderr as `kv_stage_gate=stream-wait-value ok|refused:<name>`.
    pub fn stream_wait_gate(self: &Arc<Self>) -> Result<(), String> {
        self.stream_wait
            .get_or_init(|| {
                let verdict = self.probe_stream_wait();
                match &verdict {
                    Ok(()) => eprintln!("tenta-backend-nvidia kv_stage_gate=stream-wait-value ok"),
                    Err(name) => {
                        eprintln!(
                            "tenta-backend-nvidia kv_stage_gate=stream-wait-value refused:{name}"
                        );
                    }
                }
                verdict
            })
            .clone()
    }

    /// **The known answer**: a wait on a mapped host word reads not ready, a host thread writes the word, and the wait
    /// releases within [`STREAM_WAIT_RELEASE_BOUND`]. A wait it did not release is released by the host writing the word
    /// again (the wait polls that one host word, so a write from the card would land in the same memory and is no surer)
    /// and given a second bound: drained, the probe answers [`STREAM_WAIT_NOT_RELEASED`] and the card serves without the
    /// gate. Still queued, it keeps its word and its stream for the process's life (freeing the word under it would hand
    /// the card freed memory) and answers [`STREAM_WAIT_STUCK`]: a host copy or a free on any stream waits that wait, so
    /// the card's open fails by name.
    fn probe_stream_wait(self: &Arc<Self>) -> Result<(), String> {
        let named = |error: DriverError| error.name;
        self.bind().map_err(named)?;
        let entries = &self.driver.entries;
        let mut word: *mut c_void = std::ptr::null_mut();
        // SAFETY: an out-pointer and four bytes of portable, mapped host memory.
        self.driver
            .check("cuMemHostAlloc", unsafe {
                (entries.mem_host_alloc)(
                    &mut word,
                    4,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                )
            })
            .map_err(named)?;
        let word = word.cast::<u32>();
        // SAFETY: the four bytes were allocated above and nothing reads them yet.
        unsafe { word.write_volatile(0) };
        let free_word = || {
            // SAFETY: allocated above by `cuMemHostAlloc`, and no queued work names it.
            unsafe { (entries.mem_free_host)(word.cast()) };
        };
        let mut device: CuDevicePtr = 0;
        // SAFETY: an out-pointer and the word, mapped (DEVICEMAP).
        let made = self
            .driver
            .check("cuMemHostGetDevicePointer", unsafe {
                (entries.mem_host_get_device_pointer)(&mut device, word.cast(), 0)
            })
            .and_then(|()| self.create_stream(StreamKind::non_blocking()));
        let stream = match made {
            Ok(stream) => stream,
            Err(error) => {
                free_word();
                return Err(error.name);
            }
        };
        // SAFETY: a live stream and the word's device address.
        let queued = self.driver.check("cuStreamWaitValue32", unsafe {
            (entries.stream_wait_value32)(stream.handle, device, 1, CU_STREAM_WAIT_VALUE_GEQ)
        });
        if let Err(error) = queued {
            drop(stream);
            free_word();
            return Err(error.name);
        }
        // SAFETY: a live stream.
        let before = unsafe { (entries.stream_query)(stream.handle) };
        let address = word as usize;
        // the value the first write writes, and whether the host writes the word again where it did not release
        #[cfg(not(test))]
        let (first, releases) = (1_u32, true);
        #[cfg(test)]
        let (first, releases) = match probe_fault() {
            ProbeFault::None => (1_u32, true),
            ProbeFault::FirstWriteMissed => (0, true),
            ProbeFault::NoWriteReleases => (0, false),
        };
        let write = |value: u32| {
            // SAFETY: the word stays allocated until the wait released or is kept for good.
            unsafe { (address as *mut u32).write_volatile(value) };
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        };
        std::thread::scope(|scope| {
            scope.spawn(|| write(first));
        });
        // `Ok(true)` drained, `Ok(false)` still queued at the bound
        let drained = || -> Result<bool, String> {
            let started = std::time::Instant::now();
            loop {
                // SAFETY: a live stream.
                let code = unsafe { (entries.stream_query)(stream.handle) };
                if code != CUDA_ERROR_NOT_READY {
                    return self
                        .driver
                        .check("cuStreamQuery", code)
                        .map(|()| true)
                        .map_err(named);
                }
                if started.elapsed() > STREAM_WAIT_RELEASE_BOUND {
                    return Ok(false);
                }
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        };
        let released = match drained() {
            Ok(true) => Ok(()),
            Ok(false) => {
                if releases {
                    write(1);
                }
                match drained() {
                    Ok(true) => Err(STREAM_WAIT_NOT_RELEASED.to_owned()),
                    Ok(false) => Err(STREAM_WAIT_STUCK.to_owned()),
                    Err(name) => Err(name),
                }
            }
            Err(name) => Err(name),
        };
        if released
            .as_ref()
            .map_or_else(|name| name == STREAM_WAIT_NOT_RELEASED, |()| true)
        {
            // the stream's one wait released: its drop waits nothing, and no queued work names the word
            drop(stream);
            free_word();
        } else {
            std::mem::forget(stream);
        }
        released?;
        if before == CUDA_ERROR_NOT_READY {
            Ok(())
        } else if before == 0 {
            Err("released-before-its-word".to_owned())
        } else {
            self.driver.check("cuStreamQuery", before).map_err(named)
        }
    }
}

impl DeviceView<'_> {
    /// Queues a copy of the view into `host` at `host_offset` on `stream` and returns without waiting. The copy is
    /// ordered with everything already queued on the stream and before everything queued after it. `host` may have
    /// been allocated through another card's context (it is pinned for every context); the stream must be the view's.
    pub fn read_async(
        &self,
        host: &PinnedBuffer,
        host_offset: usize,
        stream: &Stream,
    ) -> Result<(), DriverError> {
        let end = host_offset.checked_add(self.len);
        if end.is_none_or(|end| end > host.bytes) {
            return Err(refusal(
                "cuMemcpyDtoHAsync",
                "the copy leaves the pinned buffer",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.buffer.card) {
            return Err(refusal(
                "cuMemcpyDtoHAsync",
                "the stream belongs to another card than the view",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: the range lies inside the live pinned buffer (checked above).
        unsafe {
            let start = host.pointer.cast::<u8>().add(host_offset);
            self.buffer.card.mark_host_pages_used(start, self.len);
        }
        // SAFETY: the view lies inside the live buffer, the destination range lies inside the live pinned buffer, and
        // the stream is live; the caller waits for the copy before it reads the destination or frees it.
        self.buffer.card.driver.check("cuMemcpyDtoHAsync", unsafe {
            (self.buffer.card.driver.entries.memcpy_dtoh_async)(
                host.pointer.cast::<u8>().add(host_offset).cast(),
                self.address(),
                self.len,
                stream.handle,
            )
        })
    }
}

impl DeviceView<'_> {
    /// **Copies `host` (pageable) into the view, ordered on `stream`** (`cuMemcpyHtoDAsync`, then a wait for `stream`): the
    /// copy lands after everything already queued on `stream`, and the call returns once it landed, so `host` may be reused
    /// at once (a copy from pageable memory is not promised to read its source before the call returns, on a card that
    /// reads pageable memory least of all). Unlike [`Self::write`] it is not ordered on the legacy stream, so it does not
    /// wait for another blocking stream's work.
    pub fn write_on(&self, host: &[u8], stream: &Stream) -> Result<(), DriverError> {
        if host.len() > self.len {
            return Err(refusal(
                "cuMemcpyHtoDAsync",
                "the host slice is longer than the view",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.buffer.card) {
            return Err(refusal(
                "cuMemcpyHtoDAsync",
                "the stream belongs to another card than the view",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: the view lies inside the live buffer, the slice stays readable until the wait below has returned, and the
        // stream is live.
        self.buffer.card.driver.check("cuMemcpyHtoDAsync", unsafe {
            (self.buffer.card.driver.entries.memcpy_htod_async)(
                self.address(),
                host.as_ptr().cast(),
                host.len(),
                stream.handle,
            )
        })?;
        stream.synchronize()
    }

    /// **Copies the view into `host` (pageable), ordered on `stream`** (`cuMemcpyDtoHAsync` into pageable memory): the
    /// call returns once the copy completed, after everything already queued on `stream`. Unlike [`Self::read`] it waits
    /// for `stream` alone, not for another blocking stream's work.
    pub fn read_on(&self, host: &mut [u8], stream: &Stream) -> Result<(), DriverError> {
        if host.len() > self.len {
            return Err(refusal(
                "cuMemcpyDtoHAsync",
                "the host slice is longer than the view",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.buffer.card) {
            return Err(refusal(
                "cuMemcpyDtoHAsync",
                "the stream belongs to another card than the view",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: the view lies inside the live buffer, the slice is writable for the call, and the stream is live; into
        // pageable memory the call returns only once the copy completed, so nothing writes the slice after it.
        self.buffer.card.driver.check("cuMemcpyDtoHAsync", unsafe {
            (self.buffer.card.driver.entries.memcpy_dtoh_async)(
                host.as_mut_ptr().cast(),
                self.address(),
                host.len(),
                stream.handle,
            )
        })?;
        stream.synchronize()
    }
}

impl DeviceView<'_> {
    /// Queues a copy of `self.len()` bytes of `host` from `host_offset` into the view on `stream` and returns without
    /// waiting: the mirror of [`Self::read_async`]. The copy is ordered with everything already queued on the stream
    /// and before everything queued after it; `host` must stay allocated and unwritten until the copy completes.
    pub fn write_async(
        &self,
        host: &PinnedBuffer,
        host_offset: usize,
        stream: &Stream,
    ) -> Result<(), DriverError> {
        let end = host_offset.checked_add(self.len);
        if end.is_none_or(|end| end > host.bytes) {
            return Err(refusal(
                "cuMemcpyHtoDAsync",
                "the copy leaves the pinned buffer",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.buffer.card) {
            return Err(refusal(
                "cuMemcpyHtoDAsync",
                "the stream belongs to another card than the view",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: the range lies inside the live pinned buffer (checked above).
        unsafe {
            let start = host.pointer.cast::<u8>().add(host_offset);
            self.buffer.card.mark_host_pages_used(start, self.len);
        }
        // SAFETY: the view lies inside the live buffer, the source range lies inside the live pinned buffer, and the
        // stream is live; the caller keeps the source allocated and unwritten until the copy completes.
        self.buffer.card.driver.check("cuMemcpyHtoDAsync", unsafe {
            (self.buffer.card.driver.entries.memcpy_htod_async)(
                self.address(),
                host.pointer.cast::<u8>().add(host_offset).cast(),
                self.len,
                stream.handle,
            )
        })
    }
}

impl DeviceView<'_> {
    /// **Queues a copy of `rows` rows of `width` bytes, `host_pitch` bytes apart in `host` from `host_offset`, into rows
    /// `pitch` bytes apart from the view's start** (`cuMemcpy2DAsync`) on `stream` and returns without waiting: the bytes
    /// of each row past `width` keep what they held on both sides. Ordered as [`Self::write_async`]; `host` must stay
    /// allocated and unwritten until the copy completes. No row: nothing is queued.
    pub fn write_rows_async(
        &self,
        host: &PinnedBuffer,
        host_offset: usize,
        (width, rows, host_pitch, pitch): (usize, usize, usize, usize),
        stream: &Stream,
    ) -> Result<(), DriverError> {
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let source_end = host_pitch
            .checked_mul(rows - 1)
            .and_then(|bytes| bytes.checked_add(width))
            .and_then(|bytes| bytes.checked_add(host_offset));
        if width > host_pitch || source_end.is_none_or(|end| end > host.bytes) {
            return Err(refusal(
                "cuMemcpy2DAsync",
                "the rows are wider than their host pitch or leave the pinned buffer",
            ));
        }
        let destination_end = pitch
            .checked_mul(rows - 1)
            .and_then(|bytes| bytes.checked_add(width));
        if width > pitch || destination_end.is_none_or(|end| end > self.len) {
            return Err(refusal(
                "cuMemcpy2DAsync",
                "the rows are wider than their pitch or leave the view",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.buffer.card) {
            return Err(refusal(
                "cuMemcpy2DAsync",
                "the stream belongs to another card than the view",
            ));
        }
        let copy = Memcpy2d {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: MEMORY_TYPE_HOST,
            // SAFETY: `host_offset` lies inside the pinned allocation (checked above).
            src_host: unsafe { host.pointer.cast::<u8>().add(host_offset).cast() },
            src_device: 0,
            src_array: std::ptr::null_mut(),
            src_pitch: host_pitch,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: MEMORY_TYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device: self.address(),
            dst_array: std::ptr::null_mut(),
            dst_pitch: pitch,
            width_in_bytes: width,
            height: rows,
        };
        self.buffer.card.bind()?;
        // SAFETY: the rows lie inside the live pinned buffer (checked above).
        unsafe {
            let start = host.pointer.cast::<u8>().add(host_offset);
            let bytes = host_pitch * (rows - 1) + width;
            self.buffer.card.mark_host_pages_used(start, bytes);
        }
        // SAFETY: the source rows lie inside the live pinned buffer and the destination rows inside the view (checked
        // above), the descriptor is read before the call returns, and the stream is live; the caller keeps the source
        // allocated and unwritten until the copy completes.
        self.buffer.card.driver.check("cuMemcpy2DAsync", unsafe {
            (self.buffer.card.driver.entries.memcpy_2d_async)(&raw const copy, stream.handle)
        })
    }

    /// **Queues a copy of `rows` rows of `width` bytes, `pitch` bytes apart from the view's start, into rows as far apart
    /// from `destination`'s start** (`cuMemcpy2DAsync`, same card) on `stream` and returns without waiting: the bytes of
    /// each destination row past `width` keep what they held. Ordered as [`Self::copy_to_async`]; the two ranges must not
    /// overlap. No row: nothing is queued.
    pub fn copy_rows_to_async(
        &self,
        destination: &DeviceView<'_>,
        (width, rows, pitch): (usize, usize, usize),
        stream: &Stream,
    ) -> Result<(), DriverError> {
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let end = pitch
            .checked_mul(rows - 1)
            .and_then(|bytes| bytes.checked_add(width));
        if width > pitch || end.is_none_or(|end| end > self.len || end > destination.len) {
            return Err(refusal(
                "cuMemcpy2DAsync",
                "the rows are wider than their pitch or leave a view",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.buffer.card)
            || !Arc::ptr_eq(&destination.buffer.card, &self.buffer.card)
        {
            return Err(refusal(
                "cuMemcpy2DAsync",
                "the views and the stream are not of one card",
            ));
        }
        let copy = Memcpy2d {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: MEMORY_TYPE_DEVICE,
            src_host: std::ptr::null(),
            src_device: self.address(),
            src_array: std::ptr::null_mut(),
            src_pitch: pitch,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: MEMORY_TYPE_DEVICE,
            dst_host: std::ptr::null_mut(),
            dst_device: destination.address(),
            dst_array: std::ptr::null_mut(),
            dst_pitch: pitch,
            width_in_bytes: width,
            height: rows,
        };
        self.buffer.card.bind()?;
        // SAFETY: the rows lie inside both live views of this card's context (checked above), the descriptor is read
        // before the call returns, and the stream is live; the caller keeps the ranges apart and allocated until the
        // stream passes the copy.
        self.buffer.card.driver.check("cuMemcpy2DAsync", unsafe {
            (self.buffer.card.driver.entries.memcpy_2d_async)(&raw const copy, stream.handle)
        })
    }

    /// Queues a copy of the view into `destination` (same length, same card) on `stream` and returns without
    /// waiting. The copy is ordered with everything already queued on the stream and before everything queued after
    /// it; the two ranges must not overlap.
    pub fn copy_to_async(
        &self,
        destination: &DeviceView<'_>,
        stream: &Stream,
    ) -> Result<(), DriverError> {
        if destination.len != self.len {
            return Err(refusal(
                "cuMemcpyDtoDAsync",
                "the destination is of another length than the view",
            ));
        }
        if !Arc::ptr_eq(&stream.card, &self.buffer.card)
            || !Arc::ptr_eq(&destination.buffer.card, &self.buffer.card)
        {
            return Err(refusal(
                "cuMemcpyDtoDAsync",
                "the views and the stream are not of one card",
            ));
        }
        self.buffer.card.bind()?;
        // SAFETY: both views lie inside live buffers of this card's context and the stream is live; the caller keeps
        // the ranges apart and allocated until the stream passes the copy.
        self.buffer.card.driver.check("cuMemcpyDtoDAsync", unsafe {
            (self.buffer.card.driver.entries.memcpy_dtod_async)(
                destination.address(),
                self.address(),
                self.len,
                stream.handle,
            )
        })
    }
}

/// A timing event of one card, destroyed on drop.
pub struct Event {
    card: Arc<Card>,
    handle: CuEvent,
}

// SAFETY: a CUDA event is a handle the driver API accepts from any thread; it is destroyed once, in `Drop`.
unsafe impl Send for Event {}
// SAFETY: every method takes `&self` and makes one driver call on the handle (record, query, wait, elapsed time), which the
// driver API serialises itself; the card's copy batch slot ([`Card::copy_batch`]) shares an event between models' queues.
unsafe impl Sync for Event {}

impl Drop for Event {
    fn drop(&mut self) {
        if self.card.bind().is_ok() {
            // SAFETY: the event was created on this card and is destroyed once.
            unsafe { (self.card.driver.entries.event_destroy)(self.handle) };
        }
    }
}

impl Card {
    pub fn create_event(self: &Arc<Self>) -> Result<Event, DriverError> {
        self.bind()?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer; flags 0 keeps timing enabled.
        self.driver.check("cuEventCreate", unsafe {
            (self.driver.entries.event_create)(&mut handle, 0)
        })?;
        Ok(Event {
            card: Arc::clone(self),
            handle,
        })
    }
}

impl Event {
    /// A second event on the same card.
    pub(crate) fn same_card_event(&self) -> Result<Event, DriverError> {
        self.card.create_event()
    }

    /// Records the event on `stream` (the default stream when `None`).
    pub fn record(&self, stream: Option<&Stream>) -> Result<(), DriverError> {
        self.card.bind()?;
        let stream = stream.map_or_else(|| default_lane(&self.card), |stream| stream.handle);
        // SAFETY: live event and stream (or the default stream) of this card's context.
        self.card.driver.check("cuEventRecord", unsafe {
            (self.card.driver.entries.event_record)(self.handle, stream)
        })
    }

    /// Makes later work on the default stream wait for this event.
    pub fn hold_default(&self) -> Result<(), DriverError> {
        self.card.bind()?;
        let lane = default_lane(&self.card);
        // SAFETY: a live event of this card's context, whose default stream the null handle names.
        self.card.driver.check("cuStreamWaitEvent", unsafe {
            (self.card.driver.entries.stream_wait_event)(lane, self.handle, 0)
        })
    }

    /// **Makes later work on the default stream of `card` wait for this event, which may be another card's**
    /// ([`Stream::wait_peer_event`]).
    pub fn hold_default_of(&self, card: &Arc<Card>) -> Result<(), DriverError> {
        card.bind()?;
        let lane = default_lane(card);
        // SAFETY: the default stream of a live context and a live event; the driver accepts an event of another context.
        card.driver.check("cuStreamWaitEvent", unsafe {
            (card.driver.entries.stream_wait_event)(lane, self.handle, 0)
        })
    }

    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.card.bind()?;
        // SAFETY: live event.
        self.card.driver.check("cuEventSynchronize", unsafe {
            (self.card.driver.entries.event_synchronize)(self.handle)
        })
    }

    /// Waits for the event at most `budget`: `true` once it completed, `false` when the budget ran out first (the
    /// work before it may still be running). Polls `cuEventQuery`, yielding the thread for the first millisecond and
    /// sleeping 100 µs between looks after it.
    pub fn wait_within(&self, budget: std::time::Duration) -> Result<bool, DriverError> {
        self.card.bind()?;
        let started = std::time::Instant::now();
        loop {
            // SAFETY: live event.
            let code = unsafe { (self.card.driver.entries.event_query)(self.handle) };
            if code != CUDA_ERROR_NOT_READY {
                return self.card.driver.check("cuEventQuery", code).map(|()| true);
            }
            let waited = started.elapsed();
            if waited >= budget {
                return Ok(false);
            }
            if waited < std::time::Duration::from_millis(1) {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
    }

    /// Milliseconds from `start` to this event; both must be recorded and completed.
    pub fn elapsed_ms_since(&self, start: &Event) -> Result<f32, DriverError> {
        if !Arc::ptr_eq(&self.card, &start.card) {
            return Err(refusal(
                "cuEventElapsedTime",
                "the events belong to different cards",
            ));
        }
        self.card.bind()?;
        let mut milliseconds = 0.0f32;
        // SAFETY: valid out-pointer and live events.
        self.card.driver.check("cuEventElapsedTime", unsafe {
            (self.card.driver.entries.event_elapsed)(&mut milliseconds, start.handle, self.handle)
        })?;
        Ok(milliseconds)
    }
}

impl Card {
    /// **The card's copy batch window** ([`Self::copy_batch`]'s field), held while a transfer queue settles the batches
    /// complete and, where the window admits it, submits the next: so every model's batches on the card share it.
    pub(crate) fn copy_batch(
        &self,
    ) -> std::sync::MutexGuard<'_, super::CopyWindow<std::sync::Weak<Event>>> {
        self.copy_batch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// **Registers `range` for every context** (`cuMemHostRegister`, portable): the card then reads and writes the pages
    /// at the same address (unified addressing). The registration holds the driver's lock while it pins the pages (about
    /// 18 ms for 162 MB resident, [`Self::alloc_pinned`]).
    ///
    /// # Errors
    /// The driver's refusal of the registration (nothing registered).
    pub fn register_host(
        self: &Arc<Self>,
        range: HostRange,
    ) -> Result<HostRegistration, DriverError> {
        self.bind()?;
        // SAFETY: the range's promise (`HostRange::new`): live host memory kept mapped while registered.
        self.driver.check("cuMemHostRegister", unsafe {
            (self.driver.entries.mem_host_register)(
                range.pointer.cast(),
                range.bytes,
                CU_MEMHOSTREGISTER_PORTABLE,
            )
        })?;
        note_host_held(range.pointer as u64, range.bytes);
        Ok(HostRegistration {
            card: Arc::clone(self),
            pointer: range.pointer,
            bytes: range.bytes,
            registered: true,
        })
    }
}

/// **Host pages a test registers**: `bytes` (whole pages) allocated zeroed and never freed or referenced again, so the
/// registration over them is their one user (read through `HostRegistration::bytes_mut`).
#[cfg(test)]
#[must_use]
pub fn leaked_host_pages(bytes: usize) -> HostRange {
    let layout = std::alloc::Layout::from_size_align(bytes, HOST_PAGE).expect("a layout");
    // SAFETY: a layout of nonzero size (a test's).
    let pointer = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!pointer.is_null(), "host memory");
    // SAFETY: the allocation is never freed and no other reference to it exists, so it stays mapped past every
    // registration over it and the registration's access is exclusive.
    unsafe { HostRange::new(pointer, bytes) }.expect("whole pages")
}

/// **A file mapped read-only and shared into the process** ([`MappedFile::read_only`]): its pages are the system's file
/// cache, read where they lie by a card that [`Card::reads_pageable_memory`]. Nothing is registered with the driver;
/// the drop unmaps it.
#[cfg(target_os = "linux")]
pub(crate) struct MappedFile {
    pointer: *mut c_void,
    bytes: usize,
}

// SAFETY: a read-only mapping of a file: no Rust reference into it is handed out, only its address, and the mapping is
// valid from any thread until the drop.
#[cfg(target_os = "linux")]
unsafe impl Send for MappedFile {}
// SAFETY: as `Send`: nothing is written through the mapping.
#[cfg(target_os = "linux")]
unsafe impl Sync for MappedFile {}

/// **No file is mapped for a card off Linux**: the device that reads pageable host memory through the host's page
/// tables (the GB10) runs Linux. The type has no value elsewhere, so nothing that is read in place is ever built there
/// and a tier's blocks take the copy road.
#[cfg(not(target_os = "linux"))]
pub(crate) enum MappedFile {}

#[cfg(not(target_os = "linux"))]
impl MappedFile {
    /// No value of the type exists.
    #[must_use]
    pub fn address(&self) -> u64 {
        match *self {}
    }

    /// No value of the type exists.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        match *self {}
    }
}

#[cfg(target_os = "linux")]
impl MappedFile {
    /// **Maps `bytes` of the file `fd` names, from its start, read-only and shared**: the mapping is the file's own pages,
    /// so a later write to the file is read through it. The descriptor is used for this one call and not kept.
    ///
    /// # Errors
    /// An empty length, or the system's refusal of the mapping (its `errno` named).
    pub fn read_only(fd: std::os::fd::BorrowedFd<'_>, bytes: u64) -> Result<Self, DriverError> {
        use std::os::fd::AsRawFd;
        let bytes = usize::try_from(bytes)
            .ok()
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| refusal("mmap", "an empty or too large file to map"))?;
        // SAFETY: a fresh shared read-only mapping of the file; the kernel chooses the address.
        let pointer = unsafe {
            mmap(
                std::ptr::null_mut(),
                bytes,
                PROT_READ,
                MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if pointer as isize == -1 {
            return Err(refusal(
                "mmap",
                format!(
                    "the system refused to map the file: {}",
                    std::io::Error::last_os_error()
                ),
            ));
        }
        Ok(Self { pointer, bytes })
    }

    /// The mapping's first byte's address (the card reads it at the same address).
    #[must_use]
    pub fn address(&self) -> u64 {
        self.pointer as u64
    }

    /// The mapping's length in bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(target_os = "linux")]
impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: the mapping made by `read_only`, unmapped once; nothing reads it past this value's life.
        unsafe { munmap(self.pointer, self.bytes) };
    }
}

/// **Host memory admitted for a registration**: whole pages at a page boundary, with the caller's promise
/// ([`Self::new`]).
pub struct HostRange {
    pointer: *mut u8,
    bytes: usize,
}

impl HostRange {
    /// A range of `bytes` at `pointer`, refused unless it is not empty and whole 4 KiB pages at a page boundary.
    ///
    /// # Safety
    /// `pointer..pointer + bytes` is live host memory that stays mapped and is not freed until its registration is given
    /// back ([`HostRegistration::unregister`] or its drop), and the registration's access to it is exclusive meanwhile:
    /// no other Rust reference to the range is used while it is registered (the registration hands its bytes out,
    /// [`HostRegistration::bytes_mut`]), and the host touches no byte a queued copy names until that copy completed.
    ///
    /// # Errors
    /// An empty range, or one that is not whole pages at a page boundary.
    pub unsafe fn new(pointer: *mut u8, bytes: usize) -> Result<Self, DriverError> {
        if bytes == 0
            || !bytes.is_multiple_of(HOST_PAGE)
            || !(pointer as usize).is_multiple_of(HOST_PAGE)
        {
            return Err(refusal(
                "cuMemHostRegister",
                "a registration is whole pages at a page boundary",
            ));
        }
        Ok(Self { pointer, bytes })
    }
}

/// **Host memory a card has registered** ([`Card::register_host`]); the memory is the caller's, only the registration
/// this value's. Given back by [`Self::unregister`], or on drop where that was not asked.
pub struct HostRegistration {
    card: Arc<Card>,
    pointer: *mut u8,
    bytes: usize,
    registered: bool,
}

// SAFETY: a registration names host pages and a context; the driver API is callable from any thread.
unsafe impl Send for HostRegistration {}

impl HostRegistration {
    /// The registered range's first byte, the address the card reads it at too.
    #[must_use]
    pub fn address(&self) -> u64 {
        self.pointer as u64
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.bytes
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// **The registered bytes as a host slice**, `None` for a range past them. As [`PinnedBuffer::as_slice`], it is for
    /// where no copy the card queued reads or writes the range (the range's promise, [`HostRange::new`]).
    pub fn bytes_mut(&mut self, range: std::ops::Range<usize>) -> Option<&mut [u8]> {
        if range.start > range.end || range.end > self.bytes {
            return None;
        }
        // SAFETY: inside the registered live range (the registration's promise), and no copy touches it (the caller's).
        Some(unsafe {
            std::slice::from_raw_parts_mut(self.pointer.add(range.start), range.end - range.start)
        })
    }

    /// **Gives the registration back** (`cuMemHostUnregister`); a refusal leaves it registered and answers the
    /// registration with the error, so the caller may ask again.
    ///
    /// # Errors
    /// The driver's refusal, with the registration still held.
    pub fn unregister(mut self) -> Result<(), (Self, DriverError)> {
        let mut answer = Ok(());
        give_back_held(self.pointer as u64, || {
            answer = self.card.bind().and_then(|()| {
                // SAFETY: registered once, by `register_host`, and not given back yet.
                self.card.driver.check("cuMemHostUnregister", unsafe {
                    (self.card.driver.entries.mem_host_unregister)(self.pointer.cast())
                })
            });
            answer.is_ok()
        });
        match answer {
            Ok(()) => {
                self.registered = false;
                Ok(())
            }
            Err(error) => Err((self, error)),
        }
    }
}

impl Drop for HostRegistration {
    /// The range leaves [`HOST_HELD`] whatever the driver answers: the pages are the caller's again (its memory may be
    /// freed or reused), so no copy may name them.
    fn drop(&mut self) {
        if self.registered {
            give_back_held(self.pointer as u64, || {
                if self.card.bind().is_ok() {
                    // SAFETY: registered once, by `register_host`, and not given back yet.
                    unsafe { (self.card.driver.entries.mem_host_unregister)(self.pointer.cast()) };
                }
                true
            });
        }
    }
}

impl Card {
    /// An event that orders work and is queried, with no timing (`CU_EVENT_DISABLE_TIMING`: cheaper to record).
    pub fn create_sync_event(self: &Arc<Self>) -> Result<Event, DriverError> {
        self.bind()?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        self.driver.check("cuEventCreate", unsafe {
            (self.driver.entries.event_create)(&mut handle, CU_EVENT_DISABLE_TIMING)
        })?;
        Ok(Event {
            card: Arc::clone(self),
            handle,
        })
    }
}

impl Event {
    /// **Whether the work before the event completed, without waiting** (`cuEventQuery`): `false` while it runs.
    ///
    /// # Errors
    /// The driver's answer other than complete or not ready (the work failed).
    pub fn is_done(&self) -> Result<bool, DriverError> {
        self.card.bind()?;
        // SAFETY: live event.
        let code = unsafe { (self.card.driver.entries.event_query)(self.handle) };
        if code == CUDA_ERROR_NOT_READY {
            return Ok(false);
        }
        self.card.driver.check("cuEventQuery", code).map(|()| true)
    }
}

impl Card {
    /// **The device memory range `address` lies in**, as the driver answers it (`[start, start + size)` of its allocation
    /// or mapping), `None` for an address that is no device memory, managed memory, or another card's memory.
    fn device_range(&self, address: u64) -> Option<(u64, u64)> {
        let mut kind: c_uint = 0;
        let mut managed: c_uint = 1;
        let mut ordinal: c_int = -1;
        let mut start: CuDevicePtr = 0;
        let mut size: usize = 0;
        let ask = |attribute: c_uint, data: *mut c_void| {
            // SAFETY: `data` is a valid out-pointer of the attribute's type; any address may be asked about.
            unsafe {
                (self.driver.entries.pointer_get_attribute)(data, attribute, address as CuDevicePtr)
                    == 0
            }
        };
        let device = ask(CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (&raw mut kind).cast())
            && kind == CU_MEMORYTYPE_DEVICE
            && ask(CU_POINTER_ATTRIBUTE_IS_MANAGED, (&raw mut managed).cast())
            && managed == 0
            && ask(
                CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                (&raw mut ordinal).cast(),
            )
            && u32::try_from(ordinal).is_ok_and(|ordinal| ordinal == self.info.ordinal)
            && ask(
                CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                (&raw mut start).cast(),
            )
            && ask(CU_POINTER_ATTRIBUTE_RANGE_SIZE, (&raw mut size).cast());
        (device && size > 0).then(|| (start, start.saturating_add(size as u64)))
    }

    /// **Whether `bytes` at `address` are wholly device memory**: the ranges the driver answers, walked from the first
    /// byte, cover them with no gap (a copy may span adjacent mappings of one reservation).
    fn device_held(&self, address: u64, bytes: u64) -> bool {
        let Some(end) = address.checked_add(bytes) else {
            return false;
        };
        let mut at = address;
        while at < end {
            match self.device_range(at) {
                Some((start, past)) if start <= at && past > at => at = past,
                _ => return false,
            }
        }
        true
    }
}

impl Stream {
    /// **Queues a copy of `bytes` from address `source` to address `target` on this stream** (`cuMemcpyAsync`: the
    /// driver reads each side's kind from the address under unified addressing) and returns without waiting. Each side is
    /// held first to memory a copy may name: wholly inside host memory this process page-locked for the cards
    /// ([`HOST_HELD`], read-held across the check and the enqueue, so its pages are not given back meanwhile) or wholly
    /// device memory, not managed ([`Card::device_held`]); the two sides must not overlap. Anything else is refused with
    /// nothing queued, so no copy names memory the process never handed to the card.
    ///
    /// The caller names only memory it owns and holds no reference to while the copy may run (a registration's pages
    /// read through [`HostRegistration::bytes_mut`] or a [`PinnedBuffer::as_slice`] only after the copy completed): the
    /// transfer queue's places (`engine::copy_queue`), which the shared ticket book holds for a move's life.
    ///
    /// # Errors
    /// A side this process does not hold, overlapping sides, or the driver's refusal to queue the copy.
    pub(crate) fn copy_held_async(
        &self,
        target: u64,
        source: u64,
        bytes: usize,
    ) -> Result<(), DriverError> {
        let length = bytes as u64;
        if bytes == 0 {
            return Ok(());
        }
        if source < target.saturating_add(length) && target < source.saturating_add(length) {
            return Err(refusal(
                "cuMemcpyAsync",
                "the copy's source and target overlap",
            ));
        }
        self.card.bind()?;
        let held = HOST_HELD
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let holds = |address: u64| {
            host_held(&held, address, length) || self.card.device_held(address, length)
        };
        if !holds(target) || !holds(source) {
            return Err(refusal(
                "cuMemcpyAsync",
                "a side of the copy is no memory this process holds for the card",
            ));
        }
        for side in [source, target] {
            if host_held(&held, side, length) {
                // SAFETY: page-locked host memory that is not given back while `held` is read.
                unsafe {
                    let start = std::ptr::with_exposed_provenance(side as usize);
                    self.card.mark_host_pages_used(start, bytes);
                }
            }
        }
        // SAFETY: the stream is live; each side lies wholly inside device memory the driver answers, not managed, or
        // inside host memory the process page-locked for the cards, whose pages are not given back while `held` is read
        // (`give_back_held`); the sides do not overlap.
        self.card.driver.check("cuMemcpyAsync", unsafe {
            (self.card.driver.entries.memcpy_async)(
                target as CuDevicePtr,
                source as CuDevicePtr,
                bytes,
                self.handle,
            )
        })
    }

    /// **Makes later work on this stream wait for `event` of another card** (a span's stage waiting for the stage before's
    /// hand-off): the driver takes an event of another context in `cuStreamWaitEvent`.
    pub fn wait_peer_event(&self, event: &Event) -> Result<(), DriverError> {
        if !Arc::ptr_eq(&self.card, &event.card) {
            self.card.meet(&event.card);
        }
        self.card.bind()?;
        // SAFETY: live stream of this card's context and a live event; the driver accepts an event of another context.
        self.card.driver.check("cuStreamWaitEvent", unsafe {
            (self.card.driver.entries.stream_wait_event)(self.handle, event.handle, 0)
        })
    }

    /// Makes later work on this stream wait for `event`.
    pub fn wait_event(&self, event: &Event) -> Result<(), DriverError> {
        if !Arc::ptr_eq(&self.card, &event.card) {
            return Err(refusal(
                "cuStreamWaitEvent",
                "the event belongs to another card",
            ));
        }
        self.card.bind()?;
        // SAFETY: live stream and event of one context.
        self.card.driver.check("cuStreamWaitEvent", unsafe {
            (self.card.driver.entries.stream_wait_event)(self.handle, event.handle, 0)
        })
    }
}

/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: a capture forbids unsafe calls on the capturing thread only, so the
/// threads of a tensor group capture their own cards' streams at once.
const CAPTURE_THREAD_LOCAL: c_int = 1;

impl Stream {
    /// **Starts recording this stream's work into a graph instead of running it**, and answers the capture's guard:
    /// every launch queued on the stream until [`Capture::end`] is recorded, none executes. The capture takes the
    /// card's gate and holds it until the guard ends or drops.
    ///
    /// **`None`: the capture is skipped.** The gate was not free within [`CAPTURE_WAIT_BOUND`] of the call (another
    /// thread's capture, or a wait of the card in progress). Nothing has been done, so the caller queues the same
    /// launches uncaptured: the same kernels in the same order, the row's bits the replay's. Nothing crosses the
    /// plugin for it; a line is said once a process. **A known limit, for NVIDIA 3a to settle**: a thread skipped
    /// once tries its capture again at its next step, so under sustained contention on one card (two threads, one
    /// holding the gate through a multi-second pass) each try can cost up to the bound; with one serving thread a
    /// card it is not reached. The cure is not to try again for some steps after a skip, or until the gate was seen
    /// free.
    ///
    /// # Errors
    /// The driver's refusal to begin the capture.
    pub(crate) fn begin_capture(&self) -> Result<Option<Capture>, DriverError> {
        self.card.bind()?;
        #[cfg(test)]
        if SKIP_CAPTURES.with(std::cell::Cell::get) {
            return Ok(None);
        }
        if !self.card.take_the_capture_gate() {
            say_capture_skipped();
            return Ok(None);
        }
        // the guard exists before the driver is asked, so a refused begin gives the gate back too
        let mut capture = Capture {
            card: Arc::clone(&self.card),
            stream: self.handle,
            open: false,
            begun: std::time::Instant::now(),
        };
        // SAFETY: live stream of the current context.
        self.card.driver.check("cuStreamBeginCapture", unsafe {
            (self.card.driver.entries.stream_begin_capture)(self.handle, CAPTURE_THREAD_LOCAL)
        })?;
        capture.open = true;
        Ok(Some(capture))
    }
}

thread_local! {
    /// The card whose default stream this thread records, and the stream that stands in for it ([`Stream::record`]).
    static RECORDED_LANE: std::cell::Cell<(*const Card, CuStream)> =
        const { std::cell::Cell::new((std::ptr::null(), std::ptr::null_mut())) };
}

/// Where work that names no stream goes: the default stream of `card`, or what records it on this thread.
fn default_lane(card: &Arc<Card>) -> CuStream {
    let (recorded, stream) = RECORDED_LANE.get();
    if std::ptr::eq(recorded, Arc::as_ptr(card)) {
        stream
    } else {
        std::ptr::null_mut()
    }
}

impl Stream {
    /// **Records what `work` queues on its card's default stream**, launches and events alike, without running it: this
    /// stream stands in for the default one on this thread until `work` returns. Another stream that waits for a recorded
    /// event joins the recording, and the default one must take it up again behind an event of its own. `None` where the
    /// capture was skipped ([`Self::begin_capture`]): nothing was queued.
    ///
    /// # Errors
    /// The refusal of `work`, or the driver's.
    pub(crate) fn record<E: From<DriverError>>(
        &self,
        work: impl FnOnce() -> Result<(), E>,
    ) -> Result<Option<GraphTemplate>, E> {
        /// Gives the default stream back, however `work` ends.
        struct Lane((*const Card, CuStream));
        impl Drop for Lane {
            fn drop(&mut self) {
                RECORDED_LANE.set(self.0);
            }
        }
        let Some(capture) = self.begin_capture()? else {
            return Ok(None);
        };
        let lane = Lane(RECORDED_LANE.replace((Arc::as_ptr(&self.card), self.handle)));
        let worked = work();
        drop(lane);
        let template = capture.end();
        worked?;
        Ok(Some(template?))
    }
}

/// **An open graph capture of one stream** ([`Stream::begin_capture`]): ended by [`Self::end`], and **abandoned by
/// its drop on every other path**, an unwinding included (every plugin word catches a panic and the engine and its
/// stream live on, so a capture left open would hold the card's gate for ever and every later wait of the card
/// with it). Dropping ends the capture in the driver, discards what it recorded and gives the gate back.
///
/// It keeps the card and the stream's raw handle, not a borrow of its [`Stream`] (the hybrid engine records through
/// `&mut self`, which a borrow of its stream would forbid), so **it must not outlive its stream**: every site ends
/// it in the function that began it. Where the card's context cannot be made current at the end, the capture stays
/// open in the driver and the gate is still given back: that card is lost, and holding the gate would only stall
/// its fence.
#[must_use = "a capture records until it is ended; dropping it abandons what it recorded"]
pub(crate) struct Capture {
    card: Arc<Card>,
    stream: CuStream,
    /// Whether the driver's capture is open (false once ended, and where its begin was refused).
    open: bool,
    begun: std::time::Instant,
}

impl Capture {
    /// Ends the capture and answers what it recorded, not yet instantiated (no card memory is taken until
    /// [`GraphTemplate::instantiate`]); the stream is back to executing its work whatever the outcome.
    pub(crate) fn end(mut self) -> Result<GraphTemplate, DriverError> {
        let graph = self.close()?;
        // owned at once, so a refused count below still destroys the graph
        let mut template = GraphTemplate {
            card: Arc::clone(&self.card),
            graph,
            nodes: 0,
        };
        // SAFETY: a live graph; a null node array asks for the count alone.
        self.card.driver.check("cuGraphGetNodes", unsafe {
            (self.card.driver.entries.graph_get_nodes)(
                graph,
                std::ptr::null_mut(),
                &raw mut template.nodes,
            )
        })?;
        Ok(template)
    }

    /// Ends the driver's capture, if it is open, and answers its graph; a graph of a refused end is destroyed.
    fn close(&mut self) -> Result<CuGraph, DriverError> {
        if !std::mem::replace(&mut self.open, false) {
            return Err(refusal("cuStreamEndCapture", "the capture is not open"));
        }
        self.card.bind()?;
        let mut graph: CuGraph = std::ptr::null_mut();
        // SAFETY: live stream in capture; a valid out-pointer.
        let ended = self.card.driver.check("cuStreamEndCapture", unsafe {
            (self.card.driver.entries.stream_end_capture)(self.stream, &raw mut graph)
        });
        LONGEST_CAPTURE_US.fetch_max(
            u64::try_from(self.begun.elapsed().as_micros()).unwrap_or(u64::MAX),
            std::sync::atomic::Ordering::Relaxed,
        );
        if let Err(error) = ended {
            if !graph.is_null() {
                // SAFETY: the graph came from the capture and is destroyed once.
                unsafe { (self.card.driver.entries.graph_destroy)(graph) };
            }
            return Err(error);
        }
        Ok(graph)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        // not ended (a refusal between begin and end, or an unwinding): end it in the driver and discard the graph
        if self.open
            && let Ok(graph) = self.close()
            && !graph.is_null()
        {
            // SAFETY: the graph came from the capture and is destroyed once.
            unsafe { (self.card.driver.entries.graph_destroy)(graph) };
        }
        // the gate goes back with this thread's last capture, and the waits it held out wake
        let mut gate = self
            .card
            .capture
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *gate = match *gate {
            Some((thread, depth)) if depth > 1 => Some((thread, depth - 1)),
            _ => None,
        };
        drop(gate);
        self.card.capture_ended.notify_all();
    }
}

/// `CUgraphExecUpdateResultInfo`: why an update was refused, and the nodes it was refused at.
#[repr(C)]
struct GraphUpdateInfo {
    result: c_int,
    error_node: *mut c_void,
    error_from_node: *mut c_void,
}

/// A captured graph of one card's launches before its instantiation: host memory only, destroyed on drop.
pub(crate) struct GraphTemplate {
    card: Arc<Card>,
    graph: CuGraph,
    /// The nodes the capture recorded (one a kernel launch or copy).
    nodes: usize,
}

impl Drop for GraphTemplate {
    fn drop(&mut self) {
        if self.card.bind().is_ok() {
            // SAFETY: the graph came from a capture and is destroyed once.
            unsafe { (self.card.driver.entries.graph_destroy)(self.graph) };
        }
    }
}

impl GraphTemplate {
    /// The nodes the capture recorded: what the instantiated graph's card memory grows with.
    pub(crate) const fn nodes(&self) -> usize {
        self.nodes
    }

    /// Instantiates the captured launches on their card, where the graph takes its card memory.
    pub(crate) fn instantiate(self) -> Result<CapturedGraph, DriverError> {
        self.card.bind()?;
        let mut exec: CuGraphExec = std::ptr::null_mut();
        // SAFETY: a live graph and a valid out-pointer; flags 0.
        self.card
            .driver
            .check("cuGraphInstantiateWithFlags", unsafe {
                (self.card.driver.entries.graph_instantiate)(&raw mut exec, self.graph, 0)
            })?;
        // An instantiated graph does not refer to the graph it was made from (dropped with the template).
        Ok(CapturedGraph {
            card: Arc::clone(&self.card),
            exec,
            nodes: self.nodes,
        })
    }
}

/// An instantiated graph of one card's recorded launches, destroyed on drop.
pub(crate) struct CapturedGraph {
    card: Arc<Card>,
    exec: CuGraphExec,
    /// The nodes the capture recorded (one a kernel launch or copy).
    nodes: usize,
}

// SAFETY: a graph exec handle is usable from any thread once its card's context is current there, and every call
// binds the context first.
unsafe impl Send for CapturedGraph {}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        if self.card.bind().is_ok() {
            // SAFETY: the exec was instantiated on this card and is destroyed once.
            unsafe { (self.card.driver.entries.graph_exec_destroy)(self.exec) };
        }
    }
}

impl CapturedGraph {
    /// **Updates the instantiated graph in place to `template`'s launches** (`cuGraphExecUpdate`: the same nodes, each
    /// kernel's arguments and launch shape taken from the template), so one instantiation serves another row count.
    ///
    /// # Errors
    /// A driver refusal, the update result named (a topology or a kernel the update cannot change).
    pub(crate) fn update_from(&mut self, template: &GraphTemplate) -> Result<(), DriverError> {
        if !Arc::ptr_eq(&self.card, &template.card) {
            return Err(refusal(
                "cuGraphExecUpdate",
                "the template belongs to another card",
            ));
        }
        self.card.bind()?;
        let mut info = GraphUpdateInfo {
            result: 0,
            error_node: std::ptr::null_mut(),
            error_from_node: std::ptr::null_mut(),
        };
        // SAFETY: a live exec and graph of one context and a valid out-pointer.
        self.card
            .driver
            .check("cuGraphExecUpdate", unsafe {
                (self.card.driver.entries.graph_exec_update)(
                    self.exec,
                    template.graph,
                    &raw mut info,
                )
            })
            .map_err(|mut error| {
                error.log = format!("update result {}", info.result);
                error
            })?;
        self.nodes = template.nodes;
        Ok(())
    }

    /// The nodes the capture recorded: what the instantiated graph's card memory grows with.
    pub(crate) const fn nodes(&self) -> usize {
        self.nodes
    }

    /// **Uploads the graph's work to the card on `stream`** (`cuGraphUpload`) ahead of its first launch, which then pays
    /// none of it: the first replay after an instantiation or an update otherwise takes 190 to 230 us of host time in its
    /// launch and finishes about 850 us later than a steady one (Qwen4-35B-A3B's decode graph on the GB10,
    /// `evidence/TF-P02-140/gb10-tenta-qwen4-decode-past-llamacpp-20261209.md`). The next launch on the stream runs after it.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn upload(&self, stream: &Stream) -> Result<(), DriverError> {
        if !Arc::ptr_eq(&self.card, &stream.card) {
            return Err(refusal(
                "cuGraphUpload",
                "the stream belongs to another card",
            ));
        }
        self.card.bind()?;
        // SAFETY: live exec and stream of one context.
        self.card.driver.check("cuGraphUpload", unsafe {
            (self.card.driver.entries.graph_upload)(self.exec, stream.handle)
        })
    }

    /// Queues the recorded launches on the card's default stream and returns without waiting.
    pub(crate) fn replay(&self) -> Result<(), DriverError> {
        self.card.bind()?;
        // SAFETY: a live exec, on the default stream of its own context.
        self.card.driver.check("cuGraphLaunch", unsafe {
            (self.card.driver.entries.graph_launch)(self.exec, std::ptr::null_mut())
        })
    }

    /// Queues the recorded launches on `stream`, in their recorded order, and returns without waiting.
    pub(crate) fn launch(&self, stream: &Stream) -> Result<(), DriverError> {
        if !Arc::ptr_eq(&self.card, &stream.card) {
            return Err(refusal(
                "cuGraphLaunch",
                "the stream belongs to another card",
            ));
        }
        self.card.bind()?;
        // SAFETY: live exec and stream of one context.
        self.card.driver.check("cuGraphLaunch", unsafe {
            (self.card.driver.entries.graph_launch)(self.exec, stream.handle)
        })
    }
}

#[cfg(test)]
mod account_refuses_tests {
    use super::account_refuses;
    use tenta_cache::device_ledger::DeviceLedger;

    const GRANULE: u64 = 2 << 20;

    /// The driver fails on the middle undo. Later runs still go back, and the
    /// account keeps exactly the allocation the driver did not give back.
    #[test]
    fn only_a_released_run_refunds_its_charge() {
        for failed in [None, Some(1), Some(3)] {
            let account = DeviceLedger::new().account(8 * GRANULE, GRANULE).unwrap();
            let grant = account.request(3 * GRANULE).unwrap();
            let mut tried = Vec::new();
            let (freed, result) = super::release_runs((0..3).rev(), |run| {
                tried.push(run);
                if failed == Some(3) || failed == Some(run) {
                    Err(super::refusal("cuMemUnmap", "refused"))
                } else {
                    Ok(GRANULE as usize)
                }
            });
            assert_eq!(tried, [2, 1, 0]);
            assert_eq!(result.is_err(), failed.is_some());
            let retained = failed.unwrap_or(0) as u64 * GRANULE;
            assert_eq!(freed as u64, 3 * GRANULE - retained);
            super::settle_refused_map(&account, grant, retained, 8 * GRANULE);
            assert_eq!(account.own_mapped(), retained);
            assert_eq!(account.promised(), 0);
            assert_eq!(account.free(), 8 * GRANULE - retained);
        }
    }

    /// **A map over many buffers is refused by its whole size before the first of them is mapped**: a state page of 60
    /// granules beside a budget with 31 free (one RTX 3090's in a crowd) is refused and leaves the budget as it was, the
    /// 31 it holds are not, and bytes a refused map once took off the budget count again as soon as the card has them.
    /// **Mutation.** Answer `false` always (the arenas are then mapped one by one up to the refusal), or leave the
    /// recovery out: this fails.
    #[test]
    fn a_page_past_the_budget_is_refused_before_any_of_it_is_mapped() {
        let account = DeviceLedger::new()
            .account(100 * GRANULE, GRANULE)
            .expect("an account");
        let held = account.request(69 * GRANULE).expect("69 of 100");
        account.mapped(held);
        let before = (account.own_mapped(), account.free());
        assert!(account_refuses(&account, 60 * GRANULE, u64::MAX));
        assert!(!account_refuses(&account, 31 * GRANULE, u64::MAX));
        assert_eq!((account.own_mapped(), account.free()), before);
        // another process took the card's room for a while and gave it back
        account.refused_for_room(10 * GRANULE);
        assert!(account_refuses(&account, 31 * GRANULE, 10 * GRANULE));
        assert!(!account_refuses(&account, 31 * GRANULE, 40 * GRANULE));
    }
}

#[cfg(test)]
mod pinned_pages_tests {
    use super::*;

    /// **A pinned buffer's pages are zero, whole host pages and freed whole, at every size road**: a buffer under a host
    /// page, one under a huge page (the heap's), one of a huge page and an odd tail (Linux's own mapping, at a huge page's
    /// boundary there) and one past [`PINNED_SPLIT_BYTES`] whose runs are written on several threads, each made over a
    /// dirtied heap first so a heap road that skipped its write shows; every byte reads zero, the pages hold at least the
    /// bytes in whole host pages, and each is freed. **Mutation.** Skip the heap's write, or map off the huge page's
    /// boundary: this fails.
    #[test]
    fn pinned_pages_are_zero_and_whole_at_every_size() {
        for bytes in [
            100,
            HUGE_PAGE - HOST_PAGE - 7,
            HUGE_PAGE + 3 * HOST_PAGE + 5,
            PINNED_SPLIT_BYTES + 5 * HUGE_PAGE + 11,
        ] {
            // a heap allocation of the heap road's layout dirtied and given back: the road may hand it out again
            let layout =
                std::alloc::Layout::from_size_align(bytes.next_multiple_of(HOST_PAGE), HOST_PAGE)
                    .expect("a layout");
            // SAFETY: a layout of nonzero size, written whole and freed with it.
            unsafe {
                let dirty = std::alloc::alloc(layout);
                assert!(!dirty.is_null());
                std::ptr::write_bytes(dirty, 0xa5, layout.size());
                std::alloc::dealloc(std::hint::black_box(dirty), layout);
            }
            let (pointer, pages) = PinnedPages::zeroed(bytes).expect("pages");
            assert!(pages.len() >= bytes && pages.len().is_multiple_of(HOST_PAGE));
            assert!((pointer as usize).is_multiple_of(HOST_PAGE));
            #[cfg(target_os = "linux")]
            if bytes >= HUGE_PAGE {
                assert!((pointer as usize).is_multiple_of(HUGE_PAGE), "{bytes}");
            }
            // SAFETY: the pages just made, `pages.len()` bytes, read before they are freed.
            let held = unsafe { std::slice::from_raw_parts(pointer, pages.len()) };
            assert!(held.iter().all(|byte| *byte == 0), "{bytes} bytes not zero");
            // SAFETY: made above, never registered, not read after.
            unsafe { pages.free(pointer) };
        }
    }
}

#[cfg(test)]
mod stream_kind_tests {
    use super::*;

    /// Every `.rs` file under `dir`, with its path.
    fn sources(dir: &std::path::Path, into: &mut Vec<(std::path::PathBuf, String)>) {
        for entry in std::fs::read_dir(dir).expect("a source directory") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                sources(&path, into);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                let text = std::fs::read_to_string(&path).expect("a source file");
                into.push((path, text));
            }
        }
    }

    /// **Only the driver names a non-blocking stream** ([`StreamKind`]'s rule): the engines order their
    /// legacy-stream launches, copies and fills against their own streams by the legacy stream's implicit
    /// synchronization, which a non-blocking stream is outside of. So no source file of the backend but this one, the
    /// transfer queue's (`engine/copy_queue.rs`, whose stream orders against the compute stream by its own events and
    /// is waited by nothing else) and those that the rule names asks for the non-blocking kind, and nothing but
    /// [`Card::create_stream`] creates a stream. Past this crate the compiler holds the rule (the non-blocking
    /// constructor is `pub(crate)`); this is the line inside it. Two limits, said: a doc comment in
    /// another file that spells the constructor's path fails it (write the name without its path there), and it
    /// reads the source tree at run time, so it needs the checkout it was built from.
    #[test]
    fn only_the_driver_names_a_non_blocking_stream() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        sources(&root, &mut files);
        assert!(files.len() > 50, "the backend's sources were read");
        // the names are put together here so that this file's own census lines are not what it finds
        let kind = ["StreamKind::", "non_blocking"].concat();
        let creator = ["stream", "_create_with_priority)("].concat();
        let driver = root.join("driver").join("ffi.rs");
        let named = [
            "engine/copy_queue.rs",
            "nano_group/wide.rs",
            "nano_handoff.rs",
            "nano_head.rs",
            "nano_side.rs",
        ]
        .map(|file| root.join(file));
        // Every file that breaks the rule is named at once.
        let mut broken = Vec::new();
        for (path, text) in &files {
            if *path == driver {
                assert_eq!(
                    text.matches(&creator).count(),
                    1,
                    "one creator of streams in the driver"
                );
                continue;
            }
            if text.contains(&kind) && !named.contains(path) {
                broken.push(format!("{} asks for a non-blocking stream", path.display()));
            }
            if text.contains(&creator) {
                broken.push(format!(
                    "{} creates a stream past Card::create_stream",
                    path.display()
                ));
            }
        }
        assert!(broken.is_empty(), "{broken:#?}");
    }

    /// **The card's copy stream waits on a word the host writes** (what the disk tier is listed on): the open-time known answer
    /// holds on this card, the verdict is kept (a second ask answers it without probing again), and the probe left no
    /// stream in the card's registry. **Mutation.** Skip the host's first write of the word: the wait releases only at the
    /// host's second write and the probe answers `not-released-by-the-device`.
    #[test]
    #[ignore = "opens a GPU"]
    fn a_copy_stream_waits_on_a_host_word_until_the_host_writes_it() {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let before = card.live_streams();
        assert_eq!(card.stream_wait_gate(), Ok(()));
        assert_eq!(card.stream_wait_gate(), Ok(()));
        assert_eq!(card.live_streams(), before);
    }

    /// **The card's registry holds a stream exactly while it lives** (what `Card::synchronize` waits): each stream
    /// created is one entry more, of either kind, and each drop one fewer, back to where it began, so a server that
    /// loads and drops lanes or graph seats for hours does not grow it.
    #[test]
    #[ignore = "opens a GPU"]
    fn the_registry_holds_a_stream_only_while_it_lives() {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let before = card.live_streams();
        let streams: Vec<Stream> = (0..64)
            .map(|index| {
                let kind = if index % 2 == 0 {
                    StreamKind::blocking()
                } else {
                    StreamKind::non_blocking()
                };
                card.create_stream(kind).expect("a stream")
            })
            .collect();
        assert_eq!(card.live_streams(), before + 64);
        card.synchronize().expect("a wait over 32 blocking streams");
        drop(streams);
        assert_eq!(card.live_streams(), before, "every drop left the registry");
        card.synchronize().expect("a wait over no stream");
    }

    /// **Cards whose streams waited for one another are dropped in any order and opened again**, and have their contexts still. It
    /// is no proof of what the driver does otherwise: with released contexts these few turns passed as well, where a tensor
    /// group of Nano crashed or hung at its end in five of ten runs ([`Card`]'s drop).
    #[test]
    #[ignore = "opens the first four cards"]
    fn cards_that_waited_for_one_another_are_dropped_in_any_order() {
        const BYTES: usize = 1 << 20;
        let driver = Driver::load().expect("the driver");
        let mut contexts = Vec::new();
        for turn in 0..4 {
            let cards: Vec<_> = (0..4).map(|id| driver.open(id).expect("a card")).collect();
            for (a, b) in (0..16).map(|n| (&cards[n / 4], &cards[n % 4])) {
                if !Arc::ptr_eq(a, b) {
                    a.enable_peer_access(b).expect("peer access");
                }
            }
            let own = cards.iter().map(|card| {
                let stream = card
                    .create_stream(StreamKind::blocking())
                    .expect("a stream");
                let event = card.create_event().expect("an event");
                (stream, event, card.alloc(4 * BYTES).expect("a buffer"))
            });
            let own: Vec<_> = own.collect();
            for _ in 0..200 {
                for (n, (stream, event, from)) in own.iter().enumerate() {
                    for (_, _, to) in &own {
                        let to = to.alias(n * BYTES, BYTES).expect("a part");
                        to.copy_from_async(from, BYTES, stream).expect("a copy");
                    }
                    event.record(Some(stream)).expect("recorded");
                }
                for (stream, ..) in &own {
                    for (_, event, _) in &own {
                        stream.wait_peer_event(event).expect("a wait");
                    }
                }
            }
            let mut cards: Vec<_> = cards.into_iter().zip(own).collect();
            contexts.push(
                cards
                    .iter()
                    .map(|(card, _)| card.context as usize)
                    .collect(),
            );
            cards.rotate_left(turn);
            for (card, own) in cards {
                assert!(card.met.load(std::sync::atomic::Ordering::Acquire));
                drop((own, card));
            }
        }
        let same = |pair: &[Vec<usize>]| pair[0] == pair[1];
        assert!(contexts.windows(2).all(same), "{contexts:x?}");
    }

    /// **A stream dropped with work queued is waited for at its drop** (the 3090's case: `cuCtxSynchronize` waited
    /// for work on a stream already destroyed, and a wait over the registry cannot): sixteen copies of 256 MiB are
    /// queued on a blocking stream, an event recorded after them, and the stream dropped at once; the event is
    /// complete when the drop returns, before any `Card::synchronize`, and the bytes are the card's.
    ///
    /// **Mutation.** Destroy the stream without waiting: the event is not ready after the drop.
    #[test]
    #[ignore = "opens a GPU and holds 512 MiB on it and in page-locked host memory"]
    fn a_stream_dropped_with_work_queued_is_waited_for_at_its_drop() {
        const BYTES: usize = 256 << 20;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let device = card.alloc(BYTES).expect("the card's buffer");
        device.fill(0xa5).expect("filled");
        card.synchronize().expect("the fill is done");
        let host = card.alloc_pinned(BYTES).expect("a registered region");
        let done = card.create_event().expect("an event");
        let stream = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let view = device.view(0, BYTES).expect("the whole buffer");
        for _ in 0..16 {
            view.read_async(&host, 0, &stream).expect("queued");
        }
        done.record(Some(&stream)).expect("recorded");
        let ready_before = done
            .wait_within(std::time::Duration::ZERO)
            .expect("a query");
        drop(stream);
        let ready_after = done
            .wait_within(std::time::Duration::ZERO)
            .expect("a query");
        eprintln!("ready before the drop: {ready_before}, after it: {ready_after}");
        assert!(!ready_before, "the copies were still queued at the drop");
        assert!(ready_after, "the drop waited for the stream's work");
        card.synchronize().expect("the card's wait");
        assert!(host.as_slice().iter().all(|byte| *byte == 0xa5));
    }

    /// **The card's wait is the context's less the non-blocking streams**: copies queued on a blocking stream are
    /// done when `Card::synchronize` returns, and copies queued on a non-blocking stream after them are not waited
    /// for (their event is not ready when it returns) and complete on their own. The second half is the slice's
    /// premise that the documentation does not state: neither a blocking stream's wait nor the legacy stream's
    /// waits for a non-blocking stream.
    ///
    /// **Mutation.** Wait with `cuCtxSynchronize`: the non-blocking stream's event is ready when it returns.
    #[test]
    #[ignore = "opens a GPU and holds 768 MiB on it and in page-locked host memory"]
    fn the_cards_wait_leaves_a_non_blocking_stream_out() {
        const BYTES: usize = 256 << 20;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let device = card.alloc(BYTES).expect("the card's buffer");
        device.fill(0x3c).expect("filled");
        card.synchronize().expect("the fill is done");
        let near = card.alloc_pinned(BYTES).expect("a registered region");
        let far = card.alloc_pinned(BYTES).expect("a registered region");
        let blocking = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let transfer = card
            .create_stream(StreamKind::non_blocking())
            .expect("a non-blocking stream");
        let (near_done, far_done) = (
            card.create_event().expect("an event"),
            card.create_event().expect("an event"),
        );
        let view = device.view(0, BYTES).expect("the whole buffer");
        for _ in 0..4 {
            view.read_async(&near, 0, &blocking).expect("queued");
        }
        near_done.record(Some(&blocking)).expect("recorded");
        for _ in 0..128 {
            view.read_async(&far, 0, &transfer).expect("queued");
        }
        far_done.record(Some(&transfer)).expect("recorded");
        let started = std::time::Instant::now();
        card.synchronize().expect("the card's wait");
        let waited = started.elapsed();
        let near_ready = near_done
            .wait_within(std::time::Duration::ZERO)
            .expect("a query");
        let far_ready = far_done
            .wait_within(std::time::Duration::ZERO)
            .expect("a query");
        assert!(
            far_done
                .wait_within(std::time::Duration::from_secs(120))
                .expect("a query"),
            "the transfer's copies completed"
        );
        eprintln!(
            "the card's wait took {waited:?}: the blocking stream's copies ready {near_ready}, the non-blocking \
             stream's ready {far_ready}; those were done after {:?}",
            started.elapsed()
        );
        assert!(near_ready, "the card's wait covers a blocking stream");
        assert!(
            !far_ready,
            "the card's wait waited for the non-blocking stream ({waited:?})"
        );
        assert!(far.as_slice().iter().all(|byte| *byte == 0x3c));
    }

    /// **Inside its own graph capture a thread's wait of the card is refused, as the context's was** (the engines
    /// capture on the capturing thread at a seal and lazily for some widths; no caller waits the card inside its
    /// own capture): the driver refuses every stream's wait on a thread whose capture is open
    /// (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`), as it refused `cuCtxSynchronize` there (measured on the GB10
    /// before the backend stopped resolving that entry: code 900), and the capture is invalidated either way. The
    /// old behaviour, an error; a transfer's poll must not run inside a capture for the same reason.
    #[test]
    #[ignore = "opens a GPU"]
    fn inside_its_own_capture_a_threads_wait_of_the_card_is_refused() {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let stream = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let capture = stream
            .begin_capture()
            .expect("a capture")
            .expect("the card's gate");
        let whole = card.synchronize().map_err(|error| error.to_string());
        let ended = capture.end().map(|_| ()).map_err(|error| error.to_string());
        eprintln!("inside a capture: Card::synchronize {whole:?}; the capture's end {ended:?}");
        assert!(
            whole.is_err_and(|error| error.contains("CUDA_ERROR_STREAM_CAPTURE")),
            "the card's wait is refused on the capturing thread"
        );
        card.synchronize()
            .expect("the card's wait after the capture");
    }

    /// **Another thread's graph capture neither breaks the card's wait nor is broken by it** (the card is one for
    /// every model of the process, and two models may step on two threads): while one thread holds a thread-local
    /// capture open on its stream, another thread's `Card::synchronize` waits the capture out and then succeeds,
    /// and the capture ends whole. The other thread says it is about to wait before the capture is ended, so its
    /// being held out is seen and not assumed.
    ///
    /// **Mutation.** Drop the gate (wait at once): the other thread's wait is refused
    /// (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, or `..._IMPLICIT` for the legacy stream where the capturing stream
    /// is passed over) and the capture's end answers that it was invalidated.
    #[test]
    #[ignore = "opens a GPU"]
    fn another_threads_capture_and_the_cards_wait_leave_each_other_whole() {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let capturing = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        // a second blocking stream, another model's
        let _stepping = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let capture = capturing
            .begin_capture()
            .expect("a capture")
            .expect("the card's gate");
        let (about_to_wait, told) = std::sync::mpsc::channel();
        let returned = std::sync::atomic::AtomicBool::new(false);
        let (waited, ended, held_out) = std::thread::scope(|scope| {
            let other = scope.spawn(|| {
                about_to_wait
                    .send(())
                    .expect("the capturing thread listens");
                let waited = card.synchronize().map_err(|error| error.to_string());
                returned.store(true, std::sync::atomic::Ordering::SeqCst);
                waited
            });
            told.recv().expect("the other thread is about to wait");
            // long enough for a wait that is not held out to return
            std::thread::sleep(std::time::Duration::from_millis(100));
            let held_out = !returned.load(std::sync::atomic::Ordering::SeqCst);
            let ended = capture.end().map(|_| ()).map_err(|error| error.to_string());
            (other.join().expect("the other thread"), ended, held_out)
        });
        eprintln!(
            "the other thread's wait: {waited:?}, held out while the capture was open: {held_out}; the capture's \
             end: {ended:?}"
        );
        assert!(
            held_out,
            "the card's wait returned inside another thread's capture"
        );
        assert_eq!(waited, Ok(()), "the other thread's wait");
        assert_eq!(ended, Ok(()), "the capture's end");
        card.synchronize()
            .expect("the card's wait after the capture");
    }

    /// **A capture whose body panics gives the card's gate back** (every plugin word, `run_graph` and the rank
    /// workers catch a panic, and the engine and its stream live on: a capture left open by the unwinding would
    /// hold every later wait of the card for ever). The capture's guard is dropped by the unwinding, which ends the
    /// capture in the driver and returns the gate: another thread's `Card::synchronize` then returns, the stream
    /// captures again, and a nested capture on a second stream of the thread keeps the gate until both are done.
    ///
    /// **Mutation.** Give the gate back only at `end`: the other thread's wait is held out until the gate's bound
    /// and answers its refusal.
    #[test]
    #[ignore = "opens a GPU"]
    fn a_capture_whose_body_panics_gives_the_gate_back() {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let stream = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _capture = stream
                .begin_capture()
                .expect("a capture")
                .expect("the card's gate");
            panic!("a launch of the capture's body panics");
        }));
        assert!(caught.is_err(), "the body panicked");
        let started = std::time::Instant::now();
        let waited = std::thread::scope(|scope| {
            scope
                .spawn(|| card.synchronize().map_err(|error| error.to_string()))
                .join()
                .expect("the other thread")
        });
        eprintln!(
            "after a capture's body panicked, another thread's wait: {waited:?} in {:?}",
            started.elapsed()
        );
        assert_eq!(waited, Ok(()), "the gate was given back");
        // the stream captures again, and a nested capture keeps the gate until the outer one is done
        let second = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let outer = stream
            .begin_capture()
            .expect("a capture after the panic")
            .expect("the card's gate");
        let inner = second
            .begin_capture()
            .expect("a nested capture")
            .expect("the card's gate");
        inner.end().expect("the nested capture's end");
        assert!(
            card.capture
                .lock()
                .expect("the gate")
                .is_some_and(|(_, depth)| depth == 1),
            "the gate is still this thread's while its outer capture is open"
        );
        outer.end().expect("the outer capture's end");
        assert!(card.capture.lock().expect("the gate").is_none());
        card.synchronize().expect("the card's wait");
    }

    /// **A capture that does not get the card's gate within the bound is skipped, not refused and not waited for
    /// ever**: while one thread holds a capture open, another thread's `begin_capture` on its own stream answers
    /// `None` after about [`CAPTURE_WAIT_BOUND`], counted from its call; the first capture then ends whole and
    /// the second stream captures. (Its caller runs its launches uncaptured: the engines' tests hold the bits.)
    #[test]
    #[ignore = "opens a GPU; waits out the capture gate's bound"]
    fn a_capture_held_out_past_the_bound_is_skipped() {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let first = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let held = first
            .begin_capture()
            .expect("a capture")
            .expect("the card's gate");
        let (skipped, waited) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let second = card
                        .create_stream(StreamKind::blocking())
                        .expect("a stream");
                    let started = std::time::Instant::now();
                    let capture = second.begin_capture().expect("no driver refusal");
                    (capture.is_none(), started.elapsed())
                })
                .join()
                .expect("the other thread")
        });
        eprintln!("the second capture was skipped: {skipped}, after {waited:?}");
        assert!(skipped, "a capture began inside another thread's capture");
        assert!(
            waited >= CAPTURE_WAIT_BOUND && waited < 3 * CAPTURE_WAIT_BOUND,
            "held out for {waited:?}"
        );
        held.end().expect("the first capture's end");
        let again = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        again
            .begin_capture()
            .expect("a capture")
            .expect("the card's gate, free again")
            .end()
            .expect("its end");
    }

    /// **What another thread may do to its own stream while a capture is open** (the question behind
    /// `Stream`'s drop, which takes no gate): beside one thread's thread-local capture, another thread creates a
    /// blocking stream, queues a copy on it, waits it and drops it (the drop waits and destroys). Printed; asserted
    /// that the capture still ends whole whatever those answered, since a capture invalidated by another thread's
    /// stream going away is what would make the drop need the gate.
    #[test]
    #[ignore = "opens a GPU"]
    fn another_threads_own_stream_beside_a_capture() {
        const BYTES: usize = 1 << 20;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let from = card.alloc(BYTES).expect("a buffer");
        let to = card.alloc(BYTES).expect("a buffer");
        from.fill(7).expect("filled");
        card.synchronize().expect("the fill");
        let capturing = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let capture = capturing
            .begin_capture()
            .expect("a capture")
            .expect("the card's gate");
        let (queued, waited) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let own = card
                        .create_stream(StreamKind::blocking())
                        .expect("a stream");
                    let queued = from
                        .view(0, BYTES)
                        .expect("a view")
                        .copy_to_async(&to.view(0, BYTES).expect("a view"), &own)
                        .map_err(|error| error.to_string());
                    let waited = own.synchronize().map_err(|error| error.to_string());
                    // the drop waits the stream and destroys it
                    drop(own);
                    (queued, waited)
                })
                .join()
                .expect("the other thread")
        });
        let ended = capture.end().map(|_| ()).map_err(|error| error.to_string());
        eprintln!(
            "beside a capture, another thread's own stream: a copy queued {queued:?}, its wait {waited:?}, then \
             dropped; the capture's end: {ended:?}"
        );
        assert_eq!(
            ended,
            Ok(()),
            "the capture was invalidated by another thread's own stream"
        );
        card.synchronize().expect("the card's wait");
    }

    /// **Where a page-locked buffer shows in the process's figures** (a measurement, printed): VmRSS, RssAnon,
    /// RssFile, RssShmem, VmLck and VmPin before and after a 256 MiB `alloc_pinned`.
    #[test]
    #[ignore = "opens a GPU; a measurement"]
    fn where_a_page_locked_buffer_shows() {
        let read = || {
            let status = std::fs::read_to_string("/proc/self/status").expect("status");
            status
                .lines()
                .filter(|line| {
                    ["VmRSS", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin"]
                        .iter()
                        .any(|key| line.starts_with(key))
                })
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let before = read();
        let held = card.alloc_pinned(256 << 20).expect("a buffer");
        let after = read();
        for (a, b) in before.iter().zip(&after) {
            eprintln!("{a:30} -> {b}");
        }
        drop(held);
    }

    /// **A page-locked buffer that the system marked unused is copied as fast as before**, out of the card and into it: the
    /// referenced marks of the whole process are cleared as reclaim clears them (`/proc/self/clear_refs`), and the copy behind
    /// it takes less than eight times the fastest of three before; a GB10 takes about a hundred times without
    /// [`Card::mark_host_pages_used`].
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "opens a GPU"]
    fn a_buffer_marked_unused_is_copied_as_fast() {
        const BYTES: usize = 31_653_888;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let host = card.alloc_pinned(BYTES).expect("a buffer");
        assert!(host.as_slice().iter().all(|&byte| byte == 0), "zeroed");
        let device = card.alloc(BYTES).expect("card memory");
        let stream = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let view = device.view(0, BYTES).expect("the whole");
        let copy = |out: bool| {
            let started = std::time::Instant::now();
            if out {
                view.read_async(&host, 0, &stream).expect("a copy out");
            } else {
                view.write_async(&host, 0, &stream).expect("a copy in");
            }
            stream.synchronize().expect("the wait");
            started.elapsed()
        };
        for out in [true, false] {
            let used = (0..3).map(|_| copy(out)).min().expect("three");
            std::fs::write("/proc/self/clear_refs", "1").expect("the marks cleared");
            let unused = copy(out);
            eprintln!("out {out}: used {used:?}, marked unused {unused:?}");
            assert!(unused < used * 8, "out {out}: {used:?} became {unused:?}");
        }
    }

    /// **What filling a snapshot pool to its budget at the start costs** (a measurement, printed): thirty pages of
    /// 83,361,792 bytes (the 27B's snapshot page and the 2.5 GB budget's page count on the GB10) allocated, zeroed
    /// and registered one after another on one thread, as `alloc_pinned` makes each, and the same thirty on four
    /// threads (the pool's fill since host_held slice B).
    #[test]
    #[ignore = "opens a GPU and page-locks 2.5 GB of host memory; a measurement"]
    fn the_cost_of_a_snapshot_pool_filled_at_the_start() {
        const PAGE: usize = 83_361_792;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        for pages in [8_usize, 30] {
            let started = std::time::Instant::now();
            let held: Vec<PinnedBuffer> = (0..pages)
                .map(|_| card.alloc_pinned(PAGE).expect("a page"))
                .collect();
            let took = started.elapsed();
            eprintln!(
                "{pages} pages of {PAGE} bytes ({} bytes) on one thread: {took:?}, {:?} a page",
                pages * PAGE,
                took / pages as u32
            );
            let started = std::time::Instant::now();
            drop(held);
            eprintln!("  given back in {:?}", started.elapsed());
        }
        let started = std::time::Instant::now();
        let held: Vec<PinnedBuffer> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|worker| {
                    let card = &card;
                    scope.spawn(move || {
                        (0..30)
                            .filter(|page| page % 4 == worker)
                            .map(|_| card.alloc_pinned(PAGE).expect("a page"))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().expect("a worker"))
                .collect()
        });
        eprintln!(
            "30 pages on four threads: {:?} ({} pages held)",
            started.elapsed(),
            held.len()
        );
    }

    /// **An unmap asked from inside the same thread's open capture is refused, not made unwaited**: the wait an
    /// unmap makes first is refused by the driver on a capturing thread, and the granules stay mapped; once the
    /// capture has ended the same unmap goes through.
    #[test]
    #[ignore = "opens a GPU"]
    fn an_unmap_inside_the_threads_own_capture_is_refused() {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let granule = card.growable_granule().expect("the granule");
        let account = Arc::new(
            card.ledger()
                .account(8 * granule as u64, granule as u64)
                .expect("an account"),
        );
        let mut buffer = card
            .reserve_growable(8 * granule, granule)
            .expect("a reservation");
        buffer.attach_account(account).expect("the account");
        buffer.map(0, 4 * granule).expect("four granules");
        let stream = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let capture = stream
            .begin_capture()
            .expect("a capture")
            .expect("the card's gate");
        let refused = buffer.unmap(0, 4 * granule);
        // the capture was invalidated by the refused wait; its end is not what is tested here
        drop(capture);
        assert!(
            refused.is_err(),
            "an unmap inside the thread's own capture went through: {refused:?}"
        );
        assert_eq!(buffer.mapped_bytes(), 4 * granule, "nothing was unmapped");
        assert_eq!(
            buffer.unmap(0, 4 * granule).expect("the unmap"),
            4 * granule
        );
    }

    /// A named operation of [`what_waits_for_a_transfer_on_a_non_blocking_stream`].
    type Operation<'a> = (&'a str, Box<dyn FnMut() + 'a>);

    /// **What waits for a transfer queued on a non-blocking stream, and what does not** (the premise of the
    /// transfer stream, which the documentation does not state, held here on each driver). A transfer is 64
    /// device-to-host copies of 256 MiB into a registered region, queued at once on a non-blocking stream.
    ///
    /// **Asserted: these do not wait for it.** With the transfer queued, a device-to-device copy on a blocking
    /// stream and that stream's wait, a fill, the blocking stream's wait alone and the card's wait all return with
    /// the transfer still running.
    ///
    /// **Measured and printed, no direction asserted: the driver's memory calls and a host copy.** An allocation,
    /// its free (`cuMemFree`, which the documentation says "may perform implicit synchronization"), a map and an
    /// unmap of a growable buffer's granule, and four forms of a 1 MiB host copy (asynchronous to and from a
    /// registered region on a blocking stream with that stream's wait; synchronous to and from pageable memory),
    /// each with nothing queued, behind the whole transfer and behind one piece, one line a form and arm:
    /// `nvidia copy_queue form=.. arm=idle|behind|behind_one_piece us=.. transfer_done_at_return=.. piece_bytes=..
    /// piece_us=..`. On the GB10 (one queue for host copies across all streams): every host copy, the free and the
    /// unmap return only when the whole transfer is done (290 ms against 25 to 1,100 µs idle); the allocation and
    /// the map take about one piece's time (3 to 4 ms) with the transfer still running. A device with a queue a
    /// direction, or a stream, prints otherwise; a transfer engine must assume neither.
    ///
    /// **Asserted: the bound a transfer engine relies on instead.** With ONE piece (256 MiB) of the transfer
    /// queued, every one of the eight returns within four pieces' time and 5 ms: what a step's copy, a buffer's
    /// drop or a trim waits for is what the transfer has queued, so a transfer that keeps one bounded piece in the
    /// driver bounds the stall (the rule of ADR-0069 step 3's NVIDIA copy queue).
    ///
    /// **Each form is measured alone, right after its own queue**, never in a sequence after one queue: the first
    /// form that waits empties the queue and every form after it then runs beside nothing (a first cut of this
    /// test read a free, a map and an unmap as not waiting for exactly that reason). A form added here is measured
    /// the same way.
    #[test]
    #[ignore = "opens a GPU and holds 512 MiB on it and in page-locked host memory"]
    fn what_waits_for_a_transfer_on_a_non_blocking_stream() {
        const BYTES: usize = 256 << 20;
        const SMALL: usize = 1 << 20;
        const PIECES: u32 = 64;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let granule = card.growable_granule().expect("the granule");
        let account = Arc::new(
            card.ledger()
                .account(8 * granule as u64, granule as u64)
                .expect("an account"),
        );
        let mut growable = card
            .reserve_growable(8 * granule, granule)
            .expect("a reservation");
        growable
            .attach_account(Arc::clone(&account))
            .expect("the account");
        let device = card.alloc(BYTES).expect("the card's buffer");
        device.fill(0x77).expect("filled");
        let small = card.alloc(SMALL).expect("a small buffer");
        let other = card.alloc(SMALL).expect("a small buffer");
        card.synchronize().expect("the fills are done");
        let host = card.alloc_pinned(BYTES).expect("a registered region");
        let small_host = card.alloc_pinned(SMALL).expect("a registered region");
        let mut pageable = vec![0_u8; SMALL];
        let written = vec![3_u8; SMALL];
        // the streams after the buffers: a panic drops, and so waits for, them first
        let compute = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let transfer = card
            .create_stream(StreamKind::non_blocking())
            .expect("a non-blocking stream");
        let done = card.create_event().expect("an event");
        let view = device.view(0, BYTES).expect("the whole buffer");
        let small_view = small.view(0, SMALL).expect("the small buffer");
        let other_view = other.view(0, SMALL).expect("the small buffer");
        // queues `pieces` of the transfer, runs the operation, and answers its time and whether the transfer was
        // still running when it returned; the transfer is waited for before the next
        let beside = |pieces: u32, operation: &mut dyn FnMut()| {
            for _ in 0..pieces {
                view.read_async(&host, 0, &transfer).expect("queued");
            }
            done.record(Some(&transfer)).expect("recorded");
            let started = std::time::Instant::now();
            operation();
            let took = started.elapsed();
            let running = !done
                .wait_within(std::time::Duration::ZERO)
                .expect("a query");
            transfer.synchronize().expect("the transfer");
            (took, running)
        };
        // the whole transfer's own time
        let (whole, _) = beside(PIECES, &mut || {
            transfer.synchronize().expect("the transfer")
        });
        let piece = whole / PIECES;
        eprintln!("the transfer: {PIECES} pieces of {BYTES} bytes in {whole:?}, {piece:?} a piece");

        // nothing but a host copy waits for it
        let mut unaffected: Vec<Operation<'_>> = vec![
            (
                "a device-to-device copy on a blocking stream and its wait",
                Box::new(|| {
                    small_view
                        .copy_to_async(&other_view, &compute)
                        .expect("queued");
                    compute.synchronize().expect("the wait");
                }),
            ),
            ("a fill", Box::new(|| other.fill(1).expect("a fill"))),
            (
                "a blocking stream's wait",
                Box::new(|| compute.synchronize().expect("the wait")),
            ),
            (
                "the card's wait",
                Box::new(|| card.synchronize().expect("the wait")),
            ),
        ];
        for (name, operation) in &mut unaffected {
            let (took, running) = beside(PIECES, operation);
            eprintln!("{name}: {took:?} beside the transfer, which was still running: {running}");
            assert!(
                running,
                "{name} waited for the non-blocking stream ({took:?})"
            );
        }
        drop(unaffected);

        // a host copy: measured beside the whole transfer, bounded beside one piece
        // the driver's memory calls and the host copies: measured beside the whole transfer, bounded beside a piece
        let held: std::cell::RefCell<Option<DeviceBuffer>> = std::cell::RefCell::new(None);
        let growable = std::cell::RefCell::new(growable);
        let mut measured: Vec<Operation<'_>> = vec![
            (
                "alloc",
                Box::new(|| *held.borrow_mut() = Some(card.alloc(4 << 20).expect("an allocation"))),
            ),
            ("free", Box::new(|| drop(held.borrow_mut().take()))),
            (
                "map-granule",
                Box::new(|| {
                    growable.borrow_mut().map(0, granule).expect("a map");
                }),
            ),
            (
                "unmap-granule",
                Box::new(|| {
                    growable.borrow_mut().unmap(0, granule).expect("an unmap");
                }),
            ),
            (
                "async-dtoh-registered-blocking-stream",
                Box::new(|| {
                    small_view
                        .read_async(&small_host, 0, &compute)
                        .expect("queued");
                    compute.synchronize().expect("the wait");
                }),
            ),
            (
                "async-htod-registered-blocking-stream",
                Box::new(|| {
                    small_view
                        .write_async(&small_host, 0, &compute)
                        .expect("queued");
                    compute.synchronize().expect("the wait");
                }),
            ),
            (
                "sync-dtoh-pageable",
                Box::new(|| small.read(&mut pageable).expect("a read")),
            ),
            (
                "sync-htod-pageable",
                Box::new(|| small.write(&written).expect("a write")),
            ),
        ];
        // each of alloc/free and map/unmap is run as a pair in order, so every round leaves what it found
        for round in 0..3 {
            for (form, operation) in &mut measured {
                let pieces = [0, PIECES, 1][round];
                let (took, running) = if pieces == 0 {
                    let started = std::time::Instant::now();
                    operation();
                    (started.elapsed(), false)
                } else {
                    beside(pieces, operation)
                };
                let arm = ["idle", "behind", "behind_one_piece"][round];
                // one line a form and arm, the same on every card: a discrete card's and WDDM's answers are read
                // from it
                eprintln!(
                    "nvidia copy_queue form={form} arm={arm} us={} transfer_done_at_return={} piece_bytes={BYTES} \
                     piece_us={}",
                    took.as_micros(),
                    pieces != 0 && !running,
                    piece.as_micros()
                );
                if pieces == 1 {
                    assert!(
                        took <= 4 * piece + std::time::Duration::from_millis(5),
                        "{form} waited {took:?} beside one piece of {piece:?}"
                    );
                }
            }
        }
    }

    /// **The piece-size sweep of a transfer** (a measurement, printed; it asserts only that the bytes arrive): what
    /// a step's own host copy and a free wait for beside ONE piece of a transfer in the driver, and how fast an
    /// export moves when its pieces are fed one at a time. One line a piece size:
    /// `nvidia copy_piece bytes=.. piece_us=.. stall_dtoh_us=.. stall_htod_us=.. stall_free_us=..
    /// export_gib_s_fed_at_once=.. export_gib_s_fed_every_10ms=.. feed_after_readback_25ms: readback_us_max=..
    /// export_gib_s=.. feed_after_readback_10ms: readback_us_max=.. export_gib_s=..`.
    ///
    /// - `stall_*`: the median of five, each measured alone right after its own piece is queued.
    /// - `fed_at_once`: the next piece submitted the moment a query of the previous one's event says done (the
    ///   ceiling). `fed_every_10ms`: the query made every 10 ms, a poll at each round boundary of a server stepping a
    ///   hundred rounds a second.
    /// - `feed_after_readback_Nms`: rounds of N ms (the host sleeps where a round would compute), each ended by a
    ///   device-to-host readback of 1 MiB whose time is taken; a piece is submitted right after each readback where
    ///   the previous one is done. A piece shorter than the round is done before the next readback and costs it
    ///   nothing: the feed point after a word's last host copy.
    #[test]
    #[ignore = "opens a GPU and holds 512 MiB on it and in page-locked host memory; a measurement"]
    fn the_piece_size_sweep_of_a_transfer() {
        const WHOLE: usize = 256 << 20;
        const SMALL: usize = 1 << 20;
        const EXPORT: usize = 4 << 30;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let device = card.alloc(WHOLE).expect("the card's buffer");
        device.fill(0x42).expect("filled");
        let small = card.alloc(SMALL).expect("a small buffer");
        card.synchronize().expect("the fills are done");
        let host = card.alloc_pinned(WHOLE).expect("a registered region");
        let small_host = card.alloc_pinned(SMALL).expect("a registered region");
        let written = vec![3_u8; SMALL];
        let compute = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        let transfer = card
            .create_stream(StreamKind::non_blocking())
            .expect("a non-blocking stream");
        let done = card.create_event().expect("an event");
        let small_view = small.view(0, SMALL).expect("the small buffer");
        let ready = |event: &Event| {
            event
                .wait_within(std::time::Duration::ZERO)
                .expect("a query")
        };
        let readback = || {
            let started = std::time::Instant::now();
            small_view
                .read_async(&small_host, 0, &compute)
                .expect("queued");
            compute.synchronize().expect("the wait");
            started.elapsed()
        };
        for mib in [8_usize, 16, 32, 64, 128, 256] {
            let bytes = mib << 20;
            let piece = device.view(0, bytes).expect("a piece");
            let submit = || {
                piece.read_async(&host, 0, &transfer).expect("queued");
                done.record(Some(&transfer)).expect("recorded");
            };
            // one piece's own time
            let started = std::time::Instant::now();
            submit();
            transfer.synchronize().expect("the piece");
            let piece_time = started.elapsed();
            // what waits beside one piece, each alone, the median of five
            let stall = |prepare: &mut dyn FnMut(), operation: &mut dyn FnMut()| {
                let mut times: Vec<std::time::Duration> = (0..5)
                    .map(|_| {
                        prepare();
                        submit();
                        let started = std::time::Instant::now();
                        operation();
                        let took = started.elapsed();
                        transfer.synchronize().expect("the piece");
                        took
                    })
                    .collect();
                times.sort();
                times[2]
            };
            let stall_dtoh = stall(&mut || {}, &mut || {
                readback();
            });
            let stall_htod = stall(&mut || {}, &mut || small.write(&written).expect("a write"));
            // the buffer is allocated before the piece is queued, so the free alone is timed
            let held = std::cell::RefCell::new(None);
            let stall_free = stall(
                &mut || *held.borrow_mut() = Some(card.alloc(4 << 20).expect("an allocation")),
                &mut || drop(held.borrow_mut().take()),
            );
            // an export fed one piece at a time
            let pieces = EXPORT / bytes;
            let fed = |poll: Option<std::time::Duration>| {
                let started = std::time::Instant::now();
                for _ in 0..pieces {
                    submit();
                    while !ready(&done) {
                        match poll {
                            Some(every) => std::thread::sleep(every),
                            None => std::thread::yield_now(),
                        }
                    }
                }
                (EXPORT as f64 / f64::from(1_u32 << 30)) / started.elapsed().as_secs_f64()
            };
            let at_once = fed(None);
            let every_10ms = fed(Some(std::time::Duration::from_millis(10)));
            // the feed point after a round's readback
            let rounds = |round: std::time::Duration| {
                let mut worst = std::time::Duration::ZERO;
                let mut moved = 0_usize;
                let mut in_flight = false;
                let started = std::time::Instant::now();
                for _ in 0..200 {
                    std::thread::sleep(round);
                    worst = worst.max(readback());
                    if in_flight && !ready(&done) {
                        continue;
                    }
                    if in_flight {
                        moved += bytes;
                    }
                    submit();
                    in_flight = true;
                }
                let elapsed = started.elapsed().as_secs_f64();
                transfer.synchronize().expect("the last piece");
                (worst, (moved as f64 / f64::from(1_u32 << 30)) / elapsed)
            };
            let (worst_25, rate_25) = rounds(std::time::Duration::from_millis(25));
            let (worst_10, rate_10) = rounds(std::time::Duration::from_millis(10));
            eprintln!(
                "nvidia copy_piece bytes={bytes} piece_us={} stall_dtoh_us={} stall_htod_us={} stall_free_us={} \
                 export_gib_s_fed_at_once={at_once:.2} export_gib_s_fed_every_10ms={every_10ms:.2} \
                 feed_after_readback_25ms: readback_us_max={} export_gib_s={rate_25:.2} \
                 feed_after_readback_10ms: readback_us_max={} export_gib_s={rate_10:.2}",
                piece_time.as_micros(),
                stall_dtoh.as_micros(),
                stall_htod.as_micros(),
                stall_free.as_micros(),
                worst_25.as_micros(),
                worst_10.as_micros(),
            );
            assert!(
                host.as_slice()[..bytes].iter().all(|byte| *byte == 0x42),
                "the card's bytes"
            );
        }
        let idle: Vec<u128> = (0..5).map(|_| readback().as_micros()).collect();
        eprintln!("a readback with nothing queued, five times: {idle:?} us");
    }

    /// **A copy into a registered host region on a non-blocking stream is queued, not made, by its call** (the
    /// transfer stream's premise): sixteen device-to-host copies of 256 MiB each into page-locked memory return
    /// before they are done (an event recorded after them is not ready when first queried, the query being what a
    /// poll must make: a host flag alone may leave the work in the driver's batch), the event then completes, and
    /// the bytes are the card's. The stream's kind is the one asked for. On a card whose copies run faster than the
    /// calls return (none known) the first query would be ready and the test says so by failing.
    #[test]
    #[ignore = "opens a GPU and holds 512 MiB on it and in page-locked host memory"]
    fn a_registered_copy_on_a_non_blocking_stream_returns_before_it_is_done() {
        const BYTES: usize = 256 << 20;
        const COPIES: usize = 16;
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        let device = card.alloc(BYTES).expect("the card's buffer");
        device.fill(0x5a).expect("filled");
        card.synchronize().expect("the fill is done");
        let host = card.alloc_pinned(BYTES).expect("a registered region");
        let done = card.create_event().expect("an event");
        // the streams are made after the buffers, so that a panic drops (and so waits for) them first: no copy
        // is still running into a region being unregistered
        let blocking = card
            .create_stream(StreamKind::blocking())
            .expect("a stream");
        assert_eq!(blocking.kind(), StreamKind::blocking());
        let stream = card
            .create_stream(StreamKind::non_blocking())
            .expect("a non-blocking stream");
        assert_eq!(stream.kind(), StreamKind::non_blocking());
        let view = device.view(0, BYTES).expect("the whole buffer");
        let queued = std::time::Instant::now();
        for _ in 0..COPIES {
            view.read_async(&host, 0, &stream).expect("queued");
        }
        done.record(Some(&stream)).expect("recorded");
        let calls = queued.elapsed();
        let ready_at_once = done
            .wait_within(std::time::Duration::ZERO)
            .expect("a query");
        assert!(
            done.wait_within(std::time::Duration::from_secs(60))
                .expect("a query"),
            "the copies completed"
        );
        let copied = queued.elapsed();
        eprintln!(
            "{COPIES} copies of {BYTES} bytes: the calls returned in {calls:?}, ready at the first query: \
             {ready_at_once}, done after {copied:?}"
        );
        assert!(
            !ready_at_once,
            "the copies were done when their calls returned: the calls blocked ({calls:?})"
        );
        assert!(
            host.as_slice().iter().all(|byte| *byte == 0x5a),
            "the card's bytes"
        );
    }
}

#[cfg(test)]
mod report_free_tests {
    use super::*;

    /// **Where NVML does not count this process at a card's first report, its reports move by what the card's ledger
    /// backs, for the process's life** ([`HeldSource::Ledger`]; no card: the driver's count is given as nothing and
    /// the ledger is the test's own). A mapped grant lowers the report by exactly its bytes, its release raises it
    /// back, the first figure stands whatever the host's available memory reads later, a first report taken after
    /// a build equals one taken before it less the build, and **a count NVML answers later is not read**: the
    /// source does not switch.
    #[test]
    fn without_the_drivers_count_the_report_moves_by_what_the_ledger_backs() {
        const GRANULE: u64 = 2 << 20;
        let ledger = tenta_cache::device_ledger::DeviceLedger::new();
        let account = ledger.account(64 * GRANULE, GRANULE).expect("an account");
        let firsts = std::sync::Mutex::new(Vec::new());
        let address = (0xffff, 0xff, 0x1f);
        let total = 128 << 30;
        let report = |available: Option<u64>, driver: Option<u64>| {
            report_of(
                &firsts,
                address,
                total,
                || available,
                || driver,
                || ledger.backed(),
            )
        };
        assert_eq!(
            report(None, None),
            None,
            "no first figure without the host's available memory"
        );
        let first = report(Some(100 << 30), None).expect("a report");
        assert_eq!(first, 100 << 30);
        let grant = account.request(8 * GRANULE).expect("room");
        account.mapped(grant);
        assert_eq!(ledger.backed(), 8 * GRANULE);
        // the host's available memory moved by something else meanwhile: not read again
        assert_eq!(report(Some(3 << 30), None), Some(first - 8 * GRANULE));
        // NVML answers now, with the context and what the ledger does not hold: the report does not jump to it
        assert_eq!(report(None, Some(5 << 30)), Some(first - 8 * GRANULE));
        account.unmapped(8 * GRANULE);
        assert_eq!(report(None, None), Some(first));
        // a first report taken after a build equals one taken before it, less the build
        let later = std::sync::Mutex::new(Vec::new());
        let grant = account.request(4 * GRANULE).expect("room");
        account.mapped(grant);
        assert_eq!(
            report_of(
                &later,
                address,
                total,
                || Some((100 << 30) - 4 * GRANULE),
                || None,
                || ledger.backed()
            ),
            Some((100 << 30) - 4 * GRANULE)
        );
    }

    /// **A card whose first report read the driver's count keeps the driver's count** ([`HeldSource::Driver`]): the
    /// report moves by the count; a reading NVML does not answer (a failed listing, more processes than a buffer, no
    /// entry) subtracts the LAST count it answered and never the ledger's figure, which leaves out the context and
    /// everything not on the ledger and would raise the report by gigabytes for that one reading; the next count is
    /// read again; and the kept-count sentence is said once a card.
    ///
    /// **Mutation.** Subtract the ledger's backed bytes where the driver does not answer (the first cut): the
    /// report rises by the 3 GiB the ledger does not hold.
    #[test]
    fn a_card_that_began_on_the_drivers_count_never_reads_the_ledger() {
        let firsts = std::sync::Mutex::new(Vec::new());
        let address = (0xfffe, 0xff, 0x1f);
        let total = 128 << 30;
        let backed = 1_u64 << 30;
        let report = |driver: Option<u64>| {
            report_of(
                &firsts,
                address,
                total,
                || Some(100 << 30),
                || driver,
                || backed,
            )
        };
        // the first report: the context's 178 MB are counted already
        let context = 178_765_824_u64;
        assert_eq!(report(Some(context)), Some(100 << 30));
        let held = (4_u64 << 30) + context;
        assert_eq!(report(Some(held)), Some((100 << 30) + context - held));
        // NVML does not answer: the last count, not the ledger's 1 GiB
        assert_eq!(report(None), Some((100 << 30) + context - held));
        assert_eq!(report(None), Some((100 << 30) + context - held));
        // and answers again
        assert_eq!(report(Some(context)), Some(100 << 30));
        let firsts = firsts.lock().expect("the firsts");
        assert!(firsts[0].kept_count_said, "said, once, for this card");
        assert_eq!(firsts[0].source, HeldSource::Driver);
    }

    /// **One unanswered reading at a card's first report does not put the process on the ledger for its life**
    /// (the review's Medium: the ledger's source reads free by everything the ledger does not hold, and the first
    /// cut chose it on a single failure). Two roads back to the driver's count, neither moving a figure: the first
    /// report asks NVML up to [`FIRST_READING_TRIES`] times; and a card that did start on the ledger is moved to the
    /// driver's count the first time NVML answers while the ledger still backs nothing, its first figure raised by
    /// that count, so the report before and after is the same number. Once the ledger backs anything the source
    /// stays (the test above).
    ///
    /// **Mutation.** Choose the ledger at the first unanswered reading: the first card's source is the ledger.
    /// Move a ledger card to the driver without raising its first figure: the report falls by the context's count.
    #[test]
    fn a_first_reading_nvml_misses_is_asked_again_and_a_ledger_start_moves_to_the_driver_while_nothing_is_backed()
     {
        let total = 128 << 30;
        let context = 178_765_824_u64;
        // asked again at the first report: the third reading answers
        let retried = std::sync::Mutex::new(Vec::new());
        let asked = std::cell::Cell::new(0_usize);
        let report = report_of(
            &retried,
            (0xfffd, 0xff, 0x1f),
            total,
            || Some(100 << 30),
            || {
                asked.set(asked.get() + 1);
                (asked.get() == FIRST_READING_TRIES).then_some(context)
            },
            || 0,
        );
        assert_eq!(report, Some(100 << 30));
        assert_eq!(asked.get(), FIRST_READING_TRIES);
        assert_eq!(
            retried.lock().expect("the firsts")[0].source,
            HeldSource::Driver
        );
        // never answered at the first report: the ledger, then the driver once NVML answers with nothing backed
        let moved = std::sync::Mutex::new(Vec::new());
        let address = (0xfffc, 0xff, 0x1f);
        let report = |driver: Option<u64>, backed: u64| {
            report_of(
                &moved,
                address,
                total,
                || Some(100 << 30),
                || driver,
                || backed,
            )
        };
        assert_eq!(report(None, 0), Some(100 << 30));
        assert_eq!(
            moved.lock().expect("the firsts")[0].source,
            HeldSource::Ledger
        );
        assert_eq!(report(None, 0), Some(100 << 30));
        // NVML answers; the ledger backs nothing: the same report, now on the driver's count
        assert_eq!(report(Some(context), 0), Some(100 << 30));
        assert_eq!(
            moved.lock().expect("the firsts")[0].source,
            HeldSource::Driver
        );
        assert_eq!(
            moved.lock().expect("the firsts")[0].first,
            (100 << 30) + context
        );
        // and from here it moves by the driver's count, whatever the ledger says
        let held = (2_u64 << 30) + context;
        assert_eq!(report(Some(held), 1 << 30), Some((100 << 30) - (2 << 30)));
    }

    /// **NVML's list is read for this process's entry alone, and neither a missing entry nor "not available" is a
    /// number** ([`own_entry`]): no entry of this id is [`ProcessListing::NoEntry`] (a container's PID namespace:
    /// NVML lists the host's ids, so none matches; a zero there would be a report that never falls), an entry whose
    /// memory is all ones is [`ProcessListing::Failed`] (it would be 16 EiB held), and another process's entry is
    /// never this one's.
    #[test]
    fn a_missing_entry_and_an_unavailable_figure_are_not_numbers() {
        let entry = |pid, used_gpu_memory| NvmlProcess {
            pid,
            used_gpu_memory,
            gpu_instance: 0,
            compute_instance: 0,
        };
        let listed = [entry(11, 7 << 20), entry(42, 5 << 30), entry(43, u64::MAX)];
        assert_eq!(own_entry(&listed, 42), ProcessListing::Entry(5 << 30));
        assert_eq!(own_entry(&listed, 44), ProcessListing::NoEntry);
        assert_eq!(own_entry(&[], 42), ProcessListing::NoEntry);
        assert_eq!(own_entry(&listed, 43), ProcessListing::Failed);
    }

    /// **On a card that shares the host's memory the report's free memory moves by what the backend holds and by
    /// nothing else** (`Card::report_free`): an allocation on the card lowers it by exactly what the driver counts for
    /// it and its release gives exactly that back; a gigabyte of host memory allocated and touched, and a file read
    /// into the page cache, move it by zero. The host's available memory, which the report used to be, moves with
    /// both.
    ///
    /// And the first report fixes "what the card had before the backend took anything" whenever it comes: on a card
    /// whose first report is taken AFTER an allocation, releasing the allocation raises the report by exactly it.
    ///
    /// **Mutation.** Answer the host's available memory now (the old report): the host-memory half moves by about a
    /// gigabyte.
    #[test]
    #[ignore = "opens a NVIDIA card whose memory is the host's (the GB10); the card's only process, run alone"]
    fn an_integrated_cards_report_moves_by_what_the_backend_holds_alone() {
        const HELD: usize = 256 << 20;
        const HOST: usize = 1 << 30;
        let driver = Driver::load().expect("the driver");
        let first;
        {
            let card = driver.open(0).expect("a card");
            if !card.info().integrated {
                skipped!("the card's memory is its own: its report is the driver's free figure");
                return;
            }
            if card.process_memory().is_none() {
                skipped!("NVML does not count this process's card memory here");
                return;
            }
            let started = std::time::Instant::now();
            for _ in 0..1_000 {
                std::hint::black_box(card.process_memory());
            }
            eprintln!(
                "process_memory: {} ns a reading, the reader kept open",
                started.elapsed().as_nanos() / 1_000
            );
            first = card.report_free().expect("a report");
            let counted_before = card.process_memory().expect("the driver's count");
            let held = card.alloc(HELD).expect("an allocation");
            let counted = card.process_memory().expect("the driver's count") - counted_before;
            let with = card.report_free().expect("a report");
            eprintln!(
                "an allocation of {HELD} bytes: the driver counts {counted}, the report fell by {}",
                first - with
            );
            assert!(counted >= HELD as u64, "the driver counts the allocation");
            assert_eq!(
                first - with,
                counted,
                "the report falls by what the backend took"
            );
            // host memory, allocated and touched: the host's, not the backend's
            let available_before = host_available_memory().expect("the host's available memory");
            let mut host = vec![0_u8; HOST];
            for page in host.chunks_mut(4096) {
                page[0] = 1;
            }
            std::hint::black_box(&host);
            let available_with = host_available_memory().expect("the host's available memory");
            let with_host = card.report_free().expect("a report");
            eprintln!(
                "a gigabyte of host memory touched: the host's available memory fell by {}, the report by {}",
                available_before.saturating_sub(available_with),
                with.abs_diff(with_host)
            );
            assert_eq!(with_host, with, "host memory moves the report by nothing");
            assert!(
                available_before.saturating_sub(available_with) > (HOST as u64) / 2,
                "the host's available memory did fall, so the old report would have"
            );
            drop(host);
            // a file read through the page cache
            if let Ok(mut file) = std::fs::File::open("/proc/self/exe") {
                use std::io::Read as _;
                let mut sink = vec![0_u8; 1 << 20];
                let mut read = 0_usize;
                while read < HOST {
                    match file.read(&mut sink) {
                        Ok(0) | Err(_) => break,
                        Ok(bytes) => read += bytes,
                    }
                }
                eprintln!("read {read} bytes of a file");
            }
            assert_eq!(
                card.report_free().expect("a report"),
                with,
                "the page cache moves it by nothing"
            );
            drop(held);
            assert_eq!(
                card.report_free().expect("a report"),
                first,
                "the release gives it back"
            );
        }
        // **a card opened again reports from the same first reading** (the host reads a card through a probe's
        // opening and then the serving session's), and a report taken AFTER the backend holds something equals one
        // taken before it less what it holds
        let card = driver.open(0).expect("a card");
        let counted_before = card.process_memory().expect("the driver's count");
        let held = card.alloc(HELD).expect("an allocation");
        let counted = card.process_memory().expect("the driver's count") - counted_before;
        let reopened_with = card.report_free().expect("a report");
        drop(held);
        let reopened = card.report_free().expect("a report");
        eprintln!(
            "reopened: with the allocation {reopened_with}, after its release {reopened}, the first card's {first}"
        );
        assert_eq!(reopened - reopened_with, counted);
        assert_eq!(
            reopened, first,
            "the reopened card's report is the first card's: nothing the host or the page cache moved between them"
        );
    }
}

#[cfg(all(test, windows))]
mod nvml_free_memory_tests {
    use super::*;

    /// NVML's live free figure for card 0 is a real number under the card's total, and it drops
    /// by at least what a held allocation takes (a card-less machine skips).
    #[test]
    fn nvml_free_memory_follows_a_held_allocation() {
        let Ok(driver) = Driver::load() else { return };
        if driver.device_count().unwrap_or(0) == 0 {
            return;
        }
        let Ok(card) = driver.open(0) else {
            return; // another test holds the card (one GPU process at a time)
        };
        let info = card.info();
        let Some(before) = nvml_free_memory(info.pci_domain, info.pci_bus, info.pci_device) else {
            return; // no NVML on this machine
        };
        assert!(before > 0 && before <= info.total_memory);
        let held = card.alloc(256 << 20).expect("256 MiB");
        let during = nvml_free_memory(info.pci_domain, info.pci_bus, info.pci_device)
            .expect("NVML answered once already");
        drop(held);
        assert!(
            before.saturating_sub(during) >= 200 << 20,
            "free {before} -> {during}: the held 256 MiB is not visible"
        );
    }
}

#[cfg(all(test, unix))]
mod card_lock_tests {
    use super::{CardInfo, lock_card};

    /// Whether another process can take the lock at `path` now (`flock -n`, exit 0 when it took it).
    fn another_process_takes(path: &std::path::Path) -> bool {
        std::process::Command::new("flock")
            .args(["-n", "-E", "7"])
            .arg(path)
            .arg("true")
            .status()
            .expect("flock runs")
            .code()
            == Some(0)
    }

    /// **One opener a card, and the lock goes back with it** (one GPU process a card): while an opener holds a card's
    /// lock, a second opener of this process and another process are both refused; once it drops, another process takes
    /// the lock and this one can take it again, so nothing keeps it for the process's life.
    /// **Mutation caught:** a lock kept past its file (the check after the drop fails), or a lock taken twice (the second
    /// opener passes).
    #[test]
    fn a_card_lock_has_one_opener_and_goes_back_when_it_drops() {
        let info = CardInfo {
            ordinal: 9,
            name: "a lock test".to_owned(),
            compute_capability: (0, 0),
            multiprocessors: 0,
            total_memory: 0,
            pci_domain: 0xfffe,
            pci_bus: std::process::id() & 0xff,
            pci_device: 0x1f,
            integrated: false,
        };
        let path = std::env::temp_dir().join(format!(
            "tenta-nvidia-card-{:04x}-{:02x}-{:02x}.lock",
            info.pci_domain, info.pci_bus, info.pci_device
        ));
        let first = lock_card(&info).expect("the lock");
        assert!(lock_card(&info).is_err(), "a second opener is refused");
        assert!(!another_process_takes(&path), "another process is refused");
        drop(first);
        assert!(
            another_process_takes(&path),
            "the opener's drop gave the lock back"
        );
        let again = lock_card(&info).expect("taken again");
        assert!(!another_process_takes(&path));
        drop(again);
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod mapped_file_tests {
    use super::MappedFile;
    use std::os::fd::AsFd;
    use std::os::unix::fs::FileExt;

    /// **A mapped file reads the file's bytes and a write made after the mapping**: three pages of a file under
    /// `runtime/target` mapped; a byte written to the file after the mapping is read through it.
    ///
    /// **Mutation.** Map from the file's second page (`mmap`'s offset 4096): the file's bytes differ.
    #[test]
    fn a_mapped_file_reads_its_bytes_and_a_later_write() {
        let directory =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/mapped-file-test");
        std::fs::create_dir_all(&directory).expect("the directory");
        let path = directory.join(format!("file-{}", std::process::id()));
        let file = std::fs::File::options()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("the file");
        std::fs::remove_file(&path).expect("unnamed");
        let bytes: Vec<u8> = (0..3 * 4096).map(|at| (at % 251) as u8).collect();
        file.write_all_at(&bytes, 0).expect("written");
        let mapped = MappedFile::read_only(file.as_fd(), bytes.len() as u64).expect("mapped");
        file.write_all_at(&[7], 5_000).expect("a later write");
        // SAFETY: the mapping is `bytes` readable bytes from `pointer`, alive for this borrow.
        let seen = unsafe { std::slice::from_raw_parts(mapped.pointer.cast::<u8>(), mapped.bytes) };
        assert_eq!(seen[..5_000], bytes[..5_000], "the file's bytes");
        assert_eq!(
            seen[5_000], 7,
            "the write after the mapping is read through it"
        );
        assert_eq!(seen[5_001..], bytes[5_001..], "the rest of the file");
    }
}

#[cfg(test)]
mod whole_granule_tests {
    use super::whole_granules;

    const G: usize = 2 << 20;

    /// A range shorter than a granule and not aligned to one holds no whole granule, so the unmap's run lookup is never
    /// asked for a window whose start is past its end.
    #[test]
    fn a_short_unaligned_range_holds_no_whole_granule() {
        assert_eq!(whole_granules(G + 4096, G + 4096 + 8192, G), None);
        assert_eq!(whole_granules(4096, G - 4096, G), None);
        assert_eq!(whole_granules(G + 1, 2 * G + 1, G), None);
        assert_eq!(whole_granules(G, G, G), None);
    }

    #[test]
    fn an_exact_granule_is_one_whole_granule() {
        assert_eq!(whole_granules(G, 2 * G, G), Some(1..2));
        assert_eq!(whole_granules(0, G, G), Some(0..1));
    }

    /// A range across two granules holds only the granules it covers whole.
    #[test]
    fn a_range_across_granules_holds_only_the_whole_ones() {
        assert_eq!(whole_granules(G - 4096, 2 * G + 4096, G), Some(1..2));
        assert_eq!(whole_granules(G - 4096, 3 * G, G), Some(1..3));
        assert_eq!(whole_granules(0, 3 * G + 1, G), Some(0..3));
    }
}

#[cfg(test)]
mod growable_extent_tests {
    use super::*;

    /// **A trim past the live top gives back every extent wholly past it, and the account's mapped figure falls by
    /// them**: one map of 40 granules cut into extents of four, an unmap from granule 10 frees the 28 granules from 12 up
    /// (granules 10 and 11 share their extent with the live 8 and 9), and the undo of a later map straddling the frontier
    /// gives back exactly its own runs (needs a card: `--ignored`).
    #[test]
    #[ignore = "opens a GPU"]
    fn a_trim_gives_back_every_extent_wholly_past_the_live_top() {
        let driver = Driver::load().expect("the driver");
        let card = driver.open(0).expect("card 0");
        let granule = card.growable_granule().expect("the granule");
        let account = Arc::new(
            card.ledger()
                .account(64 * granule as u64, granule as u64)
                .expect("an account"),
        );
        let mut buffer = card
            .reserve_growable(64 * granule, 4 * granule)
            .expect("a reservation");
        buffer
            .attach_account(Arc::clone(&account))
            .expect("the account");
        buffer.map(0, 40 * granule).expect("40 granules");
        assert_eq!(buffer.mapped_bytes(), 40 * granule);
        assert_eq!(account.own_mapped(), 40 * granule as u64);
        let freed = buffer.unmap(10 * granule, 30 * granule).expect("the trim");
        assert_eq!(freed, 28 * granule, "the extents wholly past the live top");
        assert_eq!(buffer.mapped_bytes(), 12 * granule);
        assert_eq!(
            account.own_mapped(),
            12 * granule as u64,
            "the account falls"
        );
        assert!(buffer.is_mapped(0, 12 * granule));
        buffer.map(10 * granule, 10 * granule).expect("a growth");
        assert_eq!(buffer.mapped_bytes(), 20 * granule);
        let undone = buffer.undo_last_map().expect("the undo");
        assert_eq!(undone, 8 * granule, "exactly the runs the growth made");
        assert_eq!(buffer.mapped_bytes(), 12 * granule);
        assert_eq!(account.own_mapped(), 12 * granule as u64);
    }
}
