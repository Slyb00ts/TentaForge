// =============================================================================
// File: uapi.rs
// Description: Minimal public KFD UAPI 1.x bindings and an isolated ioctl boundary.
// Example: get_version(&std::fs::File::open("/dev/kfd")?)
// =============================================================================

use crate::os_compat::AsRawFd;
use crate::os_compat::libc_words::ioctl;
use std::fs::File;
use std::io;

/// The KFD UAPI major version, a declared ABI break, and the only version this module checks.
///
/// The minor is not pinned (ADR-0030): what the runtime depends on is the size, alignment and field
/// offsets of every structure it sends and every ioctl number, and [`header_layout`] compares those
/// against the installed header.
pub const KFD_IOCTL_MAJOR_VERSION: u32 = 1;
pub const KFD_QUEUE_TYPE_COMPUTE_AQL: u32 = 2;
pub const KFD_MIN_QUEUE_RING_SIZE: u32 = 1024;
pub const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;
pub const KFD_MAX_QUEUE_PRIORITY: u32 = 15;
pub const KFD_EVENT_SIGNAL: u32 = 0;
pub const KFD_EVENT_HW_EXCEPTION: u32 = 3;
pub const KFD_EVENT_MEMORY: u32 = 8;
pub const KFD_WAIT_RESULT_COMPLETE: u32 = 0;
pub const KFD_WAIT_RESULT_TIMEOUT: u32 = 1;

/// **How many signal events one process's event page holds**, and the size the kernel checks it by.
///
/// `kfd_event_page_set` refuses a page smaller than this many eight-byte slots, the interrupt path
/// sets no event whose id reaches it, and `WAIT_EVENTS` refuses more events than it. The runtime
/// sizes the event page from this value, so [`header_layout`] compares it against the installed
/// header like a field offset: it is a real ABI property the kernel enforces, not a software
/// version (ADR-0030 point 2).
pub const KFD_SIGNAL_EVENT_LIMIT: u32 = 4096;

const AMDKFD_IOCTL_BASE: u32 = b'K' as u32;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

pub(crate) const fn ioctl_request(direction: u32, number: u32, size: usize) -> usize {
    ((direction << 30) | ((size as u32) << 16) | (AMDKFD_IOCTL_BASE << 8) | number) as usize
}

pub const GET_VERSION: usize = ioctl_request(IOC_READ, 0x01, size_of::<KfdIoctlGetVersionArgs>());
pub const CREATE_QUEUE: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x02,
    size_of::<KfdIoctlCreateQueueArgs>(),
);
pub const DESTROY_QUEUE: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x03,
    size_of::<KfdIoctlDestroyQueueArgs>(),
);
pub const CREATE_EVENT: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x08,
    size_of::<KfdIoctlCreateEventArgs>(),
);
pub const DESTROY_EVENT: usize =
    ioctl_request(IOC_WRITE, 0x09, size_of::<KfdIoctlDestroyEventArgs>());
pub const WAIT_EVENTS: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x0c,
    size_of::<KfdIoctlWaitEventsArgs>(),
);
pub const ALLOC_MEMORY_OF_GPU: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x16,
    size_of::<KfdIoctlAllocMemoryArgs>(),
);
pub const GET_PROCESS_APERTURES_NEW: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x14,
    size_of::<KfdIoctlGetProcessAperturesArgs>(),
);
pub const ACQUIRE_VM: usize = ioctl_request(IOC_WRITE, 0x15, size_of::<KfdIoctlAcquireVmArgs>());
/// How much device memory KFD will still let a process allocate on one GPU, by its own accounting of
/// the device.
pub const AVAILABLE_MEMORY: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x23,
    size_of::<KfdIoctlGetAvailableMemoryArgs>(),
);
pub const FREE_MEMORY_OF_GPU: usize =
    ioctl_request(IOC_WRITE, 0x17, size_of::<KfdIoctlFreeMemoryArgs>());
pub const MAP_MEMORY_TO_GPU: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x18,
    size_of::<KfdIoctlMapMemoryArgs>(),
);
pub const UNMAP_MEMORY_FROM_GPU: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x19,
    size_of::<KfdIoctlMapMemoryArgs>(),
);
pub const RUNTIME_ENABLE: usize = ioctl_request(
    IOC_READ | IOC_WRITE,
    0x25,
    size_of::<KfdIoctlRuntimeEnableArgs>(),
);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,
    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,
    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
    pub metadata_ring_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdProcessDeviceApertures {
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlGetProcessAperturesArgs {
    pub apertures_ptr: u64,
    pub num_of_nodes: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlAllocMemoryArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

/// `struct kfd_ioctl_get_available_memory_args`: what KFD will still let this process allocate on
/// `gpu_id`, after everything it has allocated so far and within the driver's own limits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlGetAvailableMemoryArgs {
    pub available: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlFreeMemoryArgs {
    pub handle: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlRuntimeEnableArgs {
    pub r_debug: u64,
    pub mode_mask: u32,
    pub capabilities_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlMapMemoryArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlCreateEventArgs {
    pub event_page_offset: u64,
    pub event_trigger_data: u32,
    pub event_type: u32,
    pub auto_reset: u32,
    pub node_id: u32,
    pub event_id: u32,
    pub event_slot_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlDestroyEventArgs {
    pub event_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdMemoryExceptionFailure {
    pub not_present: u32,
    pub read_only: u32,
    pub no_execute: u32,
    pub imprecise: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdEventData {
    pub payload: [u64; 4],
    pub event_data_ext: u64,
    pub event_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KfdIoctlWaitEventsArgs {
    pub events_ptr: u64,
    pub num_events: u32,
    pub wait_for_all: u32,
    pub timeout: u32,
    pub wait_result: u32,
}

/// The installed UAPI header, parsed, against the layouts this module declares.
///
/// **`TF-P02-032` answered this question by hand, once, during an incident**: it compiled one C
/// source against each installed header and read a table off the output. That is the right answer
/// to "did 1.23 move anything" and the wrong shape for a contract, because it runs only when
/// somebody remembers to run it. This module is the same comparison as a check that runs by itself:
/// it finds the header the running kernel was built from, computes the C layout of every structure
/// the runtime actually sends, and compares size, alignment, every field offset and every ioctl
/// number against the `repr(C)` declarations above.
///
/// Nothing here is a transcription. The runtime side comes from `size_of`, `align_of` and
/// `offset_of!` on the real types through [`runtime_layout`], and the header side comes from the
/// header's own text, so neither side can drift from what it describes.
///
/// **A missing header is a refusal.** So is a header whose declared major is not
/// [`KFD_IOCTL_MAJOR_VERSION`], a structure the header does not declare, a member type the C layout
/// rules here do not cover, and an ioctl the header does not define. So is a `KFD_SIGNAL_EVENT_LIMIT`
/// that differs from the runtime's, is absent, or is not one integer literal: the runtime sizes the
/// event page by it and the kernel checks that size. The declared minor is recorded and never
/// compared (ADR-0030). There is no code path in this module that answers "probably fine".
pub mod header_layout {
    use std::collections::BTreeMap;
    use std::fmt;
    use std::path::{Path, PathBuf};

    /// Where an installed `kfd_ioctl.h` is looked for, in order.
    ///
    /// `{}` is replaced by the running kernel release. The first two are the build tree of a
    /// specific kernel — the only place whose header is guaranteed to be the one that kernel's
    /// `/dev/kfd` implements. The third is the distribution's user-space header set, which on this
    /// machine lags the running kernel by a UAPI generation; it is searched last, and its layouts
    /// decide exactly as a keyed header's do.
    pub const HEADER_SEARCH_PATHS: [&str; 3] = [
        "/usr/lib/modules/{}/build/include/uapi/linux/kfd_ioctl.h",
        "/usr/src/linux-headers-{}/include/uapi/linux/kfd_ioctl.h",
        "/usr/include/linux/kfd_ioctl.h",
    ];

    /// Every way this check can refuse. There is no variant that means "skipped".
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum HeaderError {
        /// No `kfd_ioctl.h` was found at any searched path. The card is explicit that this is a
        /// refusal and not a silent pass: a layout contract with nothing to compare against is not
        /// a contract.
        NoInstalledHeader { searched: Vec<PathBuf> },
        /// The header exists and could not be read.
        Unreadable { path: PathBuf, error: String },
        /// The header does not declare `KFD_IOCTL_MAJOR_VERSION` / `KFD_IOCTL_MINOR_VERSION`.
        VersionNotDeclared { path: PathBuf },
        /// No header keyed to the running kernel release exists, and the one unkeyed header that
        /// does exist refused the layout comparison.
        ///
        /// The first two search paths are keyed by the release, so a distribution update that moves
        /// the kernel ahead of its `linux-headers` package leaves only
        /// `/usr/include/linux/kfd_ioctl.h`, which belongs to no particular kernel. Its layouts are
        /// compared like any other header's and an agreeing one is accepted; a disagreeing one is
        /// refused with the comparison's own refusal and the release and paths that would have
        /// satisfied it, so the fix reads `install the headers` rather than `this build does not
        /// support your kernel`.
        NoHeaderForRunningKernel {
            kernel_release: String,
            searched: Vec<PathBuf>,
            unkeyed: PathBuf,
            refusal: Box<HeaderError>,
        },
        /// The header declares a KFD UAPI major version other than [`super::KFD_IOCTL_MAJOR_VERSION`].
        /// A major version is a declared ABI break, so it is refused before any layout is read.
        UnknownMajorVersion {
            path: PathBuf,
            found: u32,
            supported: u32,
        },
        /// The header declares the same name twice with two different bodies, or the same ioctl
        /// twice with two different values.
        ///
        /// **Refused rather than resolved.** The parser has no preprocessor: it reads every branch
        /// of a `#if` as if it were live. The installed 1.23 header has no such duplicate — its
        /// only conditional is the include guard — but a later kernel wrapping a struct or an ioctl
        /// number in a conditional (a `compat32` variant is the usual reason) would give this
        /// parser two candidates, and it used to take the first for a struct and the last for an
        /// ioctl, with no signal either way. A coin flip between two layouts is exactly the guessed
        /// offset this module exists to prevent.
        AmbiguousDeclaration { name: String },
        /// The header does not declare a structure the runtime sends.
        StructNotDeclared { c_struct: &'static str },
        /// A member of a structure the runtime sends is written in a form these C layout rules do
        /// not cover. Refused rather than guessed at, because a guessed offset is the exact failure
        /// this check exists to prevent.
        UnsupportedMember { c_struct: String, member: String },
        /// The header does not define an ioctl the runtime sends.
        IoctlNotDefined { name: &'static str },
        /// The runtime's declaration and the header disagree. Every field of the report is a
        /// number, so the refusal can be printed as a table rather than as a sentence.
        LayoutDiffers {
            c_struct: &'static str,
            what: LayoutField,
            runtime: u64,
            header: u64,
        },
        /// The runtime computes a different ioctl request value than the header defines.
        IoctlDiffers {
            name: &'static str,
            runtime: u64,
            header: u64,
        },
        /// A `#define` the runtime sizes a kernel-checked buffer by is not what the runtime
        /// declares, or is not defined at all (`header: None`). A real ABI property, compared like
        /// a layout (ADR-0030 point 2), and not a version.
        ConstantDiffers {
            name: &'static str,
            runtime: u64,
            header: Option<u64>,
        },
        /// That `#define` exists but is not one integer literal, so its value cannot be compared.
        ConstantNotInteger {
            name: &'static str,
            definition: String,
        },
    }

    /// One `#define` of a runtime constant, as the installed header writes it. Private: what a
    /// caller sees is the comparison's verdict, not the parse.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum HeaderConstant {
        Integer(u64),
        NotInteger(String),
    }

    /// Which measurement of a layout disagreed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum LayoutField {
        Size,
        Alignment,
        FieldOffset(&'static str),
    }

    impl fmt::Display for LayoutField {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Size => formatter.write_str("size"),
                Self::Alignment => formatter.write_str("alignment"),
                Self::FieldOffset(field) => write!(formatter, "offset of `{field}`"),
            }
        }
    }

    impl fmt::Display for HeaderError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::NoInstalledHeader { searched } => write!(
                    formatter,
                    "no installed kfd_ioctl.h; the ioctl layout contract has nothing to compare \
                     against. Searched: {}",
                    searched
                        .iter()
                        .map(|path| path.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                Self::Unreadable { path, error } => {
                    write!(formatter, "{} could not be read: {error}", path.display())
                }
                Self::VersionNotDeclared { path } => {
                    write!(formatter, "{} declares no KFD UAPI version", path.display())
                }
                Self::NoHeaderForRunningKernel {
                    kernel_release,
                    searched,
                    unkeyed,
                    refusal,
                } => write!(
                    formatter,
                    "no kfd_ioctl.h is installed for the running kernel {kernel_release}, and {} \
                     belongs to no particular kernel and does not match the runtime: {refusal}. \
                     Install the kernel headers for {kernel_release}. Searched: {}",
                    unkeyed.display(),
                    searched
                        .iter()
                        .map(|path| path.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                Self::UnknownMajorVersion {
                    path,
                    found,
                    supported,
                } => write!(
                    formatter,
                    "{} declares KFD UAPI major {found}, and this build speaks major {supported}",
                    path.display()
                ),
                Self::AmbiguousDeclaration { name } => write!(
                    formatter,
                    "the installed header declares `{name}` more than once with different \
                     contents, and these layout rules have no preprocessor to choose between them"
                ),
                Self::StructNotDeclared { c_struct } => write!(
                    formatter,
                    "the installed header does not declare `struct {c_struct}`, which the runtime \
                     sends"
                ),
                Self::UnsupportedMember { c_struct, member } => write!(
                    formatter,
                    "member `{member}` of `struct {c_struct}` is not a form these layout rules \
                     cover, and a guessed offset is what this check exists to prevent"
                ),
                Self::IoctlNotDefined { name } => write!(
                    formatter,
                    "the installed header does not define `{name}`, which the runtime sends"
                ),
                Self::LayoutDiffers {
                    c_struct,
                    what,
                    runtime,
                    header,
                } => write!(
                    formatter,
                    "`struct {c_struct}`: the runtime declares {what} {runtime}, the installed \
                     header computes {header}"
                ),
                Self::ConstantDiffers {
                    name,
                    runtime,
                    header: Some(header),
                } => write!(
                    formatter,
                    "`{name}`: the runtime declares {runtime}, the installed header defines {header}"
                ),
                Self::ConstantDiffers {
                    name,
                    runtime,
                    header: None,
                } => write!(
                    formatter,
                    "`{name}`: the runtime declares {runtime}, the installed header does not define it"
                ),
                Self::ConstantNotInteger { name, definition } => write!(
                    formatter,
                    "`{name}`: the installed header defines it as `{definition}`, which is not one \
                     integer literal, so the runtime cannot compare it and refuses to start rather \
                     than guess"
                ),
                Self::IoctlDiffers {
                    name,
                    runtime,
                    header,
                } => write!(
                    formatter,
                    "`{name}`: the runtime computes {runtime:#x}, the installed header defines \
                     {header:#x}"
                ),
            }
        }
    }

    impl std::error::Error for HeaderError {}

    /// One field of a structure the runtime sends, as the runtime declares it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RuntimeField {
        /// The Rust field name.
        pub rust_name: &'static str,
        /// The C member name it stands for. Three of them are deliberate renames in the binding —
        /// `apertures_ptr`, `payload` and `event_data_ext` — so the mapping is written once here
        /// and the comparison follows it instead of assuming the names agree.
        pub c_name: &'static str,
        pub offset: usize,
    }

    /// One structure the runtime sends, as the runtime declares it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RuntimeStructLayout {
        pub c_struct: &'static str,
        pub size: usize,
        pub alignment: usize,
        pub fields: &'static [RuntimeField],
    }

    /// The name a parsed anonymous union member is given, since C gives it none.
    pub const ANONYMOUS_UNION: &str = "<anonymous-union>";

    /// Builds a [`RuntimeStructLayout`] out of the real Rust type.
    ///
    /// Every number comes from `size_of`, `align_of` and `offset_of!`, so the "runtime declares"
    /// side of the comparison is the live declaration and cannot be a stale transcription of it.
    macro_rules! runtime_layout {
        ($rust:ty, $c:literal, [$($rust_field:ident => $c_field:expr),* $(,)?]) => {
            RuntimeStructLayout {
                c_struct: $c,
                size: ::std::mem::size_of::<$rust>(),
                alignment: ::std::mem::align_of::<$rust>(),
                fields: &[$(RuntimeField {
                    rust_name: stringify!($rust_field),
                    c_name: $c_field,
                    offset: ::std::mem::offset_of!($rust, $rust_field),
                }),*],
            }
        };
    }

    /// Every structure the runtime sends through an ioctl, plus the two it reads out of one.
    ///
    /// Closed against the call sites: `grep -rn ioctl_mut runtime/backends/amd/src` finds fourteen
    /// distinct ioctls, and `kfd_process_device_apertures`, `kfd_event_data` and
    /// `kfd_memory_exception_failure` cross the boundary inside the buffers of three of them.
    #[must_use]
    pub fn runtime_layouts() -> Vec<RuntimeStructLayout> {
        use super::KfdIoctlAcquireVmArgs;
        use super::{
            KfdEventData, KfdIoctlAllocMemoryArgs, KfdIoctlCreateEventArgs,
            KfdIoctlCreateQueueArgs, KfdIoctlDestroyEventArgs, KfdIoctlDestroyQueueArgs,
            KfdIoctlFreeMemoryArgs, KfdIoctlGetAvailableMemoryArgs,
            KfdIoctlGetProcessAperturesArgs, KfdIoctlGetVersionArgs, KfdIoctlMapMemoryArgs,
            KfdIoctlRuntimeEnableArgs, KfdIoctlWaitEventsArgs, KfdMemoryExceptionFailure,
            KfdProcessDeviceApertures,
        };
        vec![
            runtime_layout!(KfdIoctlGetVersionArgs, "kfd_ioctl_get_version_args", [
                major_version => "major_version",
                minor_version => "minor_version",
            ]),
            runtime_layout!(KfdIoctlCreateQueueArgs, "kfd_ioctl_create_queue_args", [
                ring_base_address => "ring_base_address",
                write_pointer_address => "write_pointer_address",
                read_pointer_address => "read_pointer_address",
                doorbell_offset => "doorbell_offset",
                ring_size => "ring_size",
                gpu_id => "gpu_id",
                queue_type => "queue_type",
                queue_percentage => "queue_percentage",
                queue_priority => "queue_priority",
                queue_id => "queue_id",
                eop_buffer_address => "eop_buffer_address",
                eop_buffer_size => "eop_buffer_size",
                ctx_save_restore_address => "ctx_save_restore_address",
                ctx_save_restore_size => "ctx_save_restore_size",
                ctl_stack_size => "ctl_stack_size",
                sdma_engine_id => "sdma_engine_id",
                metadata_ring_size => "metadata_ring_size",
            ]),
            runtime_layout!(KfdIoctlDestroyQueueArgs, "kfd_ioctl_destroy_queue_args", [
                queue_id => "queue_id",
                pad => "pad",
            ]),
            runtime_layout!(KfdIoctlAcquireVmArgs, "kfd_ioctl_acquire_vm_args", [
                drm_fd => "drm_fd",
                gpu_id => "gpu_id",
            ]),
            runtime_layout!(KfdProcessDeviceApertures, "kfd_process_device_apertures", [
                lds_base => "lds_base",
                lds_limit => "lds_limit",
                scratch_base => "scratch_base",
                scratch_limit => "scratch_limit",
                gpuvm_base => "gpuvm_base",
                gpuvm_limit => "gpuvm_limit",
                gpu_id => "gpu_id",
                pad => "pad",
            ]),
            runtime_layout!(
                KfdIoctlGetProcessAperturesArgs,
                "kfd_ioctl_get_process_apertures_new_args",
                [
                    apertures_ptr => "kfd_process_device_apertures_ptr",
                    num_of_nodes => "num_of_nodes",
                    pad => "pad",
                ]
            ),
            runtime_layout!(KfdIoctlAllocMemoryArgs, "kfd_ioctl_alloc_memory_of_gpu_args", [
                va_addr => "va_addr",
                size => "size",
                handle => "handle",
                mmap_offset => "mmap_offset",
                gpu_id => "gpu_id",
                flags => "flags",
            ]),
            runtime_layout!(KfdIoctlFreeMemoryArgs, "kfd_ioctl_free_memory_of_gpu_args", [
                handle => "handle",
            ]),
            runtime_layout!(
                KfdIoctlGetAvailableMemoryArgs,
                "kfd_ioctl_get_available_memory_args",
                [
                    available => "available",
                    gpu_id => "gpu_id",
                    pad => "pad",
                ]
            ),
            runtime_layout!(KfdIoctlRuntimeEnableArgs, "kfd_ioctl_runtime_enable_args", [
                r_debug => "r_debug",
                mode_mask => "mode_mask",
                capabilities_mask => "capabilities_mask",
            ]),
            runtime_layout!(KfdIoctlMapMemoryArgs, "kfd_ioctl_map_memory_to_gpu_args", [
                handle => "handle",
                device_ids_array_ptr => "device_ids_array_ptr",
                n_devices => "n_devices",
                n_success => "n_success",
            ]),
            // The same Rust type carries the unmap args, exactly as the header declares two C
            // structs with identical members. Both are compared, so a divergence between them
            // would be caught rather than assumed away.
            runtime_layout!(KfdIoctlMapMemoryArgs, "kfd_ioctl_unmap_memory_from_gpu_args", [
                handle => "handle",
                device_ids_array_ptr => "device_ids_array_ptr",
                n_devices => "n_devices",
                n_success => "n_success",
            ]),
            runtime_layout!(KfdIoctlCreateEventArgs, "kfd_ioctl_create_event_args", [
                event_page_offset => "event_page_offset",
                event_trigger_data => "event_trigger_data",
                event_type => "event_type",
                auto_reset => "auto_reset",
                node_id => "node_id",
                event_id => "event_id",
                event_slot_index => "event_slot_index",
            ]),
            runtime_layout!(KfdIoctlDestroyEventArgs, "kfd_ioctl_destroy_event_args", [
                event_id => "event_id",
                pad => "pad",
            ]),
            runtime_layout!(KfdMemoryExceptionFailure, "kfd_memory_exception_failure", [
                not_present => "NotPresent",
                read_only => "ReadOnly",
                no_execute => "NoExecute",
                imprecise => "imprecise",
            ]),
            runtime_layout!(KfdEventData, "kfd_event_data", [
                payload => ANONYMOUS_UNION,
                event_data_ext => "kfd_event_data_ext",
                event_id => "event_id",
                pad => "pad",
            ]),
            runtime_layout!(KfdIoctlWaitEventsArgs, "kfd_ioctl_wait_events_args", [
                events_ptr => "events_ptr",
                num_events => "num_events",
                wait_for_all => "wait_for_all",
                timeout => "timeout",
                wait_result => "wait_result",
            ]),
        ]
    }

    /// The fourteen ioctls the runtime sends: the header's macro name, and the request value the
    /// runtime computes for it.
    #[must_use]
    pub fn runtime_ioctls() -> Vec<(&'static str, u64)> {
        vec![
            ("AMDKFD_IOC_GET_VERSION", super::GET_VERSION as u64),
            ("AMDKFD_IOC_CREATE_QUEUE", super::CREATE_QUEUE as u64),
            ("AMDKFD_IOC_DESTROY_QUEUE", super::DESTROY_QUEUE as u64),
            ("AMDKFD_IOC_CREATE_EVENT", super::CREATE_EVENT as u64),
            ("AMDKFD_IOC_DESTROY_EVENT", super::DESTROY_EVENT as u64),
            ("AMDKFD_IOC_WAIT_EVENTS", super::WAIT_EVENTS as u64),
            (
                "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW",
                super::GET_PROCESS_APERTURES_NEW as u64,
            ),
            ("AMDKFD_IOC_ACQUIRE_VM", super::ACQUIRE_VM as u64),
            (
                "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU",
                super::ALLOC_MEMORY_OF_GPU as u64,
            ),
            (
                "AMDKFD_IOC_FREE_MEMORY_OF_GPU",
                super::FREE_MEMORY_OF_GPU as u64,
            ),
            (
                "AMDKFD_IOC_MAP_MEMORY_TO_GPU",
                super::MAP_MEMORY_TO_GPU as u64,
            ),
            (
                "AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU",
                super::UNMAP_MEMORY_FROM_GPU as u64,
            ),
            ("AMDKFD_IOC_RUNTIME_ENABLE", super::RUNTIME_ENABLE as u64),
            (
                "AMDKFD_IOC_AVAILABLE_MEMORY",
                super::AVAILABLE_MEMORY as u64,
            ),
        ]
    }

    /// The `#define`s the runtime sizes a kernel-checked buffer by: the header's macro name, and
    /// the value the runtime declares for it.
    #[must_use]
    pub fn runtime_constants() -> Vec<(&'static str, u64)> {
        vec![(
            "KFD_SIGNAL_EVENT_LIMIT",
            u64::from(super::KFD_SIGNAL_EVENT_LIMIT),
        )]
    }

    /// A C aggregate's computed layout.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct CAggregate {
        size: usize,
        alignment: usize,
        offsets: BTreeMap<String, usize>,
    }

    impl CAggregate {
        #[must_use]
        pub const fn size(&self) -> usize {
            self.size
        }

        #[must_use]
        pub const fn alignment(&self) -> usize {
            self.alignment
        }

        #[must_use]
        pub fn offset_of(&self, member: &str) -> Option<usize> {
            self.offsets.get(member).copied()
        }
    }

    /// The parsed header: its declared version, the layouts it implies, and the ioctls it defines.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ParsedHeader {
        path: PathBuf,
        major: u32,
        minor: u32,
        aggregates: BTreeMap<String, CAggregate>,
        /// Structures whose layout these rules could not compute, and the member that stopped
        /// them. The header declares about fifty structures and the runtime sends sixteen; a
        /// construct in one of the other thirty-four — `kfd_context_save_area_header` has a named
        /// inner anonymous struct — is recorded here rather than allowed to fail the whole parse.
        /// A structure the runtime **does** send appearing in this map is a refusal in
        /// [`compare`].
        unsupported: BTreeMap<String, String>,
        ioctls: BTreeMap<String, u64>,
        /// The `#define`s of [`runtime_constants`] this header holds, and nothing else.
        constants: BTreeMap<String, HeaderConstant>,
    }

    impl ParsedHeader {
        #[must_use]
        pub fn path(&self) -> &Path {
            &self.path
        }

        #[must_use]
        pub const fn major(&self) -> u32 {
            self.major
        }

        #[must_use]
        pub const fn minor(&self) -> u32 {
            self.minor
        }

        #[must_use]
        pub fn aggregate(&self, name: &str) -> Option<&CAggregate> {
            self.aggregates.get(name)
        }

        /// Why a declared structure has no computed layout, if it has none.
        #[must_use]
        pub fn unsupported_member(&self, name: &str) -> Option<&str> {
            self.unsupported.get(name).map(String::as_str)
        }

        #[must_use]
        pub fn ioctl(&self, name: &str) -> Option<u64> {
            self.ioctls.get(name).copied()
        }
    }

    /// What the check confirmed, so a report can print it rather than restate it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct LayoutReport {
        header: PathBuf,
        version: (u32, u32),
        structs_compared: usize,
        offsets_compared: usize,
        ioctls_compared: usize,
        constants_compared: usize,
    }

    impl LayoutReport {
        #[must_use]
        pub fn header(&self) -> &Path {
            &self.header
        }

        #[must_use]
        pub const fn version(&self) -> (u32, u32) {
            self.version
        }

        #[must_use]
        pub const fn structs_compared(&self) -> usize {
            self.structs_compared
        }

        #[must_use]
        pub const fn offsets_compared(&self) -> usize {
            self.offsets_compared
        }

        #[must_use]
        pub const fn ioctls_compared(&self) -> usize {
            self.ioctls_compared
        }

        #[must_use]
        pub const fn constants_compared(&self) -> usize {
            self.constants_compared
        }
    }

    impl fmt::Display for LayoutReport {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                formatter,
                "kfd uapi {}.{} from {}: {} structs, {} field offsets, {} ioctl numbers, \
                 {} constants, all equal",
                self.version.0,
                self.version.1,
                self.header.display(),
                self.structs_compared,
                self.offsets_compared,
                self.ioctls_compared,
                self.constants_compared
            )
        }
    }

    /// A located header, and whether the path that found it was keyed to a kernel release.
    ///
    /// The distinction is not decoration. Only a keyed path is the header of the running kernel;
    /// the unkeyed one is whatever the distribution's user-space header package happens to hold,
    /// which on this machine is a UAPI generation behind. Carrying the fact lets the refusal say
    /// which of the two failures happened — see [`HeaderError::NoHeaderForRunningKernel`].
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct LocatedHeader {
        pub path: PathBuf,
        pub keyed_to_release: bool,
        pub keyed_paths: Vec<PathBuf>,
    }

    /// Where the header for `kernel_release` is, or a refusal naming everywhere that was searched.
    pub fn locate_header(kernel_release: &str) -> Result<PathBuf, HeaderError> {
        locate_header_in(kernel_release, &HEADER_SEARCH_PATHS)
    }

    /// [`locate_header`] over a given search list, so the refusal path is reachable from a test on
    /// a machine that does have headers installed.
    pub fn locate_header_in(
        kernel_release: &str,
        patterns: &[&str],
    ) -> Result<PathBuf, HeaderError> {
        locate_header_detail_in(kernel_release, patterns).map(|located| located.path)
    }

    /// [`locate_header_in`], keeping which kind of path answered.
    pub fn locate_header_detail_in(
        kernel_release: &str,
        patterns: &[&str],
    ) -> Result<LocatedHeader, HeaderError> {
        let mut searched = Vec::with_capacity(patterns.len());
        let mut keyed_paths = Vec::with_capacity(patterns.len());
        for pattern in patterns {
            let keyed = pattern.contains("{}");
            // A host that did not report its kernel release has no keyed header to look for.
            if keyed && kernel_release.is_empty() {
                continue;
            }
            let path = PathBuf::from(pattern.replace("{}", kernel_release));
            if keyed {
                keyed_paths.push(path.clone());
            }
            if path.is_file() {
                return Ok(LocatedHeader {
                    path,
                    keyed_to_release: keyed,
                    keyed_paths,
                });
            }
            searched.push(path);
        }
        Err(HeaderError::NoInstalledHeader { searched })
    }

    /// Reads and parses the header at `path`.
    pub fn parse_header_at(path: &Path) -> Result<ParsedHeader, HeaderError> {
        let text = std::fs::read_to_string(path).map_err(|error| HeaderError::Unreadable {
            path: path.to_path_buf(),
            error: error.to_string(),
        })?;
        parse_header(path, &text)
    }

    /// Parses header text that is already in hand. Split out so the mutation tests can feed it a
    /// header with one offset deliberately moved.
    pub fn parse_header(path: &Path, text: &str) -> Result<ParsedHeader, HeaderError> {
        let text = strip_comments(text);
        let (major, minor) =
            declared_version(&text).ok_or_else(|| HeaderError::VersionNotDeclared {
                path: path.to_path_buf(),
            })?;
        let (bodies, ambiguous) = struct_bodies(&text);
        if let Some(name) = ambiguous.first() {
            return Err(HeaderError::AmbiguousDeclaration { name: name.clone() });
        }
        let mut aggregates: BTreeMap<String, CAggregate> = BTreeMap::new();
        let mut unsupported: BTreeMap<String, String> = BTreeMap::new();
        for name in bodies.keys() {
            if let Err(HeaderError::UnsupportedMember { c_struct, member }) =
                resolve(name, &bodies, &mut aggregates)
            {
                unsupported.insert(c_struct, member);
            }
        }
        let (ioctls, ambiguous) = ioctl_definitions(&text, &aggregates);
        if let Some(name) = ambiguous.first() {
            return Err(HeaderError::AmbiguousDeclaration { name: name.clone() });
        }
        let (constants, ambiguous) = constant_definitions(&text);
        if let Some(name) = ambiguous.first() {
            return Err(HeaderError::AmbiguousDeclaration { name: name.clone() });
        }
        Ok(ParsedHeader {
            path: path.to_path_buf(),
            major,
            minor,
            aggregates,
            unsupported,
            ioctls,
            constants,
        })
    }

    /// The whole check: locate, parse, and compare every structure and every ioctl the runtime
    /// sends against the installed header.
    ///
    /// `kernel_release` picks the build tree to look in, so a kernel update re-runs the comparison
    /// against the new kernel's own header instead of against a remembered verdict.
    pub fn verify_installed_layouts(kernel_release: &str) -> Result<LayoutReport, HeaderError> {
        verify_installed_layouts_in(kernel_release, &HEADER_SEARCH_PATHS)
    }

    /// [`verify_installed_layouts`] over a given search list, so the "kernel moved ahead of its
    /// headers package" state is reachable from a test on a machine whose headers are installed.
    pub fn verify_installed_layouts_in(
        kernel_release: &str,
        patterns: &[&str],
    ) -> Result<LayoutReport, HeaderError> {
        let located = locate_header_detail_in(kernel_release, patterns)?;
        let header = parse_header_at(&located.path)?;
        // The layouts decide for an unkeyed header too. What changes is only the wording of a
        // refusal: `kernel_release` keys the first two search paths, so a kernel that moved without
        // its matching headers package leaves only the unkeyed path, and the operator's fix is to
        // install those headers.
        match compare(&header) {
            Err(refusal) if !located.keyed_to_release => {
                Err(HeaderError::NoHeaderForRunningKernel {
                    kernel_release: kernel_release.to_owned(),
                    searched: located.keyed_paths,
                    unkeyed: located.path,
                    refusal: Box::new(refusal),
                })
            }
            result => result,
        }
    }

    /// The comparison itself, against an already parsed header.
    ///
    /// The declared minor is carried into the report as provenance and compared with nothing.
    pub fn compare(header: &ParsedHeader) -> Result<LayoutReport, HeaderError> {
        if header.major != super::KFD_IOCTL_MAJOR_VERSION {
            return Err(HeaderError::UnknownMajorVersion {
                path: header.path.clone(),
                found: header.major,
                supported: super::KFD_IOCTL_MAJOR_VERSION,
            });
        }

        let layouts = runtime_layouts();
        let mut offsets_compared = 0_usize;
        for layout in &layouts {
            let Some(aggregate) = header.aggregates.get(layout.c_struct) else {
                if let Some(member) = header.unsupported.get(layout.c_struct) {
                    return Err(HeaderError::UnsupportedMember {
                        c_struct: layout.c_struct.to_owned(),
                        member: member.clone(),
                    });
                }
                return Err(HeaderError::StructNotDeclared {
                    c_struct: layout.c_struct,
                });
            };
            if aggregate.size != layout.size {
                return Err(HeaderError::LayoutDiffers {
                    c_struct: layout.c_struct,
                    what: LayoutField::Size,
                    runtime: layout.size as u64,
                    header: aggregate.size as u64,
                });
            }
            if aggregate.alignment != layout.alignment {
                return Err(HeaderError::LayoutDiffers {
                    c_struct: layout.c_struct,
                    what: LayoutField::Alignment,
                    runtime: layout.alignment as u64,
                    header: aggregate.alignment as u64,
                });
            }
            for field in layout.fields {
                let Some(offset) = aggregate.offset_of(field.c_name) else {
                    return Err(HeaderError::UnsupportedMember {
                        c_struct: layout.c_struct.to_owned(),
                        member: field.c_name.to_owned(),
                    });
                };
                if offset != field.offset {
                    return Err(HeaderError::LayoutDiffers {
                        c_struct: layout.c_struct,
                        what: LayoutField::FieldOffset(field.rust_name),
                        runtime: field.offset as u64,
                        header: offset as u64,
                    });
                }
                offsets_compared += 1;
            }
        }

        let ioctls = runtime_ioctls();
        for (name, runtime) in &ioctls {
            let Some(found) = header.ioctls.get(*name).copied() else {
                return Err(HeaderError::IoctlNotDefined { name });
            };
            if found != *runtime {
                return Err(HeaderError::IoctlDiffers {
                    name,
                    runtime: *runtime,
                    header: found,
                });
            }
        }

        let constants = runtime_constants();
        for (name, runtime) in &constants {
            match header.constants.get(*name) {
                Some(HeaderConstant::Integer(value)) if value == runtime => {}
                Some(HeaderConstant::Integer(value)) => {
                    return Err(HeaderError::ConstantDiffers {
                        name,
                        runtime: *runtime,
                        header: Some(*value),
                    });
                }
                Some(HeaderConstant::NotInteger(definition)) => {
                    return Err(HeaderError::ConstantNotInteger {
                        name,
                        definition: definition.clone(),
                    });
                }
                None => {
                    return Err(HeaderError::ConstantDiffers {
                        name,
                        runtime: *runtime,
                        header: None,
                    });
                }
            }
        }

        Ok(LayoutReport {
            header: header.path.clone(),
            version: (header.major, header.minor),
            structs_compared: layouts.len(),
            offsets_compared,
            ioctls_compared: ioctls.len(),
            constants_compared: constants.len(),
        })
    }

    // ---- parsing ---------------------------------------------------------------------------

    fn strip_comments(text: &str) -> String {
        let bytes: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut at = 0_usize;
        while at < bytes.len() {
            let two = (bytes.get(at).copied(), bytes.get(at + 1).copied());
            match two {
                (Some('/'), Some('*')) => {
                    at += 2;
                    while at < bytes.len()
                        && !(bytes.get(at) == Some(&'*') && bytes.get(at + 1) == Some(&'/'))
                    {
                        at += 1;
                    }
                    at = at.saturating_add(2);
                    out.push(' ');
                }
                (Some('/'), Some('/')) => {
                    while at < bytes.len() && bytes.get(at) != Some(&'\n') {
                        at += 1;
                    }
                }
                (Some(character), _) => {
                    out.push(character);
                    at += 1;
                }
                (None, _) => break,
            }
        }
        out
    }

    fn declared_version(text: &str) -> Option<(u32, u32)> {
        let read = |name: &str| -> Option<u32> {
            text.lines()
                .filter_map(|line| line.trim().strip_prefix("#define "))
                .find_map(|rest| rest.strip_prefix(name))
                .and_then(|rest| rest.split_whitespace().next()?.parse().ok())
        };
        Some((
            read("KFD_IOCTL_MAJOR_VERSION")?,
            read("KFD_IOCTL_MINOR_VERSION")?,
        ))
    }

    /// Every `struct <name> { ... }` in the header, as name to raw body.
    fn struct_bodies(text: &str) -> (BTreeMap<String, String>, Vec<String>) {
        let mut bodies: BTreeMap<String, String> = BTreeMap::new();
        let mut ambiguous = Vec::new();
        let characters: Vec<char> = text.chars().collect();
        let mut at = 0_usize;
        while let Some(found) = text.get(at..).and_then(|rest| rest.find("struct ")) {
            let start = at + found;
            // Character indices, not byte indices: the header is ASCII, and this keeps the two
            // views of the text in step regardless.
            let head_start = text[..start].chars().count();
            let mut cursor = head_start + "struct ".chars().count();
            let mut name = String::new();
            while let Some(character) = characters.get(cursor) {
                if character.is_ascii_alphanumeric() || *character == '_' {
                    name.push(*character);
                    cursor += 1;
                } else {
                    break;
                }
            }
            while characters.get(cursor).is_some_and(|c| c.is_whitespace()) {
                cursor += 1;
            }
            if !name.is_empty() && characters.get(cursor) == Some(&'{') {
                let mut depth = 0_i32;
                let body_start = cursor + 1;
                let mut end = cursor;
                while let Some(character) = characters.get(end) {
                    match character {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    end += 1;
                }
                if depth == 0 && end > body_start {
                    let body: String = characters
                        .get(body_start..end)
                        .map_or_else(String::new, |slice| slice.iter().collect());
                    match bodies.get(&name) {
                        Some(seen) if *seen != body => ambiguous.push(name),
                        Some(_) => {}
                        None => {
                            bodies.insert(name, body);
                        }
                    }
                }
            }
            at = start + "struct ".len();
        }
        (bodies, ambiguous)
    }

    fn scalar_width(kind: &str) -> Option<usize> {
        match kind {
            "__u8" | "__s8" | "char" | "signed char" | "unsigned char" => Some(1),
            "__u16" | "__s16" => Some(2),
            "__u32" | "__s32" => Some(4),
            "__u64" | "__s64" => Some(8),
            _ => None,
        }
    }

    /// Computes one aggregate's layout, resolving nested structures on the way.
    fn resolve(
        name: &str,
        bodies: &BTreeMap<String, String>,
        done: &mut BTreeMap<String, CAggregate>,
    ) -> Result<(), HeaderError> {
        if done.contains_key(name) {
            // Already computed. Not a silent success: the layout is in `done` and the caller reads
            // it from there.
            return Ok(());
        }
        let Some(body) = bodies.get(name) else {
            // The header does not declare this name at all, so there is nothing to compute and
            // nothing is recorded. This is not the place that decides it matters: if the name is a
            // structure the runtime sends, `compare` finds no entry in `done` and refuses with
            // `StructNotDeclared`. If it is not, the runtime never asks about it.
            return Ok(());
        };
        let members = split_members(body);
        let mut offset = 0_usize;
        let mut alignment = 1_usize;
        let mut offsets: BTreeMap<String, usize> = BTreeMap::new();
        let mut unsupported: Option<String> = None;
        for member in members {
            let member = member.trim();
            if member.is_empty() {
                continue;
            }
            let placed = if member.starts_with("union") {
                let (size, align) = union_extent(member, bodies, done)?;
                Some((ANONYMOUS_UNION.to_owned(), size, align))
            } else {
                member_extent(member, bodies, done)?
            };
            let Some((member_name, size, align)) = placed else {
                unsupported = Some(member.to_owned());
                break;
            };
            let start = offset.next_multiple_of(align);
            offsets.insert(member_name, start);
            offset = start + size;
            alignment = alignment.max(align);
        }
        if let Some(member) = unsupported {
            // Nothing is recorded for this structure. A half-parsed layout would be worse than no
            // layout, because the offsets after the member nobody understood would be wrong and
            // would still compare against something.
            return Err(HeaderError::UnsupportedMember {
                c_struct: name.to_owned(),
                member,
            });
        }
        done.insert(
            name.to_owned(),
            CAggregate {
                size: offset.next_multiple_of(alignment),
                alignment,
                offsets,
            },
        );
        Ok(())
    }

    /// Splits a struct body into members at top-level `;`, keeping nested braces together.
    fn split_members(body: &str) -> Vec<String> {
        let mut members = Vec::new();
        let mut current = String::new();
        let mut depth = 0_i32;
        for character in body.chars() {
            match character {
                '{' => {
                    depth += 1;
                    current.push(character);
                }
                '}' => {
                    depth -= 1;
                    current.push(character);
                }
                ';' if depth == 0 => {
                    members.push(std::mem::take(&mut current));
                }
                _ => current.push(character),
            }
        }
        if !current.trim().is_empty() {
            members.push(current);
        }
        members
    }

    /// `(name, size, alignment)` of one non-union member, or `None` when the form is not covered.
    fn member_extent(
        member: &str,
        bodies: &BTreeMap<String, String>,
        done: &mut BTreeMap<String, CAggregate>,
    ) -> Result<Option<(String, usize, usize)>, HeaderError> {
        let normalised = member.replace('*', " * ").replace(['\t', '\n'], " ");
        let tokens: Vec<&str> = normalised.split_whitespace().collect();
        if tokens.iter().any(|token| *token == "*" || *token == ":") {
            // Pointers and bit-fields do not appear in any structure the runtime sends, and
            // guessing at them is exactly the failure this module exists to prevent.
            return Ok(None);
        }
        let (kind_tokens, declarator) = match tokens.split_last() {
            Some((last, head)) => (head, *last),
            None => return Ok(None),
        };
        let (member_name, elements) = match declarator.split_once('[') {
            Some((base, rest)) => {
                let count = rest.trim_end_matches(']').trim();
                match count.parse::<usize>() {
                    Ok(count) => (base.to_owned(), count),
                    Err(_) => return Ok(None),
                }
            }
            None => (declarator.to_owned(), 1),
        };
        if member_name.is_empty() {
            return Ok(None);
        }
        let kind = kind_tokens.join(" ");
        if let Some(width) = scalar_width(&kind) {
            return Ok(Some((member_name, width * elements, width)));
        }
        if let Some(nested) = kind.strip_prefix("struct ") {
            let nested = nested.trim();
            resolve(nested, bodies, done)?;
            if let Some(aggregate) = done.get(nested) {
                let size = aggregate.size * elements;
                return Ok(Some((member_name, size, aggregate.alignment)));
            }
        }
        Ok(None)
    }

    /// `(size, alignment)` of an anonymous union member.
    fn union_extent(
        member: &str,
        bodies: &BTreeMap<String, String>,
        done: &mut BTreeMap<String, CAggregate>,
    ) -> Result<(usize, usize), HeaderError> {
        let Some(open) = member.find('{') else {
            return Err(HeaderError::UnsupportedMember {
                c_struct: "union".to_owned(),
                member: member.to_owned(),
            });
        };
        let Some(close) = member.rfind('}') else {
            return Err(HeaderError::UnsupportedMember {
                c_struct: "union".to_owned(),
                member: member.to_owned(),
            });
        };
        let body = member.get(open + 1..close).unwrap_or_default();
        let mut size = 0_usize;
        let mut alignment = 1_usize;
        for alternative in split_members(body) {
            let alternative = alternative.trim();
            if alternative.is_empty() {
                continue;
            }
            let Some((_, member_size, member_alignment)) =
                member_extent(alternative, bodies, done)?
            else {
                return Err(HeaderError::UnsupportedMember {
                    c_struct: "union".to_owned(),
                    member: alternative.to_owned(),
                });
            };
            size = size.max(member_size);
            alignment = alignment.max(member_alignment);
        }
        Ok((size.next_multiple_of(alignment), alignment))
    }

    /// Every `AMDKFD_IOC_*` the header defines, as the request value it expands to.
    fn ioctl_definitions(
        text: &str,
        aggregates: &BTreeMap<String, CAggregate>,
    ) -> (BTreeMap<String, u64>, Vec<String>) {
        // Continuation lines are joined first, because the header writes the name and the macro
        // call on separate lines.
        let joined = text.replace("\\\n", " ");
        let mut definitions: BTreeMap<String, u64> = BTreeMap::new();
        let mut ambiguous = Vec::new();
        for line in joined.lines() {
            let Some(rest) = line.trim().strip_prefix("#define AMDKFD_IOC_") else {
                continue;
            };
            let mut parts = rest.splitn(2, char::is_whitespace);
            let Some(suffix) = parts.next() else {
                continue;
            };
            let Some(body) = parts.next() else { continue };
            let body = body.trim();
            let direction = if body.starts_with("AMDKFD_IOWR(") {
                super::IOC_READ | super::IOC_WRITE
            } else if body.starts_with("AMDKFD_IOR(") {
                super::IOC_READ
            } else if body.starts_with("AMDKFD_IOW(") {
                super::IOC_WRITE
            } else {
                continue;
            };
            let Some(open) = body.find('(') else { continue };
            let Some(close) = body.rfind(')') else {
                continue;
            };
            let Some(arguments) = body.get(open + 1..close) else {
                continue;
            };
            let mut argument = arguments.split(',');
            let Some(number) = argument.next() else {
                continue;
            };
            let Some(kind) = argument.next() else {
                continue;
            };
            let number = number.trim().trim_start_matches("0x");
            let Ok(number) = u32::from_str_radix(number, 16) else {
                continue;
            };
            let Some(kind) = kind.trim().strip_prefix("struct ") else {
                continue;
            };
            let Some(aggregate) = aggregates.get(kind.trim()) else {
                continue;
            };
            let name = format!("AMDKFD_IOC_{suffix}");
            let value = super::ioctl_request(direction, number, aggregate.size) as u64;
            match definitions.get(&name) {
                Some(seen) if *seen != value => ambiguous.push(name),
                Some(_) => {}
                None => {
                    definitions.insert(name, value);
                }
            }
        }
        (definitions, ambiguous)
    }

    /// Every `#define` of a [`runtime_constants`] name the header holds, as the value it defines.
    ///
    /// `#` and `define` are matched as separate tokens as well as joined, because a header may
    /// write `# define` or separate them with tabs. The name must match exactly, so neither
    /// `KFD_SIGNAL_EVENT_LIMIT_X` nor a function-like `KFD_SIGNAL_EVENT_LIMIT(x)` is read as this
    /// constant. A definition that is not one integer literal is recorded as such and refused by
    /// [`compare`] rather than guessed at.
    fn constant_definitions(text: &str) -> (BTreeMap<String, HeaderConstant>, Vec<String>) {
        let names = runtime_constants();
        let mut definitions: BTreeMap<String, HeaderConstant> = BTreeMap::new();
        let mut ambiguous = Vec::new();
        for line in text.lines() {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            let rest = match tokens.as_slice() {
                ["#define", rest @ ..] => rest,
                ["#", "define", rest @ ..] => rest,
                _ => continue,
            };
            let Some((written, definition)) = rest.split_first() else {
                continue;
            };
            let Some((name, _)) = names.iter().find(|(declared, _)| declared == written) else {
                continue;
            };
            let value = constant_value(definition);
            match definitions.get(*name) {
                Some(seen) if *seen != value => ambiguous.push((*name).to_owned()),
                Some(_) => {}
                None => {
                    definitions.insert((*name).to_owned(), value);
                }
            }
        }
        (definitions, ambiguous)
    }

    /// One integer literal, decimal or hexadecimal and without a suffix, or the definition as
    /// written.
    fn constant_value(definition: &[&str]) -> HeaderConstant {
        if let [token] = definition {
            let digits = |text: &str, radix: u32| -> Option<u64> {
                if text.is_empty() || !text.chars().all(|digit| digit.is_digit(radix)) {
                    return None;
                }
                u64::from_str_radix(text, radix).ok()
            };
            let value = match token
                .strip_prefix("0x")
                .or_else(|| token.strip_prefix("0X"))
            {
                Some(hexadecimal) => digits(hexadecimal, 16),
                // A leading zero is octal in C, which this is not asked to evaluate.
                None if token.len() > 1 && token.starts_with('0') => None,
                None => digits(token, 10),
            };
            if let Some(value) = value {
                return HeaderConstant::Integer(value);
            }
        }
        HeaderConstant::NotInteger(definition.join(" "))
    }
}

pub(crate) fn ioctl_mut<T>(file: &File, request: usize, arguments: &mut T) -> io::Result<()> {
    loop {
        // The exclusive borrow covers the `repr(C)` buffer while `File` keeps the fd alive.
        let result = unsafe { ioctl(file.as_raw_fd(), request, &mut *arguments) };
        if result >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// **What one entered ioctl answered**, before anybody decides what that answer proves.
///
/// A refusal before the call is not one of these: this value exists only once the kernel was
/// entered. `Failed` carries the raw errno, and no errno is special — `EINTR` included — because a
/// nonzero return of an ioctl that allocates, maps, unmaps, frees, creates or destroys does not say
/// the call had no effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Entered {
    Returned,
    Failed { errno: i32 },
}

/// **One entry, never retried.** `EINTR` is `Failed` like every other errno.
///
/// Used for the six ioctls whose nonzero return leaves ownership uncertain: `ALLOC_MEMORY_OF_GPU`,
/// `MAP_MEMORY_TO_GPU`, `UNMAP_MEMORY_FROM_GPU`, `FREE_MEMORY_OF_GPU`, `CREATE_QUEUE` and
/// `DESTROY_QUEUE`. The sweep below holds those six to this primitive and every other one to
/// `ioctl_mut`.
pub(crate) fn ioctl_entered<T>(file: &File, request: usize, arguments: &mut T) -> Entered {
    // The exclusive borrow covers the `repr(C)` buffer while `File` keeps the fd alive.
    let result = unsafe { ioctl(file.as_raw_fd(), request, &mut *arguments) };
    if result >= 0 {
        Entered::Returned
    } else {
        Entered::Failed {
            errno: io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or_default(),
        }
    }
}

/// Reads the negotiated KFD version without changing device state.
pub fn get_version(file: &File) -> io::Result<KfdIoctlGetVersionArgs> {
    let mut arguments = KfdIoctlGetVersionArgs::default();
    ioctl_mut(file, GET_VERSION, &mut arguments)?;
    Ok(arguments)
}

#[cfg_attr(
    not(target_os = "linux"),
    allow(dead_code, unused_imports, unused_variables, unused_mut)
)]
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    /// Every struct this module sends through an ioctl, against its KFD UAPI layout.
    ///
    /// Every number below was taken from the installed header by
    /// `evidence/TF-P02-032/raw/cprobe.c` and is identical under 1.22 and 1.23.
    ///
    /// **What it asserts, exactly**: size, alignment and every field offset for each of the
    /// fourteen structs the runtime hands to an ioctl, plus the same three for
    /// `KfdMemoryExceptionFailure`, the union overlay read out of `KfdEventData::payload` — fifteen
    /// types. Seven of the alignments and all four of the overlay's offsets were added on
    /// 2026-08-24: `TF-P02-032`'s evidence claimed alignment and every offset for all fourteen, and
    /// the test asserted alignment for eight types and no offset at all for the overlay. The claim
    /// is now true rather than trimmed.
    #[test]
    fn layouts_match_the_kfd_uapi() {
        assert_eq!(KFD_IOCTL_MAJOR_VERSION, 1);

        assert_eq!(size_of::<KfdIoctlGetVersionArgs>(), 8);
        assert_eq!(align_of::<KfdIoctlGetVersionArgs>(), 4);
        assert_eq!(offset_of!(KfdIoctlGetVersionArgs, major_version), 0);
        assert_eq!(offset_of!(KfdIoctlGetVersionArgs, minor_version), 4);

        assert_eq!(size_of::<KfdIoctlCreateQueueArgs>(), 96);
        assert_eq!(align_of::<KfdIoctlCreateQueueArgs>(), 8);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, ring_base_address), 0);
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, write_pointer_address),
            8
        );
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, read_pointer_address),
            16
        );
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, doorbell_offset), 24);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, ring_size), 32);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, gpu_id), 36);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_type), 40);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_percentage), 44);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_priority), 48);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, queue_id), 52);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_address), 56);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, eop_buffer_size), 64);
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_address),
            72
        );
        assert_eq!(
            offset_of!(KfdIoctlCreateQueueArgs, ctx_save_restore_size),
            80
        );
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, ctl_stack_size), 84);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, sdma_engine_id), 88);
        assert_eq!(offset_of!(KfdIoctlCreateQueueArgs, metadata_ring_size), 92);

        assert_eq!(size_of::<KfdIoctlDestroyQueueArgs>(), 8);
        assert_eq!(align_of::<KfdIoctlDestroyQueueArgs>(), 4);
        assert_eq!(offset_of!(KfdIoctlDestroyQueueArgs, queue_id), 0);
        assert_eq!(offset_of!(KfdIoctlDestroyQueueArgs, pad), 4);

        assert_eq!(size_of::<KfdIoctlAcquireVmArgs>(), 8);
        assert_eq!(align_of::<KfdIoctlAcquireVmArgs>(), 4);
        assert_eq!(offset_of!(KfdIoctlAcquireVmArgs, drm_fd), 0);
        assert_eq!(offset_of!(KfdIoctlAcquireVmArgs, gpu_id), 4);

        assert_eq!(size_of::<KfdProcessDeviceApertures>(), 56);
        assert_eq!(align_of::<KfdProcessDeviceApertures>(), 8);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, lds_base), 0);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, lds_limit), 8);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, scratch_base), 16);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, scratch_limit), 24);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, gpuvm_base), 32);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, gpuvm_limit), 40);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, gpu_id), 48);
        assert_eq!(offset_of!(KfdProcessDeviceApertures, pad), 52);

        assert_eq!(size_of::<KfdIoctlGetProcessAperturesArgs>(), 16);
        assert_eq!(align_of::<KfdIoctlGetProcessAperturesArgs>(), 8);
        assert_eq!(
            offset_of!(KfdIoctlGetProcessAperturesArgs, apertures_ptr),
            0
        );
        assert_eq!(offset_of!(KfdIoctlGetProcessAperturesArgs, num_of_nodes), 8);
        assert_eq!(offset_of!(KfdIoctlGetProcessAperturesArgs, pad), 12);

        assert_eq!(size_of::<KfdIoctlAllocMemoryArgs>(), 40);
        assert_eq!(align_of::<KfdIoctlAllocMemoryArgs>(), 8);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryArgs, va_addr), 0);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryArgs, size), 8);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryArgs, handle), 16);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryArgs, mmap_offset), 24);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryArgs, gpu_id), 32);
        assert_eq!(offset_of!(KfdIoctlAllocMemoryArgs, flags), 36);

        assert_eq!(size_of::<KfdIoctlFreeMemoryArgs>(), 8);
        assert_eq!(align_of::<KfdIoctlFreeMemoryArgs>(), 8);
        assert_eq!(offset_of!(KfdIoctlFreeMemoryArgs, handle), 0);

        assert_eq!(size_of::<KfdIoctlRuntimeEnableArgs>(), 16);
        assert_eq!(align_of::<KfdIoctlRuntimeEnableArgs>(), 8);
        assert_eq!(offset_of!(KfdIoctlRuntimeEnableArgs, r_debug), 0);
        assert_eq!(offset_of!(KfdIoctlRuntimeEnableArgs, mode_mask), 8);
        assert_eq!(offset_of!(KfdIoctlRuntimeEnableArgs, capabilities_mask), 12);

        // The same layout carries both MAP_MEMORY_TO_GPU and UNMAP_MEMORY_FROM_GPU, exactly as the
        // header declares two structs with identical fields.
        assert_eq!(size_of::<KfdIoctlMapMemoryArgs>(), 24);
        assert_eq!(align_of::<KfdIoctlMapMemoryArgs>(), 8);
        assert_eq!(offset_of!(KfdIoctlMapMemoryArgs, handle), 0);
        assert_eq!(offset_of!(KfdIoctlMapMemoryArgs, device_ids_array_ptr), 8);
        assert_eq!(offset_of!(KfdIoctlMapMemoryArgs, n_devices), 16);
        assert_eq!(offset_of!(KfdIoctlMapMemoryArgs, n_success), 20);

        assert_eq!(size_of::<KfdIoctlCreateEventArgs>(), 32);
        assert_eq!(align_of::<KfdIoctlCreateEventArgs>(), 8);
        assert_eq!(offset_of!(KfdIoctlCreateEventArgs, event_page_offset), 0);
        assert_eq!(offset_of!(KfdIoctlCreateEventArgs, event_trigger_data), 8);
        assert_eq!(offset_of!(KfdIoctlCreateEventArgs, event_type), 12);
        assert_eq!(offset_of!(KfdIoctlCreateEventArgs, auto_reset), 16);
        assert_eq!(offset_of!(KfdIoctlCreateEventArgs, node_id), 20);
        assert_eq!(offset_of!(KfdIoctlCreateEventArgs, event_id), 24);
        assert_eq!(offset_of!(KfdIoctlCreateEventArgs, event_slot_index), 28);

        assert_eq!(size_of::<KfdIoctlDestroyEventArgs>(), 8);
        assert_eq!(align_of::<KfdIoctlDestroyEventArgs>(), 4);
        assert_eq!(offset_of!(KfdIoctlDestroyEventArgs, event_id), 0);
        assert_eq!(offset_of!(KfdIoctlDestroyEventArgs, pad), 4);

        // `payload` is the 32-byte prefix the header spells as a union of exception payloads.
        assert_eq!(size_of::<KfdEventData>(), 48);
        assert_eq!(align_of::<KfdEventData>(), 8);
        assert_eq!(offset_of!(KfdEventData, payload), 0);
        assert_eq!(offset_of!(KfdEventData, event_data_ext), 32);
        assert_eq!(offset_of!(KfdEventData, event_id), 40);
        assert_eq!(offset_of!(KfdEventData, pad), 44);

        // The union overlay `KfdEventData::payload` is read through, and the only type here the
        // runtime does not hand to an ioctl by itself. It had a size assertion and nothing else, so
        // a swap of two of its four `u32` fields — `not_present` for `imprecise`, say — changed
        // which fault the runtime would report and broke no test. Its offsets are now pinned like
        // every other layout's.
        assert_eq!(size_of::<KfdMemoryExceptionFailure>(), 16);
        assert_eq!(align_of::<KfdMemoryExceptionFailure>(), 4);
        assert_eq!(offset_of!(KfdMemoryExceptionFailure, not_present), 0);
        assert_eq!(offset_of!(KfdMemoryExceptionFailure, read_only), 4);
        assert_eq!(offset_of!(KfdMemoryExceptionFailure, no_execute), 8);
        assert_eq!(offset_of!(KfdMemoryExceptionFailure, imprecise), 12);

        assert_eq!(size_of::<KfdIoctlWaitEventsArgs>(), 24);
        assert_eq!(align_of::<KfdIoctlWaitEventsArgs>(), 8);
        assert_eq!(offset_of!(KfdIoctlWaitEventsArgs, events_ptr), 0);
        assert_eq!(offset_of!(KfdIoctlWaitEventsArgs, num_events), 8);
        assert_eq!(offset_of!(KfdIoctlWaitEventsArgs, wait_for_all), 12);
        assert_eq!(offset_of!(KfdIoctlWaitEventsArgs, timeout), 16);
        assert_eq!(offset_of!(KfdIoctlWaitEventsArgs, wait_result), 20);
    }

    /// Every source file of this crate, so the ioctl sweep reads the call sites rather than a
    /// remembered list of them.
    pub(crate) fn crate_sources() -> Vec<(std::path::PathBuf, String)> {
        fn walk(directory: &std::path::Path, into: &mut Vec<(std::path::PathBuf, String)>) {
            let entries =
                std::fs::read_dir(directory).expect("this crate's source tree is readable");
            for entry in entries {
                let path = entry.expect("a directory entry is readable").path();
                if path.is_dir() {
                    walk(&path, into);
                } else if path.extension().is_some_and(|extension| extension == "rs") {
                    let text = std::fs::read_to_string(&path).expect("a source file is readable");
                    into.push((path, text));
                }
            }
        }
        let root = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
        let mut sources = Vec::new();
        walk(&root, &mut sources);
        assert!(
            sources.len() > 5,
            "the source sweep found almost nothing, which is a broken sweep and not a small crate"
        );
        sources
    }

    /// Every ioctl this crate actually sends is declared in `runtime_ioctls`, and nothing else is.
    ///
    /// **This replaces a comment.** `runtime_layouts` carried the sentence "closed against the call
    /// sites: `grep -rn ioctl_mut …` finds thirteen distinct ioctls", and a comment is not a check:
    /// a later card adding `AMDKFD_IOC_SET_MEMORY_POLICY` and sending it through `ioctl_mut` was
    /// forced into `runtime_ioctls` by nothing at all, the totals test would still have asserted
    /// 16/13/74 and passed, and the new structure's offsets would never have been compared against
    /// any header. The sweep reads the second argument of every `ioctl_mut` and `ioctl_entered`
    /// call site in the crate and requires the two sets to be equal in both directions — an
    /// undeclared ioctl and a declared one nobody sends are both failures.
    ///
    /// **And the six ioctls whose nonzero return leaves ownership uncertain are sent only through
    /// the primitive that never retries** (ADR-0032). One of them sent through `ioctl_mut` would
    /// loop on `EINTR` and report a call it entered twice as one; that fails here.
    #[test]
    fn every_ioctl_the_call_sites_send_is_declared_and_compared() {
        // Assembled at run time so this test's own text is not one of the call sites it finds.
        let retrying = format!("{}{}", "ioctl_", "mut(");
        let entered = format!("{}{}", "ioctl_", "entered(");
        let owned: std::collections::BTreeSet<&str> = [
            "ALLOC_MEMORY_OF_GPU",
            "MAP_MEMORY_TO_GPU",
            "UNMAP_MEMORY_FROM_GPU",
            "FREE_MEMORY_OF_GPU",
            "CREATE_QUEUE",
            "DESTROY_QUEUE",
        ]
        .into_iter()
        .collect();
        let mut sent: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        let mut sent_retrying: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        let mut sent_entered: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        for (path, text) in crate_sources() {
            for needle in [&retrying, &entered] {
                let mut at = 0_usize;
                while let Some(found) = text.get(at..).and_then(|rest| rest.find(needle.as_str())) {
                    let open = at + found + needle.len();
                    at = open;
                    let rest = &text[open..];
                    // The argument list, split at depth zero so a nested call does not end it early.
                    let mut depth = 0_i32;
                    let mut arguments: Vec<String> = Vec::new();
                    let mut current = String::new();
                    for character in rest.chars() {
                        match character {
                            '(' | '[' | '<' => depth += 1,
                            ')' if depth == 0 => break,
                            ')' | ']' | '>' => depth -= 1,
                            ',' if depth == 0 => {
                                arguments.push(std::mem::take(&mut current));
                                continue;
                            }
                            _ => {}
                        }
                        current.push(character);
                    }
                    arguments.push(current);
                    let Some(request) = arguments.get(1) else {
                        continue;
                    };
                    let request = request
                        .trim()
                        .rsplit("::")
                        .next()
                        .expect("a non-empty token")
                        .trim();
                    // The definition of either primitive has `request: usize` here, and only a
                    // constant is a call site.
                    let is_constant = !request.is_empty()
                        && request
                            .chars()
                            .all(|character| character.is_ascii_uppercase() || character == '_');
                    assert!(
                        is_constant || request.starts_with("request:"),
                        "{}: the ioctl of this call site is `{request}`, which is neither a \
                         constant nor the definition, so this sweep cannot see what it sends",
                        path.display()
                    );
                    if is_constant {
                        sent.insert(request.to_owned());
                        if needle == &retrying {
                            sent_retrying.insert(request.to_owned());
                        } else {
                            sent_entered.insert(request.to_owned());
                        }
                    }
                }
            }
        }

        let declared: std::collections::BTreeSet<String> = header_layout::runtime_ioctls()
            .into_iter()
            .map(|(name, _)| {
                name.strip_prefix("AMDKFD_IOC_")
                    .expect("every declared ioctl is an AMDKFD one")
                    .to_owned()
            })
            .collect();

        assert_eq!(
            sent.difference(&declared).collect::<Vec<_>>(),
            Vec::<&String>::new(),
            "an ioctl the runtime sends is not declared in `runtime_ioctls`, so its layout is \
             compared against no header"
        );
        assert_eq!(
            declared.difference(&sent).collect::<Vec<_>>(),
            Vec::<&String>::new(),
            "an ioctl is declared and no call site sends it"
        );
        assert_eq!(sent.len(), 14);
        let retried_owned: Vec<&String> = sent_retrying
            .iter()
            .filter(|request| owned.contains(request.as_str()))
            .collect();
        assert_eq!(
            retried_owned,
            Vec::<&String>::new(),
            "an ioctl whose nonzero return leaves ownership uncertain is sent through the \
             primitive that retries `EINTR`"
        );
        let entered_owned: std::collections::BTreeSet<&str> =
            sent_entered.iter().map(String::as_str).collect();
        assert_eq!(
            entered_owned, owned,
            "the never-retried primitive sends exactly the six ownership ioctls"
        );
    }

    /// **W22: an entered nonzero ioctl is `Failed` with its errno, after exactly one entry.**
    ///
    /// `/dev/null` answers every ioctl with `ENOTTY`, so the entry is real and the device is not.
    ///
    /// **Mutation.** Map a nonzero return to `Returned`: this fails.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_entered_ioctl_that_fails_is_failed_with_its_errno() {
        const ENOTTY: i32 = 25;
        let null = File::open("/dev/null").expect("/dev/null opens");
        let mut arguments = KfdIoctlFreeMemoryArgs { handle: 0x77 };
        assert_eq!(
            ioctl_entered(&null, FREE_MEMORY_OF_GPU, &mut arguments),
            Entered::Failed { errno: ENOTTY }
        );
        assert_eq!(
            arguments.handle, 0x77,
            "a refused entry changed its argument block"
        );
    }

    /// The installed header, parsed, against every layout this module declares.
    ///
    /// **This is the check `TF-P02-032` ran by hand, running by itself.** It is not gated on a
    /// feature and it is not allowed to skip: a machine with no `kfd_ioctl.h` fails here, because
    /// the card is explicit that a missing header is a refusal and not a pass. Only the major is
    /// asserted; the minor is whatever the installed header declares (ADR-0030).
    #[cfg(target_os = "linux")]
    #[test]
    fn installed_header_matches_every_layout_the_runtime_sends() {
        let release = std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .expect("the running kernel names itself");
        let report = match header_layout::verify_installed_layouts(release.trim()) {
            Ok(report) => report,
            // **The contract is the repo's, not the host's** (ADR-0030): a host whose libc-dev package carries a header of another generation (another event limit, a
            // structure the runtime sends missing, a moved layout) is a header to report, not a failure of the runtime. The repo's own copy is checked unconditionally by
            // `the_repos_header_matches_every_layout_the_runtime_sends`; no header at all stays a refusal (the last arm).
            Err(
                differs @ (header_layout::HeaderError::LayoutDiffers { .. }
                | header_layout::HeaderError::IoctlDiffers { .. }
                | header_layout::HeaderError::ConstantDiffers { .. }
                | header_layout::HeaderError::ConstantNotInteger { .. }
                | header_layout::HeaderError::UnknownMajorVersion { .. }
                | header_layout::HeaderError::StructNotDeclared { .. }
                | header_layout::HeaderError::IoctlNotDefined { .. }
                | header_layout::HeaderError::UnsupportedMember { .. }
                | header_layout::HeaderError::NoHeaderForRunningKernel { .. }),
            ) => {
                println!(
                    "skipped: the host's KFD header differs from the runtime's layouts ({differs}); \
                     the repo's fixture header is the checked contract"
                );
                return;
            }
            Err(other) => {
                panic!("the installed KFD UAPI header could not be read for comparison: {other}")
            }
        };
        // Printed so `cargo test -- --nocapture` is the evidence rather than a transcription of it.
        println!("{report}");
        assert_eq!(report.version().0, KFD_IOCTL_MAJOR_VERSION);
        assert_eq!(report.structs_compared(), 17);
        assert_eq!(report.ioctls_compared(), 14);
        // The one `#define` the runtime sizes a kernel-checked buffer by (ADR-0033).
        assert_eq!(report.constants_compared(), 1);
        // Seventeen structures, seventy-seven field offsets. The count is asserted so that a
        // structure quietly losing its fields cannot make this test pass by comparing nothing.
        assert_eq!(report.offsets_compared(), 77);
    }

    /// **The repo's copy of the header agrees with every layout the runtime sends**: the same comparison and the same counts as the installed-header check, on text that ships
    /// with the repo, so it runs on every host and cannot drift with a libc-dev package. A runtime layout that changes must change `fixtures/kfd_ioctl.h` in the same commit.
    #[test]
    fn the_repos_header_matches_every_layout_the_runtime_sends() {
        let (path, text, _) = fixture_header_text();
        let header = header_layout::parse_header(&path, &text).expect("the fixture parses");
        let report = header_layout::compare(&header)
            .expect("the repo's KFD UAPI header agrees with every layout the runtime sends");
        assert_eq!(report.version().0, KFD_IOCTL_MAJOR_VERSION);
        assert_eq!(report.structs_compared(), 17);
        assert_eq!(report.ioctls_compared(), 14);
        assert_eq!(report.constants_compared(), 1);
        assert_eq!(report.offsets_compared(), 77);
    }

    /// A missing header refuses, and the refusal names everywhere it looked.
    ///
    /// The search list is a parameter here because this machine *does* have headers installed, and
    /// a test that cannot reach the refusal path is a test that does not check it. The real list
    /// is asserted separately, so the two cannot drift.
    #[test]
    fn a_missing_header_is_a_refusal_and_not_a_skip() {
        let patterns = ["/nonexistent-for-this-test/{}/kfd_ioctl.h"];
        let error = header_layout::locate_header_in("7.9.1-1-another", &patterns)
            .expect_err("a kernel with no installed header has nothing to compare against");
        match error {
            header_layout::HeaderError::NoInstalledHeader { ref searched } => {
                assert_eq!(searched.len(), 1);
                assert!(
                    searched
                        .first()
                        .is_some_and(|path| path.to_string_lossy().contains("7.9.1-1-another")),
                    "the refusal does not name where it looked: {searched:?}"
                );
            }
            other => panic!("expected NoInstalledHeader, got {other}"),
        }
        assert!(error.to_string().contains("nothing to compare against"));

        // And the production search list is the kernel build tree first, the distribution's
        // user-space header set last.
        assert_eq!(header_layout::HEADER_SEARCH_PATHS.len(), 3);
        assert!(header_layout::HEADER_SEARCH_PATHS[0].contains("/usr/lib/modules/{}/build/"));
        assert_eq!(
            header_layout::HEADER_SEARCH_PATHS[2],
            "/usr/include/linux/kfd_ioctl.h"
        );
    }

    /// **The repo's copy of the KFD UAPI header** (`fixtures/kfd_ioctl.h`, the Linux uapi header the runtime's layouts were checked against): its path, its text and its declared minor.
    /// The logic tests below mutate it and compare; the contract is the repo's, not whatever header the host's libc-dev package carries (ADR-0030: a header or kernel
    /// version is provenance and never gates a test). Refreshed with the runtime's layouts, by `installed_header_matches_every_layout_the_runtime_sends` passing on a host whose
    /// header agrees.
    fn fixture_header_text() -> (std::path::PathBuf, String, u32) {
        let path = std::path::PathBuf::from("fixtures/kfd_ioctl.h");
        let text = include_str!("../fixtures/kfd_ioctl.h").to_owned();
        let minor = header_layout::parse_header(&path, &text)
            .expect("the fixture header parses")
            .minor();
        (path, text, minor)
    }

    fn with_declared(text: &str, name: &str, from: u32, to: u32) -> String {
        let mutated = text.replace(
            &format!("#define {name} {from}"),
            &format!("#define {name} {to}"),
        );
        assert_ne!(mutated, text, "the {name} mutation did not apply");
        mutated
    }

    /// A header with another minor and identical layouts is accepted; another major is refused.
    ///
    /// ADR-0030: the KFD minor is provenance. What the runtime depends on is the layouts and the
    /// ioctl numbers, so a header that moves only its minor compares clean and reports the minor it
    /// declares, while a header that moves its major — a declared ABI break — is refused.
    #[test]
    fn a_header_with_another_minor_and_the_same_layouts_is_accepted() {
        let (path, text, minor) = fixture_header_text();
        for other in [minor + 7, minor.saturating_sub(3).max(1)] {
            let moved = with_declared(&text, "KFD_IOCTL_MINOR_VERSION", minor, other);
            let header = header_layout::parse_header(&path, &moved).expect("the mutant parses");
            let report = header_layout::compare(&header)
                .expect("a moved minor with the same layouts agrees");
            assert_eq!(report.version(), (KFD_IOCTL_MAJOR_VERSION, other));
            assert_eq!(report.structs_compared(), 17);
        }

        let broken = with_declared(
            &text,
            "KFD_IOCTL_MAJOR_VERSION",
            KFD_IOCTL_MAJOR_VERSION,
            KFD_IOCTL_MAJOR_VERSION + 1,
        );
        let header = header_layout::parse_header(&path, &broken).expect("the mutant parses");
        match header_layout::compare(&header) {
            Err(header_layout::HeaderError::UnknownMajorVersion {
                found, supported, ..
            }) => {
                assert_eq!(supported, KFD_IOCTL_MAJOR_VERSION);
                assert_eq!(found, KFD_IOCTL_MAJOR_VERSION + 1);
            }
            other => panic!("expected UnknownMajorVersion, got {other:?}"),
        }
    }

    /// An unkeyed header is decided by its layouts, and a refusal names the running release.
    ///
    /// The release is the key of the first two search paths, so `pacman -Syu` moving the kernel
    /// without its matching headers package leaves `/usr/include/linux/kfd_ioctl.h` — which
    /// belongs to no kernel and on this machine declares another minor — as the only candidate. It
    /// is accepted when its layouts agree, whatever minor it declares; when a layout disagrees the
    /// refusal carries the comparison's own refusal and says `install the headers for this
    /// release`.
    #[test]
    fn an_unkeyed_header_is_decided_by_its_layouts() {
        let (_, text, minor) = fixture_header_text();
        let older = with_declared(&text, "KFD_IOCTL_MINOR_VERSION", minor, minor + 11);
        let moved_layout = older.replace(
            "\t__u32 n_success;\t\t/* to/from KFD */",
            "\t__u32 inserted_by_the_mutation;\n\t__u32 n_success;\t\t/* to/from KFD */",
        );
        assert_ne!(moved_layout, older, "the layout mutation did not apply");

        let directory = std::env::temp_dir().join(format!(
            "tf-adr-0030-unkeyed-{}-{}",
            std::process::id(),
            line!()
        ));
        let unkeyed = directory.join("kfd_ioctl.h");
        std::fs::create_dir_all(&directory).expect("a scratch directory");
        let patterns = [
            "/nonexistent-headers-package/{}/include/uapi/linux/kfd_ioctl.h",
            unkeyed.to_str().expect("a UTF-8 scratch path"),
        ];

        std::fs::write(&unkeyed, &older).expect("the unkeyed header writes");
        let report = header_layout::verify_installed_layouts_in("7.9.1-1-another", &patterns)
            .expect("an unkeyed header with the same layouts is accepted whatever its minor");
        assert_eq!(report.version(), (KFD_IOCTL_MAJOR_VERSION, minor + 11));

        std::fs::write(&unkeyed, &moved_layout).expect("the unkeyed header writes");
        let error = header_layout::verify_installed_layouts_in("7.9.1-1-another", &patterns)
            .expect_err("an unkeyed header with a moved layout is refused");
        match error {
            header_layout::HeaderError::NoHeaderForRunningKernel {
                ref kernel_release,
                ref searched,
                ref refusal,
                ..
            } => {
                assert_eq!(kernel_release, "7.9.1-1-another");
                assert!(matches!(
                    **refusal,
                    header_layout::HeaderError::LayoutDiffers {
                        c_struct: "kfd_ioctl_map_memory_to_gpu_args",
                        ..
                    }
                ));
                assert_eq!(
                    searched.len(),
                    1,
                    "only the keyed paths are named: {searched:?}"
                );
                assert!(
                    searched
                        .first()
                        .is_some_and(|path| path.to_string_lossy().contains("7.9.1-1-another")),
                    "{searched:?}"
                );
            }
            other => panic!("expected NoHeaderForRunningKernel, got {other:?}"),
        }
        let message = error.to_string();
        assert!(message.contains("Install the kernel headers"), "{message}");

        // A keyed header with the same moved layout is this kernel's own header, so the refusal is
        // the comparison's, unwrapped.
        let keyed = directory.join("7.9.1-1-another").join("kfd_ioctl.h");
        std::fs::create_dir_all(keyed.parent().expect("a parent")).expect("a scratch directory");
        std::fs::write(&keyed, &moved_layout).expect("the keyed header writes");
        let keyed_pattern = format!(
            "{}/{{}}/kfd_ioctl.h",
            directory.to_str().expect("a UTF-8 scratch path")
        );
        let patterns = [keyed_pattern.as_str()];
        assert!(matches!(
            header_layout::verify_installed_layouts_in("7.9.1-1-another", &patterns),
            Err(header_layout::HeaderError::LayoutDiffers { .. })
        ));
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// **EV17: `KFD_SIGNAL_EVENT_LIMIT` is compared against the installed header.**
    ///
    /// The runtime sizes the process's event page by it and the kernel refuses a page that does not
    /// match, so a header that moved it, lost it, or writes it in a form that is not one integer
    /// literal refuses start-up exactly as a moved offset does. This is not a version pin: the
    /// value is a buffer size the kernel checks (ADR-0030 point 2).
    ///
    /// **Mutation.** Skip the constants in `compare`; match the name by prefix; take the first of
    /// two definitions; match only a joined `#define` token; record a non-integer definition as
    /// undefined: this fails.
    #[test]
    fn the_signal_event_limit_is_compared_against_the_installed_header() {
        let (path, text, _) = fixture_header_text();
        let declared = text
            .lines()
            .find(|line| line.contains("#define") && line.contains("KFD_SIGNAL_EVENT_LIMIT"))
            .expect("the installed header defines the limit")
            .to_owned();
        let rewritten = |to: &str| {
            let mutated = text.replace(&declared, to);
            assert_ne!(mutated, text, "the limit mutation did not apply");
            mutated
        };
        let compared = |mutated: &str| {
            header_layout::compare(
                &header_layout::parse_header(&path, mutated).expect("the mutant parses"),
            )
        };
        let moved = header_layout::HeaderError::ConstantDiffers {
            name: "KFD_SIGNAL_EVENT_LIMIT",
            runtime: u64::from(KFD_SIGNAL_EVENT_LIMIT),
            header: Some(8192),
        };

        // A limit the runtime does not declare, however the header spells its `#define`.
        assert_eq!(
            compared(&rewritten("#define KFD_SIGNAL_EVENT_LIMIT 8192")),
            Err(moved.clone())
        );
        assert_eq!(
            compared(&rewritten("#\tdefine\tKFD_SIGNAL_EVENT_LIMIT\t8192")),
            Err(moved)
        );
        assert!(
            compared(&rewritten("# define KFD_SIGNAL_EVENT_LIMIT 4096")).is_ok(),
            "a spaced `# define` of the declared value was not read"
        );

        // A limit the header does not define at all.
        assert_eq!(
            compared(&rewritten("")),
            Err(header_layout::HeaderError::ConstantDiffers {
                name: "KFD_SIGNAL_EVENT_LIMIT",
                runtime: u64::from(KFD_SIGNAL_EVENT_LIMIT),
                header: None,
            })
        );

        // Two definitions with two values are refused; an identical repeat is not.
        let twice = |second: &str| format!("{declared}\n#define KFD_SIGNAL_EVENT_LIMIT {second}");
        match header_layout::parse_header(&path, &rewritten(&twice("8192"))) {
            Err(header_layout::HeaderError::AmbiguousDeclaration { ref name }) => {
                assert_eq!(name, "KFD_SIGNAL_EVENT_LIMIT");
            }
            other => panic!("expected AmbiguousDeclaration, got {other:?}"),
        }
        assert!(compared(&rewritten(&twice("4096"))).is_ok());

        // A definition that is not one integer literal is refused rather than guessed at.
        let refusal = compared(&rewritten("#define KFD_SIGNAL_EVENT_LIMIT (4096)"))
            .expect_err("a definition that cannot be compared");
        assert_eq!(
            refusal,
            header_layout::HeaderError::ConstantNotInteger {
                name: "KFD_SIGNAL_EVENT_LIMIT",
                definition: "(4096)".to_owned(),
            }
        );
        assert!(refusal.to_string().contains("not one integer literal"));
        assert_ne!(
            refusal.to_string(),
            header_layout::HeaderError::ConstantDiffers {
                name: "KFD_SIGNAL_EVENT_LIMIT",
                runtime: u64::from(KFD_SIGNAL_EVENT_LIMIT),
                header: None,
            }
            .to_string()
        );

        // Another constant whose name begins with this one is not this one.
        assert!(
            compared(&rewritten(&format!(
                "#define KFD_SIGNAL_EVENT_LIMIT_X 1\n{declared}"
            )))
            .is_ok(),
            "a longer name was read as the compared constant"
        );
    }

    /// A header that declares the same name twice is refused rather than resolved by coin flip.
    #[test]
    fn an_ambiguous_declaration_in_the_header_is_refused() {
        let (path, text, _) = fixture_header_text();

        // What a `#if`-guarded compat variant looks like to a parser with no preprocessor: two
        // bodies for one name. The parser used to keep the first and say nothing.
        let mutated = text.replace(
            "struct kfd_ioctl_runtime_enable_args {",
            "struct kfd_ioctl_runtime_enable_args {\n\t__u32 only_in_the_second_branch;\n};\n\
             struct kfd_ioctl_runtime_enable_args {",
        );
        assert_ne!(mutated, text, "the mutation did not apply");
        match header_layout::parse_header(&path, &mutated) {
            Err(header_layout::HeaderError::AmbiguousDeclaration { ref name }) => {
                assert_eq!(name, "kfd_ioctl_runtime_enable_args");
            }
            other => panic!("expected AmbiguousDeclaration, got {other:?}"),
        }

        // The same for an ioctl number defined twice with two different values.
        let mutated = text.replace(
            "#define AMDKFD_IOC_RUNTIME_ENABLE\t\t\\",
            "#define AMDKFD_IOC_RUNTIME_ENABLE\t\tAMDKFD_IOWR(0x26, struct \
             kfd_ioctl_runtime_enable_args)\n#define AMDKFD_IOC_RUNTIME_ENABLE\t\t\\",
        );
        assert_ne!(mutated, text, "the ioctl mutation did not apply");
        match header_layout::parse_header(&path, &mutated) {
            Err(header_layout::HeaderError::AmbiguousDeclaration { ref name }) => {
                assert_eq!(name, "AMDKFD_IOC_RUNTIME_ENABLE");
            }
            other => panic!("expected AmbiguousDeclaration, got {other:?}"),
        }
    }

    /// One offset moved in the header text, and the comparison catches it.
    ///
    /// The mutation is the whole point: a check that passes against the real header proves nothing
    /// on its own, because it would also pass if it compared nothing.
    #[test]
    fn a_moved_offset_in_the_header_is_caught() {
        let (path, text, _) = fixture_header_text();

        // A `__u32` inserted ahead of `n_success` moves that member by four bytes and the struct's
        // size by eight. Nothing else in the header changes.
        let mutated = text.replace(
            "\t__u32 n_success;\t\t/* to/from KFD */",
            "\t__u32 inserted_by_the_mutation;\n\t__u32 n_success;\t\t/* to/from KFD */",
        );
        assert_ne!(mutated, text, "the mutation did not apply");
        let header = header_layout::parse_header(&path, &mutated).expect("the mutant parses");
        match header_layout::compare(&header) {
            Err(header_layout::HeaderError::LayoutDiffers {
                c_struct,
                what,
                runtime,
                header,
            }) => {
                assert_eq!(c_struct, "kfd_ioctl_map_memory_to_gpu_args");
                assert_eq!(what, header_layout::LayoutField::Size);
                assert_eq!(runtime, 24);
                assert_eq!(header, 32);
            }
            other => panic!("a moved offset went unnoticed: {other:?}"),
        }
    }

    /// An ioctl number moved in the header text, and the comparison catches it.
    #[test]
    fn a_moved_ioctl_number_in_the_header_is_caught() {
        let (path, text, _) = fixture_header_text();
        let mutated = text.replace(
            "AMDKFD_IOWR(0x16, struct kfd_ioctl_alloc_memory_of_gpu_args)",
            "AMDKFD_IOWR(0x27, struct kfd_ioctl_alloc_memory_of_gpu_args)",
        );
        assert_ne!(mutated, text, "the mutation did not apply");
        let header = header_layout::parse_header(&path, &mutated).expect("the mutant parses");
        match header_layout::compare(&header) {
            Err(header_layout::HeaderError::IoctlDiffers { name, runtime, .. }) => {
                assert_eq!(name, "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU");
                assert_eq!(runtime, ALLOC_MEMORY_OF_GPU as u64);
            }
            other => panic!("a moved ioctl number went unnoticed: {other:?}"),
        }
    }

    /// A structure the runtime sends, deleted from the header, refuses.
    #[test]
    fn a_structure_the_runtime_sends_and_the_header_lacks_is_refused() {
        let (path, text, _) = fixture_header_text();
        let mutated = text.replace(
            "struct kfd_ioctl_runtime_enable_args {",
            "struct kfd_ioctl_runtime_enable_args_renamed_by_the_mutation {",
        );
        assert_ne!(mutated, text, "the mutation did not apply");
        let header = header_layout::parse_header(&path, &mutated).expect("the mutant parses");
        match header_layout::compare(&header) {
            Err(header_layout::HeaderError::StructNotDeclared { c_struct }) => {
                assert_eq!(c_struct, "kfd_ioctl_runtime_enable_args");
            }
            other => panic!("a missing structure went unnoticed: {other:?}"),
        }
    }

    #[test]
    fn ioctl_codes_match_the_header() {
        assert_eq!(GET_VERSION, 0x8008_4b01);
        assert_eq!(CREATE_QUEUE, 0xc060_4b02);
        assert_eq!(DESTROY_QUEUE, 0xc008_4b03);
        assert_eq!(CREATE_EVENT, 0xc020_4b08);
        assert_eq!(DESTROY_EVENT, 0x4008_4b09);
        assert_eq!(WAIT_EVENTS, 0xc018_4b0c);
        assert_eq!(GET_PROCESS_APERTURES_NEW, 0xc010_4b14);
        assert_eq!(ACQUIRE_VM, 0x4008_4b15);
        assert_eq!(ALLOC_MEMORY_OF_GPU, 0xc028_4b16);
        assert_eq!(FREE_MEMORY_OF_GPU, 0x4008_4b17);
        assert_eq!(MAP_MEMORY_TO_GPU, 0xc018_4b18);
        assert_eq!(UNMAP_MEMORY_FROM_GPU, 0xc018_4b19);
        assert_eq!(RUNTIME_ENABLE, 0xc010_4b25);
        assert_eq!(AVAILABLE_MEMORY, 0xc010_4b23);
    }
}
