// =============================================================================
// File: descriptor.rs
// Description: Kernel descriptor, kernarg layout, launch configuration and the module image that
//              pass between the emitter and the driver (ADR-0059, "Kernel interface"). Types only.
// Example: descriptor.fingerprint()
// =============================================================================

use sha2::{Digest, Sha256};

use super::target::Target;

/// The version of the driver's fixed JIT option set. It enters the fingerprint, so a changed option
/// set can never reuse a cached module. Driver and JIT versions are provenance only (ADR-0030) and
/// never enter it.
pub const JIT_OPTIONS_VERSION: u32 = 1;

/// The type of one kernel parameter. Every kind but a map is naturally aligned to its own size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgKind {
    U32,
    F32,
    U64,
    /// A device pointer (`u64` in the parameter space).
    Ptr,
    /// A tensor map (`CUtensorMap`), 128 bytes that a kernel reads where the launch put them.
    Map,
}

impl ArgKind {
    #[must_use]
    pub const fn size(self) -> u32 {
        match self {
            Self::U32 | Self::F32 => 4,
            Self::U64 | Self::Ptr => 8,
            Self::Map => 128,
        }
    }

    /// Its alignment in the parameter space.
    #[must_use]
    pub const fn align(self) -> u32 {
        match self {
            Self::Map => 64,
            _ => self.size(),
        }
    }

    /// The PTX parameter type.
    #[must_use]
    pub const fn ptx_type(self) -> &'static str {
        match self {
            Self::U32 => ".u32",
            Self::F32 => ".f32",
            Self::U64 | Self::Ptr => ".u64",
            Self::Map => ".align 64 .b8",
        }
    }

    const fn code(self) -> u8 {
        match self {
            Self::U32 => 1,
            Self::F32 => 2,
            Self::U64 => 3,
            Self::Ptr => 4,
            Self::Map => 5,
        }
    }
}

/// One named kernarg, in declaration order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernArg {
    pub name: String,
    pub kind: ArgKind,
}

/// The bounds a kernel is written for. The driver refuses a load whose reported figures exceed them
/// (they are bounds, never JIT options) and a launch that exceeds the launch ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelBounds {
    /// The `.maxntid` the kernel is written for (threads per block).
    pub max_threads: u32,
    pub static_shared_bytes: u32,
    pub max_dynamic_shared_bytes: u32,
    /// Per-thread local memory (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`) the load may report; zero means
    /// no spill at all.
    pub max_local_bytes: u32,
    /// Registers per thread (`CU_FUNC_ATTRIBUTE_NUM_REGS`) the load may report, when bounded.
    pub max_registers: Option<u32>,
    /// The one block shape the kernel is written for, when it depends on it (a kernel that runs a
    /// warp-wide `mma` and indexes by `tid.x` is wrong in any other shape).
    pub exact_block: Option<[u32; 3]>,
}

/// What the driver needs to load and launch one kernel, and nothing else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxKernelDescriptor {
    /// The `.entry` symbol.
    pub name: String,
    pub target: Target,
    pub args: Vec<KernArg>,
    pub bounds: KernelBounds,
    image_sha256: [u8; 32],
}

impl PtxKernelDescriptor {
    /// Builds a descriptor for `image`; the image's SHA-256 is taken here.
    #[must_use]
    pub fn new(
        name: String,
        target: Target,
        args: Vec<KernArg>,
        bounds: KernelBounds,
        image: &ModuleImage,
    ) -> Self {
        Self {
            name,
            target,
            args,
            bounds,
            image_sha256: Sha256::digest(image.text().as_bytes()).into(),
        }
    }

    /// Byte offset of every kernarg and the total size, each field at its own alignment.
    #[must_use]
    pub fn layout(&self) -> (Vec<u32>, u32) {
        let mut offsets = Vec::with_capacity(self.args.len());
        let mut at = 0u32;
        for arg in &self.args {
            let size = arg.kind.size();
            at = at.next_multiple_of(arg.kind.align());
            offsets.push(at);
            at += size;
        }
        (offsets, at)
    }

    /// SHA-256 over the canonical bytes of (image, target, kernarg layout, shared sizes,
    /// maxntid). Every field is length-prefixed (`u64` little-endian) behind a domain tag.
    #[must_use]
    pub fn fingerprint(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"tenta-nvidia-kernel/v1\0");
        field(&mut h, &self.image_sha256);
        field(&mut h, self.target.name().as_bytes());
        field(&mut h, self.name.as_bytes());
        h.update((self.args.len() as u64).to_le_bytes());
        for arg in &self.args {
            h.update([arg.kind.code()]);
            field(&mut h, arg.name.as_bytes());
        }
        let b = &self.bounds;
        h.update(b.static_shared_bytes.to_le_bytes());
        h.update(b.max_dynamic_shared_bytes.to_le_bytes());
        h.update(b.max_threads.to_le_bytes());
        h.update(b.max_local_bytes.to_le_bytes());
        match b.max_registers {
            None => h.update([0u8]),
            Some(n) => {
                h.update([1u8]);
                h.update(n.to_le_bytes());
            }
        }
        match b.exact_block {
            None => h.update([0u8]),
            Some(block) => {
                h.update([1u8]);
                for extent in block {
                    h.update(extent.to_le_bytes());
                }
            }
        }
        h.update(JIT_OPTIONS_VERSION.to_le_bytes());
        h.finalize().into()
    }

    /// The fingerprint as 64 lowercase hex digits.
    #[must_use]
    pub fn fingerprint_hex(&self) -> String {
        self.fingerprint()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

fn field(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// The PTX text of one module, as `cuModuleLoadDataEx` takes it: a NUL-terminated byte string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleImage {
    text: String,
}

impl ModuleImage {
    #[must_use]
    pub fn new(text: String) -> Self {
        Self { text }
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The text followed by one NUL byte.
    #[must_use]
    pub fn to_nul_terminated(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.text.len() + 1);
        bytes.extend_from_slice(self.text.as_bytes());
        bytes.push(0);
        bytes
    }
}

/// Grid, block, dynamic shared bytes: the part of a launch the driver does not derive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchConfig {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared_bytes: u32,
}

/// Why a launch was refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchRefusal {
    ZeroDimension,
    BlockExceedsMaxThreads {
        threads: u64,
        max: u32,
    },
    DynamicSharedExceedsMax {
        bytes: u32,
        max: u32,
    },
    KernargSizeMismatch {
        given: u32,
        expected: u32,
    },
    /// The kernel is written for one block shape and the launch names another.
    BlockShapeMismatch {
        given: [u32; 3],
        expected: [u32; 3],
    },
    /// A grid or block extent above what any CUDA device accepts (grid 2^31-1, 65,535, 65,535;
    /// block 1,024, 1,024, 64).
    OverHardwareLimit,
}

const GRID_LIMIT: [u32; 3] = [i32::MAX as u32, 65_535, 65_535];
const BLOCK_LIMIT: [u32; 3] = [1024, 1024, 64];

impl LaunchConfig {
    /// Checks the launch against the descriptor; `kernarg_bytes` is the packed argument size.
    ///
    /// # Errors
    /// The first violated bound, as a [`LaunchRefusal`].
    pub fn check(&self, d: &PtxKernelDescriptor, kernarg_bytes: u32) -> Result<(), LaunchRefusal> {
        if self.grid.iter().chain(&self.block).any(|&v| v == 0) {
            return Err(LaunchRefusal::ZeroDimension);
        }
        let over = |v: [u32; 3], limit: [u32; 3]| v.iter().zip(limit).any(|(&a, l)| a > l);
        if over(self.grid, GRID_LIMIT) || over(self.block, BLOCK_LIMIT) {
            return Err(LaunchRefusal::OverHardwareLimit);
        }
        if let Some(expected) = d.bounds.exact_block
            && self.block != expected
        {
            return Err(LaunchRefusal::BlockShapeMismatch {
                given: self.block,
                expected,
            });
        }
        let threads: u64 = self.block.iter().map(|&v| u64::from(v)).product();
        if threads > u64::from(d.bounds.max_threads) {
            return Err(LaunchRefusal::BlockExceedsMaxThreads {
                threads,
                max: d.bounds.max_threads,
            });
        }
        if self.dynamic_shared_bytes > d.bounds.max_dynamic_shared_bytes {
            return Err(LaunchRefusal::DynamicSharedExceedsMax {
                bytes: self.dynamic_shared_bytes,
                max: d.bounds.max_dynamic_shared_bytes,
            });
        }
        let expected = d.layout().1;
        if kernarg_bytes != expected {
            return Err(LaunchRefusal::KernargSizeMismatch {
                given: kernarg_bytes,
                expected,
            });
        }
        Ok(())
    }
}
