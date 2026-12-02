// =============================================================================
// File: lib.rs
// Description: The one reviewed unsafe boundary for CPU SIMD and the bounded CPU worker pool, shared by the JPEG decoder and the CPU graph kernels (TF-P02-092 CG0).
// Example: let sum = Isa::detect().dispatch(AddKernel { a, b, out });
// =============================================================================
#![deny(
    unsafe_op_in_unsafe_fn,
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block
)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **Why this crate exists.** Two consumers need explicit SIMD and intra-request threads: the CPU
//! graph kernels (TF-P02-092) and the project-owned JPEG decoder (TF-P02-080 image path, slice B).
//! Both stay `#![forbid(unsafe_code)]` (or `deny`). Every `unsafe` they would otherwise need lives
//! here, once, under one review: the entry into `#[target_feature]` code, the pointer-taking
//! vector loads and stores, the pool's scoped lifetime erasure, the thread-affinity system calls
//! and the ownership of a zeroed allocation ([`memory`]). The readiness packets are
//! `evidence/TF-P02-080/cpu-graph-perf-readiness-20261012/README.md` §6 and
//! `evidence/TF-P02-080/cpu-image-perf-readiness-20261012/README.md` §5.2/§5.5.
//!
//! **Dispatch.** [`Isa::detect`] reads the CPU's features once. A consumer writes a
//! [`SimdKernel`]: a mandatory scalar body and optional per-ISA bodies that receive a token
//! ([`Avx2`], [`Avx512`], [`Neon`]). A token is a zero-sized proof that the feature was detected:
//! it has a private field, so only this crate can construct one, and only after detection.
//! [`Isa::dispatch`] calls the body for the best level through a `#[target_feature]` entry owned by
//! this crate, so the consumer's body — `#[inline(always)]`, as the trait asks — is compiled with
//! the feature enabled. Inside it the consumer uses the token's safe lane types ([`x86`]).
//!
//! **Why not a table of `unsafe fn` pointers.** A safe `#[target_feature]` function coerces to an
//! `unsafe fn` pointer, and the readiness packet proposed a table of them. The pointer type cannot
//! prove the function's only precondition is the feature: `ManuallyDrop::drop` is an
//! `unsafe fn(&mut ManuallyDrop<T>)`, and a safe dispatcher calling an arbitrary pointer of that
//! shape would let safe code double-drop. A trait whose bodies are safe Rust closes that hole: the
//! one `unsafe` per level is the call into this crate's own entry, whose only precondition is the
//! feature the token proves.
//!
//! **Bit-exact consumers and FMA.** The [`SimdKernel`] AVX2 entry enables `avx2` only, never
//! `fma`, and no lane operator fuses. Rust never contracts `a * b + c` on its own, so a kernel
//! written as `mul` then `add` keeps both roundings at every level. (`avx512f` implies `fma` in
//! LLVM's feature tree; that changes which instructions are legal, not what `mul` and `add` emit.)
//! A kernel whose contract is a tolerance rather than bits (the CPU vision tower) is a
//! [`FusedKernel`] instead: [`Isa::dispatch_fused`] gives its AVX2 body an [`Avx2Fma`] token (AVX2
//! and FMA3 detected) and its AVX-512 body the [`Avx512`] token, and it calls the fused
//! multiply-add by name (`F32x16::fused_mul_add`, `Avx2Fma::f32x8_fused_mul_add`).
//!
//! **Threads.** [`pool::WorkerPool`] is the bounded shared pool: workers created once, sized to
//! the physical cores this process may use, at most [`pool::MAX_PARTICIPANTS`] participants per
//! request (the caller included), grants from one L3 domain when the topology is known, shrinking
//! to the caller alone under load, a short spin then a park, panics carried back to the caller,
//! no allocation per lease or run, and per-participant scratch the caller funds.
//!
//! **Disjoint output cells.** [`bands::PlaneSplit`] lets the tasks of one step write one output
//! buffer concurrently: a tensor of equal planes cut into plane blocks × in-plane bands, each cell
//! handed out once, with no allocation (TF-P02-092 CG2). [`columns::ColumnSplit`] does it for a
//! row-major output whose tasks each own a column range of every row (the integer products'
//! tiles), each range claimed once and refused where it meets another.

pub mod bands;
pub mod columns;
#[cfg(target_arch = "x86_64")]
pub mod cpuid_cache;
pub mod isa;
pub mod memory;
pub mod pool;
mod scratch;
pub mod topology;
pub mod x86;
pub mod x86_pixel;
pub mod x86_w4a8;

mod affinity;
#[cfg(windows)]
mod win32;

#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(target_arch = "aarch64")]
pub mod neon_pixel;
#[cfg(target_arch = "aarch64")]
pub mod neon_w4a8;

pub use affinity::FastCoreTurn;
pub use bands::{Cell, Grid, GridError, PlaneSplit};
pub use columns::{ColumnError, ColumnSplit, Columns};
pub use isa::{
    Avx2, Avx2F16c, Avx2Fma, Avx512, Avx512Vnni, CpuFeatures, FusedKernel, Isa, LEVEL_CAP_FLAG,
    Neon, NeonDot, NeonMm, SimdKernel, SimdLevel, cap_level,
};
pub use pool::{
    LOAD_SIGNAL_FLAG, Lease, MAX_SPANNING_PARTICIPANTS, PARTICIPANTS_CAP_FLAG, PoolConfig,
    PoolStats, ScratchShortfall, WorkerPool, cap_participants, load_signal,
};

#[cfg(test)]
mod guard_tests;
