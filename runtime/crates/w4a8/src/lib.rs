// =============================================================================
// File: lib.rs
// Description: The W4A8 int8 expert product (ADR-0050 amendment of 2026-11-12, definition version 1) on the CPU: MXFP4 weights in the `mxfp4-unit-r16` layout times Q8B32 int8 activations, exact integer block sums and one fixed f32 order, bit-equal on every device; the scalar definition, the AVX-512 VNNI, AVX-512, AVX2 and NEON kernels, the SiLU and one expert.
// Example: let y = expert(Isa::detect(), &unit, &x.rows(0..n), &mut scratch, &mut out)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **What this crate is.** The one CPU kernel crate of the W4A8 expert product (TF-P02-138,
//! ADR-0068 §6.2): the CPU backend serving Qwen3.8-Flash-Next and every GPU backend's host miss
//! road compute an expert the card does not hold with it, and the card's own kernels are held to
//! the same bits (the goldens in `tests/fixtures`). The product is a function whose every step is
//! written down in `decisions/ADR-0050-amendment-2026-11-12-w4a8-int8-expert-product.md`:
//!
//! - **weights** ([`layout`]): MXFP4, `w = ±2·E2M1` an integer in `-12..=12`, one E8M0 byte `e`
//!   a block of 32, `s = 2^(e − 128)`; `e = 255` is refused when a plane is admitted;
//! - **activations** ([`activation`]): `Q8B32`, int8 codes in `-127..=127` under one binary32 scale
//!   a block of 32;
//! - **product** ([`product`]): the block integer `I = Σ w·q`, exact in `i32` in any order, then
//!   `p = f32(f32(I) · f32(d · s))`, the blocks summed in eight canonical pieces in ascending order
//!   and the pieces by a balanced tree;
//! - **SiLU** ([`silu`]): `g / (1 + 2^t)` with the five-FMA `2^f` polynomial of ABI 45's sampled
//!   pick;
//! - **expert** ([`expert`]): `y = Down(Q8B32(silu(Gate·x) ⊙ Up·x))`.
//!
//! **The definition and the kernels.** [`definition`] is the plain scalar statement of the text on
//! canonical inputs (one code a byte, one scale byte a block, row-major). The kernels read the
//! resident layout and are dispatched by [`tenta_cpu_simd::Isa`] at run time (no switch): AVX-512
//! with VNNI (`VPDPBUSD`), AVX-512 without it and AVX2 (`VPMADDUBSW` + `VPMADDWD`), NEON with the
//! dot product (`SDOT`), and a scalar body for everything else. Every kernel is held, bit for bit,
//! to the definition and to the independent reference in `tenta-reference` (ADR-0002) by the
//! permanent tests in `tests/`; a row's bits are the same alone and in a batch of any size.
//!
//! **Why the integer sum may use any instruction.** `|w| ≤ 12` and `|q| ≤ 127` (`128` for a code
//! another producer wrote), so a block's integer is at most `32 · 12 · 128 = 49,152` in magnitude:
//! exact in `i32` whatever the grouping. The unsigned-by-signed instructions read the weight plus
//! 12 (a byte in `0..=24`) and subtract `12 · Σ q`, which [`activation::QuantizedRows`] keeps a
//! block; the 16-bit pairs of `VPMADDUBSW` are at most `2 · 24 · 128 = 6,144`, so they never
//! saturate. Everything after the integer is one fixed sequence of correctly rounded binary32
//! operations, computed the same way by every kernel.

pub mod activation;
pub mod definition;
pub mod expert;
pub mod fixture;
pub mod layout;
pub mod product;
pub mod silu;

pub use activation::{ActivationRows, QuantizedRows, quantize_row};
pub use expert::{Expert, ExpertScratch, ExpertShape, expert, expert_on};
pub use layout::{Mxfp4Plane, pack_plane, plane_bytes, unit_bytes, unpack_plane};
pub use product::{KernelPath, product, product_groups, product_on};
pub use silu::gated_silu;

/// Elements under one weight scale and one activation scale.
pub const BLOCK_LEN: usize = 32;

/// The definition version this crate computes (the role's `parameters[1]`).
pub const DEFINITION_VERSION: u32 = 1;

/// The canonical quiet NaN every NaN this definition produces carries (§2).
pub const CANONICAL_NAN: u32 = 0x7fc0_0000;

/// Why a plane, an activation or a call was refused. Nothing is written when a call is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum W4a8Error {
    /// A contraction width that is zero or not a multiple of 32 (§10 "Refusals").
    Columns {
        /// The width given.
        columns: usize,
    },
    /// A matrix or a batch with no row.
    NoRows,
    /// An E8M0 byte 255 (the E8M0 NaN), refused at load by name (§3).
    NanScale {
        /// The row of the plane.
        row: usize,
        /// The block of the row.
        block: usize,
    },
    /// A buffer of the wrong length.
    Length {
        /// What the buffer is.
        what: &'static str,
        /// Its length.
        got: usize,
        /// The length the call needs.
        needed: usize,
    },
    /// Shapes that do not fit together (an activation width against a plane's, an expert's planes).
    Shape {
        /// What disagrees.
        what: &'static str,
    },
    /// A size past `usize`.
    Overflow,
    /// The calling thread's floating-point mode flushes subnormals to zero (x86 MXCSR FTZ or DAZ,
    /// aarch64 FPCR FZ): the definition's operations are IEEE binary32 with subnormals (§2), so the
    /// call is refused before anything is written, never fixed up.
    FlushingFloatMode,
}

impl std::fmt::Display for W4a8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            W4a8Error::Columns { columns } => {
                write!(
                    f,
                    "w4a8: a contraction of {columns} columns (a nonzero multiple of 32 is required)"
                )
            }
            W4a8Error::NoRows => write!(f, "w4a8: no rows"),
            W4a8Error::NanScale { row, block } => {
                write!(
                    f,
                    "w4a8: E8M0 byte 255 (NaN) at row {row}, block {block}, refused at load"
                )
            }
            W4a8Error::Length { what, got, needed } => {
                write!(f, "w4a8: {what} holds {got} elements, {needed} needed")
            }
            W4a8Error::Shape { what } => write!(f, "w4a8: {what}"),
            W4a8Error::Overflow => write!(f, "w4a8: a size past the address space"),
            W4a8Error::FlushingFloatMode => write!(
                f,
                "w4a8: this thread's floating-point mode flushes subnormals to zero (MXCSR FTZ/DAZ \
                 or FPCR FZ); the definition needs IEEE subnormals, refused"
            ),
        }
    }
}

impl std::error::Error for W4a8Error {}

/// **The known-answer probe of the calling thread's floating-point mode**, run by every entry before
/// it writes: `2^-126 · 0.5` must be the subnormal `2^-127` (a mode that flushes results, FTZ/FZ,
/// answers zero) and `2^-127 · 2` the normal `2^-126` (a mode that flushes operands, DAZ, answers
/// zero). The operands pass through [`std::hint::black_box`], so the products are computed on this
/// thread under its mode, the same mode the kernels' scalar and vector float operations run under
/// (a subnormal scale `s = 2^-127` is E8M0 byte 1).
///
/// # Errors
///
/// [`W4a8Error::FlushingFloatMode`] where either product is not IEEE's.
pub fn check_float_mode() -> Result<(), W4a8Error> {
    let normal = std::hint::black_box(f32::from_bits(0x0080_0000));
    let subnormal = std::hint::black_box(f32::from_bits(0x0040_0000));
    let flushed_result = (normal * std::hint::black_box(0.5)).to_bits() != 0x0040_0000;
    let flushed_operand = (subnormal * std::hint::black_box(2.0)).to_bits() != 0x0080_0000;
    if flushed_result || flushed_operand {
        return Err(W4a8Error::FlushingFloatMode);
    }
    Ok(())
}

/// The checked width in blocks of a contraction of `columns`.
pub(crate) fn blocks_of(columns: usize) -> Result<usize, W4a8Error> {
    if columns == 0 || !columns.is_multiple_of(BLOCK_LEN) {
        return Err(W4a8Error::Columns { columns });
    }
    Ok(columns / BLOCK_LEN)
}
