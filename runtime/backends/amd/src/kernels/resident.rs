// =============================================================================
// File: resident.rs
// Description: A quantized weight plane made resident in the arena: where it starts, how wide it is, how it is encoded, and what it occupies. One description for both model families, because a plane is a plane whichever plan builder dispatches a product over it.
// Example: if a.follows(b) { /* two products over adjacent bytes are one product */ }
// =============================================================================

//! **This was two types until `TF-P02-055` step five.**
//!
//! The dense engine carried `ResidentProjection` — offset, rows, columns and a boolean saying
//! whether the encoding was `Q6_K` — and the mixed engine carried `Plane`, which says the same
//! things and three more: where the scale plane is for `Q8_0`, how many thirty-two row groups a
//! single-token product has to answer, and what the plane occupies in the arena. The extra three
//! are facts about every plane; one family simply had no use for them yet.
//!
//! What the two types cost was not the duplication. It was that **the adjacency rule was written
//! three times** — two products whose bytes end and begin at the same offset, over the same width,
//! in the same encoding, are one product of twice the rows and one launch instead of two. Each
//! copy tested it slightly differently, and no reader could see they were the same rule.

use super::qwen::{
    GEMM_NVFP4_BLOCK_BYTES, GEMM_Q4_BLOCK_BYTES, GEMM_Q5_BLOCK_BYTES, GEMM_Q6_BLOCK_BYTES,
};
// **The plane itself lives in `tenta-schedule`** (TF-P02-077, B1 slice S5); this backend keeps its
// strides and the row-major constructor at them.
pub use tenta_schedule::plane::{Kind, Plane};

pub const Q8_BLOCK: usize = 34;

/// Thirty-two-element `Q8_0` blocks in one two-hundred-and-fifty-six-element step, which is what a
/// super-block of the k-quants covers and what the weight accounting counts by.
pub const Q8_BLOCKS_PER_STEP: usize = 8;

/// The interleaved step: eight scales then the two hundred and fifty-six bytes they scale.
pub const Q8_STEP_BYTES: usize = 16 + 256;

/// Rows of a group hold their steps together: the whole group's step sits in one run, so a
/// workgroup reads a single long stream rather than eight short ones a row stride apart. The same
/// weight stream measured `450 GB/s` through twenty-step rows and `620 GB/s` through eighty-step
/// ones, which is the difference between a short run and a long one and nothing else.
pub const INTERLEAVE: usize = 32;

pub fn interleaved(row: usize, step: usize, steps: usize, block_bytes: usize) -> usize {
    (row / INTERLEAVE) * steps * INTERLEAVE * block_bytes
        + step * INTERLEAVE * block_bytes
        + (row % INTERLEAVE) * block_bytes
}

/// **The stride this backend's matrix kernels read one super-block of `kind` at.** What the
/// `Plane` method of the same name answered before the plane moved to `tenta-schedule`; a plane
/// read from a manifest is admitted against it.
#[must_use]
pub const fn kernel_block_bytes(kind: Kind) -> usize {
    match kind {
        Kind::Q4 | Kind::Q40 => GEMM_Q4_BLOCK_BYTES,
        Kind::F16 => 512,
        Kind::Q5 => GEMM_Q5_BLOCK_BYTES,
        Kind::Q6 => GEMM_Q6_BLOCK_BYTES,
        Kind::Q8 => Q8_BLOCK * Q8_BLOCKS_PER_STEP,
        Kind::Nvfp4 => GEMM_NVFP4_BLOCK_BYTES,
        Kind::Mxfp4 => super::qwen::GEMM_MXFP4_BLOCK_BYTES,
        Kind::Bf16 => super::qwen::GEMM_BF16_BLOCK_BYTES,
        // An FP8 plane's step is a row's 256 codes (the row scales follow the codes).
        Kind::Fp8 => super::fp8_channel::RECORD_STEP_BYTES,
        // An affine plane's block is its setting's 128-column step: what the products read.
        Kind::Affine(layout) => layout.step_bytes(),
    }
}

/// **A plane packed row after row, at this backend's stride for `kind`** ([`Plane::row_major`]).
#[must_use]
pub fn row_major(offset: u64, rows: usize, columns: usize, kind: Kind) -> Plane {
    Plane::row_major(offset, rows, columns, kind, kernel_block_bytes(kind))
}

#[cfg(test)]
mod tests {
    use super::{Kind, kernel_block_bytes, row_major};

    /// The free `row_major` is the neutral one at this backend's stride.
    #[test]
    fn row_major_takes_the_kernel_stride() {
        for kind in [Kind::Q4, Kind::Q5, Kind::Q6, Kind::Q8, Kind::Nvfp4] {
            let plane = row_major(0, 32, 512, kind);
            assert_eq!(plane.block_bytes, kernel_block_bytes(kind));
            assert_eq!(plane.bytes, 32 * 2 * kernel_block_bytes(kind));
        }
    }
}
