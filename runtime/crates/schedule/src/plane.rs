// =============================================================================
// File: plane.rs
// Description: A quantized weight plane made resident in an arena — where it starts, how wide it
//              is, how it is encoded, the stride of its super-blocks and what it occupies — and the
//              rule that says when two adjacent planes are one product.
// Example: if a.follows(b) { /* two products over adjacent bytes are one product */ }
// =============================================================================

//! Moved out of the AMD backend's `kernels/resident.rs` (TF-P02-077, B1 slice S5). The one change
//! is the stride: the AMD `Plane` computed its super-block bytes from its own kernel constants,
//! which no other backend has; here the plane carries them, and each engine checks them against its
//! kernels when it admits a plane.

use tenta_execution_artifact::{AFFINE_STEP_COLUMNS, AffineResident, INTERLEAVE_ROWS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Q4,
    /// **`Q4_0` as the file stores it** (Gemma 4, ADR-0016 amendment of 2026-12-02, slice 5): row-major
    /// 18-byte blocks of 32 values, eight of them the 144 bytes of a 256-value step. Read by the
    /// `Q4_K` products' body; only Gemma 4's engine places such a plane today.
    Q40,
    /// `Q5_K` resident interleaved (TF-P02-079, registry code 121 under `amd-qwen3-dense`): the
    /// 176-byte block copied whole, read by the `Q5_K` products.
    Q5,
    Q6,
    Q8,
    /// NVFP4 kept as NVFP4: E2M1 codes under one E4M3 scale per sixteen elements, in the resident
    /// step `tenta_execution_artifact`'s transcoder lays out (ADR-0016 destination code 5 under the
    /// `amd-qwen36-nvfp4` profile). Its per-tensor scale is [`Plane::tensor_scale`].
    Nvfp4,
    /// **MXFP4 kept as MXFP4** (TF-P02-095, ADR-0016 amendment of 2026-10-16): E2M1 codes under one
    /// E8M0 scale per thirty-two elements, the 136-byte resident step of code 95 under
    /// `amd-qwen38-mxfp4`. Its input is quantized MXFP4 at run time (W4A4).
    Mxfp4,
    /// **BF16 kept as its bits** (code 71 under `amd-qwen38-mxfp4`): the 512-byte resident step, in
    /// the half-precision lane order. The head of the Quark W4A4 file.
    Bf16,
    /// **Half precision as the file stores it, row after row** (Gemma 4's per-layer projection,
    /// ADR-0016 amendment of 2026-12-02, slice 5): a 256-value step of 512 bytes, read by the BF16
    /// products' body; only Gemma 4's engine places such a plane today.
    F16,
    /// **FP8 E4M3 kept as released, one scale a row** (TF-P02-139, `fp8-e4m3-channel`, resident code
    /// 199 under `amd-qwen36-nvfp4`): rows interleaved in thirty-twos, a step a row's 256 codes, then
    /// one `f32` scale a stored row after the codes ([`Plane::bytes`] holds both). Its input is
    /// quantized to E4M3 under one scale a token at run time (W8A8, as the release).
    Fp8,
    /// **MLX affine, at its own setting** (registry code 185 under `amd-qwen3-dense` version 3,
    /// ADR-0016 amendments of 2026-10-07): 128-column steps of scale and bias pairs then codes. The
    /// setting is part of the kind, so two planes of different widths or groups are never one
    /// product.
    Affine(AffineResident),
}

impl Kind {
    /// **The columns one block of a row covers**: the 128-column step of the affine layout, the
    /// 256-element super-block of every other encoding. A plane's columns are a whole number of
    /// them, and [`Plane::block_bytes`] is what one of them occupies.
    #[must_use]
    pub const fn block_columns(self) -> usize {
        match self {
            Self::Affine(_) => AFFINE_STEP_COLUMNS,
            Self::Q4
            | Self::Q40
            | Self::Q5
            | Self::Q6
            | Self::Q8
            | Self::Nvfp4
            | Self::Mxfp4
            | Self::Bf16
            | Self::F16
            | Self::Fp8 => 256,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub offset: u64,
    pub scales: u64,
    /// Rows the resident layout holds, padded to the tile a prompt's product covers.
    pub rows: usize,
    /// Groups of thirty-two rows a continuation's product has to answer. The padding a prompt
    /// needs is not weight a continuation has to stream, and the resident layout groups rows in
    /// thirty-twos, so the shorter dispatch reads a prefix of the same runs.
    pub groups: usize,
    pub columns: usize,
    pub kind: Kind,
    /// What the plane occupies in the arena, which is what says whether the next one begins where
    /// this one ends.
    pub bytes: usize,
    /// **Bytes one block of a row occupies** — a two-hundred-and-fifty-six-element super-block, or
    /// for an affine plane a 128-column step ([`Kind::block_columns`]): the profile body's
    /// `destination_block_bytes` for a plane read from a manifest. An engine admits it
    /// against its own kernel's stride before a product reads the plane (TF-P02-077, B1 slice S5):
    /// a plane whose stride the kernel does not share would be read at the wrong offset in every
    /// super-block with nothing reported.
    pub block_bytes: usize,
    /// **How many rows of the plane hold their steps together, as a shift; zero is row after row.**
    ///
    /// The layout, carried by the plane rather than known by whichever engine is looking at it. The
    /// matrix kernels have taken it as an argument since they were written — `gemm_arguments` calls
    /// it `group_shift` and its comment already said *"zero is row-major"* — and the dense engine
    /// was getting the zero by not writing the field at all. `TF-P02-055` step five.
    pub group_shift: u32,
    /// **The factor the whole plane's product is multiplied by**: an NVFP4 tensor's second-level
    /// scale, read from its constants record. One for every other encoding, and for the NVFP4
    /// tensors the file stores without one; no program but the NVFP4 products reads it.
    pub tensor_scale: f32,
}

impl Plane {
    /// **A plane packed row after row**, which is what streaming a tensor out of a model file
    /// produces before anything repacks it.
    ///
    /// The three facts the interleaved layout needs and this one does not, stated rather than left
    /// to a caller: the rows are not padded, so every one of them carries a real weight and the
    /// groups a single-token product answers are all of them; there is no separate scale plane;
    /// and what the plane occupies is its rows times what one row occupies. `block_bytes` is
    /// the engine's own stride for `kind`.
    #[must_use]
    pub fn row_major(
        offset: u64,
        rows: usize,
        columns: usize,
        kind: Kind,
        block_bytes: usize,
    ) -> Self {
        Self {
            offset,
            scales: 0,
            rows,
            groups: rows.div_ceil(INTERLEAVE_ROWS),
            columns,
            kind,
            bytes: rows * (columns / kind.block_columns()) * block_bytes,
            block_bytes,
            group_shift: 0,
            tensor_scale: 1.0,
        }
    }

    /// **Whether `next` begins where this plane ends, over the same width and encoding.**
    ///
    /// The one reading of the rule, so the three places that fuse planes cannot disagree about
    /// when two of them are one. Two planes whose products are scaled differently are two products
    /// however their bytes lie: one launch applies one tensor scale.
    ///
    /// **An FP8 plane follows nothing**: its record is its codes and then its rows' scales, so two
    /// adjacent records are codes, scales, codes, scales — never one plane's layout.
    #[must_use]
    pub fn follows(self, next: Self) -> bool {
        self.kind != Kind::Fp8
            && self.kind == next.kind
            && self.columns == next.columns
            && self.tensor_scale.to_bits() == next.tensor_scale.to_bits()
            && self.offset + self.bytes as u64 == next.offset
    }

    /// Two adjacent planes as one plane of twice the rows, or `None` when they are not adjacent.
    ///
    /// The groups a single-token product has to answer reach the last row that carries a real
    /// weight, which is inside `next` rather than at the end of the merged plane: the padding the
    /// first one needed is in the middle now and cannot be skipped.
    #[must_use]
    pub fn joined(self, next: Self) -> Option<Self> {
        if !self.follows(next) {
            return None;
        }
        Some(Self {
            groups: (self.rows + next.groups * INTERLEAVE_ROWS).div_ceil(INTERLEAVE_ROWS),
            rows: self.rows + next.rows,
            bytes: self.bytes + next.bytes,
            ..self
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, Plane};

    /// **Two planes scaled differently are two products, however their bytes lie.**
    #[test]
    fn adjacent_planes_with_different_tensor_scales_do_not_join() {
        let first = Plane::row_major(0, 32, 256, Kind::Nvfp4, 144);
        let mut next = Plane::row_major(first.bytes as u64, 32, 256, Kind::Nvfp4, 144);
        assert!(first.follows(next));
        assert_eq!(first.joined(next).map(|plane| plane.rows), Some(64));
        next.tensor_scale = 0.5;
        assert!(!first.follows(next));
        assert!(first.joined(next).is_none());
        assert_eq!(
            first.tensor_scale, 1.0,
            "a plane is unscaled until its layer says otherwise"
        );
    }

    /// **Two adjacent FP8 records are two planes**: each holds its rows' scales after its codes.
    #[test]
    fn adjacent_fp8_planes_do_not_join() {
        let mut first = Plane::row_major(0, 128, 512, Kind::Fp8, 256);
        first.bytes += 4 * 128;
        let next = Plane::row_major(first.bytes as u64, 128, 512, Kind::Fp8, 256);
        assert!(!first.follows(next));
        assert!(first.joined(next).is_none());
    }

    /// A row-major plane occupies its rows times its super-blocks times the stride it was given.
    #[test]
    fn a_row_major_plane_occupies_its_stride() {
        let plane = Plane::row_major(0, 33, 512, Kind::Q6, 210);
        assert_eq!(plane.bytes, 33 * 2 * 210);
        assert_eq!(plane.groups, 2);
        assert_eq!(plane.block_bytes, 210);
    }
}
