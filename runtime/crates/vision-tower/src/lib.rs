// =============================================================================
// File: lib.rs
// Description: A CPU reference of the Qwen3-VL `qwen3vl_merger` vision tower (Qwen 3.8's mmproj, ADR-0065): patch rows in merge-group order to the merged 5120-wide image rows, written to be read, with binary64 accumulation and one binary32 rounding per output value. The oracle every backend's tower is compared with.
// Example: let tower = VisionTower::load(path)?; let rows = tower.forward(grid_w, grid_h, &patches)?;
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

//! **What this crate is.** The development oracle of ADR-0065 §8: the vision tower of the Qwen 3.8
//! mmproj (`clip.projector_type = qwen3vl_merger`), run on the CPU in the plainest form that is still
//! fast enough for a 32 x 32 patch grid in a release build. Every backend's tower is compared with the
//! rows it answers. It is not a serving path: nothing here is reached by `tenta serve`. NemoChonk Nano's
//! tower, another graph over the same operators, answers through [`nemochonk_rows`].
//!
//! **What it computes.** The graph of llama.cpp's `tools/mtmd/models/qwen3vl.cpp` with the helpers
//! it calls in `tools/mtmd/clip.cpp` and the CPU operators of `ggml/src/ggml-cpu/ops.cpp` (read at
//! llama.cpp `0eadefeb`; the evidence's dump read `3ef23695`, not compared line by line), step by step:
//!
//! 1. Patch embedding: the two 16 x 16 stride-16 convolutions (`v.patch_embd.weight` and
//!    `v.patch_embd.weight.1`, the temporal pair) applied to the same 768 values and summed, plus
//!    `v.patch_embd.bias`, plus the learned 48 x 48 position table bilinearly interpolated to the patch
//!    grid with **aligned corners** (`GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS`), both
//!    taken in merge-group order ([`position`]).
//! 2. 27 blocks: LayerNorm, fused QKV, the vision rotary ([`ops::rotate_head`]), full non-causal
//!    attention with scale `1/sqrt(head_dim)`, output projection and residual; LayerNorm, up, GELU (tanh
//!    form), down and residual.
//! 3. `v.post_ln`, then four consecutive tokens (one merge group) read as one `4 * hidden` row,
//!    `mm.0` + GELU + `mm.2` to the projection width (5120).
//!
//! **Numerics (the oracle's own, documented once).** Every product of two binary32 values is exact in
//! binary64. A dot product sums them in binary64 in four interleaved partial sums (element `i` into
//! partial `i mod 4`, added as `(p0 + p1) + (p2 + p3)`, then the tail in order); the bias, the residual
//! and the activation are applied in binary64 and the result is rounded to binary32 **once**. LayerNorm
//! takes its mean and variance in binary64 and rounds each output once. Rotary angles and their sines
//! and cosines are binary64; each rotated value is rounded once. Attention scores, the softmax and the
//! weighted sum of values are binary64; each output value is rounded once. The interpolated position
//! row stays binary64 until it is added into the patch embedding. Weights are read exactly: BF16 and
//! F16 widen to binary32 without rounding, Q8_0 is `f16 scale * i8` (exact in binary32). This is more
//! precise than llama.cpp (binary32 accumulation, a GELU lookup table in binary16 on its CPU backend,
//! binary32 rotary tables built by repeated multiplication), so a comparison with llama.cpp is a
//! tolerance, never bits.

mod nemochonk;
mod ops;
pub mod position;
mod weights;

#[cfg(test)]
mod tests;

use std::fmt;
use std::path::Path;

pub use nemochonk::nemochonk_rows;
pub use weights::{BlockWeights, StoredMatrix, TowerParts};

/// The most patches of a window [`VisionTower::forward`] admits (ADR-0065), whatever its sides are.
pub const MAX_GRID_PATCHES: usize = 16_384;

/// The spatial merge of `qwen3vl_merger`: a merged token is a 2 x 2 group of patches.
pub const MERGE: usize = 2;

/// The geometry of a tower. [`VisionTower::load`] reads it from the mmproj file; a synthetic tower
/// for the tests states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TowerShape {
    /// `clip.vision.embedding_length` (1152).
    pub hidden: usize,
    /// `clip.vision.attention.head_count` (16).
    pub heads: usize,
    /// `clip.vision.feed_forward_length` (4304).
    pub ffn: usize,
    /// `clip.vision.block_count` (27).
    pub blocks: usize,
    /// `clip.vision.patch_size` (16): a patch vector holds `3 * patch * patch` values.
    pub patch: usize,
    /// The side of the learned position table (48: `v.position_embd.weight` has `48 * 48` rows).
    pub position_side: usize,
    /// `clip.vision.projection_dim` (5120): the width of an answered row.
    pub output_width: usize,
    /// `clip.vision.attention.layer_norm_epsilon` (1e-6 as binary32).
    pub layer_norm_eps: f32,
    /// The rotary frequency base of the vision attention (10,000 in llama.cpp's graph).
    pub rope_theta: f64,
}

impl TowerShape {
    /// Values in one patch vector: `3 * patch * patch` (768), channel first, then rows.
    #[must_use]
    pub const fn patch_values(&self) -> usize {
        3 * self.patch * self.patch
    }

    /// Channels of one attention head (72).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        match self.hidden.checked_div(self.heads) {
            Some(width) => width,
            None => 0,
        }
    }

    /// The width of one merge group's row before `mm.0`: `MERGE * MERGE * hidden` (4608).
    #[must_use]
    pub const fn merged_width(&self) -> usize {
        MERGE * MERGE * self.hidden
    }

    fn check(&self) -> Result<(), VisionError> {
        if self.hidden == 0
            || self.heads == 0
            || self.ffn == 0
            || self.patch == 0
            || self.output_width == 0
        {
            return Err(VisionError::Parts("a zero dimension"));
        }
        if !self.hidden.is_multiple_of(self.heads) {
            return Err(VisionError::Parts("hidden is not a multiple of heads"));
        }
        if !self.head_dim().is_multiple_of(4) {
            return Err(VisionError::Parts(
                "the head width is not a multiple of four (two rotary sections of pairs)",
            ));
        }
        if self.position_side < 2 {
            return Err(VisionError::Parts("the position table side is below two"));
        }
        if !(self.layer_norm_eps.is_finite() && self.layer_norm_eps > 0.0) {
            return Err(VisionError::Parts("the LayerNorm epsilon is not positive"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(VisionError::Parts("the rotary base is not positive"));
        }
        Ok(())
    }
}

/// Why a tower was not loaded or a window not encoded.
#[derive(Debug)]
pub enum VisionError {
    /// Reading the file failed.
    Io(std::io::Error),
    /// The GGUF reader refused the file (its refusal, formatted).
    Gguf(String),
    /// A metadata key is missing or holds an unexpected value.
    Metadata {
        key: &'static str,
        reason: &'static str,
    },
    /// A tensor the tower needs is not in the file.
    MissingTensor(String),
    /// A tensor's dimensions (GGUF order, innermost first) are not the tower's.
    TensorShape {
        name: String,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// A tensor is stored in a type this reference does not read (ggml type code).
    TensorType { name: String, ggml_type: u32 },
    /// A tensor's byte length does not match its dimensions and type.
    TensorLength(String),
    /// [`VisionTower::from_parts`] was handed parts that do not fit together.
    Parts(&'static str),
    /// The patch grid has a zero side.
    GridEmpty { grid_w: usize, grid_h: usize },
    /// A grid side is odd, so the patches do not form whole 2 x 2 merge groups.
    GridNotEven { grid_w: usize, grid_h: usize },
    /// The grid has more patches than [`MAX_GRID_PATCHES`].
    GridTooLarge { grid_w: usize, grid_h: usize },
    /// The patch buffer does not hold `grid_w * grid_h` patch vectors.
    PatchLength { expected: usize, found: usize },
    /// A patch value is NaN or infinite.
    NonFiniteInput,
    /// A working buffer could not be allocated.
    Allocation,
    /// A worker thread panicked.
    Worker,
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "reading the mmproj file failed: {error}"),
            Self::Gguf(refusal) => write!(f, "the GGUF reader refused the file: {refusal}"),
            Self::Metadata { key, reason } => write!(f, "metadata `{key}`: {reason}"),
            Self::MissingTensor(name) => write!(f, "tensor `{name}` is missing"),
            Self::TensorShape {
                name,
                expected,
                found,
            } => write!(f, "tensor `{name}` is {found:?}, expected {expected:?}"),
            Self::TensorType { name, ggml_type } => {
                write!(f, "tensor `{name}` has unsupported ggml type {ggml_type}")
            }
            Self::TensorLength(name) => {
                write!(f, "tensor `{name}`'s byte length does not match its shape")
            }
            Self::Parts(reason) => write!(f, "tower parts do not fit: {reason}"),
            Self::GridEmpty { grid_w, grid_h } => {
                write!(f, "patch grid {grid_w}x{grid_h} has a zero side")
            }
            Self::GridNotEven { grid_w, grid_h } => {
                write!(f, "patch grid {grid_w}x{grid_h} has an odd side")
            }
            Self::GridTooLarge { grid_w, grid_h } => write!(
                f,
                "patch grid {grid_w}x{grid_h} has more than {MAX_GRID_PATCHES} patches"
            ),
            Self::PatchLength { expected, found } => {
                write!(f, "patch buffer holds {found} values, expected {expected}")
            }
            Self::NonFiniteInput => f.write_str("a patch value is not finite"),
            Self::Allocation => f.write_str("a working buffer could not be allocated"),
            Self::Worker => f.write_str("a worker thread panicked"),
        }
    }
}

impl std::error::Error for VisionError {}

impl From<std::io::Error> for VisionError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// A loaded vision tower.
#[derive(Debug)]
pub struct VisionTower {
    parts: TowerParts,
    source_digest: Option<[u8; 32]>,
}

impl VisionTower {
    /// Loads the tower from a `qwen3vl_merger` mmproj GGUF (BF16 or Q8_0 file; BF16, F16, Q8_0 and
    /// F32 tensors are read). Every tensor's dimensions are checked against the metadata's geometry.
    ///
    /// # Errors
    /// [`VisionError`] naming the file, metadata key or tensor that does not fit.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, VisionError> {
        let (parts, sha256) = weights::load(path.as_ref())?;
        let mut tower = Self::from_parts(parts)?;
        tower.source_digest = Some(sha256);
        Ok(tower)
    }

    /// A tower from parts already in memory (the tests' synthetic towers). Every length is checked
    /// against `parts.shape`.
    ///
    /// # Errors
    /// [`VisionError::Parts`] naming the first part that does not fit.
    pub fn from_parts(parts: TowerParts) -> Result<Self, VisionError> {
        parts.shape.check()?;
        parts.check()?;
        Ok(Self {
            parts,
            source_digest: None,
        })
    }

    /// The tower's geometry.
    #[must_use]
    pub const fn shape(&self) -> &TowerShape {
        &self.parts.shape
    }

    /// The tower's weights as loaded (each matrix in its stored type), for a backend's tests that
    /// build their own tower from the same file and compare it with this one.
    #[must_use]
    pub const fn parts(&self) -> &TowerParts {
        &self.parts
    }

    /// The SHA-256 of the whole file the tower was loaded from (the GGUF reader's admission hash);
    /// `None` for a tower built from parts.
    #[must_use]
    pub const fn source_digest(&self) -> Option<[u8; 32]> {
        self.source_digest
    }

    /// Runs the tower on one image window.
    ///
    /// `grid_w` and `grid_h` are the patch grid before the merge (both even, together at most
    /// [`MAX_GRID_PATCHES`]); `patches` holds `grid_w * grid_h` patch vectors of
    /// [`TowerShape::patch_values`] values in merge-group order, exactly as
    /// `tenta_tensor_processors::vision_patches::qwen_vl_patches` writes them. The answer is
    /// `(grid_w / 2) * (grid_h / 2)` rows of [`TowerShape::output_width`] values, merged cells in
    /// row-major order.
    ///
    /// # Errors
    /// [`VisionError`] for a grid or buffer that does not fit; nothing is computed then.
    pub fn forward(
        &self,
        grid_w: usize,
        grid_h: usize,
        patches: &[f32],
    ) -> Result<Vec<f32>, VisionError> {
        let shape = &self.parts.shape;
        if grid_w == 0 || grid_h == 0 {
            return Err(VisionError::GridEmpty { grid_w, grid_h });
        }
        if grid_w.saturating_mul(grid_h) > MAX_GRID_PATCHES {
            return Err(VisionError::GridTooLarge { grid_w, grid_h });
        }
        if !grid_w.is_multiple_of(MERGE) || !grid_h.is_multiple_of(MERGE) {
            return Err(VisionError::GridNotEven { grid_w, grid_h });
        }
        let tokens = grid_w * grid_h;
        let expected = tokens * shape.patch_values();
        if patches.len() != expected {
            return Err(VisionError::PatchLength {
                expected,
                found: patches.len(),
            });
        }
        if !patches.iter().all(|v| v.is_finite()) {
            return Err(VisionError::NonFiniteInput);
        }
        let parts = &self.parts;
        let coords = position::merge_group_coordinates(grid_w, grid_h);
        let positions = position::interpolate_table(
            &parts.position_table,
            shape.position_side,
            shape.hidden,
            grid_w,
            grid_h,
        )?;
        let mut x = ops::patch_embedding(parts, patches, &coords, &positions, grid_w)?;
        drop(positions);
        for block in &parts.blocks {
            let h = ops::layer_norm(
                &x,
                shape.hidden,
                &block.ln1_weight,
                &block.ln1_bias,
                shape.layer_norm_eps,
            )?;
            let mut qkv = ops::linear(&h, &block.qkv, &block.qkv_bias, ops::Finish::None)?;
            drop(h);
            ops::rotate_qk(&mut qkv, shape, &coords);
            let attended = ops::attention(&qkv, (shape.hidden, shape.head_dim()), tokens)?;
            drop(qkv);
            x = ops::linear(
                &attended,
                &block.out,
                &block.out_bias,
                ops::Finish::Residual(&x),
            )?;
            drop(attended);
            let h = ops::layer_norm(
                &x,
                shape.hidden,
                &block.ln2_weight,
                &block.ln2_bias,
                shape.layer_norm_eps,
            )?;
            let up = ops::linear(&h, &block.up, &block.up_bias, ops::Finish::Gelu)?;
            drop(h);
            x = ops::linear(
                &up,
                &block.down,
                &block.down_bias,
                ops::Finish::Residual(&x),
            )?;
        }
        let h = ops::layer_norm(
            &x,
            shape.hidden,
            &parts.post_ln_weight,
            &parts.post_ln_bias,
            shape.layer_norm_eps,
        )?;
        drop(x);
        // A merge group's four tokens are consecutive, so the same buffer read `4 * hidden` wide is
        // the merged rows (qwen3vl.cpp: `ggml_reshape_3d(embeddings, n_embd * 4, n_pos / 4, 1)`).
        let merged = ops::linear(
            &h,
            &parts.merger_up,
            &parts.merger_up_bias,
            ops::Finish::Gelu,
        )?;
        drop(h);
        ops::linear(
            &merged,
            &parts.merger_down,
            &parts.merger_down_bias,
            ops::Finish::None,
        )
    }
}
