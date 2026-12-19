// =============================================================================
// File: dflash.rs
// Description: The resident layout of a DFlash block-diffusion drafter (TF-P02-021): its shape,
//              and where each of its matrices and vectors lies in its one weight image, as a pure
//              function of that shape, so the host that writes the image and the backend that
//              reads it compute the same offsets.
// Example: let layout = DFlashLayout::of(&shape)?; let at = layout.matrix(DFlashMatrix::Query, 2)?;
// =============================================================================

//! **One image, laid out by its shape.** Every matrix is resident `Q8_0` in the mixed engine's
//! interleaved layout ([`DFLASH_Q8_STEP_BYTES`]-byte steps of 256 columns, rows in groups of
//! [`crate::INTERLEAVE_ROWS`]), every vector `f32`, and each starts on a 256-byte boundary. The
//! published fused matrices are split where the drafter's arithmetic splits them: the context
//! projection by target layer (its input is five residuals side by side), the attention's input
//! projection into query, key and value, the MLP's into up and gate, and the shared context
//! key/value projection into each layer's key and value. A split of an effective matrix is exact.
//!
//! **A drafter with a candidate selector** (DFlash 2, TF-P02-095) adds one `Q8_0` matrix, the
//! selector's hidden projection, and two `BF16` tables, its predecessor and successor codebooks
//! (`vocabulary × rank`). The tables lie after every tensor the card computes with, past
//! [`DFlashLayout::device_bytes`]: the selector's path walk reads them on the host, so the image's
//! tail never needs to be on the card. Such a shape encodes as metadata version 2 under profile
//! version 2; a shape without a selector keeps the version-1 bytes exactly.
//!
//! **A selector drafter whose layers attend under their own windows** (RadixArk's Qwen4 35B-A3B
//! drafter, ADR-0016 amendment of 2026-12-09: five causal sliding layers, convolutions and a
//! selector) lays its image out as version 2 does and encodes as metadata `TFDFSH04` under profile
//! version 3: version 2's fields, then one word a layer as `TFDFSH03` writes them.
//!
//! **A shape that names the words a draft never proposes** (ADR-0016 amendment of 2026-12-16: the target file's control
//! tokens other than its end-of-generation tokens, which the host reads from the file's own token types) lays its image
//! out as version 1 does and encodes as metadata `TFDFSH05` under profile version 4: `TFDFSH03`'s fields, then the
//! words' count and the words, ascending. Only a drafter without a selector whose layers name their windows (z-lab's
//! Gemma 4 drafters) carries one.
//!
//! **An image whose projections keep a GGUF drafter's `Q4_K` blocks** (Meta's INT4 drafter of Muse Glimmer 1.5 30B,
//! ADR-0012 amendment of 2026-12-19): every projection (the context projection's parts, the context key and value, the
//! query, key, value and output, gate, up and down) is ggml's `block_q4_K` exactly as the file stores it, row-major
//! ([`DFlashEncoding::Q4K`]: `columns / 256` blocks of 144 bytes a row, rows one after another), the convolutions' and
//! the selector's projections stay interleaved `Q8_0`, the vectors `f32` and the tables `BF16`. Each backend repacks
//! the blocks at its load (`tenta_quant::q4_k_plane_runs`); which precision its activations meet them in is its own
//! choice. Such an image's metadata is `TFDFSH06` then the encoding of its shape as a `Q8_0` image writes it, under
//! profile version 5 ([`DFLASH_Q4K_PROFILE_VERSION`]), and its one tensor declares fixed code 3, `Q4_K` row-major
//! ([`DFLASH_Q4K_IMAGE_ENCODING`]). A backend whose drafter pass reads `Q8_0` projections only refuses it by name at its
//! load ([`decode_dflash_shape`]); one that reads it decodes it through [`decode_dflash_image_shape`].

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

use crate::{
    ChunkDigest, ExecutionArtifactRefusal, ExecutionArtifactResult, ExecutionManifest,
    INTERLEAVE_ROWS, ManifestTensorDescriptor, ProfileDescriptor, RegionDescriptor,
    SectionDescriptor, SpanDescriptor,
};

/// Bytes one resident `Q8_0` step of 256 columns of one row occupies: eight half-precision scales
/// then 256 biased codes.
pub const DFLASH_Q8_STEP_BYTES: usize = 272;
/// Columns one step covers.
pub const DFLASH_Q8_STEP_COLUMNS: usize = 256;
/// Every tensor of the image starts on a multiple of this.
pub const DFLASH_ALIGNMENT: usize = 256;

/// **The drafter's shape**: what the converter read from the publisher's configuration and what
/// the backend's drafter pass is cut for.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlashShape {
    pub model_dim: usize,
    pub hidden_dim: usize,
    pub block_size: usize,
    pub mask_token: u32,
    pub target_layers: Vec<u32>,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    pub epsilon: f32,
    pub conv_group: usize,
    /// The attention reaches a key at most this many positions from its query.
    pub radius: usize,
    pub vocabulary: u32,
    /// The DFlash 2 candidate selector, when the drafter proposes through one rather than by the
    /// greedy choice of each row's logits.
    pub selector: Option<DFlashSelector>,
    /// **Each drafter layer's own attention** (z-lab's Gemma 4 31B drafter, ADR-0016 amendment of
    /// 2026-12-07): `Some(r)` a causal layer whose query sees the keys at most `r` positions behind it,
    /// `None` a layer with no mask over the seat's whole context. Empty where every layer attends
    /// without a mask within [`Self::radius`] on either side, as every earlier drafter does.
    pub windows: Vec<Option<usize>>,
    /// **The words a draft never proposes**, ascending (ADR-0016 amendment of 2026-12-16): the target file's control
    /// tokens other than its end-of-generation tokens, masked out of the drafter head's pick. A proposal is only ever
    /// checked by the target, so the mask moves no answer, only what a draft offers: z-lab's Gemma 4 12B drafter's tied
    /// head picked the 12B QAT file's `<image|>` row (norm 5.5 against 1 for a word) for nearly every row. Empty where the
    /// host names none.
    pub never_proposed: Vec<u32>,
}

/// **A DFlash 2 candidate selector's shape**: each proposal row's `top_k` largest logits are
/// rescored by a bilinear term of rank `rank` between the previous token's predecessor code, the
/// row's projected hidden state and each candidate's successor code, and the path is walked
/// greedily from the anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashSelector {
    pub rank: usize,
    pub top_k: usize,
}

impl DFlashShape {
    #[must_use]
    pub fn conv_rows(&self) -> usize {
        if self.conv_group == 0 {
            return 0;
        }
        4 * (self.model_dim / self.conv_group)
    }

    /// Whether the mixer and the MLP are each wrapped in a dynamic two-tap convolution (DFlash 2)
    /// or are plain (the published DFlash, `conv_group` zero).
    #[must_use]
    pub fn has_convolutions(&self) -> bool {
        self.conv_group > 0
    }

    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    #[must_use]
    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Whether the layers attend each under its own window ([`Self::windows`]).
    #[must_use]
    pub fn has_layer_windows(&self) -> bool {
        !self.windows.is_empty()
    }

    /// **Whether every layer attends under its own window** (a drafter whose every layer slides, as Qwen4 35B-A3B's DFlash
    /// 2): never a shape that names no windows, which attends over its whole context (an empty list's `all` is true).
    #[must_use]
    pub fn every_layer_slides(&self) -> bool {
        self.has_layer_windows() && self.windows.iter().all(Option::is_some)
    }
}

/// The matrices of the image. Per layer unless named otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DFlashMatrix {
    /// The context projection's columns for one target layer: `model_dim × model_dim`. Indexed by
    /// the target layer's position in [`DFlashShape::target_layers`].
    Context,
    /// One drafter layer's context key projection: `kv_width × model_dim`.
    ContextKey,
    /// One drafter layer's context value projection: `kv_width × model_dim`.
    ContextValue,
    MixerConv,
    Query,
    Key,
    Value,
    Output,
    MlpConv,
    Gate,
    Up,
    Down,
    /// The candidate selector's hidden projection, once: `rank × model_dim`.
    SelectorProjection,
}

/// The host tables of a selector image, `BF16 [vocabulary, rank]` each, after
/// [`DFlashLayout::device_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DFlashTable {
    PredecessorCodebook,
    SuccessorCodebook,
}

/// Where one host table lies, in bytes of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashPlacedTable {
    pub offset: usize,
    pub rows: usize,
    pub columns: usize,
}

impl DFlashPlacedTable {
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.rows * self.columns * 2
    }
}

/// The vectors of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DFlashVector {
    /// The context norm, once.
    ContextNorm,
    /// The output norm, once.
    OutputNorm,
    PreMixerNorm,
    PreMlpNorm,
    QueryNorm,
    KeyNorm,
    /// A convolution's static weights, `[model_dim, 2]`.
    MixerPreConv,
    MixerPostConv,
    MlpPreConv,
    MlpPostConv,
}

/// **How one matrix of the image is resident.** Either way a row is cut in steps of [`DFLASH_Q8_STEP_COLUMNS`] columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFlashEncoding {
    /// Interleaved `Q8_0`: [`DFLASH_Q8_STEP_BYTES`]-byte steps, rows in groups of [`INTERLEAVE_ROWS`]
    /// ([`dflash_q8_step_offset`]).
    Q8_0,
    /// ggml's `block_q4_K` as a GGUF file stores it, row-major: [`DFLASH_Q4K_BLOCK_BYTES`]-byte blocks, a row's blocks
    /// together and the rows one after another, every byte the file's.
    Q4K,
}

/// Bytes of one ggml `block_q4_K` (256 columns of one row): its `f16` scale and minimum, twelve bytes of six-bit sub-block
/// scales and minima, and 128 bytes of four-bit codes.
pub const DFLASH_Q4K_BLOCK_BYTES: usize = 144;

impl DFlashEncoding {
    /// Bytes one step of 256 columns of one row occupies.
    #[must_use]
    pub const fn step_bytes(self) -> usize {
        match self {
            Self::Q8_0 => DFLASH_Q8_STEP_BYTES,
            Self::Q4K => DFLASH_Q4K_BLOCK_BYTES,
        }
    }

    /// The rows whose steps stand together, step by step: an interleave group, or one row of a row-major plane.
    #[must_use]
    pub const fn group_rows(self) -> usize {
        match self {
            Self::Q8_0 => INTERLEAVE_ROWS,
            Self::Q4K => 1,
        }
    }

    /// **The destination encoding an image whose projections are `self` declares** for its one tensor: interleaved
    /// `Q8_0` ([`DFLASH_IMAGE_ENCODING`]) or `Q4_K` row-major ([`DFLASH_Q4K_IMAGE_ENCODING`]).
    #[must_use]
    pub const fn image_encoding(self) -> u32 {
        match self {
            Self::Q8_0 => DFLASH_IMAGE_ENCODING,
            Self::Q4K => DFLASH_Q4K_IMAGE_ENCODING,
        }
    }
}

/// Where one matrix lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashPlacedMatrix {
    pub offset: usize,
    pub rows: usize,
    pub columns: usize,
    pub encoding: DFlashEncoding,
}

impl DFlashPlacedMatrix {
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.rows * (self.columns / DFLASH_Q8_STEP_COLUMNS) * self.encoding.step_bytes()
    }
}

/// Where one vector lies, in `f32` elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashPlacedVector {
    pub offset: usize,
    pub elements: usize,
}

/// **The whole image's layout**, in the order the converter writes it.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlashLayout {
    matrices: Vec<(DFlashMatrix, usize, DFlashPlacedMatrix)>,
    vectors: Vec<(DFlashVector, usize, DFlashPlacedVector)>,
    tables: Vec<(DFlashTable, DFlashPlacedTable)>,
    /// Where the card's part of the image ends: every matrix and vector lies before it.
    device: usize,
    total: usize,
    /// How the projections are resident (every matrix but the convolutions' and the selector's).
    projections: DFlashEncoding,
}

fn refused(reason: &str) -> ExecutionArtifactRefusal {
    ExecutionArtifactRefusal::Invalid {
        message: format!("DFlash layout: {reason}"),
    }
}

impl DFlashLayout {
    /// Lays an image of interleaved `Q8_0` matrices out for `shape` ([`Self::with_projections`]).
    pub fn of(shape: &DFlashShape) -> ExecutionArtifactResult<Self> {
        Self::with_projections(shape, DFlashEncoding::Q8_0)
    }

    /// Lays the image out for `shape` with its projections resident as `projections` (the convolutions' and the
    /// selector's projections always `Q8_0`), refusing a shape the resident products cannot read: every matrix's
    /// columns a whole number of steps and its rows a whole number of interleave groups.
    pub fn with_projections(
        shape: &DFlashShape,
        projections: DFlashEncoding,
    ) -> ExecutionArtifactResult<Self> {
        let d = shape.model_dim;
        let shaped = shape.layers > 0
            && !shape.target_layers.is_empty()
            && shape.heads > 0
            && shape.kv_heads > 0
            && shape.heads.is_multiple_of(shape.kv_heads)
            && (shape.conv_group == 0 || d.is_multiple_of(shape.conv_group))
            // a layer's own window: one word a layer, on a plain drafter (no convolution, no selector) or on a
            // selector drafter (`TFDFSH04`); a convolution drafter without a selector has no encoding of windows
            && (shape.windows.is_empty()
                || (shape.windows.len() == shape.layers
                    && (shape.selector.is_some() || shape.conv_group == 0)))
            // the words a draft never proposes: only beside a plain drafter's own windows (`TFDFSH05`), ascending,
            // each a word of the vocabulary
            && (shape.never_proposed.is_empty()
                || (shape.selector.is_none()
                    && shape.has_layer_windows()
                    && shape.never_proposed.len() <= MAX_NEVER_PROPOSED
                    && shape.never_proposed.is_sorted_by(|a, b| a < b)
                    && shape.never_proposed.last().is_some_and(|word| *word < shape.vocabulary)))
            && [d, shape.hidden_dim, shape.query_width()]
                .iter()
                .all(|columns| columns % DFLASH_Q8_STEP_COLUMNS == 0)
            && [
                d,
                shape.hidden_dim,
                shape.query_width(),
                shape.kv_width(),
                shape.conv_rows(),
            ]
            .iter()
            .all(|rows| rows % INTERLEAVE_ROWS == 0);
        if !shaped {
            return Err(refused(
                "the shape is not a whole number of steps and groups",
            ));
        }
        if let Some(selector) = shape.selector {
            let selectable = selector.rank > 0
                && selector.rank % INTERLEAVE_ROWS == 0
                && selector.top_k > 0
                && selector.top_k <= 64
                && (selector.top_k as u64) <= u64::from(shape.vocabulary);
            if !selectable {
                return Err(refused("the selector is not a whole number of groups"));
            }
        }
        let mut layout = Self {
            matrices: Vec::new(),
            vectors: Vec::new(),
            tables: Vec::new(),
            device: 0,
            total: 0,
            projections,
        };
        for index in 0..shape.target_layers.len() {
            layout.matrix(DFlashMatrix::Context, index, d, d);
        }
        layout.vector(DFlashVector::ContextNorm, 0, d);
        for layer in 0..shape.layers {
            layout.matrix(DFlashMatrix::ContextKey, layer, shape.kv_width(), d);
            layout.matrix(DFlashMatrix::ContextValue, layer, shape.kv_width(), d);
        }
        layout.vector(DFlashVector::OutputNorm, 0, d);
        for layer in 0..shape.layers {
            layout.vector(DFlashVector::PreMixerNorm, layer, d);
            if shape.has_convolutions() {
                layout.matrix(DFlashMatrix::MixerConv, layer, shape.conv_rows(), d);
                layout.vector(DFlashVector::MixerPreConv, layer, 2 * d);
                layout.vector(DFlashVector::MixerPostConv, layer, 2 * d);
            }
            layout.matrix(DFlashMatrix::Query, layer, shape.query_width(), d);
            layout.matrix(DFlashMatrix::Key, layer, shape.kv_width(), d);
            layout.matrix(DFlashMatrix::Value, layer, shape.kv_width(), d);
            layout.vector(DFlashVector::QueryNorm, layer, shape.head_dim);
            layout.vector(DFlashVector::KeyNorm, layer, shape.head_dim);
            layout.matrix(DFlashMatrix::Output, layer, d, shape.query_width());
            layout.vector(DFlashVector::PreMlpNorm, layer, d);
            if shape.has_convolutions() {
                layout.matrix(DFlashMatrix::MlpConv, layer, shape.conv_rows(), d);
                layout.vector(DFlashVector::MlpPreConv, layer, 2 * d);
                layout.vector(DFlashVector::MlpPostConv, layer, 2 * d);
            }
            layout.matrix(DFlashMatrix::Gate, layer, shape.hidden_dim, d);
            layout.matrix(DFlashMatrix::Up, layer, shape.hidden_dim, d);
            layout.matrix(DFlashMatrix::Down, layer, d, shape.hidden_dim);
        }
        if let Some(selector) = shape.selector {
            layout.matrix(DFlashMatrix::SelectorProjection, 0, selector.rank, d);
        }
        layout.device = layout.align();
        if let Some(selector) = shape.selector {
            for table in [
                DFlashTable::PredecessorCodebook,
                DFlashTable::SuccessorCodebook,
            ] {
                let offset = layout.align();
                let placed = DFlashPlacedTable {
                    offset,
                    rows: shape.vocabulary as usize,
                    columns: selector.rank,
                };
                layout.total += placed.bytes();
                layout.tables.push((table, placed));
            }
        }
        Ok(layout)
    }

    fn align(&mut self) -> usize {
        self.total = self.total.next_multiple_of(DFLASH_ALIGNMENT);
        self.total
    }

    fn matrix(&mut self, kind: DFlashMatrix, index: usize, rows: usize, columns: usize) {
        let offset = self.align();
        let encoding = match kind {
            DFlashMatrix::MixerConv | DFlashMatrix::MlpConv | DFlashMatrix::SelectorProjection => {
                DFlashEncoding::Q8_0
            }
            _ => self.projections,
        };
        let placed = DFlashPlacedMatrix {
            offset,
            rows,
            columns,
            encoding,
        };
        self.total += placed.bytes();
        self.matrices.push((kind, index, placed));
    }

    fn vector(&mut self, kind: DFlashVector, index: usize, elements: usize) {
        let offset = self.align();
        self.total += elements * 4;
        self.vectors
            .push((kind, index, DFlashPlacedVector { offset, elements }));
    }

    /// How the image's projections are resident.
    #[must_use]
    pub const fn projections(&self) -> DFlashEncoding {
        self.projections
    }

    /// The image's length in bytes.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total.next_multiple_of(DFLASH_ALIGNMENT)
    }

    /// **The length of the image's part the card computes with**: every matrix and vector. Equal
    /// to [`Self::total_bytes`] for a drafter without a selector; the rest is host tables.
    #[must_use]
    pub const fn device_bytes(&self) -> usize {
        self.device
    }

    /// Every host table, in writing order.
    #[must_use]
    pub fn tables(&self) -> &[(DFlashTable, DFlashPlacedTable)] {
        &self.tables
    }

    /// Where host table `kind` lies.
    pub fn placed_table(&self, kind: DFlashTable) -> ExecutionArtifactResult<DFlashPlacedTable> {
        self.tables
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, placed)| *placed)
            .ok_or_else(|| refused("no such table"))
    }

    /// Every matrix, in writing order.
    #[must_use]
    pub fn matrices(&self) -> &[(DFlashMatrix, usize, DFlashPlacedMatrix)] {
        &self.matrices
    }

    /// Every vector, in writing order.
    #[must_use]
    pub fn vectors(&self) -> &[(DFlashVector, usize, DFlashPlacedVector)] {
        &self.vectors
    }

    /// Where matrix `kind` of layer (or target layer) `index` lies.
    pub fn placed_matrix(
        &self,
        kind: DFlashMatrix,
        index: usize,
    ) -> ExecutionArtifactResult<DFlashPlacedMatrix> {
        self.matrices
            .iter()
            .find(|(k, i, _)| *k == kind && *i == index)
            .map(|(_, _, placed)| *placed)
            .ok_or_else(|| refused("no such matrix"))
    }

    /// Where vector `kind` of layer `index` lies.
    pub fn placed_vector(
        &self,
        kind: DFlashVector,
        index: usize,
    ) -> ExecutionArtifactResult<DFlashPlacedVector> {
        self.vectors
            .iter()
            .find(|(k, i, _)| *k == kind && *i == index)
            .map(|(_, _, placed)| *placed)
            .ok_or_else(|| refused("no such vector"))
    }
}

/// **The byte offset of one 256-column step of one row** inside a resident matrix: the row's
/// group of [`INTERLEAVE_ROWS`], then the step, then the row within its group.
#[must_use]
pub const fn dflash_q8_step_offset(row: usize, step: usize, steps: usize) -> usize {
    (row / INTERLEAVE_ROWS) * steps * INTERLEAVE_ROWS * DFLASH_Q8_STEP_BYTES
        + step * INTERLEAVE_ROWS * DFLASH_Q8_STEP_BYTES
        + (row % INTERLEAVE_ROWS) * DFLASH_Q8_STEP_BYTES
}

/// **The drafter's resident profile** (TF-P02-021): the name a load's manifest and snapshot carry
/// so the backend reads its metadata as a [`DFlashShape`] and its weights as one [`DFlashLayout`]
/// image, beside the mixed engine (schedule class 1) whose target it drafts for.
pub const DFLASH_PROFILE_NAME: &str = "amd-dflash-drafter";
pub const DFLASH_PROFILE_VERSION: u32 = 1;
/// The profile version of a drafter with a candidate selector (TF-P02-095): the version-1 layout
/// rule, then the selector projection and the two `BF16` host tables.
pub const DFLASH_SELECTOR_PROFILE_VERSION: u32 = 2;
/// The one weights tensor of a drafter manifest: the whole image.
pub const DFLASH_IMAGE_TENSOR: &str = "dflash.image";
/// The destination encoding the image declares: resident interleaved `Q8_0`.
pub const DFLASH_IMAGE_ENCODING: u32 = 6;
/// The destination encoding an image whose projections keep a GGUF file's `Q4_K` blocks declares: fixed code 3, `Q4_K`
/// row-major (ADR-0012 amendment of 2026-12-19).
pub const DFLASH_Q4K_IMAGE_ENCODING: u32 = 3;
/// The profile version of an image whose projections are `Q4_K` row-major (ADR-0012 amendment of 2026-12-19): the layout
/// rule of the version its shape alone names, every projection a `Q4_K` plane; its shape `TFDFSH06`.
pub const DFLASH_Q4K_PROFILE_VERSION: u32 = 5;
/// The metadata of an image whose projections are `Q4_K` row-major: this magic, then the shape as a `Q8_0` image's
/// metadata encodes it (`TFDFSH01` to `TFDFSH05`).
const Q4K_SHAPE_MAGIC: &[u8; 8] = b"TFDFSH06";
const SHAPE_MAGIC: &[u8; 8] = b"TFDFSH01";
/// The metadata of a shape with a selector: version 1's fields, then the selector's rank and top k.
const SELECTOR_SHAPE_MAGIC: &[u8; 8] = b"TFDFSH02";
/// The metadata of a shape whose layers attend under their own windows: version 1's fields, then one
/// word a layer (zero a layer with no mask over the whole context, `r + 1` a causal layer of radius `r`).
const WINDOWED_SHAPE_MAGIC: &[u8; 8] = b"TFDFSH03";
/// The profile version of a selector drafter whose layers attend under their own windows (RadixArk's Qwen4 drafter,
/// ADR-0016 amendment of 2026-12-09): version 2's layout rule, its shape `TFDFSH04`.
pub const DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION: u32 = 3;
/// The metadata of a selector shape whose layers attend under their own windows: version 2's fields (version 1's, then
/// the selector's rank and top k), then one word a layer as [`WINDOWED_SHAPE_MAGIC`] writes them.
const WINDOWED_SELECTOR_SHAPE_MAGIC: &[u8; 8] = b"TFDFSH04";
/// The profile version of a drafter whose shape names the words a draft never proposes (ADR-0016 amendment of
/// 2026-12-16): version 1's layout rule, its shape `TFDFSH05`.
pub const DFLASH_UNPROPOSED_PROFILE_VERSION: u32 = 4;
/// The metadata of a windowed shape without a selector that names the words a draft never proposes: `TFDFSH03`'s
/// fields, then a `u32` count and the words as `u32`, ascending.
const UNPROPOSED_SHAPE_MAGIC: &[u8; 8] = b"TFDFSH05";
/// The most words a shape may name as never proposed.
pub const MAX_NEVER_PROPOSED: usize = 4096;
/// The most target layers a shape may name.
const MAX_TARGET_LAYERS: usize = 64;

pub(crate) fn content_hash(
    schema: &str,
    version: u32,
    bytes: &[u8],
) -> ExecutionArtifactResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::new(schema, version).map_err(|_| refused("a schema name is invalid"))?,
        Sha256::digest(bytes).into(),
    ))
}

/// **The drafter profile's descriptor**: its name and version, the hash of the layout rule it
/// names (the step bytes, the interleave and the vector encoding) and its schema reference.
pub fn dflash_profile() -> ExecutionArtifactResult<ProfileDescriptor> {
    Ok(ProfileDescriptor {
        name: DFLASH_PROFILE_NAME.to_owned(),
        version: DFLASH_PROFILE_VERSION,
        body_hash: content_hash(
            "tentaforge-dflash-profile",
            1,
            b"amd-dflash-drafter/1: q8_0 interleaved 32 rows, 272-byte steps of 256 columns; f32 vectors; 256-byte alignment",
        )?,
        schema_ref: content_hash("tentaforge-profile-schema", 1, DFLASH_PROFILE_NAME.as_bytes())?,
    })
}

/// **The profile version a drafter of `shape` loads under**: 1 without a selector, 2 with one, 3 with one and its
/// layers' own windows, 4 without one where it names the words a draft never proposes.
#[must_use]
pub fn dflash_profile_version_of(shape: &DFlashShape) -> u32 {
    match (shape.selector.is_some(), shape.has_layer_windows()) {
        (false, _) if !shape.never_proposed.is_empty() => DFLASH_UNPROPOSED_PROFILE_VERSION,
        (false, _) => DFLASH_PROFILE_VERSION,
        (true, false) => DFLASH_SELECTOR_PROFILE_VERSION,
        (true, true) => DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION,
    }
}

/// **The profile version an image of `shape` whose projections are `projections` loads under**: its shape's
/// ([`dflash_profile_version_of`]) for `Q8_0` projections, [`DFLASH_Q4K_PROFILE_VERSION`] for `Q4_K` ones.
#[must_use]
pub fn dflash_image_profile_version(shape: &DFlashShape, projections: DFlashEncoding) -> u32 {
    match projections {
        DFlashEncoding::Q8_0 => dflash_profile_version_of(shape),
        DFlashEncoding::Q4K => DFLASH_Q4K_PROFILE_VERSION,
    }
}

/// **The profile a drafter of `shape` loads under** ([`dflash_profile_version_of`]).
pub fn dflash_profile_of(shape: &DFlashShape) -> ExecutionArtifactResult<ProfileDescriptor> {
    dflash_profile_version(dflash_profile_version_of(shape))
}

/// **The drafter profile of one of its versions**, for a backend that reads the version a load
/// declares before it has the shape.
pub fn dflash_profile_version(version: u32) -> ExecutionArtifactResult<ProfileDescriptor> {
    if version == DFLASH_PROFILE_VERSION {
        return dflash_profile();
    }
    if version == DFLASH_UNPROPOSED_PROFILE_VERSION {
        return Ok(ProfileDescriptor {
            name: DFLASH_PROFILE_NAME.to_owned(),
            version: DFLASH_UNPROPOSED_PROFILE_VERSION,
            body_hash: content_hash(
                "tentaforge-dflash-profile",
                4,
                b"amd-dflash-drafter/4: amd-dflash-drafter/1's layout; shape TFDFSH05: TFDFSH03's fields, then a u32 count and the u32 words a draft never proposes, ascending",
            )?,
            schema_ref: content_hash("tentaforge-profile-schema", 1, DFLASH_PROFILE_NAME.as_bytes())?,
        });
    }
    if version == DFLASH_Q4K_PROFILE_VERSION {
        return Ok(ProfileDescriptor {
            name: DFLASH_PROFILE_NAME.to_owned(),
            version: DFLASH_Q4K_PROFILE_VERSION,
            body_hash: content_hash(
                "tentaforge-dflash-profile",
                5,
                b"amd-dflash-drafter/5: shape TFDFSH06, then a TFDFSH01 to TFDFSH05 shape; that shape's layout with every projection (context parts, context key and value, query, key, value, output, gate, up, down) ggml block_q4_K row-major, 144-byte blocks of 256 columns as the GGUF file stores them; convolution and selector projections q8_0 interleaved; f32 vectors; bf16 tables; 256-byte alignment",
            )?,
            schema_ref: content_hash("tentaforge-profile-schema", 1, DFLASH_PROFILE_NAME.as_bytes())?,
        });
    }
    if version == DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION {
        return Ok(ProfileDescriptor {
            name: DFLASH_PROFILE_NAME.to_owned(),
            version: DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION,
            body_hash: content_hash(
                "tentaforge-dflash-profile",
                3,
                b"amd-dflash-drafter/3: amd-dflash-drafter/2's layout; shape TFDFSH04: TFDFSH02's fields, then one u64 a layer (0 no mask, r + 1 a causal layer of radius r)",
            )?,
            schema_ref: content_hash("tentaforge-profile-schema", 1, DFLASH_PROFILE_NAME.as_bytes())?,
        });
    }
    if version != DFLASH_SELECTOR_PROFILE_VERSION {
        return Err(refused("an unknown drafter profile version"));
    }
    Ok(ProfileDescriptor {
        name: DFLASH_PROFILE_NAME.to_owned(),
        version: DFLASH_SELECTOR_PROFILE_VERSION,
        body_hash: content_hash(
            "tentaforge-dflash-profile",
            2,
            b"amd-dflash-drafter/2: amd-dflash-drafter/1, then the q8_0 selector projection; then bf16 predecessor and successor codebooks [vocabulary, rank], host tables past the device part",
        )?,
        schema_ref: content_hash("tentaforge-profile-schema", 1, DFLASH_PROFILE_NAME.as_bytes())?,
    })
}

/// Whether a profile descriptor names the drafter profile, by name and version.
#[must_use]
pub fn is_dflash_profile(name: &str, version: u32) -> bool {
    name == DFLASH_PROFILE_NAME
        && matches!(
            version,
            DFLASH_PROFILE_VERSION
                | DFLASH_SELECTOR_PROFILE_VERSION
                | DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION
                | DFLASH_UNPROPOSED_PROFILE_VERSION
                | DFLASH_Q4K_PROFILE_VERSION
        )
}

/// Whether a drafter profile `version` is the one a shape of this kind loads under.
#[must_use]
pub fn dflash_profile_fits(shape: &DFlashShape, version: u32) -> bool {
    version == dflash_profile_version_of(shape)
}

/// **Encodes a drafter shape** as the drafter load's resident metadata: a magic, then every field
/// little-endian, then the target layers. A shape's words never proposed are written only where it is windowed without
/// a selector (`TFDFSH05`); [`decode_dflash_shape`] refuses them anywhere else.
#[must_use]
pub fn encode_dflash_shape(shape: &DFlashShape) -> Vec<u8> {
    let unproposed = !shape.never_proposed.is_empty();
    let mut out =
        Vec::with_capacity(116 + 4 * (shape.target_layers.len() + shape.never_proposed.len()));
    out.extend_from_slice(if unproposed {
        UNPROPOSED_SHAPE_MAGIC
    } else if shape.selector.is_some() && shape.has_layer_windows() {
        WINDOWED_SELECTOR_SHAPE_MAGIC
    } else if shape.selector.is_some() {
        SELECTOR_SHAPE_MAGIC
    } else if shape.has_layer_windows() {
        WINDOWED_SHAPE_MAGIC
    } else {
        SHAPE_MAGIC
    });
    for value in [
        shape.model_dim,
        shape.hidden_dim,
        shape.block_size,
        shape.layers,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
        shape.conv_group,
        shape.radius,
    ] {
        out.extend_from_slice(&(value as u64).to_le_bytes());
    }
    out.extend_from_slice(&shape.mask_token.to_le_bytes());
    out.extend_from_slice(&shape.vocabulary.to_le_bytes());
    out.extend_from_slice(&shape.rope_base.to_bits().to_le_bytes());
    out.extend_from_slice(&shape.epsilon.to_bits().to_le_bytes());
    out.extend_from_slice(&(shape.target_layers.len() as u32).to_le_bytes());
    for layer in &shape.target_layers {
        out.extend_from_slice(&layer.to_le_bytes());
    }
    if let Some(selector) = shape.selector {
        out.extend_from_slice(&(selector.rank as u64).to_le_bytes());
        out.extend_from_slice(&(selector.top_k as u64).to_le_bytes());
    }
    if shape.has_layer_windows() {
        for window in &shape.windows {
            out.extend_from_slice(&window.map_or(0, |radius| radius as u64 + 1).to_le_bytes());
        }
    }
    if unproposed {
        out.extend_from_slice(&(shape.never_proposed.len() as u32).to_le_bytes());
        for word in &shape.never_proposed {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    out
}

/// **Encodes the metadata of an image of `shape` whose projections are `projections`**: the shape's own encoding
/// ([`encode_dflash_shape`]) for `Q8_0` projections, behind `TFDFSH06` for `Q4_K` ones.
#[must_use]
pub fn encode_dflash_image_shape(shape: &DFlashShape, projections: DFlashEncoding) -> Vec<u8> {
    match projections {
        DFlashEncoding::Q8_0 => encode_dflash_shape(shape),
        DFlashEncoding::Q4K => {
            let mut out = Q4K_SHAPE_MAGIC.to_vec();
            out.extend_from_slice(&encode_dflash_shape(shape));
            out
        }
    }
}

/// **Decodes a drafter load's metadata for a drafter pass that reads `Q8_0` projections only**: an image whose
/// projections are `Q4_K` (`TFDFSH06`, profile version 5) is refused by name, anything else as
/// [`decode_dflash_image_shape`] refuses it.
pub fn decode_dflash_shape(bytes: &[u8]) -> ExecutionArtifactResult<DFlashShape> {
    match decode_dflash_image_shape(bytes)? {
        (shape, DFlashEncoding::Q8_0) => Ok(shape),
        (_, DFlashEncoding::Q4K) => Err(refused(
            "the drafter's projections are resident Q4_K (TFDFSH06, profile version 5, a GGUF drafter's own blocks): \
             this backend's drafter pass reads Q8_0 projections only",
        )),
    }
}

/// **Decodes a drafter load's metadata and how its projections are resident**, refusing anything that is not exactly one
/// encoded shape whose layout the resident products can read.
pub fn decode_dflash_image_shape(
    bytes: &[u8],
) -> ExecutionArtifactResult<(DFlashShape, DFlashEncoding)> {
    match bytes.strip_prefix(Q4K_SHAPE_MAGIC.as_slice()) {
        Some(inner) => {
            let shape = decode_shape(inner)?;
            DFlashLayout::with_projections(&shape, DFlashEncoding::Q4K)?;
            Ok((shape, DFlashEncoding::Q4K))
        }
        None => Ok((decode_shape(bytes)?, DFlashEncoding::Q8_0)),
    }
}

/// Decodes one encoded shape (`TFDFSH01` to `TFDFSH05`).
fn decode_shape(bytes: &[u8]) -> ExecutionArtifactResult<DFlashShape> {
    let malformed = || refused("the drafter metadata is malformed");
    let mut at = 0_usize;
    let mut take = |length: usize| -> ExecutionArtifactResult<&[u8]> {
        let piece = bytes.get(at..at + length).ok_or_else(malformed)?;
        at += length;
        Ok(piece)
    };
    let (selected, windowed, unproposed) = match take(8)? {
        magic if magic == SHAPE_MAGIC => (false, false, false),
        magic if magic == SELECTOR_SHAPE_MAGIC => (true, false, false),
        magic if magic == WINDOWED_SHAPE_MAGIC => (false, true, false),
        magic if magic == WINDOWED_SELECTOR_SHAPE_MAGIC => (true, true, false),
        magic if magic == UNPROPOSED_SHAPE_MAGIC => (false, true, true),
        _ => return Err(malformed()),
    };
    let mut wide = [0_usize; 9];
    for value in &mut wide {
        let word = u64::from_le_bytes(take(8)?.try_into().map_err(|_| malformed())?);
        *value = usize::try_from(word).map_err(|_| malformed())?;
    }
    let mut word = || -> ExecutionArtifactResult<u32> {
        Ok(u32::from_le_bytes(
            take(4)?.try_into().map_err(|_| malformed())?,
        ))
    };
    let mask_token = word()?;
    let vocabulary = word()?;
    let rope_base = f32::from_bits(word()?);
    let epsilon = f32::from_bits(word()?);
    let count = usize::try_from(word()?).map_err(|_| malformed())?;
    if count == 0 || count > MAX_TARGET_LAYERS {
        return Err(malformed());
    }
    let mut target_layers = Vec::with_capacity(count);
    for _ in 0..count {
        target_layers.push(word()?);
    }
    let selector = if selected {
        let mut wide = || -> ExecutionArtifactResult<usize> {
            let word = u64::from_le_bytes(take(8)?.try_into().map_err(|_| malformed())?);
            usize::try_from(word).map_err(|_| malformed())
        };
        Some(DFlashSelector {
            rank: wide()?,
            top_k: wide()?,
        })
    } else {
        None
    };
    let mut windows = Vec::new();
    if windowed {
        for _ in 0..wide[3] {
            let word = u64::from_le_bytes(take(8)?.try_into().map_err(|_| malformed())?);
            windows.push(match word {
                0 => None,
                word => Some(usize::try_from(word - 1).map_err(|_| malformed())?),
            });
        }
    }
    let mut never_proposed = Vec::new();
    if unproposed {
        let count = u32::from_le_bytes(take(4)?.try_into().map_err(|_| malformed())?) as usize;
        if count == 0 || count > MAX_NEVER_PROPOSED {
            return Err(malformed());
        }
        for _ in 0..count {
            never_proposed.push(u32::from_le_bytes(
                take(4)?.try_into().map_err(|_| malformed())?,
            ));
        }
    }
    if at != bytes.len() {
        return Err(malformed());
    }
    let [
        model_dim,
        hidden_dim,
        block_size,
        layers,
        heads,
        kv_heads,
        head_dim,
        conv_group,
        radius,
    ] = wide;
    let shape = DFlashShape {
        model_dim,
        hidden_dim,
        block_size,
        mask_token,
        target_layers,
        layers,
        heads,
        kv_heads,
        head_dim,
        rope_base,
        epsilon,
        conv_group,
        radius,
        vocabulary,
        selector,
        windows,
        never_proposed,
    };
    let sane = shape.block_size >= 2
        && shape.never_proposed.is_sorted_by(|a, b| a < b)
        && shape
            .never_proposed
            .last()
            .is_none_or(|word| *word < shape.vocabulary)
        && shape.block_size <= 32
        && shape.mask_token < shape.vocabulary
        && rope_base.is_finite()
        && rope_base > 0.0
        && epsilon.is_finite()
        && epsilon > 0.0;
    if !sane {
        return Err(malformed());
    }
    DFlashLayout::of(&shape)?;
    Ok(shape)
}

/// **A drafter load's manifest and metadata**, for `image` laid out for `shape`.
#[derive(Clone, Debug)]
pub struct DFlashArtifact {
    pub manifest: ExecutionManifest,
    pub metadata: Vec<u8>,
}

/// The binding a drafter manifest declares: the schema id, version and hash.
#[derive(Clone, Debug)]
pub struct DFlashBinding {
    pub id: String,
    pub version: u32,
    pub hash: ContentHash,
}

/// **Builds a drafter load's manifest**: one weights span holding the image as one tensor whose
/// ADR-0035 leaves are `leaves`, and a constants span holding the encoded shape as the resident
/// metadata section.
pub fn dflash_artifact(
    shape: &DFlashShape,
    projections: DFlashEncoding,
    image_length: u64,
    leaves: Vec<ChunkDigest>,
    snapshot_hash: ContentHash,
    binding: &DFlashBinding,
) -> ExecutionArtifactResult<DFlashArtifact> {
    let layout = DFlashLayout::with_projections(shape, projections)?;
    if image_length != layout.total_bytes() as u64 {
        return Err(refused("the image is not its layout's length"));
    }
    let metadata = encode_dflash_image_shape(shape, projections);
    let manifest = image_manifest(&ImageManifest {
        profile: dflash_profile_version(dflash_image_profile_version(shape, projections))?,
        metadata: &metadata,
        image_length,
        leaves,
        snapshot_hash,
        binding,
        tensor_name: DFLASH_IMAGE_TENSOR,
        encoding: projections.image_encoding(),
        provenance: "dflash",
    })?;
    Ok(DFlashArtifact { manifest, metadata })
}

/// What a single-image drafter manifest is built from: shared by every drafter kind whose weights
/// are one tensor and whose shape is one metadata section (DFlash, MTP).
pub(crate) struct ImageManifest<'a> {
    pub profile: ProfileDescriptor,
    pub metadata: &'a [u8],
    pub image_length: u64,
    pub leaves: Vec<ChunkDigest>,
    pub snapshot_hash: ContentHash,
    pub binding: &'a DFlashBinding,
    pub tensor_name: &'a str,
    pub encoding: u32,
    pub provenance: &'a str,
}

/// **Builds the manifest of a one-image drafter**: a weights span holding the image as one tensor
/// and a constants span holding the metadata as the resident metadata section. The encode at the
/// end is the validation every reader of the manifest runs.
pub(crate) fn image_manifest(
    spec: &ImageManifest<'_>,
) -> ExecutionArtifactResult<ExecutionManifest> {
    let image_length = spec.image_length;
    let metadata = spec.metadata;
    let placeholder = |schema: &str, version: u32| -> ExecutionArtifactResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(schema, version).map_err(|_| refused("a schema name is invalid"))?,
            [0; 32],
        ))
    };
    let constants_start = image_length.next_multiple_of(256);
    let metadata_hash = content_hash("tentaforge-model-section", 1, metadata)?;
    let manifest = ExecutionManifest {
        profile: spec.profile.clone(),
        model_snapshot_hash: spec.snapshot_hash.clone(),
        binding_schema_id: spec.binding.id.clone(),
        binding_schema_version: spec.binding.version,
        binding_schema_hash: spec.binding.hash.clone(),
        schedule_class: 1,
        schedule_hash: metadata_hash.clone(),
        spans: vec![
            SpanDescriptor {
                ordinal: 0,
                kind: 0,
                arena_offset: 0,
                length: image_length,
                alignment: 256,
                hash: placeholder("tentaforge-model-span", 2)?,
            },
            SpanDescriptor {
                ordinal: 1,
                kind: 1,
                arena_offset: constants_start,
                length: (metadata.len() as u64).next_multiple_of(256),
                alignment: 256,
                hash: placeholder("tentaforge-model-span", 2)?,
            },
        ],
        tensors: vec![ManifestTensorDescriptor {
            role: 0,
            name: spec.tensor_name.to_owned(),
            dimensions: vec![image_length],
            encoding: spec.encoding,
            span: 0,
            offset: 0,
            length: image_length,
            alignment: 256,
            chunks: spec.leaves.clone(),
            hash: placeholder("tentaforge-model-tensor", 2)?,
            provenance: spec.provenance.to_owned(),
        }],
        sections: vec![SectionDescriptor {
            kind: 1,
            span: 1,
            offset: 0,
            length: metadata.len() as u64,
            alignment: 8,
            hash: metadata_hash,
        }],
        regions: vec![RegionDescriptor {
            ordinal: 0,
            kind: 0,
            section_start: 0,
            section_count: 1,
            state_role: 1,
            hash: spec.snapshot_hash.clone(),
        }],
    }
    .with_derived_hashes()?;
    manifest.encode()?;
    Ok(manifest)
}

/// **One rank's share of a DFlash drafter split over a tensor group of `ranks` cards by key heads** (ADR-0049, the
/// drafter's cache split as the target's: vLLM's `DFlashQwen3Attention` cuts a DFlash drafter so, each rank its query
/// heads, the key heads they read and its rows of the feed-forward): the query, key, value and context key and value
/// planes by the rank's rows, the output projection by its columns (its query heads), gate and up by its hidden rows
/// and down by its hidden columns, so a layer's attention output and feed-forward output are partials the group sums.
/// The context projection, the convolutions, the norms and the selector stay whole on every rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlashRankShare {
    /// Rows of the query plane this rank holds (its query heads' outputs) and columns of the output projection.
    pub query_rows: core::ops::Range<usize>,
    /// Rows of the key, value, context key and context value planes this rank holds (its key heads).
    pub kv_rows: core::ops::Range<usize>,
    /// Rows of the gate and up planes and columns of the down plane this rank holds.
    pub hidden: core::ops::Range<usize>,
}

/// **Every rank's share of a DFlash drafter over `ranks` cards**, refused where the cut by key heads is not exact: the
/// key heads cut evenly, each rank's query width and hidden width whole steps, its key rows whole interleave groups. A
/// group of more cards than the drafter's key heads is refused here: its drafter is left out (the owner's rule of
/// 2026-12-12, no slice program for a drafter nothing runs).
pub fn dflash_rank_shares(
    shape: &DFlashShape,
    ranks: usize,
) -> ExecutionArtifactResult<Vec<DFlashRankShare>> {
    if ranks == 0
        || !shape.kv_heads.is_multiple_of(ranks)
        || !shape.hidden_dim.is_multiple_of(ranks)
    {
        return Err(refused(
            "the drafter's key heads or hidden width do not cut over the group",
        ));
    }
    let query = shape.query_width() / ranks;
    let kv = shape.kv_width() / ranks;
    let hidden = shape.hidden_dim / ranks;
    if !query.is_multiple_of(DFLASH_Q8_STEP_COLUMNS)
        || !hidden.is_multiple_of(DFLASH_Q8_STEP_COLUMNS)
        || !kv.is_multiple_of(INTERLEAVE_ROWS)
    {
        return Err(refused(
            "a rank's query or hidden width is not whole steps, or its key rows not whole groups",
        ));
    }
    Ok((0..ranks)
        .map(|rank| DFlashRankShare {
            query_rows: rank * query..(rank + 1) * query,
            kv_rows: rank * kv..(rank + 1) * kv,
            hidden: rank * hidden..(rank + 1) * hidden,
        })
        .collect())
}

/// **The shape a rank's drafter computes over**: the drafter's own with `heads`, `kv_heads` and `hidden_dim` cut to one
/// rank's share of a group of `ranks`, so a rank's pass is a pass of this shape over [`cut_dflash_rank_image`]'s image,
/// which is this shape's own layout ([`DFlashLayout::of`]). Refused where [`dflash_rank_shares`] refuses the group.
pub fn dflash_rank_shape(
    shape: &DFlashShape,
    ranks: usize,
) -> ExecutionArtifactResult<DFlashShape> {
    dflash_rank_shares(shape, ranks)?;
    Ok(DFlashShape {
        heads: shape.heads / ranks,
        kv_heads: shape.kv_heads / ranks,
        hidden_dim: shape.hidden_dim / ranks,
        ..shape.clone()
    })
}

/// **One byte range of a rank's image copied from the whole image** ([`DFlashLayout::rank_copies`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashCopy {
    pub source: usize,
    pub destination: usize,
    pub length: usize,
}

impl DFlashLayout {
    /// **Where every byte of a rank's image comes from in the whole image** (`self`, the whole shape's layout; `rank`
    /// the layout of [`dflash_rank_shape`], or of a backend's rank shape whose feed-forward is padded wider than its
    /// share to its products' unit): copies of whole byte ranges, in the rank layout's order. A plane cut by rows (the
    /// query, key, value and context key and value planes, gate and up) is one range of the share's rows, its interleave
    /// groups standing together; a plane cut by columns (output, down) one range a row group of the share's columns,
    /// each at its row group's place in the rank's plane; everything else whole. A rank plane's rows or columns past the
    /// share receive no copy and stay zero (zero blocks: zero weights). Refused when `rank` is not a rank layout of this
    /// one or a plane is narrower than its share.
    pub fn rank_copies(
        &self,
        rank: &Self,
        share: &DFlashRankShare,
    ) -> ExecutionArtifactResult<Vec<DFlashCopy>> {
        if rank.matrices.len() != self.matrices.len()
            || rank.vectors.len() != self.vectors.len()
            || rank.tables.len() != self.tables.len()
            || rank.projections != self.projections
        {
            return Err(refused("the rank layout is not this layout's"));
        }
        let mut copies = Vec::new();
        for ((kind, index, whole), (rank_kind, rank_index, cut)) in
            self.matrices.iter().zip(&rank.matrices)
        {
            if kind != rank_kind || index != rank_index || whole.encoding != cut.encoding {
                return Err(refused("the rank layout is not this layout's"));
            }
            // an interleave group of `Q8_0` steps, or one row of a `Q4_K` plane, a step's bytes each
            let rows_a_group = whole.encoding.group_rows();
            let group = rows_a_group * whole.encoding.step_bytes();
            let steps = |columns: usize| columns / DFLASH_Q8_STEP_COLUMNS;
            let by_rows = match kind {
                DFlashMatrix::Query => Some(&share.query_rows),
                DFlashMatrix::Key
                | DFlashMatrix::Value
                | DFlashMatrix::ContextKey
                | DFlashMatrix::ContextValue => Some(&share.kv_rows),
                DFlashMatrix::Gate | DFlashMatrix::Up => Some(&share.hidden),
                _ => None,
            };
            let by_columns = match kind {
                DFlashMatrix::Output => Some(&share.query_rows),
                DFlashMatrix::Down => Some(&share.hidden),
                _ => None,
            };
            if let Some(columns) = by_columns {
                if cut.rows != whole.rows
                    || columns.end > whole.columns
                    || columns.len() > cut.columns
                    || !columns.start.is_multiple_of(DFLASH_Q8_STEP_COLUMNS)
                    || !columns.len().is_multiple_of(DFLASH_Q8_STEP_COLUMNS)
                {
                    return Err(refused("a plane cut by columns names other rows"));
                }
                let first_step = columns.start / DFLASH_Q8_STEP_COLUMNS;
                for row_group in 0..whole.rows / rows_a_group {
                    copies.push(DFlashCopy {
                        source: whole.offset
                            + (row_group * steps(whole.columns) + first_step) * group,
                        destination: cut.offset + row_group * steps(cut.columns) * group,
                        length: steps(columns.len()) * group,
                    });
                }
            } else if let Some(rows) = by_rows {
                if cut.columns != whole.columns
                    || rows.end > whole.rows
                    || rows.len() > cut.rows
                    || !rows.start.is_multiple_of(INTERLEAVE_ROWS)
                    || !rows.len().is_multiple_of(rows_a_group)
                {
                    return Err(refused("a plane cut by rows past its rows"));
                }
                copies.push(DFlashCopy {
                    source: whole.offset
                        + (rows.start / rows_a_group) * steps(whole.columns) * group,
                    destination: cut.offset,
                    length: rows.len() / rows_a_group * steps(whole.columns) * group,
                });
            } else {
                if cut.rows != whole.rows || cut.columns != whole.columns {
                    return Err(refused("the rank layout is not this layout's"));
                }
                copies.push(DFlashCopy {
                    source: whole.offset,
                    destination: cut.offset,
                    length: whole.bytes(),
                });
            }
        }
        for ((_, _, whole), (_, _, cut)) in self.vectors.iter().zip(&rank.vectors) {
            if whole.elements != cut.elements {
                return Err(refused("the rank layout is not this layout's"));
            }
            copies.push(DFlashCopy {
                source: whole.offset,
                destination: cut.offset,
                length: whole.elements * 4,
            });
        }
        for ((_, whole), (_, cut)) in self.tables.iter().zip(&rank.tables) {
            copies.push(DFlashCopy {
                source: whole.offset,
                destination: cut.offset,
                length: whole.bytes(),
            });
        }
        copies.sort_by_key(|copy| copy.destination);
        Ok(copies)
    }
}

/// **Cuts a rank's image out of the whole image** by [`DFlashLayout::rank_copies`]: `image` is `whole`'s, the answer
/// `rank`'s, zero wherever no copy lands.
pub fn cut_dflash_rank_image(
    whole: &DFlashLayout,
    rank: &DFlashLayout,
    share: &DFlashRankShare,
    image: &[u8],
) -> ExecutionArtifactResult<Vec<u8>> {
    if image.len() != whole.total_bytes() {
        return Err(refused("the image is not its layout's length"));
    }
    let mut cut = vec![0_u8; rank.total_bytes()];
    for copy in whole.rank_copies(rank, share)? {
        let source = image
            .get(copy.source..copy.source + copy.length)
            .ok_or_else(|| refused("a copy past the whole image"))?;
        cut.get_mut(copy.destination..copy.destination + copy.length)
            .ok_or_else(|| refused("a copy past the rank's image"))?
            .copy_from_slice(source);
    }
    Ok(cut)
}

#[cfg(test)]
mod dflash_layout_tests {
    use super::*;

    /// **A rank's image holds its share of every plane, and the group's shares cover the drafter once** (the drafter
    /// split by key heads): the rank layout is the rank shape's own; every byte of a query, key or value plane's rank
    /// rows, and every step of the output and down planes' rank columns, comes from the whole image's same element; and a
    /// group of more cards than key heads is refused.
    /// **A rank layout whose feed-forward is padded past its share holds the share and zeros past it** (a backend's
    /// `Q4_K` step product takes whole pairs of 256-column blocks: Muse Glimmer's drafter's 9,984 columns a rank of a pair,
    /// padded to 10,240 on AMD): gate and up hold the share's rows and zero rows after them, down each row's share of
    /// blocks and a zero block after it (a zero `Q4_K` block is zero weights), and a plane narrower than its share is
    /// refused.
    ///
    /// **Mutation caught:** a padded plane copied at its own width (the rows past the share read from the next rank's), a
    /// row of down landing at the share's stride instead of the padded plane's.
    #[test]
    fn a_padded_rank_image_holds_its_share_and_zeros_past_it() {
        let mut shape = mirai();
        shape.model_dim = 512;
        shape.hidden_dim = 1536;
        shape.heads = 8;
        shape.kv_heads = 2;
        shape.head_dim = 64;
        shape.target_layers = vec![1, 2];
        shape.layers = 2;
        shape.conv_group = 16;
        let q4k = DFlashEncoding::Q4K;
        let whole = DFlashLayout::with_projections(&shape, q4k).expect("whole");
        let image: Vec<u8> = (0..whole.total_bytes())
            .map(|at| (at.wrapping_mul(2_654_435_761) >> 7) as u8 | 1)
            .collect();
        // (a rank's feed-forward share of three 256-column blocks, padded to four)
        let mut rank_shape = dflash_rank_shape(&shape, 2).expect("rank shape");
        assert_eq!(rank_shape.hidden_dim, 768);
        rank_shape.hidden_dim = 1024;
        let rank = DFlashLayout::with_projections(&rank_shape, q4k).expect("rank layout");
        let block = DFLASH_Q4K_BLOCK_BYTES;
        for share in dflash_rank_shares(&shape, 2).expect("a pair") {
            let cut = cut_dflash_rank_image(&whole, &rank, &share, &image).expect("cut");
            for layer in 0..shape.layers {
                let (w, r) = (
                    whole.placed_matrix(DFlashMatrix::Up, layer).expect("up"),
                    rank.placed_matrix(DFlashMatrix::Up, layer)
                        .expect("rank up"),
                );
                let row = w.columns / 256 * block;
                let real = share.hidden.len() * row;
                assert_eq!(
                    &cut[r.offset..r.offset + real],
                    &image[w.offset + share.hidden.start * row..][..real]
                );
                assert!(
                    cut[r.offset + real..r.offset + r.bytes()]
                        .iter()
                        .all(|b| *b == 0)
                );
                let (w, r) = (
                    whole
                        .placed_matrix(DFlashMatrix::Down, layer)
                        .expect("down"),
                    rank.placed_matrix(DFlashMatrix::Down, layer)
                        .expect("rank down"),
                );
                let (whole_row, rank_row) = (w.columns / 256 * block, r.columns / 256 * block);
                let real = share.hidden.len() / 256 * block;
                for row in 0..w.rows {
                    let at = r.offset + row * rank_row;
                    assert_eq!(
                        &cut[at..at + real],
                        &image[w.offset + row * whole_row + share.hidden.start / 256 * block..]
                            [..real]
                    );
                    assert!(cut[at + real..at + rank_row].iter().all(|b| *b == 0));
                }
            }
        }
        // (a plane narrower than its share is refused)
        let mut narrow = rank_shape.clone();
        narrow.hidden_dim = 512;
        let narrow = DFlashLayout::with_projections(&narrow, q4k).expect("narrow layout");
        let share = &dflash_rank_shares(&shape, 2).expect("a pair")[0];
        assert!(whole.rank_copies(&narrow, share).is_err());
    }

    #[test]
    fn a_rank_image_holds_its_share_of_every_plane() {
        let mut shape = mirai();
        shape.model_dim = 512;
        shape.hidden_dim = 1024;
        shape.heads = 8;
        shape.kv_heads = 2;
        shape.head_dim = 64;
        shape.target_layers = vec![1, 2];
        shape.layers = 2;
        shape.conv_group = 16;
        assert!(dflash_rank_shares(&shape, 4).is_err());
        let whole = DFlashLayout::of(&shape).expect("whole");
        let image: Vec<u8> = (0..whole.total_bytes())
            .map(|at| (at.wrapping_mul(2_654_435_761) >> 7) as u8)
            .collect();
        let shares = dflash_rank_shares(&shape, 2).expect("a pair");
        let group = INTERLEAVE_ROWS * DFLASH_Q8_STEP_BYTES;
        for share in &shares {
            let rank_shape = dflash_rank_shape(&shape, 2).expect("rank shape");
            let rank = DFlashLayout::of(&rank_shape).expect("rank layout");
            let cut = cut_dflash_rank_image(&whole, &rank, share, &image).expect("cut");
            assert_eq!(cut.len(), rank.total_bytes());
            for layer in 0..shape.layers {
                for (kind, first) in [
                    (DFlashMatrix::Query, share.query_rows.start),
                    (DFlashMatrix::Key, share.kv_rows.start),
                    (DFlashMatrix::ContextValue, share.kv_rows.start),
                    (DFlashMatrix::Up, share.hidden.start),
                ] {
                    let (w, r) = (
                        whole.placed_matrix(kind, layer).expect("whole plane"),
                        rank.placed_matrix(kind, layer).expect("rank plane"),
                    );
                    let from = w.offset
                        + first / INTERLEAVE_ROWS * (w.columns / DFLASH_Q8_STEP_COLUMNS) * group;
                    assert_eq!(
                        &cut[r.offset..r.offset + r.bytes()],
                        &image[from..from + r.bytes()]
                    );
                }
                for (kind, first) in [
                    (DFlashMatrix::Output, share.query_rows.start),
                    (DFlashMatrix::Down, share.hidden.start),
                ] {
                    let (w, r) = (
                        whole.placed_matrix(kind, layer).expect("whole plane"),
                        rank.placed_matrix(kind, layer).expect("rank plane"),
                    );
                    let (ws, rs) = (
                        w.columns / DFLASH_Q8_STEP_COLUMNS,
                        r.columns / DFLASH_Q8_STEP_COLUMNS,
                    );
                    for row_group in 0..w.rows / INTERLEAVE_ROWS {
                        let from =
                            w.offset + (row_group * ws + first / DFLASH_Q8_STEP_COLUMNS) * group;
                        let to = r.offset + row_group * rs * group;
                        assert_eq!(&cut[to..to + rs * group], &image[from..from + rs * group]);
                    }
                }
                let (w, r) = (
                    whole
                        .placed_matrix(DFlashMatrix::MixerConv, layer)
                        .expect("whole conv"),
                    rank.placed_matrix(DFlashMatrix::MixerConv, layer)
                        .expect("rank conv"),
                );
                assert_eq!(
                    &cut[r.offset..r.offset + r.bytes()],
                    &image[w.offset..w.offset + w.bytes()]
                );
            }
        }
    }

    /// **A selector drafter's rank image keeps its convolutions, its selector projection and its codebooks whole**
    /// (RadixArk's Qwen4-35B-A3B DFlash 2 drafter split over a pair by key heads): both convolutions of every layer, the
    /// selector's projection and both host tables are copied byte for byte from the whole image into each rank's, and
    /// the rank layout's device part ends where the rank shape's own does.
    #[test]
    fn a_selector_rank_image_keeps_its_convolutions_and_selector_whole() {
        let shape = DFlashShape {
            model_dim: 512,
            hidden_dim: 1024,
            vocabulary: 2048,
            ..qwen4()
        };
        let whole = DFlashLayout::of(&shape).expect("whole");
        let image: Vec<u8> = (0..whole.total_bytes())
            .map(|at| (at.wrapping_mul(2_654_435_761) >> 9) as u8)
            .collect();
        let rank_shape = dflash_rank_shape(&shape, 2).expect("rank shape");
        assert_eq!((rank_shape.heads, rank_shape.kv_heads), (8, 1));
        let rank = DFlashLayout::of(&rank_shape).expect("rank layout");
        assert!(!rank.tables.is_empty());
        for share in &dflash_rank_shares(&shape, 2).expect("a pair") {
            let cut = cut_dflash_rank_image(&whole, &rank, share, &image).expect("cut");
            let mut whole_planes = vec![(DFlashMatrix::SelectorProjection, 0)];
            for layer in 0..shape.layers {
                whole_planes.push((DFlashMatrix::MixerConv, layer));
                whole_planes.push((DFlashMatrix::MlpConv, layer));
            }
            for (kind, layer) in whole_planes {
                let (w, r) = (
                    whole.placed_matrix(kind, layer).expect("whole plane"),
                    rank.placed_matrix(kind, layer).expect("rank plane"),
                );
                assert_eq!(w.bytes(), r.bytes(), "{kind:?} {layer}");
                assert_eq!(
                    &cut[r.offset..r.offset + r.bytes()],
                    &image[w.offset..w.offset + w.bytes()],
                    "{kind:?} {layer}"
                );
            }
            for ((_, w), (_, r)) in whole.tables.iter().zip(&rank.tables) {
                assert_eq!(w.bytes(), r.bytes());
                assert_eq!(
                    &cut[r.offset..r.offset + r.bytes()],
                    &image[w.offset..w.offset + w.bytes()]
                );
            }
        }
    }

    fn mirai() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5120,
            hidden_dim: 17408,
            block_size: 16,
            mask_token: 248_070,
            target_layers: vec![5, 19, 33, 47, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: None,
            windows: Vec::new(),
        }
    }

    fn inco() -> DFlashShape {
        DFlashShape {
            block_size: 8,
            selector: Some(DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            ..mirai()
        }
    }

    /// **A shape whose layers attend under their own windows crosses the metadata whole** (z-lab's
    /// Gemma 4 31B drafter): four causal layers of radius 2047 and a last one over the whole context
    /// decode to the same shape, and a window list of another length is refused.
    #[test]
    fn a_shape_of_layer_windows_round_trips_and_a_wrong_count_is_refused() {
        let shape = DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 5376,
            hidden_dim: 21504,
            block_size: 16,
            mask_token: 4,
            target_layers: vec![1, 12, 23, 35, 46, 57],
            layers: 5,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1_000_000.0,
            epsilon: 1e-6,
            conv_group: 0,
            radius: 2047,
            vocabulary: 262_144,
            selector: None,
            windows: vec![Some(2047), Some(2047), Some(2047), Some(2047), None],
        };
        let bytes = encode_dflash_shape(&shape);
        assert_eq!(decode_dflash_shape(&bytes).unwrap(), shape);
        let wrong = DFlashShape {
            windows: vec![Some(2047); 4],
            ..shape
        };
        assert!(DFlashLayout::of(&wrong).is_err());
    }

    /// **The words a draft never proposes cross as `TFDFSH05` under profile version 4** (ADR-0016 amendment of
    /// 2026-12-16): z-lab's Gemma 4 12B drafter with its target's control words round-trips, its windowed bytes are
    /// `TFDFSH03`'s with the list behind them, and a list out of order, past the vocabulary, empty under the magic, past
    /// its bound or beside a selector is refused.
    #[test]
    fn a_shape_naming_words_never_proposed_round_trips_as_version_five() {
        let shape = DFlashShape {
            never_proposed: vec![
                0, 2, 3, 4, 46, 47, 98, 105, 255_999, 256_000, 258_880, 258_884,
            ],
            model_dim: 3840,
            hidden_dim: 7680,
            block_size: 16,
            mask_token: 4,
            target_layers: vec![1, 10, 19, 27, 36, 45],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1_000_000.0,
            epsilon: 1e-6,
            conv_group: 0,
            radius: 2047,
            vocabulary: 262_144,
            selector: None,
            windows: vec![Some(2047), Some(2047), Some(2047), Some(2047), None],
        };
        assert_eq!(
            dflash_profile_version_of(&shape),
            DFLASH_UNPROPOSED_PROFILE_VERSION
        );
        assert!(dflash_profile_of(&shape).is_ok());
        assert!(is_dflash_profile(
            DFLASH_PROFILE_NAME,
            DFLASH_UNPROPOSED_PROFILE_VERSION
        ));
        DFlashLayout::of(&shape).unwrap();
        let bytes = encode_dflash_shape(&shape);
        assert_eq!(&bytes[..8], b"TFDFSH05");
        assert_eq!(decode_dflash_shape(&bytes).unwrap(), shape);
        let plain = DFlashShape {
            never_proposed: Vec::new(),
            ..shape.clone()
        };
        let plain_bytes = encode_dflash_shape(&plain);
        assert_eq!(&plain_bytes[..8], b"TFDFSH03");
        assert_eq!(bytes[8..plain_bytes.len()], plain_bytes[8..]);
        assert_eq!(dflash_profile_version_of(&plain), DFLASH_PROFILE_VERSION);
        let list_at = plain_bytes.len();
        let with_list = |words: &[u32]| {
            let mut out = bytes[..list_at].to_vec();
            out.extend_from_slice(&(words.len() as u32).to_le_bytes());
            for word in words {
                out.extend_from_slice(&word.to_le_bytes());
            }
            out
        };
        assert_eq!(
            decode_dflash_shape(&with_list(&shape.never_proposed)).unwrap(),
            shape
        );
        assert!(decode_dflash_shape(&with_list(&[5, 3])).is_err());
        assert!(decode_dflash_shape(&with_list(&[7, 7])).is_err());
        assert!(decode_dflash_shape(&with_list(&[262_144])).is_err());
        assert!(decode_dflash_shape(&with_list(&[])).is_err());
        let past: Vec<u32> = (0..=MAX_NEVER_PROPOSED as u32).collect();
        assert!(decode_dflash_shape(&with_list(&past)).is_err());
        assert!(decode_dflash_shape(&bytes[..bytes.len() - 1]).is_err());
        assert!(
            DFlashLayout::of(&DFlashShape {
                never_proposed: vec![9, 1],
                ..shape.clone()
            })
            .is_err()
        );
        assert!(
            DFlashLayout::of(&DFlashShape {
                never_proposed: vec![1],
                windows: Vec::new(),
                ..shape.clone()
            })
            .is_err()
        );
        assert!(
            DFlashLayout::of(&DFlashShape {
                never_proposed: vec![1],
                ..qwen4()
            })
            .is_err()
        );
    }

    /// RadixArk's Qwen4 35B-A3B drafter (ADR-0016 amendment of 2026-12-09): five causal layers of radius 2047, the
    /// convolutions and a selector.
    fn qwen4() -> DFlashShape {
        DFlashShape {
            never_proposed: Vec::new(),
            model_dim: 2048,
            hidden_dim: 6144,
            block_size: 8,
            mask_token: 248_077,
            target_layers: vec![19, 23, 27, 31, 35],
            layers: 5,
            heads: 16,
            kv_heads: 2,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            conv_group: 16,
            radius: 2047,
            vocabulary: 248_320,
            selector: Some(DFlashSelector {
                rank: 256,
                top_k: 16,
            }),
            windows: vec![Some(2047); 5],
        }
    }

    /// **A selector shape with its layers' windows crosses as `TFDFSH04` under profile version 3**: version 2's bytes,
    /// then a word a layer; it decodes to the same shape, a cut word or a window list of another length is refused, its
    /// layout is version 2's (the windows lay nothing out), and the versions do not cross.
    ///
    /// **Mutation caught:** the windows written after a selector dropped (the shape decodes as version 2 and loses them),
    /// the selector dropped beside windows, version 3 not admitted, or a version-2 shape fitting version 3.
    #[test]
    fn a_selector_shape_with_layer_windows_round_trips_as_version_four() {
        let shape = qwen4();
        let bytes = encode_dflash_shape(&shape);
        assert_eq!(&bytes[..8], b"TFDFSH04");
        assert_eq!(bytes.len(), 8 + 9 * 8 + 5 * 4 + 5 * 4 + 2 * 8 + 5 * 8);
        assert_eq!(decode_dflash_shape(&bytes).expect("decoded"), shape);
        assert!(decode_dflash_shape(&bytes[..bytes.len() - 8]).is_err());
        let mut version_two = bytes.clone();
        version_two[..8].copy_from_slice(b"TFDFSH02");
        assert!(decode_dflash_shape(&version_two).is_err());
        let windowless = DFlashShape {
            windows: Vec::new(),
            ..shape.clone()
        };
        assert_eq!(
            DFlashLayout::of(&shape).expect("a layout"),
            DFlashLayout::of(&windowless).expect("a layout")
        );
        let wrong = DFlashShape {
            windows: vec![Some(2047); 4],
            ..shape.clone()
        };
        assert!(DFlashLayout::of(&wrong).is_err());
        // a convolution drafter without a selector has no encoding of windows
        let unencoded = DFlashShape {
            selector: None,
            ..shape.clone()
        };
        assert!(DFlashLayout::of(&unencoded).is_err());
        assert_eq!(dflash_profile_version_of(&shape), 3);
        assert!(dflash_profile_fits(
            &shape,
            DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION
        ));
        assert!(!dflash_profile_fits(
            &shape,
            DFLASH_SELECTOR_PROFILE_VERSION
        ));
        assert!(!dflash_profile_fits(
            &windowless,
            DFLASH_WINDOWED_SELECTOR_PROFILE_VERSION
        ));
        let profile = dflash_profile_of(&shape).expect("version 3");
        assert_eq!(profile.version, 3);
        assert!(is_dflash_profile(&profile.name, profile.version));
        assert_ne!(
            profile.body_hash,
            dflash_profile_version(DFLASH_SELECTOR_PROFILE_VERSION)
                .expect("version 2")
                .body_hash
        );
        assert!(dflash_profile_version(6).is_err());
        // the card's part: about 0.43 GB of `Q8_0` matrices; the two codebooks, 254 MB, stay on the host
        let layout = DFlashLayout::of(&shape).expect("a layout");
        assert_eq!(
            layout.total_bytes() - layout.device_bytes(),
            2 * 248_320 * 256 * 2
        );
    }

    /// **The version-1 bytes of Mirai's shape are unchanged** (TF-P02-095), byte for byte against
    /// the SHA-256 of the encoding computed independently (Python `struct.pack`), and its layout has
    /// no host part.
    #[test]
    fn a_shape_without_a_selector_keeps_its_version_one_bytes() {
        let bytes = encode_dflash_shape(&mirai());
        assert_eq!(&bytes[..8], b"TFDFSH01");
        assert_eq!(bytes.len(), 8 + 9 * 8 + 5 * 4 + 5 * 4);
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(
            hex,
            "30a310c69a3c514a18ad7f8a53c99adb2f81f471c2a570521c8961567cd34044"
        );
        let layout = DFlashLayout::of(&mirai()).expect("a layout");
        assert_eq!(layout.device_bytes(), layout.total_bytes());
        assert!(layout.tables().is_empty());
        assert_eq!(
            dflash_profile_of(&mirai()).expect("v1"),
            dflash_profile().expect("v1")
        );
    }

    /// **A selector shape round-trips as version 2** and lays its codebooks past the card's part.
    #[test]
    fn a_selector_shape_round_trips_and_keeps_its_tables_on_the_host() {
        let shape = inco();
        let bytes = encode_dflash_shape(&shape);
        assert_eq!(&bytes[..8], b"TFDFSH02");
        assert_eq!(decode_dflash_shape(&bytes).expect("decoded"), shape);
        assert!(decode_dflash_shape(&bytes[..bytes.len() - 8]).is_err());
        let layout = DFlashLayout::of(&shape).expect("a layout");
        let projection = layout
            .placed_matrix(DFlashMatrix::SelectorProjection, 0)
            .expect("the projection");
        assert!(projection.offset + projection.bytes() <= layout.device_bytes());
        let first = layout
            .placed_table(DFlashTable::PredecessorCodebook)
            .expect("a table");
        let second = layout
            .placed_table(DFlashTable::SuccessorCodebook)
            .expect("a table");
        assert_eq!(first.offset, layout.device_bytes());
        assert_eq!(first.bytes(), 248_320 * 256 * 2);
        assert_eq!(second.offset, first.offset + first.bytes());
        assert_eq!(layout.total_bytes(), second.offset + second.bytes());
        assert!(dflash_profile_fits(&shape, DFLASH_SELECTOR_PROFILE_VERSION));
        assert!(!dflash_profile_fits(
            &mirai(),
            DFLASH_SELECTOR_PROFILE_VERSION
        ));
        let mut odd = shape;
        odd.selector = Some(DFlashSelector {
            rank: 100,
            top_k: 16,
        });
        assert!(DFlashLayout::of(&odd).is_err());
    }

    #[test]
    fn every_tensor_is_aligned_and_none_overlaps() {
        let layout = DFlashLayout::of(&mirai()).expect("a layout");
        let mut spans: Vec<(usize, usize)> = layout
            .matrices()
            .iter()
            .map(|(_, _, m)| (m.offset, m.offset + m.bytes()))
            .chain(
                layout
                    .vectors()
                    .iter()
                    .map(|(_, _, v)| (v.offset, v.offset + v.elements * 4)),
            )
            .collect();
        spans.sort_unstable();
        for pair in spans.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "{pair:?} overlap");
        }
        assert!(spans.iter().all(|(start, _)| start % DFLASH_ALIGNMENT == 0));
        assert!(spans.last().expect("tensors").1 <= layout.total_bytes());
        // 5 context column blocks, 10 context key/value matrices and 9 matrices a layer.
        assert_eq!(layout.matrices().len(), 5 + 10 + 5 * 9);
        // Each Q8_0 element is 272/256 bytes: about 1.97 GB for the published drafter.
        assert!(layout.total_bytes() > 1_900_000_000 && layout.total_bytes() < 2_100_000_000);
    }

    #[test]
    fn a_shape_the_products_cannot_read_is_refused() {
        let mut shape = mirai();
        shape.hidden_dim = 17_400;
        assert!(DFlashLayout::of(&shape).is_err());
    }

    #[test]
    fn a_shape_round_trips_and_a_damaged_one_is_refused() {
        let shape = mirai();
        let bytes = encode_dflash_shape(&shape);
        assert_eq!(decode_dflash_shape(&bytes).expect("decoded"), shape);
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode_dflash_shape(&longer).is_err());
        assert!(decode_dflash_shape(&bytes[..bytes.len() - 1]).is_err());
        let mut masked = shape.clone();
        masked.mask_token = masked.vocabulary;
        assert!(decode_dflash_shape(&encode_dflash_shape(&masked)).is_err());
    }

    #[test]
    fn a_drafter_manifest_encodes_and_decodes_whole() {
        let shape = mirai();
        let length = DFlashLayout::of(&shape).expect("layout").total_bytes() as u64;
        let leaves = vec![[7_u8; 32]; crate::chunk_count(length).expect("count")];
        let hash = |value: u8| {
            ContentHash::new(
                SchemaId::new("tentaforge-model-snapshot", 1).expect("id"),
                [value; 32],
            )
        };
        let artifact = dflash_artifact(
            &shape,
            DFlashEncoding::Q8_0,
            length,
            leaves,
            hash(1),
            &DFlashBinding {
                id: "draft-v1".to_owned(),
                version: 1,
                hash: hash(2),
            },
        )
        .expect("an artifact");
        let bytes = artifact.manifest.encode().expect("encoded");
        let decoded = ExecutionManifest::decode(&bytes).expect("decoded");
        assert_eq!(decoded, artifact.manifest);
        assert!(is_dflash_profile(
            &decoded.profile.name,
            decoded.profile.version
        ));
        assert_eq!(
            decode_dflash_shape(&artifact.metadata).expect("shape"),
            shape
        );
        assert!(
            dflash_artifact(
                &shape,
                DFlashEncoding::Q8_0,
                length - 256,
                Vec::new(),
                hash(1),
                &DFlashBinding {
                    id: "draft-v1".to_owned(),
                    version: 1,
                    hash: hash(2),
                },
            )
            .is_err()
        );
    }

    /// **An image whose projections are `Q4_K` lays every projection out as row-major ggml blocks and crosses the
    /// metadata whole** (ADR-0012 amendment of 2026-12-19): the context parts, the context key and value, the attention's
    /// and the feed-forward's projections are `rows × columns / 256` blocks of 144 bytes, the convolutions' and the
    /// selector's projections stay `Q8_0`; the metadata is `TFDFSH06` then the shape's own bytes, decoded back to the
    /// shape and `Q4_K`; a drafter pass that reads `Q8_0` only is refused by name; the manifest names profile version 5
    /// and fixed code 3, and an image of the `Q8_0` layout's length is refused.
    ///
    /// **Mutation caught:** a projection laid out as `Q8_0` (its bytes), a convolution laid out as `Q4_K`, the magic
    /// dropped (the shape decodes as a `Q8_0` image), the refusal lost, or the manifest naming code 6 or version 2.
    #[test]
    fn a_q4k_image_lays_its_projections_out_as_the_files_blocks() {
        let shape = DFlashShape {
            conv_group: 16,
            ..inco()
        };
        let q8 = DFlashLayout::of(&shape).expect("the Q8_0 layout");
        let q4k =
            DFlashLayout::with_projections(&shape, DFlashEncoding::Q4K).expect("the Q4_K layout");
        assert_eq!(q8.projections(), DFlashEncoding::Q8_0);
        assert_eq!(q4k.projections(), DFlashEncoding::Q4K);
        assert_eq!(q8.matrices().len(), q4k.matrices().len());
        for ((kind, index, eight), (_, _, four)) in q8.matrices().iter().zip(q4k.matrices()) {
            let kept = matches!(
                kind,
                DFlashMatrix::MixerConv | DFlashMatrix::MlpConv | DFlashMatrix::SelectorProjection
            );
            assert_eq!((four.rows, four.columns), (eight.rows, eight.columns));
            assert_eq!(eight.encoding, DFlashEncoding::Q8_0);
            if kept {
                assert_eq!(four.encoding, DFlashEncoding::Q8_0, "{kind:?} {index}");
                assert_eq!(four.bytes(), eight.bytes());
            } else {
                assert_eq!(four.encoding, DFlashEncoding::Q4K, "{kind:?} {index}");
                assert_eq!(four.bytes(), four.rows * four.columns / 256 * 144);
            }
            assert_eq!(four.offset % DFLASH_ALIGNMENT, 0);
        }
        assert!(q4k.device_bytes() < q8.device_bytes());
        assert_eq!(
            q4k.total_bytes() - q4k.device_bytes(),
            q8.total_bytes() - q8.device_bytes()
        );
        let metadata = encode_dflash_image_shape(&shape, DFlashEncoding::Q4K);
        assert_eq!(&metadata[..8], b"TFDFSH06");
        assert_eq!(&metadata[8..], encode_dflash_shape(&shape).as_slice());
        assert_eq!(
            encode_dflash_image_shape(&shape, DFlashEncoding::Q8_0),
            encode_dflash_shape(&shape)
        );
        assert_eq!(
            decode_dflash_image_shape(&metadata).expect("decoded"),
            (shape.clone(), DFlashEncoding::Q4K)
        );
        assert_eq!(
            decode_dflash_image_shape(&encode_dflash_shape(&shape)).expect("decoded"),
            (shape.clone(), DFlashEncoding::Q8_0)
        );
        let refusal = decode_dflash_shape(&metadata).expect_err("a Q8_0 reader refuses it");
        assert!(refusal.to_string().contains("resident Q4_K"), "{refusal}");
        let mut nested = Q4K_SHAPE_MAGIC.to_vec();
        nested.extend_from_slice(&metadata);
        assert!(decode_dflash_image_shape(&nested).is_err());
        assert_eq!(
            dflash_image_profile_version(&shape, DFlashEncoding::Q4K),
            DFLASH_Q4K_PROFILE_VERSION
        );
        assert_eq!(
            dflash_image_profile_version(&shape, DFlashEncoding::Q8_0),
            DFLASH_SELECTOR_PROFILE_VERSION
        );
        let hash = |value: u8| {
            ContentHash::new(
                SchemaId::new("tentaforge-model-snapshot", 1).expect("id"),
                [value; 32],
            )
        };
        let binding = DFlashBinding {
            id: "draft-v1".to_owned(),
            version: 1,
            hash: hash(2),
        };
        let length = q4k.total_bytes() as u64;
        let leaves = vec![[7_u8; 32]; crate::chunk_count(length).expect("count")];
        let artifact = dflash_artifact(
            &shape,
            DFlashEncoding::Q4K,
            length,
            leaves,
            hash(1),
            &binding,
        )
        .expect("an artifact");
        let decoded = ExecutionManifest::decode(&artifact.manifest.encode().expect("encoded"))
            .expect("decoded");
        assert_eq!(decoded.profile.version, DFLASH_Q4K_PROFILE_VERSION);
        assert!(is_dflash_profile(
            &decoded.profile.name,
            decoded.profile.version
        ));
        assert_eq!(
            decoded.profile,
            dflash_profile_version(DFLASH_Q4K_PROFILE_VERSION).expect("version 5")
        );
        assert_eq!(decoded.tensors[0].encoding, DFLASH_Q4K_IMAGE_ENCODING);
        assert_eq!(artifact.metadata, metadata);
        let q8_length = q8.total_bytes() as u64;
        let leaves = vec![[7_u8; 32]; crate::chunk_count(q8_length).expect("count")];
        assert!(
            dflash_artifact(
                &shape,
                DFlashEncoding::Q4K,
                q8_length,
                leaves,
                hash(1),
                &binding
            )
            .is_err()
        );
    }

    /// **A rank's cut of a `Q4_K` image copies its rows' and columns' whole blocks** (the drafter split by key heads
    /// over a pair): every block of a query, key or value plane's rank rows, and every block of the output and down
    /// planes' rank columns, is the whole image's same block; a rank layout of the other encoding is refused.
    #[test]
    fn a_rank_cut_of_a_q4k_image_copies_whole_blocks() {
        let mut shape = mirai();
        shape.model_dim = 512;
        shape.hidden_dim = 1024;
        shape.heads = 8;
        shape.kv_heads = 2;
        shape.head_dim = 64;
        shape.target_layers = vec![1, 2];
        shape.layers = 2;
        shape.conv_group = 16;
        let whole = DFlashLayout::with_projections(&shape, DFlashEncoding::Q4K).expect("whole");
        let image: Vec<u8> = (0..whole.total_bytes())
            .map(|at| (at.wrapping_mul(2_654_435_761) >> 7) as u8)
            .collect();
        let rank_shape = dflash_rank_shape(&shape, 2).expect("rank shape");
        let rank = DFlashLayout::with_projections(&rank_shape, DFlashEncoding::Q4K).expect("rank");
        let q8_rank = DFlashLayout::of(&rank_shape).expect("rank");
        let shares = dflash_rank_shares(&shape, 2).expect("a pair");
        assert!(whole.rank_copies(&q8_rank, &shares[0]).is_err());
        let block = DFLASH_Q4K_BLOCK_BYTES;
        for share in &shares {
            let cut = cut_dflash_rank_image(&whole, &rank, share, &image).expect("cut");
            assert_eq!(cut.len(), rank.total_bytes());
            for layer in 0..2 {
                let at = |layout: &DFlashLayout, kind| {
                    layout.placed_matrix(kind, layer).expect("placed")
                };
                for (kind, first_row) in [
                    (DFlashMatrix::Query, share.query_rows.start),
                    (DFlashMatrix::Key, share.kv_rows.start),
                    (DFlashMatrix::ContextValue, share.kv_rows.start),
                ] {
                    let (w, c) = (at(&whole, kind), at(&rank, kind));
                    let row_bytes = w.columns / 256 * block;
                    for row in 0..c.rows {
                        assert_eq!(
                            &cut[c.offset + row * row_bytes..][..row_bytes],
                            &image[w.offset + (first_row + row) * row_bytes..][..row_bytes],
                            "{kind:?} row {row}"
                        );
                    }
                }
                for (kind, first_column) in [
                    (DFlashMatrix::Output, share.query_rows.start),
                    (DFlashMatrix::Down, share.hidden.start),
                ] {
                    let (w, c) = (at(&whole, kind), at(&rank, kind));
                    let (whole_blocks, cut_blocks) = (w.columns / 256, c.columns / 256);
                    for row in 0..c.rows {
                        assert_eq!(
                            &cut[c.offset + row * cut_blocks * block..][..cut_blocks * block],
                            &image[w.offset + (row * whole_blocks + first_column / 256) * block..]
                                [..cut_blocks * block],
                            "{kind:?} row {row}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_step_offset_is_the_interleaved_one() {
        // Row 33 of a two-step matrix: group 1, then step 1, then row 1 of the group.
        assert_eq!(
            dflash_q8_step_offset(33, 1, 2),
            2 * 32 * 272 + 32 * 272 + 272
        );
    }
}
