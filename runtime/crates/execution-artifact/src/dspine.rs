// =============================================================================
// File: dspine.rs
// Description: The resident layout of a DSpine drafter (TF-P02-104 S3): its shape, and where each of its matrices, vectors and host tables lies in its one image, as a pure function of that shape, so the host that writes the image and the backend that reads it compute the same offsets.
// Example: let layout = DSpineLayout::of(&shape)?; let at = layout.placed_matrix(DSpineMatrix::Read, 2)?;
// =============================================================================

//! **What the image holds** (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`, sections 3
//! and 6): the context projection `fc` cut by target layer (its input is the target layers'
//! residuals side by side, so the cut is exact and each part is `model_dim x model_dim`), each layer's
//! query, key, value and output projections (the context's keys and values are the block's
//! projections, so there is one key and one value matrix a layer), its MLP, and its code bridge — the
//! read (`code x model_dim`) and the write (`model_dim x rank`) — and once the packed gates
//! `[G_q; G_p; A]` (`3 rank x code`). Every matrix is resident in the interleaved layout of
//! [`crate::INTERLEAVE_ROWS`]-row groups of 256-column steps: `Q8_0` ([`DFLASH_Q8_STEP_BYTES`]) or,
//! for the MLP where [`DSpineShape::mlp`] says so, MXFP4 ([`crate::MXFP4_STEP_BYTES`], the target's
//! W4A4 product). Every vector is `f32`. Past [`DSpineLayout::device_bytes`] lies the one host table,
//! the codebook (`BF16 [vocabulary, code]`), from which the host writes each draft's anchor code; the
//! card never holds it.

use crate::{
    DFLASH_ALIGNMENT, DFLASH_Q8_STEP_BYTES, ExecutionArtifactRefusal, ExecutionArtifactResult,
    INTERLEAVE_ROWS, MXFP4_STEP_BYTES,
};

/// Columns one resident step covers, whatever its encoding.
pub const DSPINE_STEP_COLUMNS: usize = 256;

/// **How a class of the drafter's matrices is resident**: the load-time format (S2's measured choice,
/// `amd-dspine-s2-acceptance-20261109.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DSpineEncoding {
    /// Resident interleaved `Q8_0`.
    Q8_0,
    /// Resident interleaved MXFP4 (E2M1 codes under an E8M0 scale a 32-block), its input quantized
    /// MXFP4 at run time (W4A4).
    Mxfp4,
}

impl DSpineEncoding {
    /// Bytes one 256-column step of one row occupies.
    #[must_use]
    pub const fn step_bytes(self) -> usize {
        match self {
            Self::Q8_0 => DFLASH_Q8_STEP_BYTES,
            Self::Mxfp4 => MXFP4_STEP_BYTES,
        }
    }
}

/// **The DSpine drafter's shape**: what the converter read from the publisher's configuration
/// (`tenta_model_formats::DSpineConfig`) and what the backend's pass is cut for. A bridge write
/// follows every layer (the published drafter's `selected_prefix_feature_layers` is every layer).
#[derive(Clone, Debug, PartialEq)]
pub struct DSpineShape {
    pub model_dim: usize,
    pub hidden_dim: usize,
    /// Rows of a draft block: the anchor and the proposal rows.
    pub block_size: usize,
    pub mask_token: u32,
    pub target_layers: Vec<u32>,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f32,
    /// Every RMS norm's epsilon.
    pub epsilon: f32,
    /// The causal window: a query sees the keys at most `window - 1` positions behind it.
    pub window: usize,
    /// A bridge code's width.
    pub code: usize,
    /// A bridge message's width.
    pub rank: usize,
    /// The bridge's epsilon (its read and its code).
    pub bridge_epsilon: f32,
    /// Candidates the head's refinement scores a proposal row over.
    pub top_k: usize,
    pub vocabulary: u32,
    /// How the MLP's planes are resident; every other matrix is `Q8_0`.
    pub mlp: DSpineEncoding,
}

impl DSpineShape {
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    #[must_use]
    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// One position's features: every target layer's residual, side by side.
    #[must_use]
    pub fn feature_width(&self) -> usize {
        self.target_layers.len() * self.model_dim
    }
}

/// The matrices of the image. Per layer unless named otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DSpineMatrix {
    /// The context projection's columns for one target layer: `model_dim x model_dim`, indexed by
    /// the target layer's position in [`DSpineShape::target_layers`].
    Context,
    Query,
    /// The key projection: the block's and the context's.
    Key,
    /// The value projection: the block's and the context's.
    Value,
    Output,
    Gate,
    Up,
    Down,
    /// The bridge's read after the layer: `code x model_dim`.
    Read,
    /// The bridge's write after the layer: `model_dim x rank`.
    Write,
    /// The packed gates `[G_q; G_p; A]`, once: `3 rank x code`.
    Packed,
}

/// The vectors of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DSpineVector {
    /// The context norm (`hidden_norm`), once.
    ContextNorm,
    /// The output norm, once.
    OutputNorm,
    InputNorm,
    PostAttentionNorm,
    QueryNorm,
    KeyNorm,
    /// `G_q`'s bias, once.
    GateBias,
}

/// The host tables of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DSpineTable {
    /// `BF16 [vocabulary, code]`: every token's unit-length code, as published.
    Codebook,
}

/// Where one matrix lies, and how it is encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DSpinePlacedMatrix {
    pub offset: usize,
    pub rows: usize,
    pub columns: usize,
    pub encoding: DSpineEncoding,
}

impl DSpinePlacedMatrix {
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.columns / DSPINE_STEP_COLUMNS
    }

    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.rows * self.steps() * self.encoding.step_bytes()
    }

    /// The byte offset of one step of one row inside the matrix, ADR-0016's interleave.
    #[must_use]
    pub const fn step_offset(&self, row: usize, step: usize) -> usize {
        let block = self.encoding.step_bytes();
        (row / INTERLEAVE_ROWS) * self.steps() * INTERLEAVE_ROWS * block
            + step * INTERLEAVE_ROWS * block
            + (row % INTERLEAVE_ROWS) * block
    }
}

/// Where one vector lies, in `f32` elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DSpinePlacedVector {
    pub offset: usize,
    pub elements: usize,
}

/// Where one host table lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DSpinePlacedTable {
    pub offset: usize,
    pub rows: usize,
    pub columns: usize,
}

impl DSpinePlacedTable {
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.rows * self.columns * 2
    }
}

/// **The whole image's layout**, in the order the converter writes it.
#[derive(Clone, Debug, PartialEq)]
pub struct DSpineLayout {
    matrices: Vec<(DSpineMatrix, usize, DSpinePlacedMatrix)>,
    vectors: Vec<(DSpineVector, usize, DSpinePlacedVector)>,
    tables: Vec<(DSpineTable, DSpinePlacedTable)>,
    device: usize,
    total: usize,
}

fn refused(reason: &str) -> ExecutionArtifactRefusal {
    ExecutionArtifactRefusal::Invalid {
        message: format!("DSpine layout: {reason}"),
    }
}

impl DSpineLayout {
    /// Lays the image out for `shape`, refusing a shape the resident products cannot read: every
    /// matrix's columns a whole number of steps and its rows a whole number of interleave groups.
    pub fn of(shape: &DSpineShape) -> ExecutionArtifactResult<Self> {
        Self::laid(
            shape,
            Widths {
                query: shape.query_width(),
                kv: shape.kv_width(),
                hidden: shape.hidden_dim,
            },
        )
    }

    /// **The image one rank of a tensor group holds** (TF-P02-104 S4, the drafter split over the
    /// group's cards): the layout of [`Self::of`] in the same order, with the query, key and value
    /// planes cut to the rank's rows, the output projection to its columns, gate and up to its
    /// hidden rows and down to its hidden columns ([`dspine_rank_shares`]); every other matrix, every
    /// vector and the codebook whole. [`Self::rank_copies`] says where each byte comes from.
    pub fn of_rank(shape: &DSpineShape, share: &DSpineRankShare) -> ExecutionArtifactResult<Self> {
        let widths = Widths {
            query: share.query_rows.len(),
            kv: share.kv_rows.len(),
            hidden: share.hidden.len(),
        };
        if share.output_columns.len() != widths.query
            || share.query_rows.end > shape.query_width()
            || share.kv_rows.end > shape.kv_width()
            || share.hidden.end > shape.hidden_dim
            || widths.query == 0
            || widths.kv == 0
            || widths.hidden == 0
            || [
                share.query_rows.start,
                share.kv_rows.start,
                share.hidden.start,
            ]
            .iter()
            .any(|start| !start.is_multiple_of(INTERLEAVE_ROWS))
            || !share
                .output_columns
                .start
                .is_multiple_of(DSPINE_STEP_COLUMNS)
            || !share.hidden.start.is_multiple_of(DSPINE_STEP_COLUMNS)
        {
            return Err(refused(
                "a rank's share is not whole groups and steps of the drafter",
            ));
        }
        Self::laid(shape, widths)
    }

    fn laid(shape: &DSpineShape, widths: Widths) -> ExecutionArtifactResult<Self> {
        let d = shape.model_dim;
        let steps = [d, widths.hidden, widths.query, shape.code, shape.rank];
        let rows = [
            d,
            widths.hidden,
            widths.query,
            widths.kv,
            shape.code,
            3 * shape.rank,
        ];
        let shaped = shape.layers > 0
            && !shape.target_layers.is_empty()
            && shape.heads > 0
            && shape.kv_heads > 0
            && shape.heads.is_multiple_of(shape.kv_heads)
            && shape.block_size >= 2
            && shape.window > shape.block_size
            && shape.top_k > 0
            && (shape.top_k as u64) <= u64::from(shape.vocabulary)
            && shape.mask_token < shape.vocabulary
            && steps
                .iter()
                .all(|columns| columns % DSPINE_STEP_COLUMNS == 0)
            && rows.iter().all(|rows| rows % INTERLEAVE_ROWS == 0);
        if !shaped {
            return Err(refused(
                "the shape is not a whole number of steps and groups",
            ));
        }
        let mut layout = Self {
            matrices: Vec::new(),
            vectors: Vec::new(),
            tables: Vec::new(),
            device: 0,
            total: 0,
        };
        let q8 = DSpineEncoding::Q8_0;
        for index in 0..shape.target_layers.len() {
            layout.matrix(DSpineMatrix::Context, index, d, d, q8);
        }
        layout.vector(DSpineVector::ContextNorm, 0, d);
        layout.vector(DSpineVector::OutputNorm, 0, d);
        layout.matrix(DSpineMatrix::Packed, 0, 3 * shape.rank, shape.code, q8);
        layout.vector(DSpineVector::GateBias, 0, shape.rank);
        for layer in 0..shape.layers {
            layout.vector(DSpineVector::InputNorm, layer, d);
            layout.matrix(DSpineMatrix::Query, layer, widths.query, d, q8);
            layout.matrix(DSpineMatrix::Key, layer, widths.kv, d, q8);
            layout.matrix(DSpineMatrix::Value, layer, widths.kv, d, q8);
            layout.vector(DSpineVector::QueryNorm, layer, shape.head_dim);
            layout.vector(DSpineVector::KeyNorm, layer, shape.head_dim);
            layout.matrix(DSpineMatrix::Output, layer, d, widths.query, q8);
            layout.vector(DSpineVector::PostAttentionNorm, layer, d);
            layout.matrix(DSpineMatrix::Gate, layer, widths.hidden, d, shape.mlp);
            layout.matrix(DSpineMatrix::Up, layer, widths.hidden, d, shape.mlp);
            layout.matrix(DSpineMatrix::Down, layer, d, widths.hidden, shape.mlp);
            layout.matrix(DSpineMatrix::Read, layer, shape.code, d, q8);
            layout.matrix(DSpineMatrix::Write, layer, d, shape.rank, q8);
        }
        layout.device = layout.align();
        let placed = DSpinePlacedTable {
            offset: layout.device,
            rows: shape.vocabulary as usize,
            columns: shape.code,
        };
        layout.total += placed.bytes();
        layout.tables.push((DSpineTable::Codebook, placed));
        Ok(layout)
    }

    fn align(&mut self) -> usize {
        self.total = self.total.next_multiple_of(DFLASH_ALIGNMENT);
        self.total
    }

    fn matrix(
        &mut self,
        kind: DSpineMatrix,
        index: usize,
        rows: usize,
        columns: usize,
        encoding: DSpineEncoding,
    ) {
        let offset = self.align();
        let placed = DSpinePlacedMatrix {
            offset,
            rows,
            columns,
            encoding,
        };
        self.total += placed.bytes();
        self.matrices.push((kind, index, placed));
    }

    fn vector(&mut self, kind: DSpineVector, index: usize, elements: usize) {
        let offset = self.align();
        self.total += elements * 4;
        self.vectors
            .push((kind, index, DSpinePlacedVector { offset, elements }));
    }

    /// The image's length in bytes.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total.next_multiple_of(DFLASH_ALIGNMENT)
    }

    /// **The length of the image's part the card computes with**: every matrix and vector; the
    /// codebook lies past it.
    #[must_use]
    pub const fn device_bytes(&self) -> usize {
        self.device
    }

    /// Every matrix, in writing order.
    #[must_use]
    pub fn matrices(&self) -> &[(DSpineMatrix, usize, DSpinePlacedMatrix)] {
        &self.matrices
    }

    /// Every vector, in writing order.
    #[must_use]
    pub fn vectors(&self) -> &[(DSpineVector, usize, DSpinePlacedVector)] {
        &self.vectors
    }

    /// Where matrix `kind` of layer `index` (zero for one that is once) lies.
    pub fn placed_matrix(
        &self,
        kind: DSpineMatrix,
        index: usize,
    ) -> ExecutionArtifactResult<DSpinePlacedMatrix> {
        self.matrices
            .iter()
            .find(|(k, i, _)| *k == kind && *i == index)
            .map(|(_, _, placed)| *placed)
            .ok_or_else(|| refused("no such matrix"))
    }

    /// Where vector `kind` of layer `index` lies.
    pub fn placed_vector(
        &self,
        kind: DSpineVector,
        index: usize,
    ) -> ExecutionArtifactResult<DSpinePlacedVector> {
        self.vectors
            .iter()
            .find(|(k, i, _)| *k == kind && *i == index)
            .map(|(_, _, placed)| *placed)
            .ok_or_else(|| refused("no such vector"))
    }

    /// Where host table `kind` lies.
    pub fn placed_table(&self, kind: DSpineTable) -> ExecutionArtifactResult<DSpinePlacedTable> {
        self.tables
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, placed)| *placed)
            .ok_or_else(|| refused("no such table"))
    }

    /// **Where every byte of a rank's image comes from in the whole image** (`self`, the layout of
    /// [`Self::of`]): copies of whole byte ranges, in the rank layout's order. A plane cut by rows
    /// (query, key, value, gate, up) is one range, its rows' interleave groups standing together;
    /// a plane cut by columns (output, down) is one range a 32-row group, the group's steps of the
    /// rank's columns standing together; everything else is copied whole. The bytes between them
    /// (alignment) are zero in both images. Refused when `rank` is not a rank layout of this one.
    pub fn rank_copies(
        &self,
        rank: &Self,
        share: &DSpineRankShare,
    ) -> ExecutionArtifactResult<Vec<DSpineCopy>> {
        if rank.matrices.len() != self.matrices.len()
            || rank.vectors.len() != self.vectors.len()
            || rank.tables.len() != self.tables.len()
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
            let group = INTERLEAVE_ROWS * whole.encoding.step_bytes();
            let first_row = match kind {
                DSpineMatrix::Query => share.query_rows.start,
                DSpineMatrix::Key | DSpineMatrix::Value => share.kv_rows.start,
                DSpineMatrix::Gate | DSpineMatrix::Up => share.hidden.start,
                _ => 0,
            };
            let first_column = match kind {
                DSpineMatrix::Output => share.output_columns.start,
                DSpineMatrix::Down => share.hidden.start,
                _ => 0,
            };
            if cut.columns != whole.columns {
                if cut.rows != whole.rows || first_column + cut.columns > whole.columns {
                    return Err(refused("a plane cut by columns names other rows"));
                }
                let first_step = first_column / DSPINE_STEP_COLUMNS;
                for row_group in 0..whole.rows / INTERLEAVE_ROWS {
                    copies.push(DSpineCopy {
                        source: whole.offset + (row_group * whole.steps() + first_step) * group,
                        destination: cut.offset + row_group * cut.steps() * group,
                        length: cut.steps() * group,
                    });
                }
            } else {
                if first_row + cut.rows > whole.rows {
                    return Err(refused("a plane cut by rows past its rows"));
                }
                copies.push(DSpineCopy {
                    source: whole.offset + (first_row / INTERLEAVE_ROWS) * whole.steps() * group,
                    destination: cut.offset,
                    length: cut.bytes(),
                });
            }
        }
        for ((_, _, whole), (_, _, cut)) in self.vectors.iter().zip(&rank.vectors) {
            if whole.elements != cut.elements {
                return Err(refused("the rank layout is not this layout's"));
            }
            copies.push(DSpineCopy {
                source: whole.offset,
                destination: cut.offset,
                length: whole.elements * 4,
            });
        }
        for ((_, whole), (_, cut)) in self.tables.iter().zip(&rank.tables) {
            copies.push(DSpineCopy {
                source: whole.offset,
                destination: cut.offset,
                length: whole.bytes(),
            });
        }
        copies.sort_by_key(|copy| copy.destination);
        Ok(copies)
    }
}

/// **The shape a rank's drafter computes over** (TF-P02-104 S4): the drafter's own with `heads`,
/// `kv_heads` and `hidden_dim` cut to one rank's share of a group of `ranks`, so a rank's pass is a
/// pass of this shape over [`DSpineLayout::of_rank`]'s image, which is this shape's own layout
/// (`DSpineLayout::of`), and its attention, rings and MLP are its share; only the two sums a layer
/// (the output projection's and down's partials) cross the group. Refused where
/// [`dspine_rank_shares`] refuses the group.
pub fn dspine_rank_shape(
    shape: &DSpineShape,
    ranks: usize,
) -> ExecutionArtifactResult<DSpineShape> {
    dspine_rank_shares(shape, ranks)?;
    Ok(DSpineShape {
        heads: shape.heads / ranks,
        kv_heads: shape.kv_heads / ranks,
        hidden_dim: shape.hidden_dim / ranks,
        ..shape.clone()
    })
}

/// The widths a layout's split planes are laid at: the whole drafter's, or one rank's.
#[derive(Clone, Copy)]
struct Widths {
    query: usize,
    kv: usize,
    hidden: usize,
}

/// **One byte range of a rank's image copied from the whole image** ([`DSpineLayout::rank_copies`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DSpineCopy {
    pub source: usize,
    pub destination: usize,
    pub length: usize,
}

/// **Cuts a rank's image out of the whole image** by [`DSpineLayout::rank_copies`]: the whole image
/// is `whole`'s length, the answer `rank`'s, zero wherever no copy lands.
pub fn cut_dspine_rank_image(
    whole: &DSpineLayout,
    rank: &DSpineLayout,
    share: &DSpineRankShare,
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

/// **Positions one seat's drafter ring holds** (every backend's): the window of 8,192, a draft block,
/// and the slack an append of a target pass (at least 256 rows) needs past what a slide keeps.
pub const DSPINE_RING_POSITIONS: usize = 12_288;
/// **Positions a slide of the ring keeps**: past the attention's reach of 8,191 and one block.
pub const DSPINE_KEPT_POSITIONS: usize = 8_704;
/// **The rings of the DSpine drafter's pool beside `seats` seats**: a ring holds 240 MiB at f16 for
/// the published shape, so the pool is cut at eight; a seat past it is served without proposals.
pub const DSPINE_POOL_RINGS: usize = 8;
/// The live requests a backend's verify width table covers; past them the host's adaptive policy
/// decides.
pub const DSPINE_VERIFY_SEATS: usize = 8;
/// **Target passes a drafter ring's seat may go without being followed before a seat that needs a
/// ring may take it** (every backend's DFlash ring pool; TF-P02-104, 2026-11-12): a seat whose
/// request ended keeps its positions for reuse, and with them its ring, so after a burst of more
/// requests than rings the rings stayed with idle seats and a later request found the pool dry and
/// never drafted (window a49-dvd: three of eight 8K requests at T = 0 after the 32-client level). A
/// live request is followed in every pass it is in, and a pass of other seats' prompts runs a few
/// passes between two of its rounds; sixty-four is far past that and far short of a finished
/// request's idle time.
pub const RING_RECLAIM_PASSES: u64 = 64;

/// The rings a pool beside `seats` seats holds: [`DSPINE_POOL_RINGS`], or the seats where fewer,
/// and at least one.
#[must_use]
pub const fn dspine_pool_rings(seats: usize) -> usize {
    let rings = if seats < DSPINE_POOL_RINGS {
        seats
    } else {
        DSPINE_POOL_RINGS
    };
    if rings == 0 { 1 } else { rings }
}

/// **The DSpine drafter's resident profile** (TF-P02-104 S4): the name a DSpine load's manifest and
/// snapshot carry, so the backend reads its metadata as a [`DSpineShape`] and its weights as one
/// [`DSpineLayout`] image.
pub const DSPINE_PROFILE_NAME: &str = "amd-dspine-drafter";
pub const DSPINE_PROFILE_VERSION: u32 = 1;
/// The one weights tensor of a DSpine manifest: the whole image.
pub const DSPINE_IMAGE_TENSOR: &str = "dspine.image";
const DSPINE_SHAPE_MAGIC: &[u8; 8] = b"TFDSSH01";
/// The most target layers a shape may name.
const DSPINE_MAX_TARGET_LAYERS: usize = 64;

/// **The DSpine profile's descriptor**: its name and version, the hash of the layout rule it names
/// and its schema reference.
pub fn dspine_profile() -> ExecutionArtifactResult<crate::ProfileDescriptor> {
    Ok(crate::ProfileDescriptor {
        name: DSPINE_PROFILE_NAME.to_owned(),
        version: DSPINE_PROFILE_VERSION,
        body_hash: crate::dflash::content_hash(
            "tentaforge-dspine-profile",
            1,
            b"amd-dspine-drafter/1: q8_0 (272-byte) or mxfp4 (136-byte) interleaved 32 rows, steps of 256 columns; f32 vectors; 256-byte alignment; then the bf16 codebook [vocabulary, code], a host table past the device part",
        )?,
        schema_ref: crate::dflash::content_hash(
            "tentaforge-profile-schema",
            1,
            DSPINE_PROFILE_NAME.as_bytes(),
        )?,
    })
}

/// Whether a profile descriptor names the DSpine profile, by name and version.
#[must_use]
pub fn is_dspine_profile(name: &str, version: u32) -> bool {
    name == DSPINE_PROFILE_NAME && version == DSPINE_PROFILE_VERSION
}

/// **Encodes a DSpine shape** as its load's resident metadata: a magic, every field little-endian
/// (sizes as `u64`, the rest as `u32`, floats by their bits), then the target layers.
#[must_use]
pub fn encode_dspine_shape(shape: &DSpineShape) -> Vec<u8> {
    let mut out = Vec::with_capacity(160 + 4 * shape.target_layers.len());
    out.extend_from_slice(DSPINE_SHAPE_MAGIC);
    for value in [
        shape.model_dim,
        shape.hidden_dim,
        shape.block_size,
        shape.layers,
        shape.heads,
        shape.kv_heads,
        shape.head_dim,
        shape.window,
        shape.code,
        shape.rank,
        shape.top_k,
    ] {
        out.extend_from_slice(&(value as u64).to_le_bytes());
    }
    for word in [
        shape.mask_token,
        shape.vocabulary,
        shape.rope_base.to_bits(),
        shape.epsilon.to_bits(),
        shape.bridge_epsilon.to_bits(),
        match shape.mlp {
            DSpineEncoding::Q8_0 => 0,
            DSpineEncoding::Mxfp4 => 1,
        },
        shape.target_layers.len() as u32,
    ] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for layer in &shape.target_layers {
        out.extend_from_slice(&layer.to_le_bytes());
    }
    out
}

/// **Decodes a DSpine load's resident metadata**, refusing anything [`encode_dspine_shape`] would not
/// have written, and a shape whose layout cannot be cut.
pub fn decode_dspine_shape(bytes: &[u8]) -> ExecutionArtifactResult<DSpineShape> {
    let malformed = || refused("the DSpine metadata is malformed");
    let mut at = 0_usize;
    let mut take = |length: usize| -> ExecutionArtifactResult<&[u8]> {
        let piece = bytes.get(at..at + length).ok_or_else(malformed)?;
        at += length;
        Ok(piece)
    };
    if take(8)? != DSPINE_SHAPE_MAGIC {
        return Err(malformed());
    }
    let mut wide = [0_usize; 11];
    for value in &mut wide {
        let word = u64::from_le_bytes(take(8)?.try_into().map_err(|_| malformed())?);
        *value = usize::try_from(word).map_err(|_| malformed())?;
    }
    let mut words = [0_u32; 7];
    for value in &mut words {
        *value = u32::from_le_bytes(take(4)?.try_into().map_err(|_| malformed())?);
    }
    let [
        mask_token,
        vocabulary,
        rope_base,
        epsilon,
        bridge_epsilon,
        mlp,
        count,
    ] = words;
    let count = count as usize;
    if count == 0 || count > DSPINE_MAX_TARGET_LAYERS {
        return Err(malformed());
    }
    let mut target_layers = Vec::with_capacity(count);
    for _ in 0..count {
        target_layers.push(u32::from_le_bytes(
            take(4)?.try_into().map_err(|_| malformed())?,
        ));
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
        window,
        code,
        rank,
        top_k,
    ] = wide;
    let shape = DSpineShape {
        model_dim,
        hidden_dim,
        block_size,
        mask_token,
        target_layers,
        layers,
        heads,
        kv_heads,
        head_dim,
        rope_base: f32::from_bits(rope_base),
        epsilon: f32::from_bits(epsilon),
        window,
        code,
        rank,
        bridge_epsilon: f32::from_bits(bridge_epsilon),
        top_k,
        vocabulary,
        mlp: match mlp {
            0 => DSpineEncoding::Q8_0,
            1 => DSpineEncoding::Mxfp4,
            _ => return Err(malformed()),
        },
    };
    DSpineLayout::of(&shape)?;
    Ok(shape)
}

/// **A DSpine drafter's manifest**: the image as one weights tensor under [`dspine_profile`], the
/// shape as its resident metadata, built as every one-image drafter's is.
pub fn dspine_artifact(
    shape: &DSpineShape,
    image_length: u64,
    leaves: Vec<crate::ChunkDigest>,
    snapshot_hash: tenta_core_types::ContentHash,
    binding: &crate::DFlashBinding,
) -> ExecutionArtifactResult<crate::DFlashArtifact> {
    let layout = DSpineLayout::of(shape)?;
    if image_length != layout.total_bytes() as u64 {
        return Err(refused("the image is not its layout's length"));
    }
    let metadata = encode_dspine_shape(shape);
    let manifest = crate::dflash::image_manifest(&crate::dflash::ImageManifest {
        profile: dspine_profile()?,
        metadata: &metadata,
        image_length,
        leaves,
        snapshot_hash,
        binding,
        tensor_name: DSPINE_IMAGE_TENSOR,
        encoding: crate::DFLASH_IMAGE_ENCODING,
        provenance: "dspine",
    })?;
    Ok(crate::DFlashArtifact { manifest, metadata })
}

/// **One rank's share of a DSpine drafter split over a tensor group of `ranks` cards** (TF-P02-104 S4,
/// design approved 2026-11-09, `amd-dspine-s4-20261109.md`): the attention by key head, the MLP by its
/// hidden columns, and the projections back into the residual (`o`, `down`) by the rows of their
/// input, so every layer's attention output and MLP output is a partial the group sums in rank order.
/// The code bridge, the norms, the context projection and the head stay whole on every rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DSpineRankShare {
    /// The key heads this rank attends with and keeps the context of, and their query heads.
    pub key_heads: core::ops::Range<usize>,
    pub query_heads: core::ops::Range<usize>,
    /// Rows of the query plane and of the key and value planes this rank holds (their outputs).
    pub query_rows: core::ops::Range<usize>,
    pub kv_rows: core::ops::Range<usize>,
    /// Columns of the output projection this rank holds (its input: this rank's query heads).
    pub output_columns: core::ops::Range<usize>,
    /// Rows of the gate and up planes and columns of the down plane this rank holds.
    pub hidden: core::ops::Range<usize>,
}

/// **Every rank's share of a DSpine drafter over `ranks` cards**, refused where the split is not
/// exact: the key heads cut evenly, each rank's query width and hidden width whole 256-column steps
/// (the resident layout's), and each rank's rows whole 32-row interleave groups.
pub fn dspine_rank_shares(
    shape: &DSpineShape,
    ranks: usize,
) -> ExecutionArtifactResult<Vec<DSpineRankShare>> {
    if ranks == 0
        || !shape.kv_heads.is_multiple_of(ranks)
        || !shape.hidden_dim.is_multiple_of(ranks)
    {
        return Err(refused(
            "the drafter's key heads or hidden width do not cut over the group",
        ));
    }
    let key_heads = shape.kv_heads / ranks;
    let group = shape.heads / shape.kv_heads;
    let query_width = key_heads * group * shape.head_dim;
    let kv_width = key_heads * shape.head_dim;
    let hidden = shape.hidden_dim / ranks;
    if !query_width.is_multiple_of(DSPINE_STEP_COLUMNS)
        || !hidden.is_multiple_of(DSPINE_STEP_COLUMNS)
        || !kv_width.is_multiple_of(INTERLEAVE_ROWS)
    {
        return Err(refused(
            "a rank's query or hidden width is not whole steps, or its key rows not whole groups",
        ));
    }
    Ok((0..ranks)
        .map(|rank| DSpineRankShare {
            key_heads: rank * key_heads..(rank + 1) * key_heads,
            query_heads: rank * key_heads * group..(rank + 1) * key_heads * group,
            query_rows: rank * query_width..(rank + 1) * query_width,
            kv_rows: rank * kv_width..(rank + 1) * kv_width,
            output_columns: rank * query_width..(rank + 1) * query_width,
            hidden: rank * hidden..(rank + 1) * hidden,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn published(mlp: DSpineEncoding) -> DSpineShape {
        DSpineShape {
            model_dim: 5120,
            hidden_dim: 17_408,
            block_size: 16,
            mask_token: 248_070,
            target_layers: vec![1, 16, 31, 46, 61],
            layers: 5,
            heads: 32,
            kv_heads: 8,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            window: 8192,
            code: 1024,
            rank: 512,
            bridge_epsilon: 1e-6,
            top_k: 16,
            vocabulary: 248_320,
            mlp,
        }
    }

    /// **The published drafter's image**: the card part 1.88 GB with every class `Q8_0` and about
    /// 1.17 GB with an MXFP4 MLP (design note section 6.1), the codebook past it, every tensor on its
    /// own 256-byte boundary and none overlapping.
    #[test]
    fn the_drafter_cuts_over_any_group_its_key_heads_divide() {
        let shape = published(DSpineEncoding::Mxfp4);
        // the published drafter's hidden width, 17,408, is 68 steps: it cuts over one, two and four
        // cards, not over eight (2,176 columns a card is not whole steps)
        for ranks in [1, 2, 4] {
            let shares = dspine_rank_shares(&shape, ranks).expect("a split");
            assert_eq!(shares.len(), ranks);
            // every head, row and column held by exactly one rank, in rank order
            assert_eq!(shares[0].key_heads.start, 0);
            assert_eq!(shares[ranks - 1].key_heads.end, shape.kv_heads);
            assert_eq!(shares[ranks - 1].query_rows.end, shape.query_width());
            assert_eq!(shares[ranks - 1].kv_rows.end, shape.kv_width());
            assert_eq!(shares[ranks - 1].hidden.end, shape.hidden_dim);
            for pair in shares.windows(2) {
                assert_eq!(pair[0].query_rows.end, pair[1].query_rows.start);
                assert_eq!(pair[0].hidden.end, pair[1].hidden.start);
            }
        }
        assert!(dspine_rank_shares(&shape, 8).is_err());
        // eight key heads do not cut over three cards
        assert!(dspine_rank_shares(&shape, 3).is_err());
        assert!(dspine_rank_shares(&shape, 16).is_err());
    }

    fn small(mlp: DSpineEncoding) -> DSpineShape {
        DSpineShape {
            model_dim: 512,
            hidden_dim: 1024,
            block_size: 16,
            mask_token: 1,
            target_layers: vec![0, 1],
            layers: 2,
            heads: 8,
            kv_heads: 4,
            head_dim: 128,
            rope_base: 1.0e7,
            epsilon: 1e-6,
            window: 64,
            code: 256,
            rank: 256,
            bridge_epsilon: 1e-6,
            top_k: 4,
            vocabulary: 64,
            mlp,
        }
    }

    /// The byte a synthetic image holds at `at` of matrix `which`'s row `row`, step `step`.
    fn marked(which: usize, row: usize, step: usize, at: usize) -> u8 {
        (which * 131 + row * 31 + step * 7 + at * 3) as u8
    }

    /// **The ranks' images put the whole image's card part back together** (TF-P02-104 S4: a drafter split
    /// over a group frees the whole one and remakes it at detach from its ranks): every byte the inverse of
    /// each rank's copies writes is the whole image's, and the copies of the group cover the card part.
    ///
    /// **Mutation caught:** a copy's source and destination swapped in the inverse, or a share left out.
    #[test]
    fn the_ranks_images_put_the_whole_card_part_back_together() {
        for mlp in [DSpineEncoding::Q8_0, DSpineEncoding::Mxfp4] {
            let shape = small(mlp);
            let whole = DSpineLayout::of(&shape).expect("a layout");
            let image: Vec<u8> = (0..whole.total_bytes())
                .map(|at| (at.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect();
            for ranks in [2, 4] {
                let rank_shape = dspine_rank_shape(&shape, ranks).expect("a rank shape");
                let card = DSpineLayout::of(&rank_shape)
                    .expect("a rank layout")
                    .device_bytes();
                let mut back = vec![0_u8; whole.device_bytes()];
                let mut covered = vec![false; whole.device_bytes()];
                for share in dspine_rank_shares(&shape, ranks).expect("a split") {
                    let cut = DSpineLayout::of_rank(&shape, &share).expect("a rank layout");
                    let rank_image =
                        cut_dspine_rank_image(&whole, &cut, &share, &image).expect("cut");
                    for copy in whole.rank_copies(&cut, &share).expect("copies") {
                        if copy.destination >= card {
                            continue;
                        }
                        back[copy.source..copy.source + copy.length].copy_from_slice(
                            &rank_image[copy.destination..copy.destination + copy.length],
                        );
                        covered[copy.source..copy.source + copy.length].fill(true);
                    }
                }
                for (at, byte) in back.iter().enumerate() {
                    if covered[at] {
                        assert_eq!(*byte, image[at], "byte {at} over {ranks} ranks");
                    }
                }
                for (_, _, placed) in whole.matrices() {
                    assert!(
                        covered[placed.offset..placed.offset + placed.bytes()]
                            .iter()
                            .all(|c| *c),
                        "a plane the group does not cover over {ranks} ranks"
                    );
                }
                for (_, _, placed) in whole.vectors() {
                    assert!(
                        covered[placed.offset..placed.offset + placed.elements * 4]
                            .iter()
                            .all(|c| *c)
                    );
                }
            }
        }
    }

    /// **A rank's image holds exactly its share of every split plane and every other tensor whole**
    /// (TF-P02-104 S4): each step of each row of a rank's plane is the whole image's step of the row
    /// and column it stands for, every vector and the codebook are the whole image's, and over the
    /// ranks of a group every row and column of a split plane is held once.
    ///
    /// **Mutation caught:** a plane cut by rows starting at another group, a plane cut by columns
    /// copying another step range or another group's steps, a split plane copied whole.
    #[test]
    fn a_rank_image_holds_its_share_of_every_plane() {
        for mlp in [DSpineEncoding::Q8_0, DSpineEncoding::Mxfp4] {
            let shape = small(mlp);
            let whole = DSpineLayout::of(&shape).expect("a layout");
            let mut image = vec![0_u8; whole.total_bytes()];
            for (which, (_, _, placed)) in whole.matrices().iter().enumerate() {
                let block = placed.encoding.step_bytes();
                for row in 0..placed.rows {
                    for step in 0..placed.steps() {
                        let at = placed.offset + placed.step_offset(row, step);
                        for byte in 0..block {
                            image[at + byte] = marked(which, row, step, byte);
                        }
                    }
                }
            }
            for (which, (_, _, placed)) in whole.vectors().iter().enumerate() {
                for byte in 0..placed.elements * 4 {
                    image[placed.offset + byte] = marked(which + 200, 0, 0, byte);
                }
            }
            let table = whole.placed_table(DSpineTable::Codebook).expect("a table");
            for byte in 0..table.bytes() {
                image[table.offset + byte] = marked(250, 0, 0, byte);
            }
            for ranks in [1, 2, 4] {
                let shares = dspine_rank_shares(&shape, ranks).expect("a split");
                let mut query_rows = 0;
                let mut down_steps = 0;
                let rank_shape = dspine_rank_shape(&shape, ranks).expect("a rank shape");
                for share in &shares {
                    let rank = DSpineLayout::of_rank(&shape, share).expect("a rank layout");
                    // a rank's image is the layout of the rank's own shape
                    assert_eq!(DSpineLayout::of(&rank_shape).expect("laid"), rank);
                    let cut = cut_dspine_rank_image(&whole, &rank, share, &image).expect("cut");
                    for (which, ((kind, _, full), (_, _, part))) in
                        whole.matrices().iter().zip(rank.matrices()).enumerate()
                    {
                        let row0 = match kind {
                            DSpineMatrix::Query => share.query_rows.start,
                            DSpineMatrix::Key | DSpineMatrix::Value => share.kv_rows.start,
                            DSpineMatrix::Gate | DSpineMatrix::Up => share.hidden.start,
                            _ => 0,
                        };
                        let step0 = match kind {
                            DSpineMatrix::Output => share.output_columns.start,
                            DSpineMatrix::Down => share.hidden.start,
                            _ => 0,
                        } / DSPINE_STEP_COLUMNS;
                        match kind {
                            DSpineMatrix::Query => query_rows += part.rows,
                            DSpineMatrix::Down => down_steps += part.steps(),
                            _ => {}
                        }
                        let block = part.encoding.step_bytes();
                        for row in 0..part.rows {
                            for step in 0..part.steps() {
                                let at = part.offset + part.step_offset(row, step);
                                for byte in [0, block / 2, block - 1] {
                                    assert_eq!(
                                        cut[at + byte],
                                        marked(which, row + row0, step + step0, byte),
                                        "{kind:?} row {row} step {step} of {ranks} ranks"
                                    );
                                }
                            }
                        }
                        assert!(full.rows >= part.rows && full.columns >= part.columns);
                    }
                    for ((_, _, full), (_, _, part)) in whole.vectors().iter().zip(rank.vectors()) {
                        assert_eq!(
                            cut[part.offset..part.offset + part.elements * 4],
                            image[full.offset..full.offset + full.elements * 4]
                        );
                    }
                    let part = rank.placed_table(DSpineTable::Codebook).expect("a table");
                    assert_eq!(
                        cut[part.offset..part.offset + part.bytes()],
                        image[table.offset..table.offset + table.bytes()]
                    );
                }
                // over the group, every query row of every layer and every down step held once
                assert_eq!(query_rows, shape.layers * shape.query_width());
                assert_eq!(
                    down_steps,
                    shape.layers * shape.hidden_dim / DSPINE_STEP_COLUMNS
                );
            }
        }
        // a share that is not this drafter's is refused
        let shape = small(DSpineEncoding::Q8_0);
        let mut share = dspine_rank_shares(&shape, 2).expect("a split")[1].clone();
        share.hidden = 8..520;
        assert!(DSpineLayout::of_rank(&shape, &share).is_err());
    }

    #[test]
    fn a_shape_reads_back_as_it_was_written_and_nothing_else_reads() {
        for mlp in [DSpineEncoding::Q8_0, DSpineEncoding::Mxfp4] {
            let shape = published(mlp);
            let bytes = encode_dspine_shape(&shape);
            assert_eq!(decode_dspine_shape(&bytes).expect("decoded"), shape);
            assert!(decode_dspine_shape(&bytes[..bytes.len() - 1]).is_err());
            let mut longer = bytes.clone();
            longer.push(0);
            assert!(decode_dspine_shape(&longer).is_err());
            let mut magic = bytes.clone();
            magic[7] ^= 1;
            assert!(decode_dspine_shape(&magic).is_err());
            // the MLP's encoding word: past the magic, eleven sizes and five words
            let mut encoding = bytes.clone();
            encoding[8 + 11 * 8 + 5 * 4] = 2;
            assert!(decode_dspine_shape(&encoding).is_err());
        }
        assert!(is_dspine_profile(
            DSPINE_PROFILE_NAME,
            DSPINE_PROFILE_VERSION
        ));
        assert!(!is_dspine_profile(DSPINE_PROFILE_NAME, 2));
        assert!(!is_dspine_profile("amd-dflash-drafter", 1));
        assert_eq!(
            dspine_profile().expect("a profile").name,
            DSPINE_PROFILE_NAME
        );
    }

    #[test]
    fn the_published_drafter_lays_out_as_the_design_note_counts() {
        for (mlp, low, high) in [
            (DSpineEncoding::Q8_0, 1_870_000_000, 1_890_000_000),
            (DSpineEncoding::Mxfp4, 1_160_000_000, 1_180_000_000),
        ] {
            let layout = DSpineLayout::of(&published(mlp)).expect("laid out");
            let device = layout.device_bytes();
            assert!((low..high).contains(&device), "{mlp:?}: {device}");
            let codebook = layout
                .placed_table(DSpineTable::Codebook)
                .expect("a codebook");
            assert_eq!(codebook.offset, device);
            assert_eq!(codebook.bytes(), 248_320 * 1024 * 2);
            assert_eq!(
                layout.total_bytes(),
                (device + codebook.bytes()).next_multiple_of(256)
            );
            let mut spans: Vec<(usize, usize)> = layout
                .matrices()
                .iter()
                .map(|(_, _, placed)| (placed.offset, placed.bytes()))
                .chain(
                    layout
                        .vectors()
                        .iter()
                        .map(|(_, _, placed)| (placed.offset, placed.elements * 4)),
                )
                .collect();
            spans.sort_unstable();
            for pair in spans.windows(2) {
                assert!(pair[0].0 % 256 == 0 && pair[0].0 + pair[0].1 <= pair[1].0);
            }
            let gate = layout.placed_matrix(DSpineMatrix::Gate, 4).expect("a gate");
            assert_eq!(gate.encoding, mlp);
            let read = layout.placed_matrix(DSpineMatrix::Read, 4).expect("a read");
            assert_eq!(
                (read.rows, read.columns, read.encoding),
                (1024, 5120, DSpineEncoding::Q8_0)
            );
        }
    }

    /// A step's offset is ADR-0016's interleave for either encoding.
    #[test]
    fn a_step_lies_where_the_interleave_puts_it() {
        let placed = DSpinePlacedMatrix {
            offset: 0,
            rows: 64,
            columns: 512,
            encoding: DSpineEncoding::Mxfp4,
        };
        assert_eq!(placed.step_offset(0, 1), 32 * 136);
        assert_eq!(placed.step_offset(33, 0), 2 * 32 * 136 + 136);
        assert_eq!(placed.bytes(), 64 * 2 * 136);
    }

    /// A shape the products cannot read is refused.
    #[test]
    fn a_shape_off_the_steps_is_refused() {
        let mut shape = published(DSpineEncoding::Q8_0);
        shape.rank = 500;
        assert!(DSpineLayout::of(&shape).is_err());
    }
}
