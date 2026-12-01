// =============================================================================
// File: graph_program.rs
// Description: The seventeen tensor-graph programs (TF-P02-080 S6 and profile versions 3, 4 and 6) as their own list, apart from `kernels::program::Program` and its shared code buffer, with the geometry each is dispatched with and the pure host builders of their argument blocks: the exact divisor multipliers, the per-axis gather geometry (broadcast strides, transposes, Resize index maps, F2) and the Conv, MaxPool/AveragePool, BatchNormalization, GlobalAveragePool/ReduceMean, ConvTranspose, Softmax and MatMul blocks.
// Example: GraphKernel::ConvDirect.build(Emitter::gfx1201())
// =============================================================================

// `plugin::graph` (S6-AMD-2) dispatches these programs; some accessors here serve only the
// device-free and on-card controls (the host's walk of a geometry, the divisor's host arithmetic,
// the descriptor bits, the single-node builders' `with_dst`).
#![cfg_attr(not(test), allow(dead_code))]

//! **Why a separate list.** `Program` is emitted into one 4 MiB buffer of 113 slots shared by
//! every decoder engine (102 used). The S6 packet (decision S6-4) gives each graph load its own
//! code buffer of [`GRAPH_CODE_BYTES`], allocated and charged by that load (slice S6-AMD-2), so a
//! decoder never carries graph programs and the shared list is untouched.
//!
//! **Numerics.** Every graph program keeps IEEE single-precision denormals:
//! `FLOAT_DENORM_MODE_32 = 3`, bits 16–17 of `compute_pgm_rsrc1` (decision S6-8). The decoders'
//! `0xe00c_0014` family flushes them and is never a graph program's descriptor (control C34).
//!
//! **Arguments.** Each builder answers the exact kernarg bytes its program reads and the
//! workgroup count; a shape that the programs' 32-bit index arithmetic cannot carry (an element
//! count, offset or word at or past 2³⁰, [`GRAPH_ELEMENT_LIMIT`]) is refused here, before anything is dispatched.

use super::{Emitter, EmitterError, NativeModule};
use tenta_schedule::graph::LinearTap;

/// Threads of every graph program's workgroup; `kernel-forge --check` binds it to the generator.
pub(crate) const GRAPH_THREADS: u32 = 256;

/// Output channels one work-item of the direct Conv accumulates; bound like the width.
pub(crate) const GRAPH_CONV_TILE: u32 = 16;

/// Output channels and pixels of one tiled pointwise workgroup; bound to the generator. 32 since the
/// TF-P02-082 performance slice (64 before): a Conv with few outputs fills the card's SIMDs.
pub(crate) const GRAPH_POINTWISE_TILE: u32 = 32;
/// Lanes of one tiled pointwise workgroup: `(32 / 4)²`, four channels by four pixels a lane; bound to
/// the generator.
pub(crate) const GRAPH_POINTWISE_THREADS: u32 = 64;
/// Local memory of the tiled pointwise Conv: the input chunk of 16 by 32 f32 and the weight chunk of
/// 16 rows of 32 f32 and 16 bytes of padding; bound to the generator.
pub(crate) const GRAPH_POINTWISE_GROUP_SEGMENT: u32 = 4352;

/// Side of one tiled Transpose workgroup's tile; bound to the generator.
pub(crate) const GRAPH_TRANSPOSE_TILE: u32 = 32;
/// Local memory of the tiled Transpose: 32 rows of 33 words; bound to the generator.
pub(crate) const GRAPH_TRANSPOSE_GROUP_SEGMENT: u32 = 4224;

/// Output channels of one tiled direct Conv wave (every lane all of them); bound to the generator.
pub(crate) const GRAPH_DIRECT_TILE_CHANNELS: u32 = 8;
/// Output channels of one wave of the narrow tiled direct Convs; bound to the generator.
pub(crate) const GRAPH_DIRECT_TILE_NARROW_CHANNELS: u32 = 4;
/// Consecutive output pixels of one row a lane of the tiled direct Conv takes; bound to the generator.
pub(crate) const GRAPH_DIRECT_TILE_PIXELS: u32 = 4;
/// Lanes of one tiled direct Conv workgroup: one wave; bound to the generator.
pub(crate) const GRAPH_DIRECT_TILE_THREADS: u32 = 32;
/// Output channels one wave of the pointwise Conv accumulates; bound to the generator.
pub(crate) const GRAPH_POINTWISE_WAVE_CHANNELS: u32 = 8;
/// Output channels one wave of the narrow pointwise Conv accumulates; bound to the generator.
pub(crate) const GRAPH_POINTWISE_WAVE_NARROW_CHANNELS: u32 = 4;
/// Output pixels a lane of the pointwise Conv accumulates; bound to the generator.
pub(crate) const GRAPH_POINTWISE_WAVE_PIXELS: u32 = 2;
/// Lanes of one pointwise Conv workgroup, one wave; bound to the generator.
pub(crate) const GRAPH_POINTWISE_WAVE_THREADS: u32 = 32;

/// Planes one GlobalAveragePool workgroup sums on the wave road (one a wave); bound to the generator.
pub(crate) const GRAPH_POOL_PLANES_PER_GROUP: u32 = 8;
/// Elements one wave of the GlobalAveragePool wave road stages in a pass, and the smallest plane that
/// takes the wave road; bound to the generator.
pub(crate) const GRAPH_POOL_WAVE_CHUNK: u32 = 512;
/// Local memory of the GlobalAveragePool program: one chunk of f32 a wave; bound to the generator.
pub(crate) const GRAPH_POOL_GROUP_SEGMENT: u32 = 16384;
/// Partials of GlobalAveragePool's fixed tree: the lanes of a plane's workgroup, 256 for every plane,
/// batch, seat count and entry (the shared reduction definition); bound to the generator.
pub(crate) const GRAPH_POOL_TREE_PARTIALS: u32 = 256;
/// The road word of the fixed tree; bound to the generator.
pub(crate) const GRAPH_POOL_TREE: u32 = 2;
// the tree's partials are the lanes of the program's one workgroup a plane
const _: () = assert!(GRAPH_POOL_TREE_PARTIALS == GRAPH_THREADS);

/// Bytes one graph program's code object is given: the shared list's slot, so a module fits.
pub(crate) const GRAPH_MODULE_BYTES: u64 = crate::kernels::program::MODULE_BYTES;

/// **The per-load graph code buffer**: one slot a program, `29 × 36,864 = 1,069,056` bytes (the S6
/// packet's eight, profile version 3's three, version 4's two, version 6's four, version 7's two, the
/// elementwise chain and the tiled Transpose of the TF-P02-082 performance slice, the row pick of
/// TF-P02-104, the Conv patch matrix of the YOLOX lowering, the tiled direct Conv of the PP-OCR
/// detector, the narrow pointwise wave and the linear Resize of profile version 8); still one 2 MiB
/// granule of the card.
/// Slice S6-AMD-2 allocates it per load.
pub(crate) const GRAPH_CODE_BYTES: u64 = GRAPH_MODULE_BYTES * GraphKernel::COUNT as u64;

/// The `compute_pgm_rsrc1` bits that select single-precision denormal handling (16–17).
pub(crate) const FLOAT_DENORM_MODE_32_MASK: u32 = 0x0003_0000;
/// Both single-precision denormal directions kept (`FLOAT_DENORM_MODE_32 = 3`).
pub(crate) const FLOAT_DENORM_MODE_32_KEEP: u32 = 0x0003_0000;

/// **The largest element count, extent, element offset or kernarg word a graph program is given,
/// exclusive: 2³⁰.** Every program forms its byte offsets in 32 bits (`v_lshlrev_b32 …, 2, …` and
/// the Conv's scalar `s_lshl_b32 …, 2`), so an element offset of 2³⁰ or more would wrap and write
/// element 2³⁰ at byte 0. Below it every byte offset is below 2³², and every numerator the
/// divisions double is below 2³¹. Every operand and every output is held to it.
pub(crate) const GRAPH_ELEMENT_LIMIT: u64 = 1 << 30;

/// **The most Resize-map entries one geometry holds, 2²⁴** (PM decision, review round 2). The
/// maps are host memory the builder allocates before the block reaches the card; YuNet's are a few
/// hundred entries. A geometry past it is refused before any map exists.
pub(crate) const GRAPH_TABLE_ENTRY_LIMIT: u64 = 1 << 24;

const _: () = assert!(GRAPH_CODE_BYTES == 1_069_056);

/// **Every tensor-graph program**, one realization each (the S6 packet's table, section 4).
///
/// Not `#[non_exhaustive]`, for the reason `Program` gives: every match over it is exhaustive, so
/// adding a program is a decision at every match rather than a default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum GraphKernel {
    /// Conv 1x1, group 1, stride 1, no padding, and the product over a patch matrix, as a wave product
    /// (TF-P02-104): a wave is eight output channels by 64 pixels, the weights its scalars, no local
    /// memory; epilogue none, Relu (F1) or SiLU.
    ConvPointwise,
    /// Conv 3x3 with group = C = M; any stride and padding; epilogue.
    ConvDepthwise3,
    /// Any admitted Conv: general group, kernel, stride and padding; epilogue.
    ConvDirect,
    /// MaxPool, compare-and-select.
    MaxPool,
    /// Standalone Resize-11 (nearest, asymmetric, floor) through load-time index maps.
    ResizeNearest,
    /// Add-7 with multidirectional broadcast, and F2 (one operand gathered through index maps).
    Add,
    /// Relu-6 and Sigmoid-6, standalone.
    Unary,
    /// Transpose, Reshape and Identity as copies, output-port copies, and F3's Sigmoid epilogue.
    CopyStrided,
    /// BatchNormalization-9, inference form (profile version 3).
    BatchNorm,
    /// GlobalAveragePool-1 (profile version 3): one plane a thread.
    GlobalAveragePool,
    /// ConvTranspose-11 with its kernel equal to its stride (profile version 3).
    ConvTranspose,
    /// Softmax-11 over the last axis (profile version 4): one wave a row, or one lane a row of at
    /// most [`GRAPH_SOFTMAX_LANE_ROW`] elements (the same values), `tenta-exp` v1 in binary64.
    Softmax,
    /// MatMul-9 on ranks 2 to 4, the batch axes broadcast (profile version 4).
    MatMul,
    /// Erf-13, Tanh-13, Sin-7, Cos-7, Exp-13 and Softplus-1 (profile version 6): the
    /// contract-fixed definitions of `tenta_numerics`, Erf in binary32, the others in binary64.
    Transcend,
    /// Where-16 (profile version 6): three operands broadcast through the gather geometry.
    Where,
    /// The depthwise Conv-11 (`group = C = M`) of any kernel, stride, padding and dilation
    /// (profile version 6).
    ConvDepthwise,
    /// Conv 1x1, group 1, stride 1, no padding, as a tiled product through local memory (profile
    /// version 6): 32 output channels by 32 pixels a workgroup of 64 lanes.
    ConvPointwiseTile,
    /// The embedding lookup (Gather-11 on axis 0, profile version 7): `int64` indices into a float
    /// table, one element a thread.
    Embedding,
    /// LayerNormalization-17 over the last axis (profile version 7): one wave a row.
    LayerNorm,
    /// An elementwise chain (TF-P02-082 performance slice): consecutive Add-7, Mul-7, Sub-7 and Div-7
    /// nodes, each taking the previous result, in one dispatch; the intermediates never stored.
    Chain,
    /// Transpose of the last two axes as a tiled copy through local memory (TF-P02-082 performance
    /// slice): a 32 x 32 tile a workgroup.
    TransposeTile,
    /// ArgMax-11 and ReduceMax-11 over the last axis (profile version 7 amendment, TF-P02-104): one
    /// wave a row, the token as `int64` or the value as `f32` by a mode word.
    RowPick,
    /// The patch matrix `[N, C · kh · kw, Ho, Wo]` of a group-one Conv (the YOLOX lowering of
    /// TF-P02-080), which the tiled pointwise product then reads with the Conv's weights as
    /// `[M, C · kh · kw]`: the direct program's terms in its order, so its bits.
    ConvPatches,
    /// A group-one 3x3 Conv of stride and dilation one as a tiled direct walk (TF-P02-080): a wave is
    /// eight output channels by 128 output pixels, four pixels of a row and every channel a lane; it
    /// reads its window from the tensor a kernel row at a time, so the Conv has no patch matrix.
    ConvDirectTile,
    /// [`Self::ConvDirectTile`] with four output channels a wave (TF-P02-104): twice the waves, each
    /// half as long, for a plane whose waves do not fill the card. The same sums, so the same bits.
    ConvDirectTileNarrow,
    /// [`Self::ConvDirectTile`] for a stride of two on both axes (TF-P02-104).
    ConvDirectTileStrided,
    /// [`Self::ConvDirectTileStrided`] with four output channels a wave.
    ConvDirectTileStridedNarrow,
    /// [`Self::ConvPointwise`] with four output channels a wave (TF-P02-104): twice the waves, each
    /// half as long, the weights of two chunks a load. The same sums, so the same bits.
    ConvPointwiseNarrow,
    /// Resize-11, linear over `half_pixel` (profile version 8; ADR-0045 amendment of 2026-12-01): four
    /// taps a result element through the host's tap tables, the definition's sums.
    ResizeLinear,
}

impl GraphKernel {
    pub const COUNT: usize = 29;

    pub const ALL: [Self; Self::COUNT] = [
        Self::ConvPointwise,
        Self::ConvDepthwise3,
        Self::ConvDirect,
        Self::MaxPool,
        Self::ResizeNearest,
        Self::Add,
        Self::Unary,
        Self::CopyStrided,
        Self::BatchNorm,
        Self::GlobalAveragePool,
        Self::ConvTranspose,
        Self::Softmax,
        Self::MatMul,
        Self::Transcend,
        Self::Where,
        Self::ConvDepthwise,
        Self::ConvPointwiseTile,
        Self::Embedding,
        Self::LayerNorm,
        Self::Chain,
        Self::TransposeTile,
        Self::RowPick,
        Self::ConvPatches,
        Self::ConvDirectTile,
        Self::ConvDirectTileNarrow,
        Self::ConvDirectTileStrided,
        Self::ConvDirectTileStridedNarrow,
        Self::ConvPointwiseNarrow,
        Self::ResizeLinear,
    ];

    /// Whether the program runs a Conv's tail ([`GRAPH_CONV_TAIL`]): the pointwise wave, the direct
    /// family and the tiled direct walks.
    #[must_use]
    pub const fn runs_a_tail(self) -> bool {
        matches!(
            self,
            Self::ConvPointwise
                | Self::ConvDepthwise3
                | Self::ConvDirect
                | Self::ConvDepthwise
                | Self::ConvDirectTile
                | Self::ConvDirectTileNarrow
                | Self::ConvDirectTileStrided
                | Self::ConvDirectTileStridedNarrow
                | Self::ConvPointwiseNarrow
        )
    }

    /// A pointwise wave product's output channels a wave (`None`: no such program).
    #[must_use]
    pub const fn pointwise_wave(self) -> Option<u32> {
        match self {
            Self::ConvPointwise => Some(GRAPH_POINTWISE_WAVE_CHANNELS),
            Self::ConvPointwiseNarrow => Some(GRAPH_POINTWISE_WAVE_NARROW_CHANNELS),
            _ => None,
        }
    }

    /// A tiled direct walk's output channels a wave and its stride (`None`: no such program).
    #[must_use]
    pub const fn direct_tile(self) -> Option<(u32, u64)> {
        match self {
            Self::ConvDirectTile => Some((GRAPH_DIRECT_TILE_CHANNELS, 1)),
            Self::ConvDirectTileNarrow => Some((GRAPH_DIRECT_TILE_NARROW_CHANNELS, 1)),
            Self::ConvDirectTileStrided => Some((GRAPH_DIRECT_TILE_CHANNELS, 2)),
            Self::ConvDirectTileStridedNarrow => Some((GRAPH_DIRECT_TILE_NARROW_CHANNELS, 2)),
            _ => None,
        }
    }

    /// Its slot in a load's graph code buffer.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::ConvPointwise => 0,
            Self::ConvDepthwise3 => 1,
            Self::ConvDirect => 2,
            Self::MaxPool => 3,
            Self::ResizeNearest => 4,
            Self::Add => 5,
            Self::Unary => 6,
            Self::CopyStrided => 7,
            Self::BatchNorm => 8,
            Self::GlobalAveragePool => 9,
            Self::ConvTranspose => 10,
            Self::Softmax => 11,
            Self::MatMul => 12,
            Self::Transcend => 13,
            Self::Where => 14,
            Self::ConvDepthwise => 15,
            Self::ConvPointwiseTile => 16,
            Self::Embedding => 17,
            Self::LayerNorm => 18,
            Self::Chain => 19,
            Self::TransposeTile => 20,
            Self::RowPick => 21,
            Self::ConvPatches => 22,
            Self::ConvDirectTile => 23,
            Self::ConvDirectTileNarrow => 24,
            Self::ConvDirectTileStrided => 25,
            Self::ConvDirectTileStridedNarrow => 26,
            Self::ConvPointwiseNarrow => 27,
            Self::ResizeLinear => 28,
        }
    }

    /// The emitter module (and generator name) that carries it.
    #[must_use]
    pub const fn module(self) -> &'static str {
        match self {
            Self::ConvPointwise => "graph_conv_pointwise",
            Self::ConvDepthwise3 => "graph_conv_depthwise3",
            Self::ConvDirect => "graph_conv_direct",
            Self::MaxPool => "graph_maxpool",
            Self::ResizeNearest => "graph_resize_nearest",
            Self::Add => "graph_add",
            Self::Unary => "graph_unary",
            Self::CopyStrided => "graph_copy_strided",
            Self::BatchNorm => "graph_batchnorm",
            Self::GlobalAveragePool => "graph_global_average_pool",
            Self::ConvTranspose => "graph_conv_transpose",
            Self::Softmax => "graph_softmax",
            Self::MatMul => "graph_matmul",
            Self::Transcend => "graph_transcend",
            Self::Where => "graph_where",
            Self::ConvDepthwise => "graph_conv_depthwise",
            Self::ConvPointwiseTile => "graph_conv_pointwise_tile",
            Self::Embedding => "graph_embedding",
            Self::LayerNorm => "graph_layernorm",
            Self::Chain => "graph_chain",
            Self::TransposeTile => "graph_transpose_tile",
            Self::RowPick => "graph_row_pick",
            Self::ConvPatches => "graph_conv_patches",
            Self::ConvDirectTile => "graph_conv_direct_tile",
            Self::ConvDirectTileNarrow => "graph_conv_direct_tile_narrow",
            Self::ConvDirectTileStrided => "graph_conv_direct_tile_strided",
            Self::ConvDirectTileStridedNarrow => "graph_conv_direct_tile_strided_narrow",
            Self::ConvPointwiseNarrow => "graph_conv_pointwise_narrow",
            Self::ResizeLinear => "graph_resize_linear",
        }
    }

    /// Its source of record under `asm/`.
    #[must_use]
    pub const fn source(self) -> &'static str {
        match self {
            Self::ConvPointwise => "graph_conv_pointwise_gfx1201_v1.s",
            Self::ConvDepthwise3 => "graph_conv_depthwise3_gfx1201_v1.s",
            Self::ConvDirect => "graph_conv_direct_gfx1201_v1.s",
            Self::MaxPool => "graph_maxpool_gfx1201_v1.s",
            Self::ResizeNearest => "graph_resize_nearest_gfx1201_v1.s",
            Self::Add => "graph_add_gfx1201_v1.s",
            Self::Unary => "graph_unary_gfx1201_v1.s",
            Self::CopyStrided => "graph_copy_strided_gfx1201_v1.s",
            Self::BatchNorm => "graph_batchnorm_gfx1201_v1.s",
            Self::GlobalAveragePool => "graph_global_average_pool_gfx1201_v1.s",
            Self::ConvTranspose => "graph_conv_transpose_gfx1201_v1.s",
            Self::Softmax => "graph_softmax_gfx1201_v1.s",
            Self::MatMul => "graph_matmul_gfx1201_v1.s",
            Self::Transcend => "graph_transcend_gfx1201_v1.s",
            Self::Where => "graph_where_gfx1201_v1.s",
            Self::ConvDepthwise => "graph_conv_depthwise_gfx1201_v1.s",
            Self::ConvPointwiseTile => "graph_conv_pointwise_tile_gfx1201_v1.s",
            Self::Embedding => "graph_embedding_gfx1201_v1.s",
            Self::LayerNorm => "graph_layernorm_gfx1201_v1.s",
            Self::Chain => "graph_chain_gfx1201_v1.s",
            Self::TransposeTile => "graph_transpose_tile_gfx1201_v1.s",
            Self::RowPick => "graph_row_pick_gfx1201_v1.s",
            Self::ConvPatches => "graph_conv_patches_gfx1201_v1.s",
            Self::ConvDirectTile => "graph_conv_direct_tile_gfx1201_v1.s",
            Self::ConvDirectTileNarrow => "graph_conv_direct_tile_narrow_gfx1201_v1.s",
            Self::ConvDirectTileStrided => "graph_conv_direct_tile_strided_gfx1201_v1.s",
            Self::ConvDirectTileStridedNarrow => {
                "graph_conv_direct_tile_strided_narrow_gfx1201_v1.s"
            }
            Self::ConvPointwiseNarrow => "graph_conv_pointwise_narrow_gfx1201_v1.s",
            Self::ResizeLinear => "graph_resize_linear_gfx1201_v1.s",
        }
    }

    /// Bytes of the argument block it reads.
    #[must_use]
    pub const fn kernarg_bytes(self) -> u16 {
        match self {
            Self::ConvPointwise
            | Self::ConvDepthwise3
            | Self::ConvDirect
            | Self::ConvDepthwise
            | Self::ConvPointwiseTile
            | Self::ConvPatches
            | Self::ConvDirectTile
            | Self::ConvDirectTileNarrow
            | Self::ConvDirectTileStrided
            | Self::ConvDirectTileStridedNarrow
            | Self::ConvPointwiseNarrow => ConvArguments::BYTES as u16,
            Self::MaxPool => PoolArguments::BYTES as u16,
            Self::ResizeNearest | Self::Add | Self::CopyStrided => GatherArguments::BYTES as u16,
            Self::Unary => UnaryArguments::BYTES as u16,
            Self::BatchNorm => BatchNormArguments::BYTES as u16,
            Self::GlobalAveragePool => GlobalPoolArguments::BYTES as u16,
            Self::ConvTranspose => ConvTransposeArguments::BYTES as u16,
            Self::Softmax => SoftmaxArguments::BYTES as u16,
            Self::MatMul => MatMulArguments::BYTES as u16,
            Self::Transcend => TranscendArguments::BYTES as u16,
            Self::Where => GatherArguments::WHERE_BYTES as u16,
            Self::Embedding => EmbeddingArguments::BYTES as u16,
            Self::LayerNorm => LayerNormArguments::BYTES as u16,
            Self::Chain => ChainArguments::BYTES as u16,
            Self::TransposeTile => TransposeTileArguments::BYTES as u16,
            Self::RowPick => RowPickArguments::BYTES as u16,
            Self::ResizeLinear => ResizeLinearArguments::BYTES as u16,
        }
    }

    /// Threads of its workgroup: 256, the tiled pointwise Conv's 64 (a 32 x 32 tile, four by four a lane),
    /// the tiled direct Conv's and the pointwise Conv's 32 (one wave).
    #[must_use]
    pub const fn threads(self) -> u16 {
        match self {
            Self::ConvPointwiseTile => GRAPH_POINTWISE_THREADS as u16,
            Self::ConvDirectTile
            | Self::ConvDirectTileNarrow
            | Self::ConvDirectTileStrided
            | Self::ConvDirectTileStridedNarrow => GRAPH_DIRECT_TILE_THREADS as u16,
            Self::ConvPointwise | Self::ConvPointwiseNarrow => GRAPH_POINTWISE_WAVE_THREADS as u16,
            _ => GRAPH_THREADS as u16,
        }
    }

    /// Local memory it declares: the tiled pointwise Conv stages its chunks there, the tiled Transpose
    /// its tile and GlobalAveragePool's wave road one chunk a wave; no other uses it.
    #[must_use]
    pub const fn group_segment(self) -> u32 {
        match self {
            Self::ConvPointwiseTile => GRAPH_POINTWISE_GROUP_SEGMENT,
            Self::TransposeTile => GRAPH_TRANSPOSE_GROUP_SEGMENT,
            Self::GlobalAveragePool => GRAPH_POOL_GROUP_SEGMENT,
            _ => 0,
        }
    }

    /// The canonical 24-byte source record its manifest hashes.
    #[must_use]
    pub(super) fn source_ir(self) -> [u8; 24] {
        let mut tag = [0_u8; 16];
        let name = match self {
            Self::ConvPointwise => b"tf.graph.convpw".as_slice(),
            Self::ConvDepthwise3 => b"tf.graph.convdw3",
            Self::ConvDirect => b"tf.graph.convdir",
            Self::MaxPool => b"tf.graph.maxpool",
            Self::ResizeNearest => b"tf.graph.resize",
            Self::Add => b"tf.graph.add",
            Self::Unary => b"tf.graph.unary",
            Self::CopyStrided => b"tf.graph.copy",
            Self::BatchNorm => b"tf.graph.bnorm",
            Self::GlobalAveragePool => b"tf.graph.gavgpl",
            Self::ConvTranspose => b"tf.graph.convtr",
            Self::Softmax => b"tf.graph.softmax",
            Self::MatMul => b"tf.graph.matmul",
            Self::Transcend => b"tf.graph.transc",
            Self::Where => b"tf.graph.where",
            Self::ConvDepthwise => b"tf.graph.convdw",
            Self::ConvPointwiseTile => b"tf.graph.convpwt",
            Self::Embedding => b"tf.graph.embed",
            Self::LayerNorm => b"tf.graph.lnorm",
            Self::Chain => b"tf.graph.chain",
            Self::TransposeTile => b"tf.graph.transt",
            Self::RowPick => b"tf.graph.rowpick",
            Self::ConvPatches => b"tf.graph.convpat",
            Self::ConvDirectTile => b"tf.graph.convdtl",
            Self::ConvDirectTileNarrow => b"tf.graph.convdtn",
            Self::ConvDirectTileStrided => b"tf.graph.convdts",
            Self::ConvDirectTileStridedNarrow => b"tf.graph.convdsn",
            Self::ConvPointwiseNarrow => b"tf.graph.convpwn",
            Self::ResizeLinear => b"tf.graph.resizel",
        };
        tag[..name.len()].copy_from_slice(name);
        let mut bytes = [0_u8; 24];
        bytes[0..16].copy_from_slice(&tag);
        bytes[16..18].copy_from_slice(&self.threads().to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes().to_le_bytes());
        bytes
    }

    /// Emits its code object.
    ///
    /// # Errors
    /// The emitter's own refusal; none is expected for a closed program.
    pub fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        match self {
            Self::ConvPointwise => emitter.emit_graph_conv_pointwise(),
            Self::ConvDepthwise3 => emitter.emit_graph_conv_depthwise3(),
            Self::ConvDirect => emitter.emit_graph_conv_direct(),
            Self::MaxPool => emitter.emit_graph_maxpool(),
            Self::ResizeNearest => emitter.emit_graph_resize_nearest(),
            Self::Add => emitter.emit_graph_add(),
            Self::Unary => emitter.emit_graph_unary(),
            Self::CopyStrided => emitter.emit_graph_copy_strided(),
            Self::BatchNorm => emitter.emit_graph_batchnorm(),
            Self::GlobalAveragePool => emitter.emit_graph_global_average_pool(),
            Self::ConvTranspose => emitter.emit_graph_conv_transpose(),
            Self::Softmax => emitter.emit_graph_softmax(),
            Self::MatMul => emitter.emit_graph_matmul(),
            Self::Transcend => emitter.emit_graph_transcend(),
            Self::Where => emitter.emit_graph_where(),
            Self::ConvDepthwise => emitter.emit_graph_conv_depthwise(),
            Self::ConvPointwiseTile => emitter.emit_graph_conv_pointwise_tile(),
            Self::Embedding => emitter.emit_graph_embedding(),
            Self::LayerNorm => emitter.emit_graph_layernorm(),
            Self::Chain => emitter.emit_graph_chain(),
            Self::TransposeTile => emitter.emit_graph_transpose_tile(),
            Self::RowPick => emitter.emit_graph_row_pick(),
            Self::ConvPatches => emitter.emit_graph_conv_patches(),
            Self::ConvDirectTile => emitter.emit_graph_conv_direct_tile(),
            Self::ConvDirectTileNarrow => emitter.emit_graph_conv_direct_tile_narrow(),
            Self::ConvDirectTileStrided => emitter.emit_graph_conv_direct_tile_strided(),
            Self::ConvDirectTileStridedNarrow => {
                emitter.emit_graph_conv_direct_tile_strided_narrow()
            }
            Self::ConvPointwiseNarrow => emitter.emit_graph_conv_pointwise_narrow(),
            Self::ResizeLinear => emitter.emit_graph_resize_linear(),
        }
    }

    /// The assembled program bytes, for the emitter's encoder.
    pub(super) fn code(self) -> Vec<u8> {
        match self {
            Self::ConvPointwise => super::graph_conv_pointwise::program(),
            Self::ConvDepthwise3 => super::graph_conv_depthwise3::program(),
            Self::ConvDirect => super::graph_conv_direct::program(),
            Self::MaxPool => super::graph_maxpool::program(),
            Self::ResizeNearest => super::graph_resize_nearest::program(),
            Self::Add => super::graph_add::program(),
            Self::Unary => super::graph_unary::program(),
            Self::CopyStrided => super::graph_copy_strided::program(),
            Self::BatchNorm => super::graph_batchnorm::program(),
            Self::GlobalAveragePool => super::graph_global_average_pool::program(),
            Self::ConvTranspose => super::graph_conv_transpose::program(),
            Self::Softmax => super::graph_softmax::program(),
            Self::MatMul => super::graph_matmul::program(),
            Self::Transcend => super::graph_transcend::program(),
            Self::Where => super::graph_where::program(),
            Self::ConvDepthwise => super::graph_conv_depthwise::program(),
            Self::ConvPointwiseTile => super::graph_conv_pointwise_tile::program(),
            Self::Embedding => super::graph_embedding::program(),
            Self::LayerNorm => super::graph_layernorm::program(),
            Self::Chain => super::graph_chain::program(),
            Self::TransposeTile => super::graph_transpose_tile::program(),
            Self::RowPick => super::graph_row_pick::program(),
            Self::ConvPatches => super::graph_conv_patches::program(),
            Self::ConvDirectTile => super::graph_conv_direct_tile::program(),
            Self::ConvDirectTileNarrow => super::graph_conv_direct_tile_narrow::program(),
            Self::ConvDirectTileStrided => super::graph_conv_direct_tile_strided::program(),
            Self::ConvDirectTileStridedNarrow => {
                super::graph_conv_direct_tile_strided_narrow::program()
            }
            Self::ConvPointwiseNarrow => super::graph_conv_pointwise_narrow::program(),
            Self::ResizeLinear => super::graph_resize_linear::program(),
        }
    }
}

/// Why a shape cannot be given to a graph program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GraphArgumentError {
    /// An element count, offset, extent or word at or past [`GRAPH_ELEMENT_LIMIT`], or a zero
    /// where none is admitted.
    Extent(&'static str),
    /// A rank past eight, or operand ranks the operation does not take.
    Rank(&'static str),
    /// Shapes the operation does not combine (broadcast, permutation, kernel, group).
    Shape(&'static str),
    /// A geometry given to a program that reads a different number of operands, or flags the
    /// program does not have.
    Program(&'static str),
    /// Host memory for a Resize map could not be reserved.
    Allocation(&'static str),
}

/// `q = v / d` as `mulhi(2v, magic) >> shift`, exact for every `v < 2³¹` (the generator's
/// `graph_common::divide_vector`). Every numerator a program divides is an element index below
/// [`GRAPH_ELEMENT_LIMIT`], so the bound holds with room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Divisor {
    divisor: u32,
    magic: u32,
    shift: u32,
}

/// The numerators [`Divisor`] divides exactly: below 2³¹.
const DIVIDEND_LIMIT: u64 = 1 << 31;

impl Divisor {
    /// `magic = ⌈2³¹⁺ˡ / d⌉` with `l = ⌈log₂ d⌉`, which is below 2³² for every `d ≥ 1`.
    ///
    /// # Errors
    /// `d = 0` or `d ≥ 2³¹`.
    pub fn new(divisor: u32) -> Result<Self, GraphArgumentError> {
        if divisor == 0 || u64::from(divisor) >= DIVIDEND_LIMIT {
            return Err(GraphArgumentError::Extent("a divisor is zero or past 2^31"));
        }
        let shift = 32 - (divisor - 1).leading_zeros();
        let numerator = 1_u64 << (31 + shift);
        let magic = numerator.div_ceil(u64::from(divisor));
        let magic = u32::try_from(magic)
            .map_err(|_| GraphArgumentError::Extent("a divisor's multiplier overflows"))?;
        Ok(Self {
            divisor,
            magic,
            shift,
        })
    }

    /// The device's arithmetic, on the host: `mulhi(2v, magic) >> shift`.
    #[must_use]
    pub fn quotient(self, value: u32) -> u32 {
        let doubled = value.wrapping_shl(1);
        let high = ((u64::from(doubled) * u64::from(self.magic)) >> 32) as u32;
        high >> self.shift
    }

    /// The three kernarg words, in the programs' order: divisor, multiplier, shift.
    #[must_use]
    pub const fn words(self) -> [u32; 3] {
        [self.divisor, self.magic, self.shift]
    }
}

/// A positive count or extent below [`GRAPH_ELEMENT_LIMIT`], as the 32-bit word a program reads.
fn positive(value: u64, what: &'static str) -> Result<u32, GraphArgumentError> {
    if value == 0 {
        return Err(GraphArgumentError::Extent(what));
    }
    word(value, what)
}

/// Any value below [`GRAPH_ELEMENT_LIMIT`] (zero admitted: a pad, an offset), as a 32-bit word.
fn word(value: u64, what: &'static str) -> Result<u32, GraphArgumentError> {
    if value >= GRAPH_ELEMENT_LIMIT {
        return Err(GraphArgumentError::Extent(what));
    }
    u32::try_from(value).map_err(|_| GraphArgumentError::Extent(what))
}

/// **Words of a geometry block**: eight a record, then every table. The programs address a table
/// entry as `(start + coordinate) · 4` in 32 bits, so the whole block must stay below 2³⁰ words —
/// checking only a table's start is not enough (review round 2: a rank-1 table of 2³⁰ − 1 entries
/// starts at word 8 and its last entry wraps to byte 24).
fn block_words(rank: usize, table_lengths: &[u64]) -> Result<u64, GraphArgumentError> {
    table_lengths
        .iter()
        .try_fold(
            rank as u64 * GRAPH_AXIS_RECORD_BYTES as u64 / 4,
            |words, length| words.checked_add(*length),
        )
        .filter(|words| *words < GRAPH_ELEMENT_LIMIT)
        .ok_or(GraphArgumentError::Extent(
            "a geometry block is past 2^30 words",
        ))
}

/// The element count of `dims`, every extent at least one, the product checked at every step.
fn element_count(dims: &[u64]) -> Result<u64, GraphArgumentError> {
    dims.iter().try_fold(1_u64, |count, &extent| {
        if extent == 0 {
            return Err(GraphArgumentError::Extent("an extent is zero"));
        }
        count
            .checked_mul(extent)
            .filter(|count| *count < GRAPH_ELEMENT_LIMIT)
            .ok_or(GraphArgumentError::Extent("an element count is past 2^30"))
    })
}

/// Row-major strides of `dims`; called on shapes [`element_count`] admitted, so no product
/// overflows.
pub(crate) fn row_major_strides(dims: &[u64]) -> Vec<u64> {
    let mut strides = vec![1_u64; dims.len()];
    for axis in (0..dims.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * dims[axis + 1];
    }
    strides
}

/// `⌊(extent + before + after − kernel) / stride⌋ + 1`, the padded extent itself below the limit
/// so every signed window coordinate a program forms stays inside 32 bits.
fn window_extent(
    extent: u64,
    before: u64,
    after: u64,
    kernel: u64,
    stride: u64,
) -> Result<u64, GraphArgumentError> {
    let padded = extent
        .checked_add(before)
        .and_then(|sum| sum.checked_add(after))
        .filter(|padded| *padded < GRAPH_ELEMENT_LIMIT)
        .ok_or(GraphArgumentError::Extent("a padded extent is past 2^30"))?;
    if stride == 0 || kernel == 0 {
        return Err(GraphArgumentError::Shape("a kernel or stride is zero"));
    }
    padded
        .checked_sub(kernel)
        .map(|span| span / stride + 1)
        .ok_or(GraphArgumentError::Shape(
            "a window is wider than its padded input",
        ))
}

fn workgroups_for(count: u32) -> u32 {
    count.div_ceil(GRAPH_THREADS)
}

fn put_u32(block: &mut [u8], at: usize, value: u32) {
    block[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(block: &mut [u8], at: usize, value: u64) {
    block[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

// ---- Unary ------------------------------------------------------------------------------------

/// The unary program's selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnaryOperation {
    Relu,
    Sigmoid,
    /// HardSigmoid-6 (profile version 3): `alpha` and `beta` as f32 bits.
    HardSigmoid {
        alpha: u32,
        beta: u32,
    },
    /// Sqrt-6 (profile version 4): the correctly rounded square root.
    Sqrt,
    /// Pow-7 with the exponent 2 (profile version 4): `x * x`.
    Square,
    /// Reciprocal-13 (profile version 6): `1 / x`, correctly rounded.
    Reciprocal,
    /// Clip-13 (profile version 6): the bounds as f32 bits, an absent one `None`.
    Clip {
        lo: Option<u32>,
        hi: Option<u32>,
    },
    /// Cast-19 between f32 (66) and the bool byte (100) (profile version 6): f32 to f32.
    CastCopy,
    /// f32 to the bool byte: `x != 0` (a NaN is true).
    CastToBool,
    /// A byte to f32: the byte's value, so `0.0` or `1.0` for a bool.
    CastFromBool,
    /// The bool byte to the bool byte, normalised to 0 or 1.
    CastBool,
    /// The float ConstantOfShape-9 (profile version 7): every element `value` (f32 bits), the
    /// source unread.
    Fill {
        value: u32,
    },
    /// A byte to its table's value (ADR-0045 amendment of 2026-11-30, the byte input): `table[byte]`,
    /// 256 f32 the host computed at the address `table`.
    ByteTable {
        table: u64,
    },
}

impl UnaryOperation {
    /// The selector word the program compares (generator `graph_unary::RELU`/`SIGMOID`).
    #[must_use]
    pub const fn word(self) -> u32 {
        match self {
            Self::Relu => GRAPH_UNARY_RELU,
            Self::Sigmoid => GRAPH_UNARY_SIGMOID,
            Self::HardSigmoid { .. } => GRAPH_UNARY_HARDSIGMOID,
            Self::Sqrt => GRAPH_UNARY_SQRT,
            Self::Square => GRAPH_UNARY_SQUARE,
            Self::Reciprocal => GRAPH_UNARY_RECIPROCAL,
            Self::Clip { .. } => GRAPH_UNARY_CLIP,
            Self::CastCopy => GRAPH_UNARY_CAST_COPY,
            Self::CastToBool => GRAPH_UNARY_CAST_TO_BOOL,
            Self::CastFromBool => GRAPH_UNARY_CAST_FROM_BOOL,
            Self::CastBool => GRAPH_UNARY_CAST_BOOL,
            Self::Fill { .. } => GRAPH_UNARY_FILL,
            Self::ByteTable { .. } => GRAPH_UNARY_BYTE_TABLE,
        }
    }

    /// The `alpha` and `beta` words the program reads (zero for the operations that read none). An
    /// absent Clip bound is `−∞` or `+∞`: no value is below `−∞` or above `+∞`, and a NaN fails
    /// both compares, so the program answers the oracle's skipped bound.
    #[must_use]
    pub const fn parameters(self) -> [u32; 2] {
        match self {
            Self::HardSigmoid { alpha, beta } => [alpha, beta],
            Self::Fill { value } => [value, 0],
            // the table's address, low word then high
            Self::ByteTable { table } => [table as u32, (table >> 32) as u32],
            Self::Clip { lo, hi } => [
                match lo {
                    Some(bits) => bits,
                    None => 0xff80_0000,
                },
                match hi {
                    Some(bits) => bits,
                    None => 0x7f80_0000,
                },
            ],
            Self::Relu
            | Self::Sigmoid
            | Self::Sqrt
            | Self::Square
            | Self::Reciprocal
            | Self::CastCopy
            | Self::CastToBool
            | Self::CastFromBool
            | Self::CastBool => [0, 0],
        }
    }

    /// The bytes of one source element and of one result element (the casts of the bool byte).
    #[must_use]
    pub const fn widths(self) -> (u64, u64) {
        match self {
            Self::CastToBool => (4, 1),
            Self::CastFromBool | Self::ByteTable { .. } => (1, 4),
            Self::CastBool => (1, 1),
            _ => (4, 4),
        }
    }
}

/// The unary selector word for Relu; bound to the generator.
pub(crate) const GRAPH_UNARY_RELU: u32 = 0;
/// The unary selector word for Sigmoid; bound to the generator.
pub(crate) const GRAPH_UNARY_SIGMOID: u32 = 1;
/// The unary selector word for HardSigmoid; bound to the generator.
pub(crate) const GRAPH_UNARY_HARDSIGMOID: u32 = 2;
/// The unary selector word for Sqrt; bound to the generator.
pub(crate) const GRAPH_UNARY_SQRT: u32 = 3;
/// The unary selector word for Pow with the exponent 2; bound to the generator.
pub(crate) const GRAPH_UNARY_SQUARE: u32 = 4;
/// The unary selector word for Reciprocal; bound to the generator.
pub(crate) const GRAPH_UNARY_RECIPROCAL: u32 = 5;
/// The unary selector word for Clip; bound to the generator.
pub(crate) const GRAPH_UNARY_CLIP: u32 = 6;
/// The unary selector words for the four casts; bound to the generator.
pub(crate) const GRAPH_UNARY_CAST_COPY: u32 = 7;
pub(crate) const GRAPH_UNARY_CAST_TO_BOOL: u32 = 8;
pub(crate) const GRAPH_UNARY_CAST_FROM_BOOL: u32 = 9;
pub(crate) const GRAPH_UNARY_CAST_BOOL: u32 = 10;
/// The unary selector word for the float fill (profile version 7); bound to the generator.
pub(crate) const GRAPH_UNARY_FILL: u32 = 11;
/// The unary selector word for a byte's value in a table (the byte input); bound to the generator.
pub(crate) const GRAPH_UNARY_BYTE_TABLE: u32 = 12;

/// `GraphKernel::Unary` over `count` contiguous f32 elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnaryArguments {
    dst: u64,
    src: u64,
    count: u32,
    operation: UnaryOperation,
}

impl UnaryArguments {
    pub const BYTES: usize = 32;

    /// # Errors
    /// A count of zero or at or past 2³⁰.
    pub fn new(
        dst: u64,
        src: u64,
        count: u64,
        operation: UnaryOperation,
    ) -> Result<Self, GraphArgumentError> {
        Ok(Self {
            dst,
            src,
            count: positive(count, "a unary count is zero or past 2^30")?,
            operation,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u32(&mut block, 0x10, self.count);
        put_u32(&mut block, 0x14, self.operation.word());
        let [alpha, beta] = self.operation.parameters();
        put_u32(&mut block, 0x18, alpha);
        put_u32(&mut block, 0x1c, beta);
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }
}

// ---- The transcendental program (profile version 6) -------------------------------------------

/// The transcendental program's selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TranscendOperation {
    Erf,
    Tanh,
    Sin,
    Cos,
    Exp,
    Softplus,
}

impl TranscendOperation {
    /// The selector word the program compares.
    #[must_use]
    pub const fn word(self) -> u32 {
        match self {
            Self::Erf => GRAPH_TRANSCEND_ERF,
            Self::Tanh => GRAPH_TRANSCEND_TANH,
            Self::Sin => GRAPH_TRANSCEND_SIN,
            Self::Cos => GRAPH_TRANSCEND_COS,
            Self::Exp => GRAPH_TRANSCEND_EXP,
            Self::Softplus => GRAPH_TRANSCEND_SOFTPLUS,
        }
    }
}

/// The transcendental selector words; bound to the generator.
pub(crate) const GRAPH_TRANSCEND_ERF: u32 = 0;
pub(crate) const GRAPH_TRANSCEND_TANH: u32 = 1;
pub(crate) const GRAPH_TRANSCEND_SIN: u32 = 2;
pub(crate) const GRAPH_TRANSCEND_COS: u32 = 3;
pub(crate) const GRAPH_TRANSCEND_EXP: u32 = 4;
pub(crate) const GRAPH_TRANSCEND_SOFTPLUS: u32 = 5;

/// `GraphKernel::Transcend` over `count` contiguous f32 elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TranscendArguments {
    dst: u64,
    src: u64,
    count: u32,
    operation: TranscendOperation,
}

impl TranscendArguments {
    pub const BYTES: usize = 32;

    /// # Errors
    /// A count of zero or at or past 2³⁰.
    pub fn new(
        dst: u64,
        src: u64,
        count: u64,
        operation: TranscendOperation,
    ) -> Result<Self, GraphArgumentError> {
        Ok(Self {
            dst,
            src,
            count: positive(count, "a transcendental count is zero or past 2^30")?,
            operation,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u32(&mut block, 0x10, self.count);
        put_u32(&mut block, 0x14, self.operation.word());
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }
}

// ---- The gather family ------------------------------------------------------------------------

/// Bytes of one axis record of a geometry block (generator `graph_gather::AXIS_RECORD_BYTES`).
pub(crate) const GRAPH_AXIS_RECORD_BYTES: usize = 32;

/// The copy's flag that applies the Sigmoid epilogue (F3); bound to the generator.
pub(crate) const GRAPH_COPY_SIGMOID: u32 = 1;

/// The Add program's flag that multiplies instead (Mul-7, profile version 2); bound to the
/// generator.
pub(crate) const GRAPH_ADD_MUL: u32 = 2;

/// The Add program's flag that subtracts instead (Sub-7, profile version 4); bound to the
/// generator.
pub(crate) const GRAPH_ADD_SUB: u32 = 8;

/// The Add program's flag that divides instead, correctly rounded (Div-7, profile version 4);
/// bound to the generator.
pub(crate) const GRAPH_ADD_DIV: u32 = 16;

/// The Add program's flag for PRelu-16 (profile version 6): `x < 0 ? slope · x : x`; bound to the
/// generator.
pub(crate) const GRAPH_ADD_PRELU: u32 = 32;

/// The Add program's flag for Equal-19 (profile version 6): `a == b` into the bool byte, one byte an
/// element; bound to the generator.
pub(crate) const GRAPH_ADD_EQUAL: u32 = 64;

/// The copy's flag for Pad-19 `constant` (profile version 7): where operand 1's offset (the count
/// of axes outside the source's window) is not zero, the element is the fill value the `src1` slot
/// carries; bound to the generator.
pub(crate) const GRAPH_COPY_PAD: u32 = 128;

/// Rows of one LayerNormalization workgroup, one row a wave; bound to the generator.
pub(crate) const GRAPH_LAYERNORM_ROWS_PER_GROUP: u32 = 8;

/// The copy's flag that writes each element at operand 1's offset (a Concat operand scattered into
/// its part of the result, profile version 2); bound to the generator.
pub(crate) const GRAPH_COPY_SCATTER: u32 = 4;

/// How one operand reads one destination axis.
#[derive(Clone, Debug, PartialEq, Eq)]
enum AxisRead {
    /// `coordinate × stride` elements (zero on a broadcast axis).
    Stride(u64),
    /// `coordinate × stride` elements for a negative stride (a Slice with a negative step): the
    /// programs form it as a 32-bit wrapping product from the geometry's base offset, which the
    /// constructor places so that no partial sum is below zero.
    Signed(i64),
    /// `table[coordinate]` elements: a Resize index map, already multiplied by the stride. Four
    /// bytes an entry, as the block holds it, so a map's host bytes are its part of
    /// [`GatherGeometry::block_bytes`] (S6-AMD-2 funds that figure from the graph account).
    Table(Vec<u32>),
}

impl AxisRead {
    fn at(&self, coordinate: u64) -> i64 {
        match self {
            Self::Stride(stride) => (coordinate * stride) as i64,
            Self::Signed(stride) => coordinate as i64 * stride,
            Self::Table(table) => i64::from(table[coordinate as usize]),
        }
    }

    /// The largest offset this read reaches over `extent` coordinates, checked (zero for a
    /// negative stride, which reaches its largest at coordinate zero).
    fn reach(&self, extent: u64) -> Option<u64> {
        match self {
            Self::Stride(stride) => (extent - 1).checked_mul(*stride),
            Self::Signed(_) => Some(0),
            Self::Table(table) => table.iter().copied().max().map(u64::from),
        }
    }

    /// How far below zero this read goes over `extent` coordinates: `(extent − 1) · |stride|` for
    /// a negative stride, zero otherwise. Checked.
    fn fall(&self, extent: u64) -> Option<u64> {
        match self {
            Self::Signed(stride) => (extent - 1).checked_mul(stride.unsigned_abs()),
            Self::Stride(_) | Self::Table(_) => Some(0),
        }
    }

    /// The read's stride when it is one (signed), for coalescing.
    fn stride(&self) -> Option<i64> {
        match self {
            Self::Stride(stride) => i64::try_from(*stride).ok(),
            Self::Signed(stride) => Some(*stride),
            Self::Table(_) => None,
        }
    }
}

/// One destination axis and how each operand reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct GatherAxis {
    extent: u64,
    reads: Vec<AxisRead>,
}

/// **The per-dispatch geometry of the gather family**: the destination's axes, outermost first,
/// and for each how every operand reads it. Built only by its validated constructors: the
/// destination count and every operand's largest offset (the sum over axes of each read's reach)
/// are below 2³⁰ elements, so the programs' byte offsets fit 32 bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GatherGeometry {
    axes: Vec<GatherAxis>,
    operands: usize,
    count: u32,
    /// Words of the encoded block, already checked by [`block_words`].
    words: u64,
    /// The element offset operand 0 starts at (a Slice's first element; zero otherwise).
    base: u64,
    /// Words written after the records and the tables, as they are (the constant list of profile
    /// version 7, which the copy reads from the block itself); empty for every other geometry.
    payload: Vec<u32>,
}

impl GatherGeometry {
    /// The destination's element count.
    #[must_use]
    pub fn count(&self) -> u64 {
        u64::from(self.count)
    }

    /// The operands it reads.
    #[must_use]
    pub const fn operands(&self) -> usize {
        self.operands
    }

    /// **Bytes of the encoded block**: the exact host (and later device) figure a caller funds
    /// before [`Self::encode`] allocates it.
    #[must_use]
    pub const fn block_bytes(&self) -> u64 {
        self.words * 4
    }

    /// The axes left after coalescing.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    /// The element offset operand 0 starts at.
    #[must_use]
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// **The largest element offset operand `operand` is read at**, over every destination
    /// element: the sum over axes of each read's reach. A caller that places the operand checks it
    /// against the operand's element count (S6-AMD-1's obligation on the first production caller).
    /// `None` for an operand the geometry does not read.
    #[must_use]
    pub fn reach(&self, operand: usize) -> Option<u64> {
        if operand >= self.operands {
            return None;
        }
        let start = if operand == 0 { self.base } else { 0 };
        self.axes.iter().try_fold(start, |reach, axis| {
            axis.reads
                .get(operand)?
                .reach(axis.extent)
                .and_then(|step| reach.checked_add(step))
        })
    }

    /// The element offset each operand reads for destination element `index`: the programs'
    /// walk, on the host, for the device-free controls.
    #[must_use]
    pub fn offsets(&self, index: u64) -> Vec<u64> {
        let mut rest = index;
        let mut offsets = vec![0_i64; self.operands];
        offsets[0] = self.base as i64;
        for axis in self.axes.iter().rev() {
            let coordinate = rest % axis.extent;
            rest /= axis.extent;
            for (offset, read) in offsets.iter_mut().zip(&axis.reads) {
                *offset += read.at(coordinate);
            }
        }
        offsets.into_iter().map(|offset| offset as u64).collect()
    }

    /// Coalesces, then checks rank, operands, the count and every operand's reach.
    fn validated(axes: Vec<GatherAxis>, operands: usize) -> Result<Self, GraphArgumentError> {
        Self::validated_from(axes, operands, 0)
    }

    /// [`Self::validated`] with operand 0 starting at element `base`: its largest offset (from
    /// `base`) stays below 2³⁰ and its smallest (every negative stride at its last coordinate) at
    /// or above zero, so every partial sum the programs form is an offset of the operand.
    fn validated_from(
        axes: Vec<GatherAxis>,
        operands: usize,
        base: u64,
    ) -> Result<Self, GraphArgumentError> {
        word(base, "a gather's base offset is past 2^30")?;
        let axes = Self::coalesced(axes);
        if axes.len() > 8 {
            return Err(GraphArgumentError::Rank("a gather's rank is past eight"));
        }
        if operands == 0 || operands > 3 || axes.iter().any(|axis| axis.reads.len() != operands) {
            return Err(GraphArgumentError::Rank(
                "a gather reads one to three operands",
            ));
        }
        let count = element_count(&axes.iter().map(|axis| axis.extent).collect::<Vec<_>>())?;
        for operand in 0..operands {
            let mut reach = if operand == 0 { base } else { 0 };
            let mut fall = 0_u64;
            for axis in &axes {
                reach = axis.reads[operand]
                    .reach(axis.extent)
                    .and_then(|step| reach.checked_add(step))
                    .filter(|reach| *reach < GRAPH_ELEMENT_LIMIT)
                    .ok_or(GraphArgumentError::Extent("an operand offset is past 2^30"))?;
                fall = axis.reads[operand]
                    .fall(axis.extent)
                    .and_then(|step| fall.checked_add(step))
                    .ok_or(GraphArgumentError::Extent("an operand offset is past 2^30"))?;
            }
            if fall > if operand == 0 { base } else { 0 } {
                return Err(GraphArgumentError::Shape(
                    "a negative stride reaches below the operand's first element",
                ));
            }
        }
        let tables: Vec<u64> = axes
            .iter()
            .flat_map(|axis| axis.reads.iter())
            .filter_map(|read| match read {
                AxisRead::Table(table) => Some(table.len() as u64),
                AxisRead::Stride(_) | AxisRead::Signed(_) => None,
            })
            .collect();
        let words = block_words(axes.len(), &tables)?;
        Ok(Self {
            axes,
            operands,
            count: positive(count, "a gather's count is zero or past 2^30")?,
            words,
            base,
            payload: Vec::new(),
        })
    }

    /// A contiguous copy of `count` elements (Reshape, Identity): one stride-1 axis.
    ///
    /// # Errors
    /// A count of zero or at or past 2³⁰.
    pub fn contiguous(count: u64) -> Result<Self, GraphArgumentError> {
        positive(count, "a copy count is zero or past 2^30")?;
        Self::validated(
            vec![GatherAxis {
                extent: count,
                reads: vec![AxisRead::Stride(1)],
            }],
            1,
        )
    }

    /// **The float constant list** (profile version 7): a contiguous copy of `values` (f32 bits,
    /// row-major) whose source is the block itself — the values follow the one axis record, and the
    /// copy reads them at [`Self::payload_offset`] bytes from the block's start.
    ///
    /// # Errors
    /// An empty list or one at or past 2³⁰ elements; a block the host cannot reserve.
    pub fn constant_list(values: &[u32]) -> Result<Self, GraphArgumentError> {
        let mut geometry = Self::contiguous(values.len() as u64)?;
        geometry.words = block_words(geometry.axes.len(), &[values.len() as u64])?;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(values.len())
            .map_err(|_| GraphArgumentError::Allocation("a constant list"))?;
        payload.extend_from_slice(values);
        geometry.payload = payload;
        Ok(geometry)
    }

    /// The byte offset of the payload in the encoded block (the constant list's values), `None` for
    /// a geometry that carries none.
    #[must_use]
    pub fn payload_offset(&self) -> Option<u64> {
        if self.payload.is_empty() {
            return None;
        }
        Some((self.words - self.payload.len() as u64) * 4)
    }

    /// **Expand-13** (profile version 7): `x` broadcast to `out` (right-aligned; an extent of one
    /// repeats and reads stride zero).
    ///
    /// # Errors
    /// A rank past eight or below `x`'s, an extent of `x` that is neither one nor the result's.
    pub fn expand(x: &[u64], out: &[u64]) -> Result<Self, GraphArgumentError> {
        if out.len() > 8 || x.len() > out.len() {
            return Err(GraphArgumentError::Rank("an Expand's rank"));
        }
        element_count(x)?;
        element_count(out)?;
        let strides = row_major_strides(x);
        let lead = out.len() - x.len();
        let mut axes = Vec::with_capacity(out.len());
        for (axis, &extent) in out.iter().enumerate() {
            let read = match axis.checked_sub(lead) {
                None => 0,
                Some(k) if x[k] == 1 => 0,
                Some(k) if x[k] == extent => strides[k],
                Some(_) => {
                    return Err(GraphArgumentError::Shape(
                        "an Expand's operand does not broadcast to its result",
                    ));
                }
            };
            axes.push(GatherAxis {
                extent,
                reads: vec![AxisRead::Stride(read)],
            });
        }
        Self::validated(axes, 1)
    }

    /// **Tile-13** (profile version 7): `out[c] = x[c mod x.extent]` on every axis, without a table:
    /// a repeated axis is two, the repeats (stride zero) outside the operand's extent (its stride).
    ///
    /// # Errors
    /// Ranks that differ or pass eight, a result extent that is not a multiple of the operand's, a
    /// geometry past eight axes after coalescing.
    pub fn tile(x: &[u64], out: &[u64]) -> Result<Self, GraphArgumentError> {
        if x.len() > 8 || x.len() != out.len() {
            return Err(GraphArgumentError::Rank("a Tile's rank"));
        }
        element_count(x)?;
        element_count(out)?;
        let strides = row_major_strides(x);
        let mut axes = Vec::with_capacity(2 * x.len());
        for (axis, (&extent, &result)) in x.iter().zip(out).enumerate() {
            if result % extent != 0 {
                return Err(GraphArgumentError::Shape(
                    "a Tile's result is not a multiple of its operand",
                ));
            }
            let repeats = result / extent;
            if repeats > 1 {
                axes.push(GatherAxis {
                    extent: repeats,
                    reads: vec![AxisRead::Stride(0)],
                });
            }
            axes.push(GatherAxis {
                extent,
                reads: vec![AxisRead::Stride(strides[axis])],
            });
        }
        Self::validated(axes, 1)
    }

    /// **Pad-19** (profile version 7), `before` the leading pad of each axis and `out` the result: a
    /// padded axis (one whose result is not the operand's, or that starts shifted) reads operand 0
    /// through a table of `clamp(c − before, 0, extent − 1) · stride` — the border repeated, which is
    /// `edge` itself — and, for `constant`, operand 1 through a table of `1` outside the window and
    /// `0` inside, so the copy's [`GRAPH_COPY_PAD`] fills where the column's sum is not zero.
    ///
    /// # Errors
    /// Ranks that differ or pass eight, a `before` past the result, extents out of range, a table
    /// the host cannot reserve.
    pub fn pad(
        x: &[u64],
        before: &[u64],
        out: &[u64],
        edge: bool,
    ) -> Result<Self, GraphArgumentError> {
        if x.len() > 8 || x.len() != out.len() || before.len() != x.len() {
            return Err(GraphArgumentError::Rank("a Pad's rank"));
        }
        element_count(x)?;
        element_count(out)?;
        let strides = row_major_strides(x);
        let operands = if edge { 1 } else { 2 };
        let mut axes = Vec::with_capacity(x.len());
        for axis in 0..x.len() {
            let (extent, shift, result) = (x[axis], before[axis], out[axis]);
            if shift.checked_add(extent).is_none_or(|end| end > result) {
                return Err(GraphArgumentError::Shape(
                    "a Pad's window is not inside its result",
                ));
            }
            if shift == 0 && result == extent {
                let mut reads = vec![AxisRead::Stride(strides[axis])];
                if !edge {
                    reads.push(AxisRead::Stride(0));
                }
                axes.push(GatherAxis { extent, reads });
                continue;
            }
            let mut source = Vec::new();
            source
                .try_reserve_exact(result as usize)
                .map_err(|_| GraphArgumentError::Allocation("a Pad table"))?;
            let mut outside = Vec::new();
            if !edge {
                outside
                    .try_reserve_exact(result as usize)
                    .map_err(|_| GraphArgumentError::Allocation("a Pad table"))?;
            }
            for c in 0..result {
                let inside = c >= shift && c - shift < extent;
                let at = if inside {
                    c - shift
                } else if c < shift {
                    0
                } else {
                    extent - 1
                };
                source.push(word(at * strides[axis], "a Pad offset is past 2^30")?);
                if !edge {
                    outside.push(u32::from(!inside));
                }
            }
            let mut reads = vec![AxisRead::Table(source)];
            if !edge {
                reads.push(AxisRead::Table(outside));
            }
            axes.push(GatherAxis {
                extent: result,
                reads,
            });
        }
        Self::validated(axes, operands)
    }

    /// Transpose-1: destination axis `k` is the operand's axis `perm[k]`.
    ///
    /// # Errors
    /// A `perm` that is not a permutation of the rank, a rank past eight, an extent out of range.
    pub fn transpose(dims: &[u64], perm: &[usize]) -> Result<Self, GraphArgumentError> {
        if dims.len() > 8 || perm.len() != dims.len() {
            return Err(GraphArgumentError::Rank(
                "a transpose's perm is not its rank",
            ));
        }
        let mut seen = [false; 8];
        for &axis in perm {
            if axis >= dims.len() || std::mem::replace(&mut seen[axis], true) {
                return Err(GraphArgumentError::Shape("perm is not a permutation"));
            }
        }
        element_count(dims)?;
        let strides = row_major_strides(dims);
        Self::validated(
            perm.iter()
                .map(|&axis| GatherAxis {
                    extent: dims[axis],
                    reads: vec![AxisRead::Stride(strides[axis])],
                })
                .collect(),
            1,
        )
    }

    /// Add-7's multidirectional broadcast of `a` and `b`, right-aligned.
    ///
    /// # Errors
    /// Ranks past eight, axes that neither match nor broadcast, extents out of range.
    pub fn broadcast(a: &[u64], b: &[u64]) -> Result<Self, GraphArgumentError> {
        Self::broadcast_all(&[a, b])
    }

    /// **Where-16's broadcast** (profile version 6): the condition, `x` and `y`, right-aligned, as
    /// Add's.
    ///
    /// # Errors
    /// As [`Self::broadcast`].
    pub fn broadcast3(condition: &[u64], x: &[u64], y: &[u64]) -> Result<Self, GraphArgumentError> {
        Self::broadcast_all(&[condition, x, y])
    }

    /// The multidirectional broadcast of every operand, right-aligned: on each axis the operands
    /// whose extent is not one agree, and an extent of one reads stride zero.
    fn broadcast_all(operands: &[&[u64]]) -> Result<Self, GraphArgumentError> {
        let rank = operands.iter().map(|dims| dims.len()).max().unwrap_or(0);
        if rank > 8 {
            return Err(GraphArgumentError::Rank("an Add's rank is past eight"));
        }
        for dims in operands {
            element_count(dims)?;
        }
        let operand = |dims: &[u64]| -> Vec<(u64, u64)> {
            let strides = row_major_strides(dims);
            let mut padded = vec![(1_u64, 0_u64); rank - dims.len()];
            padded.extend(
                dims.iter()
                    .zip(strides)
                    .map(|(&extent, stride)| (extent, if extent == 1 { 0 } else { stride })),
            );
            padded
        };
        let padded: Vec<Vec<(u64, u64)>> = operands.iter().map(|dims| operand(dims)).collect();
        let mut axes = Vec::with_capacity(rank);
        for axis in 0..rank {
            let mut extent = 1_u64;
            for column in &padded {
                let (e, _) = column[axis];
                if e != 1 {
                    if extent != 1 && extent != e {
                        return Err(GraphArgumentError::Shape("Add's shapes do not broadcast"));
                    }
                    extent = e;
                }
            }
            axes.push(GatherAxis {
                extent,
                reads: padded
                    .iter()
                    .map(|column| AxisRead::Stride(column[axis].1))
                    .collect(),
            });
        }
        Self::validated(axes, operands.len())
    }

    /// Resize-11, nearest, asymmetric, floor: per axis `⌊d · scale⌋` destination elements, each
    /// reading source index `clamp(⌊i / scale⌋, 0, d − 1)`, both in binary64 from the f32 scale
    /// (S3 contract 3.2). The maps are what the program reads.
    ///
    /// # Errors
    /// A scale that is not finite and positive, a scale count other than the rank, an extent or
    /// a result count out of range (refused before any map is allocated), a map the host cannot
    /// reserve.
    pub fn resize(dims: &[u64], scales: &[f32]) -> Result<Self, GraphArgumentError> {
        Self::validated(resize_axes(dims, scales)?, 1)
    }

    /// Fusion F2: `resized(small) + other`, where `small` is the Resize's operand and the Add
    /// reads it through the Resize's index maps (operand 0) beside `other` (operand 1), whose
    /// shape is the Resize's result. No broadcast: YuNet's two sites add equal shapes.
    ///
    /// # Errors
    /// See [`Self::resize`]; an `other` whose shape is not the Resize's result.
    pub fn resize_add(
        small: &[u64],
        scales: &[f32],
        other: &[u64],
    ) -> Result<Self, GraphArgumentError> {
        let mut axes = resize_axes(small, scales)?;
        let extents: Vec<u64> = axes.iter().map(|axis| axis.extent).collect();
        if extents != other {
            return Err(GraphArgumentError::Shape(
                "F2's other operand is not the Resize's result",
            ));
        }
        for (axis, stride) in axes.iter_mut().zip(row_major_strides(other)) {
            axis.reads.push(AxisRead::Stride(stride));
        }
        Self::validated(axes, 2)
    }

    /// **Slice-13 with constant selections** (profile version 2): `selection` lists `(axis, start,
    /// end, step)`, each axis already non-negative and below the rank; every other axis is taken
    /// whole. Each listed axis reads `first + i · step` by the specification's clamping (the CPU
    /// oracle's `slice_axis`): its first element goes into the base offset and its step times the
    /// axis's stride is the read's stride, negative for a negative step.
    ///
    /// # Errors
    /// A rank past eight, a repeated or out-of-range axis, a zero step, an empty result, an extent
    /// or offset out of range.
    pub fn slice(
        dims: &[u64],
        selection: &[(usize, i64, i64, i64)],
    ) -> Result<Self, GraphArgumentError> {
        if dims.len() > 8 {
            return Err(GraphArgumentError::Rank("a Slice's rank is past eight"));
        }
        element_count(dims)?;
        let strides = row_major_strides(dims);
        let mut first = vec![0_i64; dims.len()];
        let mut step = vec![1_i64; dims.len()];
        let mut extents = dims.to_vec();
        let mut seen = [false; 8];
        for &(axis, start, end, by) in selection {
            if axis >= dims.len() || by == 0 || std::mem::replace(&mut seen[axis], true) {
                return Err(GraphArgumentError::Shape(
                    "a Slice axis is repeated, out of range or steps by zero",
                ));
            }
            // `dims[axis] < 2^30`, so it is an `i64`.
            let (at, len) = slice_axis(dims[axis] as i64, start, end, by);
            if len == 0 {
                return Err(GraphArgumentError::Extent("a Slice selects nothing"));
            }
            first[axis] = at;
            step[axis] = by;
            extents[axis] = len;
        }
        let mut base = 0_u64;
        let mut axes = Vec::with_capacity(dims.len());
        for axis in 0..dims.len() {
            // `first` is in `[0, dim)`, so this is an element of the operand, below 2^30.
            base += first[axis] as u64 * strides[axis];
            let stride = i64::try_from(strides[axis])
                .ok()
                .and_then(|stride| stride.checked_mul(step[axis]))
                .ok_or(GraphArgumentError::Extent("a Slice stride is past 2^30"))?;
            let read = if stride >= 0 {
                AxisRead::Stride(stride as u64)
            } else {
                AxisRead::Signed(stride)
            };
            axes.push(GatherAxis {
                extent: extents[axis],
                reads: vec![read],
            });
        }
        Self::validated_from(axes, 1, base)
    }

    /// **One Concat operand's part of the result** (profile version 2): the operand of `dims`, read
    /// row-major (operand 0), written at the result's strides (operand 1, the scatter's
    /// destination offsets) from the element the answer's second word names, which is where the
    /// operand's first element goes: the extents of the earlier operands on `axis` (`before`) times
    /// the result's extents after it. The copy runs it with [`GRAPH_COPY_SCATTER`].
    ///
    /// # Errors
    /// Ranks that differ or pass eight, an axis past the rank, an operand that is not the result
    /// on every other axis or does not fit after `before`, an extent or offset out of range.
    pub fn concat_part(
        dims: &[u64],
        out_dims: &[u64],
        axis: usize,
        before: u64,
    ) -> Result<(Self, u64), GraphArgumentError> {
        if dims.len() > 8 || dims.len() != out_dims.len() || axis >= dims.len() {
            return Err(GraphArgumentError::Rank(
                "a Concat operand is not its result's rank",
            ));
        }
        element_count(dims)?;
        let total = element_count(out_dims)?;
        if dims
            .iter()
            .zip(out_dims)
            .enumerate()
            .any(|(a, (d, o))| a != axis && d != o)
            || before
                .checked_add(dims[axis])
                .is_none_or(|end| end > out_dims[axis])
        {
            return Err(GraphArgumentError::Shape(
                "a Concat operand does not fit its result",
            ));
        }
        let (source, destination) = (row_major_strides(dims), row_major_strides(out_dims));
        let start = before * destination[axis];
        let geometry = Self::validated(
            dims.iter()
                .zip(source.iter().zip(&destination))
                .map(|(&extent, (&s, &d))| GatherAxis {
                    extent,
                    reads: vec![AxisRead::Stride(s), AxisRead::Stride(d)],
                })
                .collect(),
            2,
        )?;
        if geometry
            .reach(1)
            .and_then(|reach| reach.checked_add(start))
            .is_none_or(|end| end >= total)
        {
            return Err(GraphArgumentError::Shape(
                "a Concat operand writes past its result",
            ));
        }
        Ok((geometry, start))
    }

    /// **A copy of a strided view** (TF-P02-080, YOLOX's Focus): the destination row-major over `axes`
    /// (`(extent, stride)`, outermost first), each element the source's at `base + Σ coordinate ·
    /// stride`: a Concat of Slices of one source, read in one walk.
    ///
    /// # Errors
    /// A rank past eight, an extent, offset or base out of range.
    pub fn strided_view(axes: &[(u64, u64)], base: u64) -> Result<Self, GraphArgumentError> {
        if axes.len() > 8 {
            return Err(GraphArgumentError::Rank("a view's rank is past eight"));
        }
        element_count(&axes.iter().map(|(extent, _)| *extent).collect::<Vec<_>>())?;
        Self::validated_from(
            axes.iter()
                .map(|&(extent, stride)| GatherAxis {
                    extent,
                    reads: vec![AxisRead::Stride(stride)],
                })
                .collect(),
            1,
            base,
        )
    }

    /// **A scatter at given destination strides** (TF-P02-080, YOLOX's head): the operand of `dims`, read
    /// row-major (operand 0), written at `destination` strides (operand 1) from the element the caller
    /// places; the copy runs it with [`GRAPH_COPY_SCATTER`]. [`Self::concat_part`] is this with the
    /// result's own strides.
    ///
    /// # Errors
    /// A rank past eight or not the strides', an extent or offset out of range.
    pub fn scatter(dims: &[u64], destination: &[u64]) -> Result<Self, GraphArgumentError> {
        if dims.len() > 8 || dims.len() != destination.len() {
            return Err(GraphArgumentError::Rank(
                "a scatter's strides are not its rank",
            ));
        }
        element_count(dims)?;
        Self::validated(
            dims.iter()
                .zip(row_major_strides(dims).iter().zip(destination))
                .map(|(&extent, (&s, &d))| GatherAxis {
                    extent,
                    reads: vec![AxisRead::Stride(s), AxisRead::Stride(d)],
                })
                .collect(),
            2,
        )
    }

    /// **Adjacent axes merged where every operand reads them as one**: the outer axis's read is
    /// a stride that equals the inner's stride times the inner extent. A broadcast or a table
    /// stops a merge. Fewer axes is fewer divisions a thread; the offsets are unchanged
    /// (`a_transpose_reads_the_permuted_element` and its siblings).
    fn coalesced(axes: Vec<GatherAxis>) -> Vec<GatherAxis> {
        // An axis of extent one reads coordinate zero only, which every stride and every Resize
        // map (`⌊0 / scale⌋ = 0`) turns into offset zero, so it is dropped; a table whose first
        // entry is not zero would keep it.
        let axes: Vec<GatherAxis> = axes
            .into_iter()
            .filter(|axis| axis.extent != 1 || axis.reads.iter().any(|read| read.at(0) != 0))
            .collect();
        let mut merged: Vec<GatherAxis> = Vec::with_capacity(axes.len());
        for axis in axes.into_iter().rev() {
            let Some(inner) = merged.last_mut() else {
                merged.push(axis);
                continue;
            };
            // `inner` is the innermost axis kept so far; `axis` is the next one outward.
            let mergeable = axis
                .reads
                .iter()
                .zip(&inner.reads)
                .all(
                    |(outward, inward)| match (outward.stride(), inward.stride()) {
                        (Some(o), Some(i)) => {
                            i64::try_from(inner.extent)
                                .ok()
                                .and_then(|extent| i.checked_mul(extent))
                                == Some(o)
                        }
                        _ => false,
                    },
                );
            match inner.extent.checked_mul(axis.extent) {
                Some(extent) if mergeable => inner.extent = extent,
                _ => merged.push(axis),
            }
        }
        merged.reverse();
        merged
    }

    /// The block the programs walk: one 32-byte record an axis, then the tables, written straight
    /// into one buffer of exactly [`Self::block_bytes`], reserved fallibly. Every word is already
    /// bounded by [`Self::validated`]; the conversions are checked again here.
    ///
    /// # Errors
    /// The host cannot reserve the block; a word past 2³⁰ (unreachable for a validated geometry).
    pub fn encode(&self) -> Result<Vec<u8>, GraphArgumentError> {
        let bytes = usize::try_from(self.block_bytes())
            .map_err(|_| GraphArgumentError::Allocation("a geometry block"))?;
        let mut block: Vec<u8> = Vec::new();
        block
            .try_reserve_exact(bytes)
            .map_err(|_| GraphArgumentError::Allocation("a geometry block"))?;
        self.encode_to(|piece| {
            block.extend_from_slice(piece);
            Ok(())
        })?;
        debug_assert_eq!(block.len(), bytes);
        Ok(block)
    }

    /// **The same block, streamed**: handed to `sink` in order, in pieces of at most
    /// [`GRAPH_ENCODE_PIECE_BYTES`] from one fixed buffer, so a caller that writes it straight
    /// into device memory holds no host copy of it (S6-AMD-2: the tables are the geometry's only
    /// host bytes). The pieces concatenate to exactly what [`Self::encode`] answers.
    ///
    /// # Errors
    /// A word past 2³⁰ (unreachable for a validated geometry); the sink's own refusal.
    pub fn encode_to(
        &self,
        mut sink: impl FnMut(&[u8]) -> Result<(), GraphArgumentError>,
    ) -> Result<(), GraphArgumentError> {
        let mut piece = [0_u8; GRAPH_ENCODE_PIECE_BYTES];
        let mut used = 0_usize;
        let mut put = |bytes: [u8; 4],
                       piece: &mut [u8; GRAPH_ENCODE_PIECE_BYTES],
                       used: &mut usize|
         -> Result<(), GraphArgumentError> {
            if *used == piece.len() {
                sink(&piece[..])?;
                *used = 0;
            }
            piece[*used..*used + 4].copy_from_slice(&bytes);
            *used += 4;
            Ok(())
        };
        let mut next_table = self.axes.len() as u64 * GRAPH_AXIS_RECORD_BYTES as u64 / 4;
        for axis in &self.axes {
            let extent = positive(axis.extent, "an axis extent is zero or past 2^30")?;
            let mut record = [0_u32; GRAPH_AXIS_RECORD_BYTES / 4];
            record[..3].copy_from_slice(&Divisor::new(extent)?.words());
            for (j, read) in axis.reads.iter().enumerate() {
                record[4 + j] = match read {
                    AxisRead::Stride(stride) => word(*stride, "a stride is past 2^30")?,
                    // The two's complement the programs' wrapping product reads.
                    AxisRead::Signed(stride) => {
                        let magnitude = word(stride.unsigned_abs(), "a stride is past 2^30")?;
                        if *stride < 0 {
                            magnitude.wrapping_neg()
                        } else {
                            magnitude
                        }
                    }
                    AxisRead::Table(table) => {
                        if table.len() as u64 != axis.extent {
                            return Err(GraphArgumentError::Shape(
                                "a table is not its axis's extent",
                            ));
                        }
                        record[3] |= 1 << j;
                        let at = word(next_table, "a geometry block is past 2^30 words")?;
                        next_table += table.len() as u64;
                        at
                    }
                };
            }
            for value in record {
                put(value.to_le_bytes(), &mut piece, &mut used)?;
            }
        }
        for read in self.axes.iter().flat_map(|axis| axis.reads.iter()) {
            if let AxisRead::Table(table) = read {
                for &entry in table {
                    let entry = word(u64::from(entry), "a table entry is past 2^30")?;
                    put(entry.to_le_bytes(), &mut piece, &mut used)?;
                }
            }
        }
        for &value in &self.payload {
            put(value.to_le_bytes(), &mut piece, &mut used)?;
        }
        if used > 0 {
            sink(&piece[..used])?;
        }
        Ok(())
    }
}

/// The largest piece [`GatherGeometry::encode_to`] hands its sink: a fixed stack buffer.
pub(crate) const GRAPH_ENCODE_PIECE_BYTES: usize = 4096;

/// What a Slice-13 selects on one axis of extent `dim`: the first element and the count, by the
/// specification's rules — the CPU oracle's `slice_axis`, which the on-card checks hold this to (a
/// negative `start` or `end` adds `dim`; a positive step clamps both to `[0, dim]`, a negative step
/// clamps `start` to `[0, dim − 1]` and `end` to `[−1, dim − 1]`; `step` is never zero).
pub(crate) fn slice_axis(dim: i64, start: i64, end: i64, step: i64) -> (i64, u64) {
    let wrap = |v: i64| if v < 0 { v.saturating_add(dim) } else { v };
    let (start, end) = (wrap(start), wrap(end));
    if step > 0 {
        let (s, e) = (start.clamp(0, dim), end.clamp(0, dim));
        let len = if e > s { (e - s + step - 1) / step } else { 0 };
        (s, len as u64)
    } else {
        let (s, e) = (start.clamp(0, dim - 1), end.clamp(-1, dim - 1));
        let len = if s > e {
            (s - e + (-step) - 1) / (-step)
        } else {
            0
        };
        (s, len as u64)
    }
}

fn resize_axes(dims: &[u64], scales: &[f32]) -> Result<Vec<GatherAxis>, GraphArgumentError> {
    if dims.len() > 8 || scales.len() != dims.len() {
        return Err(GraphArgumentError::Rank(
            "a Resize's scales are not its rank",
        ));
    }
    if scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(GraphArgumentError::Shape(
            "a Resize scale is not finite and positive",
        ));
    }
    element_count(dims)?;
    // Every result extent, and their product, before any map is allocated: an adversarial
    // scale must be refused here, not by an allocation the size of its answer.
    let mut outputs = Vec::with_capacity(dims.len());
    for (&extent, &scale) in dims.iter().zip(scales) {
        let product = extent as f64 * f64::from(scale);
        if !product.is_finite() || product >= GRAPH_ELEMENT_LIMIT as f64 || product.floor() < 1.0 {
            return Err(GraphArgumentError::Extent(
                "a Resize extent is out of range",
            ));
        }
        outputs.push(product.floor() as u64);
    }
    element_count(&outputs)
        .map_err(|_| GraphArgumentError::Extent("a Resize result count is past 2^30"))?;
    // A scale of exactly one reads by stride and needs no map; every other axis may need one.
    let mapped = outputs
        .iter()
        .zip(scales)
        .filter(|(_, scale)| **scale != 1.0)
        .try_fold(0_u64, |entries, (out, _)| entries.checked_add(*out))
        .filter(|entries| *entries <= GRAPH_TABLE_ENTRY_LIMIT)
        .ok_or(GraphArgumentError::Extent("Resize maps past 2^24 entries"))?;
    block_words(dims.len(), &[mapped])?;
    let strides = row_major_strides(dims);
    let mut axes = Vec::with_capacity(dims.len());
    for (((&extent, &scale), stride), out) in dims.iter().zip(scales).zip(strides).zip(outputs) {
        if scale == 1.0 {
            axes.push(GatherAxis {
                extent: out,
                reads: vec![AxisRead::Stride(stride)],
            });
            continue;
        }
        let last = extent - 1;
        let mut map: Vec<u32> = Vec::new();
        map.try_reserve_exact(out as usize)
            .map_err(|_| GraphArgumentError::Allocation("a Resize map"))?;
        for i in 0..out {
            let source = (i as f64 / f64::from(scale)).floor();
            let index = if source >= last as f64 {
                last
            } else {
                source as u64
            };
            // `index < extent < 2^30` and `stride < 2^30`, so the product fits `u64`; an entry the
            // programs cannot address (2^30 or more) is refused here and again by `validated`.
            map.push(word(index * stride, "a Resize map entry is past 2^30")?);
        }
        let read = if map
            .iter()
            .enumerate()
            .all(|(i, &at)| u64::from(at) == i as u64 * stride)
        {
            AxisRead::Stride(stride)
        } else {
            AxisRead::Table(map)
        };
        axes.push(GatherAxis {
            extent: out,
            reads: vec![read],
        });
    }
    Ok(axes)
}

/// `GraphKernel::{Add, CopyStrided, ResizeNearest}`: pointers, the geometry block's address
/// and the destination count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GatherArguments {
    program: GraphKernel,
    dst: u64,
    src0: u64,
    src1: u64,
    /// Where's third operand (`y`), at `0x30`; zero for the other programs.
    src2: u64,
    geometry: u64,
    count: u32,
    flags: u32,
    rank: u32,
    /// Operand 0's base offset, the word after the rank.
    base: u32,
}

impl GatherArguments {
    pub const BYTES: usize = 48;
    /// Where's block: the shared 48 bytes, then `src2` and a word of padding.
    pub const WHERE_BYTES: usize = 64;

    /// **Where-16** (profile version 6): the condition (one byte an element), `x` and `y` through a
    /// three-operand geometry.
    ///
    /// # Errors
    /// A geometry that does not read three operands.
    pub fn where_select(
        dst: u64,
        sources: [u64; 3],
        geometry_address: u64,
        geometry: &GatherGeometry,
    ) -> Result<Self, GraphArgumentError> {
        if geometry.operands != 3 {
            return Err(GraphArgumentError::Program(
                "the geometry's operand count is not the program's",
            ));
        }
        Ok(Self {
            program: GraphKernel::Where,
            dst,
            src0: sources[0],
            src1: sources[1],
            src2: sources[2],
            geometry: geometry_address,
            count: geometry.count,
            flags: 0,
            rank: geometry.axes.len() as u32,
            base: word(geometry.base, "a gather's base offset is past 2^30")?,
        })
    }

    /// **Pad-19 `constant`** (profile version 7): the copy with [`GRAPH_COPY_PAD`] through a
    /// two-column [`GatherGeometry::pad`], the fill value's bits in the `src1` slot.
    ///
    /// # Errors
    /// A geometry that does not read two operands.
    pub fn pad_constant(
        dst: u64,
        src: u64,
        geometry_address: u64,
        geometry: &GatherGeometry,
        value: u32,
    ) -> Result<Self, GraphArgumentError> {
        if geometry.operands != 2 {
            return Err(GraphArgumentError::Program(
                "the geometry's operand count is not the program's",
            ));
        }
        Ok(Self {
            program: GraphKernel::CopyStrided,
            dst,
            src0: src,
            src1: u64::from(value),
            src2: 0,
            geometry: geometry_address,
            count: geometry.count,
            flags: GRAPH_COPY_PAD,
            rank: geometry.axes.len() as u32,
            base: word(geometry.base, "a gather's base offset is past 2^30")?,
        })
    }

    /// The copy's geometry has two operand columns exactly when it scatters
    /// ([`GRAPH_COPY_SCATTER`]): the second is the destination's offsets, never a source.
    ///
    /// # Errors
    /// A program outside the gather family, a geometry whose operand count is not the
    /// program's, flags the program does not have.
    pub fn new(
        program: GraphKernel,
        dst: u64,
        sources: [u64; 2],
        geometry_address: u64,
        geometry: &GatherGeometry,
        flags: u32,
    ) -> Result<Self, GraphArgumentError> {
        let (operands, sources_read, allowed_flags) = match program {
            GraphKernel::Add => (
                2,
                2,
                GRAPH_ADD_MUL | GRAPH_ADD_SUB | GRAPH_ADD_DIV | GRAPH_ADD_PRELU | GRAPH_ADD_EQUAL,
            ),
            GraphKernel::CopyStrided if flags & GRAPH_COPY_SCATTER != 0 => {
                (2, 1, GRAPH_COPY_SIGMOID | GRAPH_COPY_SCATTER)
            }
            GraphKernel::CopyStrided => (1, 1, GRAPH_COPY_SIGMOID | GRAPH_COPY_SCATTER),
            GraphKernel::ResizeNearest => (1, 1, 0),
            _ => return Err(GraphArgumentError::Program("not a gather program")),
        };
        if geometry.operands != operands {
            return Err(GraphArgumentError::Program(
                "the geometry's operand count is not the program's",
            ));
        }
        if flags & !allowed_flags != 0 {
            return Err(GraphArgumentError::Program(
                "flags the program does not have",
            ));
        }
        if program == GraphKernel::Add && flags.count_ones() > 1 {
            return Err(GraphArgumentError::Program(
                "more than one of the Add program's operations",
            ));
        }
        Ok(Self {
            program,
            dst,
            src0: sources[0],
            src1: if sources_read == 2 { sources[1] } else { 0 },
            src2: 0,
            geometry: geometry_address,
            count: geometry.count,
            flags,
            rank: geometry.axes.len() as u32,
            base: word(geometry.base, "a gather's base offset is past 2^30")?,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let bytes = if self.program == GraphKernel::Where {
            Self::WHERE_BYTES
        } else {
            Self::BYTES
        };
        let mut block = vec![0_u8; bytes];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src0);
        put_u64(&mut block, 0x10, self.src1);
        put_u64(&mut block, 0x18, self.geometry);
        put_u32(&mut block, 0x20, self.count);
        put_u32(&mut block, 0x24, self.flags);
        put_u32(&mut block, 0x28, self.rank);
        put_u32(&mut block, 0x2c, self.base);
        if self.program == GraphKernel::Where {
            put_u64(&mut block, 0x30, self.src2);
        }
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }
}

// ---- MaxPool ----------------------------------------------------------------------------------

/// MaxPool-11's admitted parameters, `[top, left, bottom, right]` pads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GraphPoolShape {
    pub kernel: [u64; 2],
    pub pads: [u64; 4],
    pub strides: [u64; 2],
}

/// `GraphKernel::MaxPool` over `X = [N, C, H, W]`: every word checked at construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolArguments {
    dst: u64,
    src: u64,
    out_dims: [u64; 4],
    /// `count, H, W, Ho, Wo, Wo's multiplier and shift, Ho's multiplier and shift, kh, kw, sh,
    /// sw, pt, pl`, the program's order.
    words: [u32; 15],
    /// The last word: zero for MaxPool; for AveragePool the f32 bits of `f32(kh · kw)`.
    average: u32,
}

impl PoolArguments {
    pub const BYTES: usize = 80;

    /// # Errors
    /// A rank other than four, a window outside the admitted domain, an extent or word out of
    /// range.
    pub fn new(
        dst: u64,
        src: u64,
        dims: &[u64],
        shape: GraphPoolShape,
    ) -> Result<Self, GraphArgumentError> {
        let &[n, c, h, w] = dims else {
            return Err(GraphArgumentError::Rank("MaxPool takes NCHW"));
        };
        let [kh, kw] = shape.kernel;
        let [pt, pl, pb, pr] = shape.pads;
        let [sh, sw] = shape.strides;
        if kh == 0 || kw == 0 || sh == 0 || sw == 0 || pt >= kh || pb >= kh || pl >= kw || pr >= kw
        {
            return Err(GraphArgumentError::Shape(
                "a MaxPool window outside the admitted domain",
            ));
        }
        element_count(dims)?;
        let ho = window_extent(h, pt, pb, kh, sh)?;
        let wo = window_extent(w, pl, pr, kw, sw)?;
        let count = element_count(&[n, c, ho, wo])?;
        let range = "a MaxPool word is past 2^30";
        let [wo_word, ho_word] = [
            positive(wo, "Wo is out of range")?,
            positive(ho, "Ho is out of range")?,
        ];
        let [_, wo_magic, wo_shift] = Divisor::new(wo_word)?.words();
        let [_, ho_magic, ho_shift] = Divisor::new(ho_word)?.words();
        Ok(Self {
            dst,
            src,
            out_dims: [n, c, ho, wo],
            words: [
                positive(count, "a MaxPool count is zero or past 2^30")?,
                positive(h, range)?,
                positive(w, range)?,
                ho_word,
                wo_word,
                wo_magic,
                wo_shift,
                ho_magic,
                ho_shift,
                positive(kh, range)?,
                positive(kw, range)?,
                positive(sh, range)?,
                positive(sw, range)?,
                word(pt, range)?,
                word(pl, range)?,
            ],
            average: 0,
        })
    }

    /// **AveragePool-11** (profile version 4, no padding, no ceil) over `X = [N, C, H, W]`: the
    /// MaxPool program with its last word the divisor `f32(kh · kw)`, which turns its window scan
    /// into the oracle's row-major sum from `+0` and one correctly rounded division.
    ///
    /// # Errors
    /// [`Self::new`]'s.
    #[allow(clippy::cast_precision_loss)]
    pub fn average(
        dst: u64,
        src: u64,
        dims: &[u64],
        kernel: [u64; 2],
        strides: [u64; 2],
    ) -> Result<Self, GraphArgumentError> {
        let mut arguments = Self::new(
            dst,
            src,
            dims,
            GraphPoolShape {
                kernel,
                pads: [0; 4],
                strides,
            },
        )?;
        // kh and kw are below 2^30 each; their product as the oracle's `u64` then `f32`.
        arguments.average = ((kernel[0] * kernel[1]) as f32).to_bits();
        Ok(arguments)
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        for (k, word) in self.words.iter().enumerate() {
            put_u32(&mut block, 0x10 + 4 * k, *word);
        }
        put_u32(&mut block, 0x4c, self.average);
        block
    }

    /// The result's element count.
    #[must_use]
    pub const fn count(&self) -> u32 {
        self.words[0]
    }

    /// The result's `[N, C, Ho, Wo]`.
    #[must_use]
    pub const fn out_dims(&self) -> [u64; 4] {
        self.out_dims
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count())
    }

    /// The same dispatch writing to `dst`.
    #[must_use]
    pub const fn with_dst(mut self, dst: u64) -> Self {
        self.dst = dst;
        self
    }
}

// ---- Conv -------------------------------------------------------------------------------------

/// The Conv flags word (generator `graph_conv::RELU`, `graph_conv::BIAS`).
pub(crate) const GRAPH_CONV_RELU: u32 = 1;
pub(crate) const GRAPH_CONV_BIAS: u32 = 2;
/// The tiled product's flag: each batch has its own weights (a MatMul of two batched operands); bound
/// to the generator (`graph_conv::BATCHED_WEIGHTS`).
pub(crate) const GRAPH_CONV_BATCHED_WEIGHTS: u32 = 4;
/// The depthwise program's flag: edge padding, a coordinate outside the plane clamped to the nearest
/// inside (a folded Pad-19 of mode `edge`); bound to the generator (`graph_conv::EDGE`).
pub(crate) const GRAPH_CONV_EDGE: u32 = 8;
/// The SiLU epilogue (TF-P02-080): after the bias, `x · σ(x)` with the chain program's Sigmoid
/// sequence and Mul, so the bits of the Conv followed by that chain; bound to the generator
/// (`graph_conv::SILU`). Read by every Conv program but the transpose.
pub(crate) const GRAPH_CONV_SILU: u32 = 16;
/// With [`GRAPH_CONV_SILU`]: the product is `σ(x) · x` (the Mul's operands in the chain's order);
/// bound to the generator (`graph_conv::SILU_SIGMOID_FIRST`).
pub(crate) const GRAPH_CONV_SILU_SIGMOID_FIRST: u32 = 32;
/// The Conv flag for **the tail**: operations of the chain program run on each output after the bias
/// and the Relu, their own operands one value a channel or one for all ([`ConvArguments::with_tail`]);
/// bound to the generator (`graph_conv::TAIL`). Read by the programs of
/// [`GraphKernel::runs_a_tail`]. Never beside [`GRAPH_CONV_SILU`].
pub(crate) const GRAPH_CONV_TAIL: u32 = 64;
/// Operations a Conv's tail holds at most; bound to the generator.
pub(crate) const GRAPH_CONV_TAIL_OPERATIONS: u32 = 6;
/// Bits of one operation's field in the tail's word (its code in the low four, then
/// [`GRAPH_CONV_TAIL_A_CHANNEL`]; a field of zero ends the tail); bound to the generator.
pub(crate) const GRAPH_CONV_TAIL_FIELD_BITS: u32 = 5;
/// The field bit of a binary operation whose own operand is one value an output channel; bound to
/// the generator.
pub(crate) const GRAPH_CONV_TAIL_A_CHANNEL: u32 = 16;
/// The tail's operation codes: Add and Mul with the stream first, the same with the stream second,
/// then the operations on the stream alone; bound to the generator.
pub(crate) const GRAPH_CONV_TAIL_ADD: u32 = 1;
pub(crate) const GRAPH_CONV_TAIL_MUL: u32 = 2;
pub(crate) const GRAPH_CONV_TAIL_ADD_RIGHT: u32 = 3;
pub(crate) const GRAPH_CONV_TAIL_MUL_RIGHT: u32 = 4;
pub(crate) const GRAPH_CONV_TAIL_RELU: u32 = 5;
pub(crate) const GRAPH_CONV_TAIL_HARDSIGMOID: u32 = 6;
pub(crate) const GRAPH_CONV_TAIL_HARDSWISH: u32 = 7;
pub(crate) const GRAPH_CONV_TAIL_HARDSWISH_SWAPPED: u32 = 8;
pub(crate) const GRAPH_CONV_TAIL_SIGMOID: u32 = 9;
/// The sum of the stream and a tensor of the result's dimensions, the stream first or second (the
/// pointwise program's; a residual connection's Add); bound to the generator.
pub(crate) const GRAPH_CONV_TAIL_SUM: u32 = 10;
pub(crate) const GRAPH_CONV_TAIL_SUM_RIGHT: u32 = 11;
/// Where the tail's word with the HardSigmoid's `alpha` and `beta`, and the address of its
/// operands' addresses, lie in the Conv's block; bound to the generator.
pub(crate) const GRAPH_CONV_TAIL_AT: u32 = 144;
pub(crate) const GRAPH_CONV_TAIL_OPERANDS_AT: u32 = 160;
/// Where the address of the one tensor a tail's sum adds lies in the Conv's block (a seat's own
/// block: the tensor is a value the seat computes); bound to the generator.
pub(crate) const GRAPH_CONV_TAIL_TENSOR_AT: u32 = 168;

/// The one pair of `alpha` and `beta` a block holds: `pair`, unless another is held already.
fn one_pair(held: Option<[u32; 2]>, pair: [u32; 2]) -> Result<[u32; 2], GraphArgumentError> {
    if held.is_some_and(|held| held != pair) {
        return Err(GraphArgumentError::Program(
            "a tail holds one HardSwish's or HardSigmoid's alpha and beta",
        ));
    }
    Ok(pair)
}

/// **The bytes a channel of a tail operation's own operand**: 4 where the operand is one value an
/// output channel of the Conv (`[.., M, 1, 1]` with ones before), 0 where it is one value for all
/// (every extent one); `None` for any other shape (the lanes would each read their own element,
/// which the chain program does).
#[must_use]
pub(crate) fn conv_tail_operand_bytes(dims: &[u64], outputs: u64) -> Option<u32> {
    if dims.len() > 4 {
        return None;
    }
    if dims.iter().all(|extent| *extent == 1) {
        return Some(0);
    }
    let channel = dims.len().checked_sub(3)?;
    dims.iter()
        .enumerate()
        .all(|(axis, extent)| *extent == if axis == channel { outputs } else { 1 })
        .then_some(4)
}

/// **Whether a tail operation's own operand is the tensor its sum adds** ([`GRAPH_CONV_TAIL_SUM`]): an
/// Add on the pointwise program whose operand has the result's own dimensions and is neither one
/// value a channel nor one for all ([`conv_tail_operand_bytes`], which the tail's list takes). Such
/// an operand's address lies in the Conv's block, a seat's own, so it may be a value the seat
/// computes.
#[must_use]
pub(crate) fn conv_tail_sums_a_tensor(
    program: GraphKernel,
    kind: ChainKind,
    dims: &[u64],
    out_dims: &[u64; 4],
) -> bool {
    program.pointwise_wave().is_some()
        && kind == ChainKind::Add
        && dims == out_dims.as_slice()
        && conv_tail_operand_bytes(dims, out_dims[1]).is_none()
}

/// A Conv's tail: the operations' word, one pair of `alpha` and `beta`, where the list of its
/// operands' addresses lies and the list itself (`operands` of them real).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TailWords {
    word: u32,
    hardsigmoid: [u32; 2],
    list: u64,
    addresses: [u64; GRAPH_CONV_TAIL_OPERATIONS as usize],
    operands: usize,
    /// The tensor its one sum adds ([`GRAPH_CONV_TAIL_SUM`]).
    tensor: Option<u64>,
}

/// Conv-11's admitted parameters (B3: `auto_pad = NOTSET`, dilations 1), `[top, left, bottom,
/// right]` pads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GraphConvShape {
    pub group: u64,
    pub kernel: [u64; 2],
    pub pads: [u64; 4],
    pub strides: [u64; 2],
    /// Profile version 6: the dilation of each kernel axis (`[1, 1]` before it).
    pub dilations: [u64; 2],
}

/// Which Conv program a shape may run on: the direct one always; the pointwise and the depthwise
/// only on their own shapes.
impl GraphConvShape {
    #[must_use]
    pub fn admits(&self, program: GraphKernel, x: &[u64], w: &[u64]) -> bool {
        let (&[_, c, h, _], &[m, _, _, _]) = (x, w) else {
            return false;
        };
        let pointwise = self.group == 1
            && self.kernel == [1, 1]
            && self.strides == [1, 1]
            && self.pads == [0; 4];
        match program {
            GraphKernel::ConvDirect => true,
            // a 1x1 kernel reads tap zero only, whatever its dilation
            GraphKernel::ConvPointwise | GraphKernel::ConvPointwiseNarrow => pointwise,
            // the tiled product also runs a row convolution (one input row, a kernel of one row, stride
            // one, any width, dilation and left/right padding) over the virtual channels `c · kw + t`
            GraphKernel::ConvPointwiseTile => {
                pointwise
                    || (self.group == 1
                        && h == 1
                        && self.kernel[0] == 1
                        && self.strides == [1, 1]
                        && self.pads[0] == 0
                        && self.pads[2] == 0)
            }
            GraphKernel::ConvDepthwise3 => {
                self.group == c && c == m && self.kernel == [3, 3] && self.dilations == [1, 1]
            }
            GraphKernel::ConvDepthwise => self.group == c && c == m,
            // the patch matrix of any group-one Conv: the tiled product reads it with the weights flat
            GraphKernel::ConvPatches => self.group == 1,
            // a tiled direct walk: one group, 3x3, its stride, dilation one (a ragged last tile of
            // channels and a ragged last quad of a row are computed and not stored)
            GraphKernel::ConvDirectTile
            | GraphKernel::ConvDirectTileNarrow
            | GraphKernel::ConvDirectTileStrided
            | GraphKernel::ConvDirectTileStridedNarrow => {
                let stride = program.direct_tile().map_or(0, |(_, stride)| stride);
                self.group == 1
                    && self.kernel == [3, 3]
                    && self.strides == [stride, stride]
                    && self.dilations == [1, 1]
            }
            _ => false,
        }
    }
}

/// One Conv dispatch: `X = [N, C, H, W]`, `W = [M, C/g, kh, kw]`, an optional bias; every word
/// checked at construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConvArguments {
    dst: u64,
    x: u64,
    w: u64,
    bias: Option<u64>,
    out_dims: [u64; 4],
    workgroups: u32,
    /// The 28 words from `0x20`, in the program's order (see `graph_conv.rs`): the last two are the
    /// dilations (profile version 6).
    words: [u32; 28],
    /// The tail ([`Self::with_tail`]; no operation without it).
    tail: TailWords,
}

impl ConvArguments {
    pub const BYTES: usize = 176;

    /// # Errors
    /// A program that does not admit the shape, ranks other than four, a zero extent (the batch
    /// included), a group that does not divide the channels, a window wider than its padded
    /// input, an extent, count or word out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        program: GraphKernel,
        dst: u64,
        x: u64,
        w: u64,
        bias: Option<u64>,
        relu: bool,
        x_dims: &[u64],
        w_dims: &[u64],
        shape: GraphConvShape,
    ) -> Result<Self, GraphArgumentError> {
        let (&[n, c, h, wd], &[m, cg, kh, kw]) = (x_dims, w_dims) else {
            return Err(GraphArgumentError::Rank("Conv takes NCHW and MCKK"));
        };
        if !shape.admits(program, x_dims, w_dims) {
            return Err(GraphArgumentError::Shape(
                "this Conv program does not admit the shape",
            ));
        }
        element_count(x_dims)?;
        element_count(w_dims)?;
        let g = shape.group;
        if g == 0
            || c % g != 0
            || cg.checked_mul(g) != Some(c)
            || m % g != 0
            || shape.kernel != [kh, kw]
        {
            return Err(GraphArgumentError::Shape(
                "the Conv's group, channels or kernel",
            ));
        }
        let [pt, pl, pb, pr] = shape.pads;
        let [sh, sw] = shape.strides;
        let [dh, dw] = shape.dilations;
        if dh == 0 || dw == 0 {
            return Err(GraphArgumentError::Shape("a Conv dilation is zero"));
        }
        // the dilated window: (k - 1) * d + 1 positions
        let window = |k: u64, d: u64| {
            (k - 1)
                .checked_mul(d)
                .and_then(|span| span.checked_add(1))
                .filter(|span| *span < GRAPH_ELEMENT_LIMIT)
                .ok_or(GraphArgumentError::Extent("a dilated window is past 2^30"))
        };
        let ho = window_extent(h, pt, pb, window(kh, dh)?, sh)?;
        let wo = window_extent(wd, pl, pr, window(kw, dw)?, sw)?;
        // the patch matrix's rows are `(c, i, j)`, one channel of the input a tile of workgroups
        let out_dims = if program == GraphKernel::ConvPatches {
            let rows = [c, kh, kw]
                .iter()
                .try_fold(1_u64, |product, factor| product.checked_mul(*factor))
                .ok_or(GraphArgumentError::Extent("a patch matrix is past 2^30"))?;
            [n, rows, ho, wo]
        } else {
            [n, m, ho, wo]
        };
        element_count(&out_dims)?;
        let (tile, block) = match program {
            GraphKernel::ConvDepthwise3 | GraphKernel::ConvDepthwise => (1, GRAPH_THREADS),
            GraphKernel::ConvPointwiseTile => {
                (u64::from(GRAPH_POINTWISE_TILE), GRAPH_POINTWISE_TILE)
            }
            GraphKernel::ConvDirectTile
            | GraphKernel::ConvDirectTileNarrow
            | GraphKernel::ConvDirectTileStrided
            | GraphKernel::ConvDirectTileStridedNarrow => (
                program
                    .direct_tile()
                    .map_or(1, |(channels, _)| u64::from(channels)),
                GRAPH_DIRECT_TILE_THREADS * GRAPH_DIRECT_TILE_PIXELS,
            ),
            GraphKernel::ConvPointwise | GraphKernel::ConvPointwiseNarrow => (
                program.pointwise_wave().map_or(1, u64::from),
                GRAPH_POINTWISE_WAVE_THREADS * GRAPH_POINTWISE_WAVE_PIXELS,
            ),
            _ => (u64::from(GRAPH_CONV_TILE), GRAPH_THREADS),
        };
        // the tiled direct Conv's lanes are quads of a row's pixels, and its `Wo` divisor divides by them
        let quads = wo.div_ceil(u64::from(GRAPH_DIRECT_TILE_PIXELS));
        let blocks = if program.direct_tile().is_some() {
            (ho * quads).div_ceil(u64::from(GRAPH_DIRECT_TILE_THREADS))
        } else {
            (ho * wo).div_ceil(u64::from(block))
        };
        let tiles = if program == GraphKernel::ConvPatches {
            c
        } else {
            (m / g).div_ceil(tile)
        };
        let workgroups = [n, g, tiles, blocks]
            .iter()
            .try_fold(1_u64, |product, factor| product.checked_mul(*factor))
            .filter(|workgroups| *workgroups < GRAPH_ELEMENT_LIMIT)
            .ok_or(GraphArgumentError::Extent(
                "a Conv's workgroup count is past 2^30",
            ))?;
        let range = "a Conv word is zero or past 2^30";
        let row_divisor = if program.direct_tile().is_some() {
            quads
        } else {
            wo
        };
        let [_, wo_magic, wo_shift] = Divisor::new(positive(row_divisor, range)?)?.words();
        let blocks = Divisor::new(positive(blocks, range)?)?.words();
        let tiles = Divisor::new(positive(tiles, range)?)?.words();
        let groups = Divisor::new(positive(g, range)?)?.words();
        let flags = if relu { GRAPH_CONV_RELU } else { 0 }
            | if bias.is_some() { GRAPH_CONV_BIAS } else { 0 };
        Ok(Self {
            dst,
            x,
            w,
            bias,
            out_dims,
            workgroups: workgroups as u32,
            words: [
                positive(c, range)?,
                positive(h, range)?,
                positive(wd, range)?,
                positive(cg, range)?,
                positive(m / g, range)?,
                positive(m, range)?,
                positive(kh, range)?,
                positive(kw, range)?,
                positive(sh, range)?,
                positive(sw, range)?,
                word(pt, "a Conv pad is past 2^30")?,
                word(pl, "a Conv pad is past 2^30")?,
                positive(ho, range)?,
                positive(wo, range)?,
                wo_magic,
                wo_shift,
                blocks[0],
                blocks[1],
                blocks[2],
                tiles[0],
                tiles[1],
                tiles[2],
                groups[0],
                groups[1],
                groups[2],
                flags,
                positive(dh, range)?,
                positive(dw, range)?,
            ],
            tail: TailWords::default(),
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.w);
        put_u64(&mut block, 0x18, self.bias.unwrap_or(0));
        for (k, word) in self.words.iter().enumerate() {
            put_u32(&mut block, 0x20 + 4 * k, *word);
        }
        let at = GRAPH_CONV_TAIL_AT as usize;
        put_u32(&mut block, at, self.tail.word);
        put_u32(&mut block, at + 4, self.tail.hardsigmoid[0]);
        put_u32(&mut block, at + 8, self.tail.hardsigmoid[1]);
        put_u64(
            &mut block,
            GRAPH_CONV_TAIL_OPERANDS_AT as usize,
            self.tail.list,
        );
        put_u64(
            &mut block,
            GRAPH_CONV_TAIL_TENSOR_AT as usize,
            self.tail.tensor.unwrap_or(0),
        );
        block
    }

    #[must_use]
    pub const fn workgroups(&self) -> u32 {
        self.workgroups
    }

    /// The result's `[N, M, Ho, Wo]`.
    #[must_use]
    pub const fn out_dims(&self) -> [u64; 4] {
        self.out_dims
    }

    /// The same dispatch writing to `dst`, for a caller that learns the result's size from
    /// [`Self::new`] before it places the destination.
    #[must_use]
    pub const fn with_dst(mut self, dst: u64) -> Self {
        self.dst = dst;
        self
    }

    /// **The same Conv with edge padding**: its padding positions read the nearest element inside the
    /// plane (the depthwise program clamps the coordinate) instead of `+0`, which is the Conv of the
    /// edge-padded input (a Pad-19 of mode `edge` folded into it).
    ///
    /// # Errors
    /// A program other than the depthwise one.
    pub fn with_edge(mut self, program: GraphKernel) -> Result<Self, GraphArgumentError> {
        if program != GraphKernel::ConvDepthwise {
            return Err(GraphArgumentError::Program(
                "only the depthwise program pads by the edge",
            ));
        }
        self.words[25] |= GRAPH_CONV_EDGE;
        Ok(self)
    }

    /// **The same Conv with the SiLU epilogue** (TF-P02-080): each output `x`, after the bias, becomes
    /// `x · σ(x)` (`σ(x) · x` when `sigmoid_first`), the chain program's Sigmoid and Mul on the value it
    /// would have read back, so the bits of the Conv followed by that chain.
    ///
    /// # Errors
    /// A Conv with the Relu epilogue, or a program without the SiLU epilogue (the transpose, the patch
    /// matrix).
    pub fn with_silu(
        mut self,
        program: GraphKernel,
        sigmoid_first: bool,
    ) -> Result<Self, GraphArgumentError> {
        if !matches!(
            program,
            GraphKernel::ConvPointwise
                | GraphKernel::ConvDepthwise3
                | GraphKernel::ConvDirect
                | GraphKernel::ConvDepthwise
                | GraphKernel::ConvPointwiseTile
                | GraphKernel::ConvDirectTile
                | GraphKernel::ConvDirectTileNarrow
                | GraphKernel::ConvDirectTileStrided
                | GraphKernel::ConvDirectTileStridedNarrow
                | GraphKernel::ConvPointwiseNarrow
        ) || self.words[25] & (GRAPH_CONV_RELU | GRAPH_CONV_TAIL) != 0
        {
            return Err(GraphArgumentError::Program(
                "the SiLU epilogue is a Conv program's, never beside the Relu or a tail",
            ));
        }
        self.words[25] |= GRAPH_CONV_SILU;
        if sigmoid_first {
            self.words[25] |= GRAPH_CONV_SILU_SIGMOID_FIRST;
        }
        Ok(self)
    }

    /// **The tail** ([`GRAPH_CONV_TAIL`]): operation `j` of `ops` is the chain's `(kind, stream_right)`
    /// on the Conv's value after its bias and Relu (the stream), `operands[j]` its own operand's
    /// address and dimensions, `None` for an operation on the stream alone. The addresses of the
    /// operands lie at `list` ([`Self::tail_list`] is what the caller writes there).
    ///
    /// # Errors
    /// A program without the tail, a Conv with the SiLU epilogue, no operation or more than
    /// [`GRAPH_CONV_TAIL_OPERATIONS`], a kind the tail does not run (it runs Add, Mul, Relu,
    /// Sigmoid, HardSigmoid and HardSwish), a binary operation without an operand or with one that is neither
    /// one value a channel nor one for all ([`conv_tail_operand_bytes`]), an operation on the stream
    /// alone with an operand or marked as taking the stream on the right, two pairs of `alpha` and
    /// `beta`.
    pub fn with_tail(
        mut self,
        program: GraphKernel,
        list: u64,
        ops: &[(ChainKind, bool)],
        operands: &[Option<(u64, &[u64])>],
    ) -> Result<Self, GraphArgumentError> {
        if !program.runs_a_tail() || self.words[25] & GRAPH_CONV_SILU != 0 {
            return Err(GraphArgumentError::Program(
                "the tail is a Conv program's, never beside the SiLU epilogue",
            ));
        }
        if ops.is_empty()
            || ops.len() > GRAPH_CONV_TAIL_OPERATIONS as usize
            || operands.len() != ops.len()
        {
            return Err(GraphArgumentError::Program(
                "a tail is one to six operations, an operand slot each",
            ));
        }
        let mut tail = TailWords {
            list,
            ..TailWords::default()
        };
        let mut hardsigmoid: Option<[u32; 2]> = None;
        for (position, ((kind, right), operand)) in ops.iter().zip(operands).enumerate() {
            let unary = match kind {
                ChainKind::Add | ChainKind::Mul => None,
                ChainKind::Unary(UnaryOperation::Relu) => Some(GRAPH_CONV_TAIL_RELU),
                ChainKind::Unary(UnaryOperation::Sigmoid) => Some(GRAPH_CONV_TAIL_SIGMOID),
                ChainKind::HardSwish {
                    alpha,
                    beta,
                    hardsigmoid_first,
                } => {
                    hardsigmoid = Some(one_pair(hardsigmoid, [*alpha, *beta])?);
                    Some(if *hardsigmoid_first {
                        GRAPH_CONV_TAIL_HARDSWISH_SWAPPED
                    } else {
                        GRAPH_CONV_TAIL_HARDSWISH
                    })
                }
                ChainKind::Unary(UnaryOperation::HardSigmoid { alpha, beta }) => {
                    hardsigmoid = Some(one_pair(hardsigmoid, [*alpha, *beta])?);
                    Some(GRAPH_CONV_TAIL_HARDSIGMOID)
                }
                _ => {
                    return Err(GraphArgumentError::Program(
                        "a tail runs Add, Mul, Relu, Sigmoid, HardSigmoid and HardSwish",
                    ));
                }
            };
            let field = match (unary, operand, right) {
                (Some(code), None, false) => code,
                (None, Some((address, dims)), right) => {
                    match conv_tail_operand_bytes(dims, self.out_dims[1]) {
                        Some(bytes) => {
                            tail.addresses[tail.operands] = *address;
                            tail.operands += 1;
                            let code = match (kind, right) {
                                (ChainKind::Add, false) => GRAPH_CONV_TAIL_ADD,
                                (ChainKind::Add, true) => GRAPH_CONV_TAIL_ADD_RIGHT,
                                (_, false) => GRAPH_CONV_TAIL_MUL,
                                (_, true) => GRAPH_CONV_TAIL_MUL_RIGHT,
                            };
                            code | if bytes == 0 {
                                0
                            } else {
                                GRAPH_CONV_TAIL_A_CHANNEL
                            }
                        }
                        // a tensor of the result's own dimensions: the pointwise program's sum
                        None if conv_tail_sums_a_tensor(program, *kind, dims, &self.out_dims)
                            && tail.tensor.is_none() =>
                        {
                            tail.tensor = Some(*address);
                            if *right {
                                GRAPH_CONV_TAIL_SUM_RIGHT
                            } else {
                                GRAPH_CONV_TAIL_SUM
                            }
                        }
                        None => {
                            return Err(GraphArgumentError::Shape(
                                "a tail's operand is one value a channel, one for all, or the one tensor of the result's dimensions a pointwise Conv adds",
                            ));
                        }
                    }
                }
                _ => {
                    return Err(GraphArgumentError::Program(
                        "a tail's binary operation has an operand, one on the stream alone none",
                    ));
                }
            };
            tail.word |= field << (GRAPH_CONV_TAIL_FIELD_BITS * position as u32);
        }
        tail.hardsigmoid = hardsigmoid.unwrap_or([0; 2]);
        self.tail = tail;
        self.words[25] |= GRAPH_CONV_TAIL;
        Ok(self)
    }

    /// The bytes at a tail's list: the address of each binary operation's own operand, in the
    /// operations' order (empty without one).
    #[must_use]
    pub fn tail_list(&self) -> Vec<u8> {
        self.tail.addresses[..self.tail.operands]
            .iter()
            .flat_map(|address| address.to_le_bytes())
            .collect()
    }

    /// **A MatMul-9 as the tiled product** (TF-P02-082 performance slice): `C = A · B` with `A`
    /// `[.., M, K]` and `B` `[.., K, N]` is the pointwise Conv of the input `B` (`[K][N]`, `K` channels of
    /// `N` pixels) by the weights `A` (`[M][K]`), every output `Σ_k` ascending from `+0` as `acc + f32(a ·
    /// b)`, the oracle's `matmul-9-s11-v1` order; no bias, no Relu. Two shapes: `B` without a batch (every
    /// batch axis of one), `A`'s batch folded into its rows (`[batch · M][K]`, contiguous); or both with
    /// the same batch, each batch its own weights ([`GRAPH_CONV_BATCHED_WEIGHTS`]). The result is
    /// `[batch, M, N]` row-major either way, the MatMul's own layout.
    ///
    /// # Errors
    /// Ranks below two, `K` not shared, batches that are neither of the two shapes, or what
    /// [`Self::new`] refuses.
    pub fn matmul_tile(
        dst: u64,
        a: u64,
        b: u64,
        a_dims: &[u64],
        b_dims: &[u64],
    ) -> Result<Self, GraphArgumentError> {
        let (ra, rb) = (a_dims.len(), b_dims.len());
        if ra < 2 || rb < 2 || a_dims[ra - 1] != b_dims[rb - 2] {
            return Err(GraphArgumentError::Shape(
                "a MatMul's operands do not chain",
            ));
        }
        let (m, k, n) = (a_dims[ra - 2], a_dims[ra - 1], b_dims[rb - 1]);
        let a_batch: u64 = a_dims[..ra - 2].iter().product();
        let b_batch: u64 = b_dims[..rb - 2].iter().product();
        let pointwise = GraphConvShape {
            group: 1,
            kernel: [1, 1],
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        };
        let conv = |batch: u64, rows: u64| {
            Self::new(
                GraphKernel::ConvPointwiseTile,
                dst,
                b,
                a,
                None,
                false,
                &[batch, k, 1, n],
                &[rows, k, 1, 1],
                pointwise,
            )
        };
        if b_batch == 1 {
            conv(
                1,
                a_batch
                    .checked_mul(m)
                    .ok_or(GraphArgumentError::Extent("a MatMul's rows are past 2^30"))?,
            )
        } else if ra == rb && a_dims[..ra - 2] == b_dims[..rb - 2] {
            let mut args = conv(b_batch, m)?;
            args.words[25] |= GRAPH_CONV_BATCHED_WEIGHTS;
            Ok(args)
        } else {
            Err(GraphArgumentError::Shape(
                "the tiled MatMul takes a B without a batch or the same batch on both",
            ))
        }
    }
}

// ---- profile version 3: BatchNormalization, GlobalAveragePool, ConvTranspose -------------------

/// `GraphKernel::BatchNorm` over an `[N, C, …]` value: every element of channel `c` normalized by
/// that channel's four parameters (each a `[C]` value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchNormArguments {
    dst: u64,
    /// `x`, `scale`, `bias`, `mean`, `var`.
    sources: [u64; 5],
    count: u32,
    plane: Divisor,
    channels: Divisor,
    epsilon: u32,
}

impl BatchNormArguments {
    pub const BYTES: usize = 80;

    /// `sources` are `x`, `scale`, `bias`, `mean` and `var`, `dims` the shape of `x` (rank at
    /// least two), `epsilon` its f32 bits.
    ///
    /// # Errors
    /// A rank below two or past eight, a zero extent, or a count at or past 2³⁰.
    pub fn new(
        dst: u64,
        sources: [u64; 5],
        dims: &[u64],
        epsilon: u32,
    ) -> Result<Self, GraphArgumentError> {
        if dims.len() < 2 || dims.len() > 8 {
            return Err(GraphArgumentError::Rank("a BatchNormalization rank"));
        }
        let count = element_count(dims)?;
        let plane = element_count(&dims[2..])?;
        Ok(Self {
            dst,
            sources,
            count: positive(count, "a BatchNormalization count")?,
            plane: Divisor::new(positive(plane, "a BatchNormalization plane")?)?,
            channels: Divisor::new(positive(dims[1], "a BatchNormalization channel count")?)?,
            epsilon,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        for (k, source) in self.sources.iter().enumerate() {
            put_u64(&mut block, 0x08 + 8 * k, *source);
        }
        let [_, plane_magic, plane_shift] = self.plane.words();
        let [channels, channels_magic, channels_shift] = self.channels.words();
        for (k, word) in [
            self.count,
            plane_magic,
            plane_shift,
            channels,
            channels_magic,
            channels_shift,
            self.epsilon,
        ]
        .into_iter()
        .enumerate()
        {
            put_u32(&mut block, 0x30 + 4 * k, word);
        }
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }
}

/// How the GlobalAveragePool program sums a plane or a row (the kernarg's road word).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolRoad {
    /// ReduceMean and ReduceSum: one row a thread, in row-major order.
    Lane,
    /// ReduceMean and ReduceSum over a row of at least [`GRAPH_POOL_WAVE_CHUNK`]: one row a wave,
    /// its chunks staged in local memory by coalesced loads and added by one lane in row-major order
    /// (the same bits as [`Self::Lane`]).
    Wave,
    /// GlobalAveragePool: the shared fixed tree, one plane a workgroup of
    /// [`GRAPH_POOL_TREE_PARTIALS`] lanes (the reduction definition of
    /// `evidence/TF-P02-104/graph-globalavgpool-fixed-order-sm86-20261105.md`).
    Tree,
}

impl PoolRoad {
    const fn word(self) -> u32 {
        match self {
            Self::Lane => 0,
            Self::Wave => 1,
            Self::Tree => GRAPH_POOL_TREE,
        }
    }
}

/// `GraphKernel::GlobalAveragePool` over an `[N, C, H, W]` value: one result a plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GlobalPoolArguments {
    dst: u64,
    src: u64,
    planes: u32,
    plane: u32,
    /// Whether the sum is divided by `f32(plane)`; ReduceSum-13 (profile version 7) divides by
    /// `1.0`, which is exact for every value.
    mean: bool,
    road: PoolRoad,
}

#[cfg(test)]
static LANE_POOLS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Every ReduceMean and ReduceSum on the lane road while the guard lives** (the A/B of the wave
/// road's bit-identity controls), in this test process; dropping the guard, on a panic too, gives
/// the wave road back. Taken under [`crate::plugin::executor::plugin_lock`].
#[cfg(test)]
pub(crate) struct LanePools(());

#[cfg(test)]
impl LanePools {
    pub(crate) fn for_a_test(_lock: &std::sync::MutexGuard<'static, ()>) -> Self {
        LANE_POOLS.store(true, std::sync::atomic::Ordering::SeqCst);
        Self(())
    }
}

#[cfg(test)]
impl Drop for LanePools {
    fn drop(&mut self) {
        LANE_POOLS.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// **The serial road of a row of `n` elements**: the wave road from one chunk of
/// [`GRAPH_POOL_WAVE_CHUNK`] up (on the lane road one thread's dependent loads set the time), else
/// the lane road; the two add the same elements in the same order.
fn serial_road(n: u32) -> PoolRoad {
    #[cfg(test)]
    if LANE_POOLS.load(std::sync::atomic::Ordering::SeqCst) {
        return PoolRoad::Lane;
    }
    if n >= GRAPH_POOL_WAVE_CHUNK {
        PoolRoad::Wave
    } else {
        PoolRoad::Lane
    }
}

impl GlobalPoolArguments {
    pub const BYTES: usize = 32;

    /// **GlobalAveragePool-1** on the fixed tree: each `(n, c)` plane's mean as the reduction
    /// definition every backend shares writes it.
    ///
    /// # Errors
    /// A rank other than four, a zero extent, or a count at or past 2³⁰.
    pub fn new(dst: u64, src: u64, dims: &[u64]) -> Result<Self, GraphArgumentError> {
        let [n, c, h, w] = <[u64; 4]>::try_from(dims)
            .map_err(|_| GraphArgumentError::Rank("a GlobalAveragePool takes NCHW"))?;
        element_count(dims)?;
        Ok(Self {
            dst,
            src,
            planes: positive(n * c, "a GlobalAveragePool plane count")?,
            plane: positive(h * w, "a GlobalAveragePool plane")?,
            mean: true,
            road: PoolRoad::Tree,
        })
    }

    /// **ReduceMean-11 over the last axis** (profile version 4) as the same program: `rows` rows of
    /// `n` contiguous elements, each summed in ascending order from `+0` and divided by `f32(n)`.
    ///
    /// # Errors
    /// A zero count or extent, or a count at or past 2³⁰.
    pub fn rows(dst: u64, src: u64, rows: u64, n: u64) -> Result<Self, GraphArgumentError> {
        element_count(&[rows, n])?;
        let plane = positive(n, "a ReduceMean row")?;
        Ok(Self {
            dst,
            src,
            planes: positive(rows, "a ReduceMean row count")?,
            plane,
            mean: true,
            road: serial_road(plane),
        })
    }

    /// **ReduceSum-13 over the last axis** (profile version 7) as the same program: each row summed
    /// in ascending order from `+0`, then divided by `1.0`, which leaves every sum as it is (NaN
    /// payloads included: the quotient's fix-up answers the quiet numerator).
    ///
    /// # Errors
    /// As [`Self::rows`].
    pub fn sums(dst: u64, src: u64, rows: u64, n: u64) -> Result<Self, GraphArgumentError> {
        Ok(Self {
            mean: false,
            ..Self::rows(dst, src, rows, n)?
        })
    }

    /// The road it runs on.
    #[must_use]
    pub const fn road(&self) -> PoolRoad {
        self.road
    }

    /// The divisor the oracle divides by: `f32(H · W)`, rounded to nearest.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn divisor(&self) -> f32 {
        if self.mean { self.plane as f32 } else { 1.0 }
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u32(&mut block, 0x10, self.planes);
        put_u32(&mut block, 0x14, self.plane);
        put_u32(&mut block, 0x18, self.divisor().to_bits());
        put_u32(&mut block, 0x1c, self.road.word());
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        match self.road {
            PoolRoad::Lane => workgroups_for(self.planes),
            PoolRoad::Wave => self.planes.div_ceil(GRAPH_POOL_PLANES_PER_GROUP),
            PoolRoad::Tree => self.planes,
        }
    }
}

/// The transposed convolution's flag word: a bias is read; bound to the generator.
pub(crate) const GRAPH_CONV_TRANSPOSE_BIAS: u32 = 1;

/// `GraphKernel::ConvTranspose`: `x` `[N, C, H, W]`, `w` `[C, M, kh, kw]`, the result
/// `[N, M, H · kh, W · kw]` (one group, no padding, stride equal to the kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConvTransposeArguments {
    dst: u64,
    x: u64,
    w: u64,
    bias: Option<u64>,
    /// `count`, flags, `C`, `H · W`, `M · kh · kw`, `C · H · W`, `W`.
    words: [u32; 7],
    /// `Wo`, `Ho`, `M`, `kh`, `kw`.
    divisors: [Divisor; 5],
    out_dims: [u64; 4],
}

impl ConvTransposeArguments {
    pub const BYTES: usize = 128;

    /// # Errors
    /// Ranks other than four, a weight whose channels or kernel are not the input's and `kernel`,
    /// or any count, extent or product at or past 2³⁰.
    pub fn new(
        dst: u64,
        x: u64,
        w: u64,
        bias: Option<u64>,
        x_dims: &[u64],
        w_dims: &[u64],
        kernel: [u64; 2],
    ) -> Result<Self, GraphArgumentError> {
        let [n, c, h, width] = <[u64; 4]>::try_from(x_dims)
            .map_err(|_| GraphArgumentError::Rank("a ConvTranspose input is not NCHW"))?;
        let [wc, m, kh, kw] = <[u64; 4]>::try_from(w_dims)
            .map_err(|_| GraphArgumentError::Rank("a ConvTranspose weight is not rank four"))?;
        if wc != c || [kh, kw] != kernel {
            return Err(GraphArgumentError::Shape(
                "a ConvTranspose weight is not its input's channels and kernel",
            ));
        }
        element_count(x_dims)?;
        element_count(w_dims)?;
        let ho = h
            .checked_mul(kh)
            .ok_or(GraphArgumentError::Extent("a ConvTranspose height"))?;
        let wo = width
            .checked_mul(kw)
            .ok_or(GraphArgumentError::Extent("a ConvTranspose width"))?;
        let out_dims = [n, m, ho, wo];
        let count = element_count(&out_dims)?;
        let words = [
            positive(count, "a ConvTranspose count")?,
            if bias.is_some() {
                GRAPH_CONV_TRANSPOSE_BIAS
            } else {
                0
            },
            positive(c, "a ConvTranspose channel count")?,
            positive(h * width, "a ConvTranspose input plane")?,
            positive(m * kh * kw, "a ConvTranspose weight stride")?,
            positive(c * h * width, "a ConvTranspose input image")?,
            positive(width, "a ConvTranspose input width")?,
        ];
        let divisor = |value: u64, what| -> Result<Divisor, GraphArgumentError> {
            Divisor::new(positive(value, what)?)
        };
        Ok(Self {
            dst,
            x,
            w,
            bias,
            words,
            divisors: [
                divisor(wo, "a ConvTranspose output width")?,
                divisor(ho, "a ConvTranspose output height")?,
                divisor(m, "a ConvTranspose output channel count")?,
                divisor(kh, "a ConvTranspose kernel height")?,
                divisor(kw, "a ConvTranspose kernel width")?,
            ],
            out_dims,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.w);
        put_u64(&mut block, 0x18, self.bias.unwrap_or(0));
        for (k, word) in self.words.iter().enumerate() {
            put_u32(&mut block, 0x20 + 4 * k, *word);
        }
        // Each divisor as the program reads it: its multiplier, its shift, then the divisor.
        for (k, divisor) in self.divisors.iter().enumerate() {
            let [value, magic, shift] = divisor.words();
            put_u32(&mut block, 0x3c + 12 * k, magic);
            put_u32(&mut block, 0x40 + 12 * k, shift);
            put_u32(&mut block, 0x44 + 12 * k, value);
        }
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.words[0])
    }

    /// The result's `[N, M, Ho, Wo]`.
    #[must_use]
    pub const fn out_dims(&self) -> [u64; 4] {
        self.out_dims
    }
}

// ---- profile version 4: Softmax and MatMul ----------------------------------------------------

/// Rows one Softmax workgroup computes, one a wave; bound to the generator.
pub(crate) const GRAPH_SOFTMAX_ROWS_PER_GROUP: u32 = 8;

const _: () = assert!(GRAPH_SOFTMAX_ROWS_PER_GROUP * 32 == GRAPH_THREADS);

/// The road word that names the program's row-a-lane road; bound to the generator.
pub(crate) const GRAPH_SOFTMAX_ROW_A_LANE: u32 = 1;
/// The longest row a lane holds (a longer row is a wave's); bound to the generator.
pub(crate) const GRAPH_SOFTMAX_LANE_ROW: u32 = 16;

/// `GraphKernel::Softmax` over `rows` contiguous rows of `n` elements (the last axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SoftmaxArguments {
    dst: u64,
    src: u64,
    rows: u32,
    n: u32,
    /// A row a lane ([`GRAPH_THREADS`] rows a workgroup) in place of a row a wave: the road of a
    /// row of at most [`GRAPH_SOFTMAX_LANE_ROW`] elements, a function of the shape alone. Both
    /// roads answer the same bits (`version_four_programs_are_bit_equal_to_the_cpu_oracle` runs
    /// every short case on both).
    row_a_lane: bool,
}

impl SoftmaxArguments {
    pub const BYTES: usize = 32;

    /// `dims` the value's shape (rank at least one): the rows are every axis but the last.
    ///
    /// # Errors
    /// A rank of zero or past eight, a zero extent, or a count at or past 2³⁰.
    pub fn new(dst: u64, src: u64, dims: &[u64]) -> Result<Self, GraphArgumentError> {
        let (&n, outer) = dims
            .split_last()
            .filter(|_| dims.len() <= 8)
            .ok_or(GraphArgumentError::Rank("a Softmax rank"))?;
        element_count(dims)?;
        Ok(Self {
            dst,
            src,
            rows: positive(element_count(outer)?, "a Softmax row count")?,
            n: positive(n, "a Softmax row")?,
            row_a_lane: n <= u64::from(GRAPH_SOFTMAX_LANE_ROW),
        })
    }

    /// The same block on the road `row_a_lane` names where the row is short enough for either (the
    /// device tests run both).
    #[cfg(test)]
    #[must_use]
    pub const fn on_road(mut self, row_a_lane: bool) -> Self {
        self.row_a_lane = row_a_lane && self.n <= GRAPH_SOFTMAX_LANE_ROW;
        self
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u32(&mut block, 0x10, self.rows);
        put_u32(&mut block, 0x14, self.n);
        put_u32(
            &mut block,
            0x18,
            if self.row_a_lane {
                GRAPH_SOFTMAX_ROW_A_LANE
            } else {
                0
            },
        );
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        if self.row_a_lane {
            self.rows.div_ceil(GRAPH_THREADS)
        } else {
            self.rows.div_ceil(GRAPH_SOFTMAX_ROWS_PER_GROUP)
        }
    }
}

// ---- the linear Resize (profile version 8) ----------------------------------------------------

/// Bytes of one tap entry of a linear Resize's block: the two taps' element offsets and their two
/// weights; bound to the generator. Four entries of the shared plan's geometry block
/// (`tenta_schedule::graph::RESIZE_LINEAR_ENTRIES`).
pub(crate) const GRAPH_RESIZE_TAP_BYTES: u64 = 16;

/// **The tap block of a linear Resize**: an entry a result row, then an entry a result column
/// ([`GRAPH_RESIZE_TAP_BYTES`] each). A row's offsets are in elements of the input plane
/// (`tap · width`), a column's in elements of a row; the weights are the definition's bits.
///
/// # Errors
/// A plane whose offsets leave the programs' 32-bit words.
pub(crate) fn resize_linear_block(
    width: u64,
    rows: &[LinearTap],
    columns: &[LinearTap],
) -> Result<Vec<u8>, GraphArgumentError> {
    let mut block = Vec::new();
    block
        .try_reserve_exact((rows.len() + columns.len()) * GRAPH_RESIZE_TAP_BYTES as usize)
        .map_err(|_| GraphArgumentError::Allocation("a linear Resize's taps"))?;
    for (taps, stride) in [(rows, width), (columns, 1)] {
        for tap in taps {
            for element in [tap.first, tap.second] {
                let offset = element
                    .checked_mul(stride)
                    .ok_or(GraphArgumentError::Extent("a linear Resize's tap"))?;
                block.extend_from_slice(&word(offset, "a linear Resize's tap")?.to_le_bytes());
            }
            block.extend_from_slice(&tap.first_weight.to_bits().to_le_bytes());
            block.extend_from_slice(&tap.second_weight.to_bits().to_le_bytes());
        }
    }
    Ok(block)
}

/// `GraphKernel::ResizeLinear` over the planes of `[N, C, H, W]`: the result's rows and columns, the
/// divisors that split an element's index into them, and the tap block's address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResizeLinearArguments {
    dst: u64,
    src: u64,
    taps: u64,
    count: u32,
    width: Divisor,
    height: Divisor,
    plane: u32,
    columns: u32,
}

impl ResizeLinearArguments {
    pub const BYTES: usize = 64;

    /// `dims` the input's `[N, C, H, W]`, `rows` and `columns` the result plane's extents, `taps`
    /// the address of [`resize_linear_block`]'s bytes.
    ///
    /// # Errors
    /// A rank other than four, a zero extent, a count at or past 2³⁰, or a tap block at or past 2³⁰ bytes.
    pub fn new(
        dst: u64,
        src: u64,
        taps: u64,
        dims: &[u64],
        rows: u64,
        columns: u64,
    ) -> Result<Self, GraphArgumentError> {
        let [n, c, h, w] = <[u64; 4]>::try_from(dims)
            .map_err(|_| GraphArgumentError::Rank("a linear Resize takes NCHW"))?;
        element_count(dims)?;
        let count = element_count(&[n, c, rows, columns])?;
        // a thread addresses an entry by a 32-bit byte offset into the block: the whole block stays a word
        word(
            (rows + columns) * GRAPH_RESIZE_TAP_BYTES,
            "a linear Resize's tap block",
        )?;
        Ok(Self {
            dst,
            src,
            taps,
            count: positive(count, "a linear Resize's count")?,
            width: Divisor::new(positive(columns, "a linear Resize's row")?)?,
            height: Divisor::new(positive(rows, "a linear Resize's rows")?)?,
            plane: positive(h * w, "a linear Resize's plane")?,
            columns: word(
                rows * GRAPH_RESIZE_TAP_BYTES,
                "a linear Resize's row entries",
            )?,
        })
    }

    /// Bytes of the tap block these arguments address.
    #[must_use]
    pub fn block_bytes(&self) -> u64 {
        (u64::from(self.height.words()[0]) + u64::from(self.width.words()[0]))
            * GRAPH_RESIZE_TAP_BYTES
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u64(&mut block, 0x10, self.taps);
        put_u32(&mut block, 0x18, self.count);
        let [width, width_magic, width_shift] = self.width.words();
        put_u32(&mut block, 0x1c, width);
        put_u32(&mut block, 0x20, width_magic);
        put_u32(&mut block, 0x24, width_shift);
        let [height, height_magic, height_shift] = self.height.words();
        put_u32(&mut block, 0x28, height);
        put_u32(&mut block, 0x2c, height_magic);
        put_u32(&mut block, 0x30, height_shift);
        put_u32(&mut block, 0x34, self.plane);
        put_u32(&mut block, 0x38, self.columns);
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }
}

// ---- the picks: ArgMax-11 and ReduceMax-11 over the last axis (TF-P02-104) --------------------

/// Rows one pick workgroup computes, one a wave; bound to the generator.
pub(crate) const GRAPH_ROW_PICK_ROWS_PER_GROUP: u32 = 8;

const _: () = assert!(GRAPH_ROW_PICK_ROWS_PER_GROUP * 32 == GRAPH_THREADS);

/// What a pick writes a row: the largest element's index as `int64`, or its value as `f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PickResult {
    /// ArgMax-11: eight bytes a row, the token (`u32::MAX` for a row of nothing but NaN).
    Token,
    /// ReduceMax-11: four bytes a row, the value (negative infinity for a row of nothing but NaN).
    Value,
}

/// `GraphKernel::RowPick` over `rows` contiguous rows of `n` elements (the last axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowPickArguments {
    dst: u64,
    src: u64,
    rows: u32,
    n: u32,
    pick: PickResult,
}

impl RowPickArguments {
    pub const BYTES: usize = 32;

    /// `dims` the value's shape (rank at least one): the rows are every axis but the last.
    ///
    /// # Errors
    /// A rank of zero or past eight, a zero extent, or a count at or past 2³⁰.
    pub fn new(
        dst: u64,
        src: u64,
        dims: &[u64],
        pick: PickResult,
    ) -> Result<Self, GraphArgumentError> {
        let (&n, outer) = dims
            .split_last()
            .filter(|_| dims.len() <= 8)
            .ok_or(GraphArgumentError::Rank("a pick rank"))?;
        element_count(dims)?;
        // the token store forms `row << 3` in 32 bits: eight bytes a row must stay below 2³²
        if element_count(outer)? >= (1 << 29) {
            return Err(GraphArgumentError::Extent("a pick row count"));
        }
        Ok(Self {
            dst,
            src,
            rows: positive(element_count(outer)?, "a pick row count")?,
            n: positive(n, "a pick row")?,
            pick,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u32(&mut block, 0x10, self.rows);
        put_u32(&mut block, 0x14, self.n);
        put_u32(&mut block, 0x18, u32::from(self.pick == PickResult::Value));
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        self.rows.div_ceil(GRAPH_ROW_PICK_ROWS_PER_GROUP)
    }
}

// ---- profile version 7: the embedding lookup and LayerNormalization ----------------------------

/// `GraphKernel::Embedding`: `ids` int64 indices into a `[rows, row]` f32 table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EmbeddingArguments {
    dst: u64,
    table: u64,
    ids: u64,
    count: u32,
    row: Divisor,
    rows: u32,
}

impl EmbeddingArguments {
    pub const BYTES: usize = 48;

    /// `ids` index elements (below 2²⁸, so `8 · k` is a 32-bit byte offset), the table `[rows, row]`
    /// below 2³⁰ elements.
    ///
    /// # Errors
    /// A zero or out-of-range count or extent.
    pub fn new(
        dst: u64,
        table: u64,
        ids: u64,
        id_count: u64,
        rows: u64,
        row: u64,
    ) -> Result<Self, GraphArgumentError> {
        element_count(&[rows, row])?;
        if id_count == 0 || id_count >= 1 << 28 {
            return Err(GraphArgumentError::Extent(
                "an embedding's index count is zero or past 2^28",
            ));
        }
        let count = id_count
            .checked_mul(row)
            .ok_or(GraphArgumentError::Extent("an embedding's result"))?;
        Ok(Self {
            dst,
            table,
            ids,
            count: positive(count, "an embedding's result is past 2^30")?,
            row: Divisor::new(positive(row, "an embedding row")?)?,
            rows: positive(rows, "an embedding table")?,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.table);
        put_u64(&mut block, 0x10, self.ids);
        put_u32(&mut block, 0x18, self.count);
        let [row, magic, shift] = self.row.words();
        put_u32(&mut block, 0x1c, row);
        put_u32(&mut block, 0x20, magic);
        put_u32(&mut block, 0x24, shift);
        put_u32(&mut block, 0x28, self.rows);
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }
}

/// Operands a chain dispatch reads (the head operation's two, then one a later operation); bound to
/// the generator.
pub(crate) const GRAPH_CHAIN_OPERANDS: u32 = 8;
/// Axes a chain's geometry holds after coalescing; bound to the generator.
pub(crate) const GRAPH_CHAIN_RANK: u32 = 4;
/// Bytes of one chain axis record; bound to the generator.
pub(crate) const GRAPH_CHAIN_RECORD_BYTES: u32 = 64;
/// The operation-word bit saying the stream is the operation's second operand; bound to the
/// generator.
pub(crate) const GRAPH_CHAIN_STREAM_RIGHT: u32 = 4;
/// **A chain's element count, every extent and every stride stay below 2²⁴**: the program forms its
/// offsets with 24-bit multiply-adds.
pub(crate) const GRAPH_CHAIN_ELEMENT_LIMIT: u64 = 1 << 24;

/// The operation-word field (from this bit up) of a unary chain operation; bound to the generator.
pub(crate) const GRAPH_CHAIN_UNARY_SHIFT: u32 = 3;
/// The unary codes of the Unary program's operators a chain runs (a transcendental operator's code
/// is its selector plus one); bound to the generator.
pub(crate) const GRAPH_CHAIN_UNARY_RELU: u32 = 7;
pub(crate) const GRAPH_CHAIN_UNARY_SIGMOID: u32 = 8;
pub(crate) const GRAPH_CHAIN_UNARY_SQRT: u32 = 9;
pub(crate) const GRAPH_CHAIN_UNARY_SQUARE: u32 = 10;
pub(crate) const GRAPH_CHAIN_UNARY_RECIPROCAL: u32 = 11;
/// The chain's HardSwish on the stream `t`: `t · HardSigmoid(t)` with the block's `alpha` and `beta`, the Mul naming `t`
/// first ([`ChainKind::HardSwish`]), and with the Mul naming the HardSigmoid first; bound to the generator.
pub(crate) const GRAPH_CHAIN_UNARY_HARDSWISH: u32 = 12;
pub(crate) const GRAPH_CHAIN_UNARY_HARDSWISH_SWAPPED: u32 = 13;
/// The chain's HardSigmoid on the stream, with the block's `alpha` and `beta`; bound to the generator.
pub(crate) const GRAPH_CHAIN_UNARY_HARDSIGMOID: u32 = 14;

/// The arithmetic of one chain operation: the Add program's four binary kinds, and (the second chain
/// slice of TF-P02-082) the unary operators of the Transcend program and the parameterless f32 ones of
/// the Unary program, on the stream alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChainKind {
    Add,
    Mul,
    Sub,
    Div,
    Transcend(TranscendOperation),
    /// Relu, Sigmoid, Sqrt, Square, Reciprocal or HardSigmoid ([`Self::unary`] refuses every other; a HardSigmoid's `alpha`
    /// and `beta` are the block's, one pair a chain).
    Unary(UnaryOperation),
    /// **HardSwish on the stream** (TF-P02-080, the PP-OCR detector's PP-LCNet blocks): a HardSigmoid-6
    /// of the stream `t` (`alpha`, `beta` as f32 bits), exactly the Unary program's sequence, then the
    /// Mul-7 of `t` and that value in the Mul's order (`hardsigmoid_first`: the Mul named the
    /// HardSigmoid first). A chain carries at most one pair of `alpha` and `beta` (its block's).
    HardSwish {
        alpha: u32,
        beta: u32,
        hardsigmoid_first: bool,
    },
}

impl ChainKind {
    /// The chain kind of a Unary-program operator, where the chain program has it.
    #[must_use]
    pub const fn unary(operation: UnaryOperation) -> Option<Self> {
        match operation {
            UnaryOperation::Relu
            | UnaryOperation::Sigmoid
            | UnaryOperation::Sqrt
            | UnaryOperation::Square
            | UnaryOperation::Reciprocal
            | UnaryOperation::HardSigmoid { .. } => Some(Self::Unary(operation)),
            _ => None,
        }
    }

    /// Whether the operation reads the stream alone (no operand of its own).
    #[must_use]
    pub const fn is_unary(self) -> bool {
        matches!(
            self,
            Self::Transcend(_) | Self::Unary(_) | Self::HardSwish { .. }
        )
    }

    fn code(self) -> Option<u32> {
        let unary = |code: u32| Some(code << GRAPH_CHAIN_UNARY_SHIFT);
        match self {
            Self::Add => Some(0),
            Self::Mul => Some(1),
            Self::Sub => Some(2),
            Self::Div => Some(3),
            Self::Transcend(operation) => unary(operation.word() + 1),
            Self::Unary(UnaryOperation::Relu) => unary(GRAPH_CHAIN_UNARY_RELU),
            Self::Unary(UnaryOperation::Sigmoid) => unary(GRAPH_CHAIN_UNARY_SIGMOID),
            Self::Unary(UnaryOperation::Sqrt) => unary(GRAPH_CHAIN_UNARY_SQRT),
            Self::Unary(UnaryOperation::Square) => unary(GRAPH_CHAIN_UNARY_SQUARE),
            Self::Unary(UnaryOperation::Reciprocal) => unary(GRAPH_CHAIN_UNARY_RECIPROCAL),
            Self::Unary(UnaryOperation::HardSigmoid { .. }) => unary(GRAPH_CHAIN_UNARY_HARDSIGMOID),
            Self::Unary(_) => None,
            Self::HardSwish {
                hardsigmoid_first: false,
                ..
            } => unary(GRAPH_CHAIN_UNARY_HARDSWISH),
            Self::HardSwish {
                hardsigmoid_first: true,
                ..
            } => unary(GRAPH_CHAIN_UNARY_HARDSWISH_SWAPPED),
        }
    }
}

/// **One elementwise chain dispatch** (`GraphKernel::Chain`, TF-P02-082 performance slice): operation
/// `j` of `ops` is `(kind, stream_right)`; operation 0 reads operands 0 and 1, operation `j ≥ 1` the
/// previous result (its second operand when `stream_right`, else its first) and operand `j + 1`. A
/// unary operation reads the previous result alone (the head: operand 0), never on the right; its
/// operand slot is read and unused, so the caller names an operand already read there (operand 0).
/// Every operand is broadcast to `out_dims` (right-aligned, an extent of one read at stride zero);
/// the axes every operand steps over contiguously are coalesced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChainArguments {
    dst: u64,
    geometry: u64,
    count: u32,
    ops: u32,
    addresses: [u64; GRAPH_CHAIN_OPERANDS as usize],
    words: [u32; GRAPH_CHAIN_OPERANDS as usize],
    /// Per coalesced axis, outermost first: its extent and one element stride an operand; `rank` of
    /// them are real.
    axes: [(u64, [u64; GRAPH_CHAIN_OPERANDS as usize]); GRAPH_CHAIN_RANK as usize],
    rank: usize,
    /// The HardSwish's `alpha` and `beta` (f32 bits; zero where the chain has none).
    hardswish: [u32; 2],
}

impl ChainArguments {
    pub const BYTES: usize = 136;

    /// # Errors
    /// Fewer than two or more than seven operations, an operand count other than `ops + 1`, a first
    /// operation marked as taking a stream, an operand that does not broadcast to `out_dims`, a count
    /// of zero or at or past [`GRAPH_CHAIN_ELEMENT_LIMIT`], more than [`GRAPH_CHAIN_RANK`] axes left
    /// after coalescing.
    pub fn new(
        dst: u64,
        geometry: u64,
        out_dims: &[u64],
        operands: &[(u64, &[u64])],
        ops: &[(ChainKind, bool)],
    ) -> Result<Self, GraphArgumentError> {
        let most = GRAPH_CHAIN_OPERANDS as usize - 1;
        if ops.len() < 2 || ops.len() > most || operands.len() != ops.len() + 1 || ops[0].1 {
            return Err(GraphArgumentError::Program(
                "a chain is two to seven operations over one more operand",
            ));
        }
        if ops
            .iter()
            .any(|(kind, right)| kind.code().is_none() || (kind.is_unary() && *right))
        {
            return Err(GraphArgumentError::Program(
                "a chain operation the chain program does not run",
            ));
        }
        let count = element_count(out_dims)?;
        if count == 0 || count >= GRAPH_CHAIN_ELEMENT_LIMIT {
            return Err(GraphArgumentError::Extent(
                "a chain's count is zero or past 2^24",
            ));
        }
        let rank = out_dims.len();
        // per operand, its right-aligned stride on every axis of the result (zero where it broadcasts)
        let mut strides = vec![[0_u64; GRAPH_CHAIN_OPERANDS as usize]; rank];
        for (o, (_, dims)) in operands.iter().enumerate() {
            if dims.len() > rank {
                return Err(GraphArgumentError::Shape(
                    "a chain operand is of a higher rank than its result",
                ));
            }
            element_count(dims)?;
            let own = row_major_strides(dims);
            let skip = rank - dims.len();
            for (k, (&extent, stride)) in dims.iter().zip(own).enumerate() {
                let axis = skip + k;
                if extent == out_dims[axis] {
                    strides[axis][o] = if extent == 1 { 0 } else { stride };
                } else if extent != 1 {
                    return Err(GraphArgumentError::Shape(
                        "a chain operand does not broadcast to its result",
                    ));
                }
            }
        }
        // drop the axes of extent one, then merge an axis into the next inner one wherever every
        // operand steps over the pair contiguously
        let mut axes: Vec<(u64, [u64; GRAPH_CHAIN_OPERANDS as usize])> = Vec::with_capacity(rank);
        for (axis, &extent) in out_dims.iter().enumerate() {
            if extent == 1 {
                continue;
            }
            axes.push((extent, strides[axis]));
        }
        let mut merged: Vec<(u64, [u64; GRAPH_CHAIN_OPERANDS as usize])> =
            Vec::with_capacity(axes.len());
        for (extent, row) in axes {
            if let Some((outer_extent, outer)) = merged.last_mut()
                && outer.iter().zip(row.iter()).all(|(&o, &i)| o == i * extent)
            {
                *outer_extent *= extent;
                *outer = row;
                continue;
            }
            merged.push((extent, row));
        }
        if merged.is_empty() {
            merged.push((1, [0; GRAPH_CHAIN_OPERANDS as usize]));
        }
        if merged.len() > GRAPH_CHAIN_RANK as usize {
            return Err(GraphArgumentError::Rank(
                "a chain's coalesced rank is past four",
            ));
        }
        let mut addresses = [operands[0].0; GRAPH_CHAIN_OPERANDS as usize];
        for (slot, (address, _)) in addresses.iter_mut().zip(operands) {
            *slot = *address;
        }
        let mut words = [0_u32; GRAPH_CHAIN_OPERANDS as usize];
        for (word, (kind, right)) in words.iter_mut().zip(ops) {
            *word = kind.code().unwrap_or(0) | if *right { GRAPH_CHAIN_STREAM_RIGHT } else { 0 };
        }
        let mut axes = [(0_u64, [0_u64; GRAPH_CHAIN_OPERANDS as usize]); GRAPH_CHAIN_RANK as usize];
        axes[..merged.len()].copy_from_slice(&merged);
        // the block holds one HardSwish's alpha and beta
        let mut hardswish: Option<[u32; 2]> = None;
        for (kind, _) in ops {
            if let ChainKind::HardSwish { alpha, beta, .. }
            | ChainKind::Unary(UnaryOperation::HardSigmoid { alpha, beta }) = kind
            {
                if hardswish.is_some_and(|held| held != [*alpha, *beta]) {
                    return Err(GraphArgumentError::Program(
                        "a chain holds one HardSwish's or HardSigmoid's alpha and beta",
                    ));
                }
                hardswish = Some([*alpha, *beta]);
            }
        }
        Ok(Self {
            dst,
            geometry,
            count: count as u32,
            ops: ops.len() as u32,
            addresses,
            words,
            axes,
            rank: merged.len(),
            hardswish: hardswish.unwrap_or([0; 2]),
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.geometry);
        put_u32(&mut block, 0x10, self.count);
        put_u32(&mut block, 0x14, self.rank as u32);
        put_u32(&mut block, 0x18, self.ops);
        for (k, address) in self.addresses.iter().enumerate() {
            put_u64(&mut block, 0x20 + 8 * k, *address);
        }
        for (k, word) in self.words.iter().enumerate() {
            put_u32(&mut block, 0x60 + 4 * k, *word);
        }
        put_u32(&mut block, 0x80, self.hardswish[0]);
        put_u32(&mut block, 0x84, self.hardswish[1]);
        block
    }

    /// Bytes of the geometry block: one record an axis.
    #[must_use]
    pub fn block_bytes(&self) -> u64 {
        self.rank as u64 * u64::from(GRAPH_CHAIN_RECORD_BYTES)
    }

    /// **The geometry block**: per axis, outermost first, its extent, the extent's division
    /// multiplier and shift, a reserved word, the operands' element strides, four reserved words.
    ///
    /// # Errors
    /// An extent the divisor refuses (none past the checks of [`Self::new`]).
    pub fn block(&self) -> Result<Vec<u8>, GraphArgumentError> {
        let mut block = vec![0_u8; self.block_bytes() as usize];
        for (k, (extent, strides)) in self.axes[..self.rank].iter().enumerate() {
            let at = k * GRAPH_CHAIN_RECORD_BYTES as usize;
            let divisor = Divisor::new(positive(*extent, "a chain extent is zero or past 2^30")?)?;
            for (w, value) in divisor.words().iter().enumerate() {
                put_u32(&mut block, at + 4 * w, *value);
            }
            for (o, stride) in strides.iter().enumerate() {
                put_u32(
                    &mut block,
                    at + 16 + 4 * o,
                    word(*stride, "a chain stride is past 2^30")?,
                );
            }
        }
        Ok(block)
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }
}

/// `GraphKernel::LayerNorm` over `rows` contiguous rows of `n` elements (the last axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerNormArguments {
    dst: u64,
    src: u64,
    scale: u64,
    bias: Option<u64>,
    rows: u32,
    n: u32,
    epsilon: u32,
}

impl LayerNormArguments {
    pub const BYTES: usize = 64;

    /// `dims` the value's shape (rank at least one): the rows are every axis but the last;
    /// `scale` and `bias` are `[n]`.
    ///
    /// # Errors
    /// A rank of zero or past eight, a zero extent, or a count at or past 2³⁰.
    pub fn new(
        dst: u64,
        src: u64,
        scale: u64,
        bias: Option<u64>,
        dims: &[u64],
        epsilon: u32,
    ) -> Result<Self, GraphArgumentError> {
        let (&n, outer) = dims
            .split_last()
            .filter(|_| dims.len() <= 8)
            .ok_or(GraphArgumentError::Rank("a LayerNormalization rank"))?;
        element_count(dims)?;
        Ok(Self {
            dst,
            src,
            scale,
            bias,
            rows: positive(element_count(outer)?, "a LayerNormalization row count")?,
            n: positive(n, "a LayerNormalization row")?,
            epsilon,
        })
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u64(&mut block, 0x10, self.scale);
        put_u64(&mut block, 0x18, self.bias.unwrap_or(0));
        put_u32(&mut block, 0x20, self.rows);
        put_u32(&mut block, 0x24, self.n);
        put_u32(&mut block, 0x28, (self.n as f32).to_bits());
        put_u32(&mut block, 0x2c, self.epsilon);
        put_u32(&mut block, 0x30, u32::from(self.bias.is_some()));
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        self.rows.div_ceil(GRAPH_LAYERNORM_ROWS_PER_GROUP)
    }
}

/// `GraphKernel::MatMul`: `A [.., M, K] × B [.., K, N]` on ranks 2 to 4, the batch axes broadcast
/// (a missing or unit axis reads coordinate zero).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MatMulArguments {
    dst: u64,
    a: u64,
    b: u64,
    count: u32,
    /// `N`, `M` and `B₁`, the inner batch extent (1 without one).
    divisors: [Divisor; 3],
    k: u32,
    /// `A`'s outer and inner batch strides, then `B`'s, in elements (zero where broadcast).
    strides: [u32; 4],
    out_dims: [u64; 4],
    rank: usize,
}

impl MatMulArguments {
    pub const BYTES: usize = 96;

    /// # Errors
    /// Ranks outside 2 to 4, inner extents that do not agree, batch axes that do not broadcast,
    /// or any count, extent or stride at or past 2³⁰.
    pub fn new(
        dst: u64,
        a: u64,
        b: u64,
        a_dims: &[u64],
        b_dims: &[u64],
    ) -> Result<Self, GraphArgumentError> {
        if !(2..=4).contains(&a_dims.len()) || !(2..=4).contains(&b_dims.len()) {
            return Err(GraphArgumentError::Rank("a MatMul takes ranks 2 to 4"));
        }
        element_count(a_dims)?;
        element_count(b_dims)?;
        let (m, k) = (a_dims[a_dims.len() - 2], a_dims[a_dims.len() - 1]);
        let (kb, n) = (b_dims[b_dims.len() - 2], b_dims[b_dims.len() - 1]);
        if k != kb {
            return Err(GraphArgumentError::Shape("a MatMul's inner extents differ"));
        }
        let (a_batch, b_batch) = (&a_dims[..a_dims.len() - 2], &b_dims[..b_dims.len() - 2]);
        let batch_rank = a_batch.len().max(b_batch.len());
        // The broadcast batch extent of output batch axis `axis`, and each operand's stride on it.
        let mut batch = [1_u64; 2];
        let mut strides = [0_u64; 4];
        for axis in 0..batch_rank {
            let from_end = batch_rank - axis;
            let extent_of = |own: &[u64]| own.len().checked_sub(from_end).map(|i| own[i]);
            let (ea, eb) = (extent_of(a_batch), extent_of(b_batch));
            let extent = match (ea, eb) {
                (Some(x), Some(y)) if x == y || y == 1 => x,
                (Some(1), Some(y)) => y,
                (Some(x), None) => x,
                (None, Some(y)) => y,
                _ => {
                    return Err(GraphArgumentError::Shape(
                        "a MatMul's batch axes do not broadcast",
                    ));
                }
            };
            // the output's last two batch axes are words 0 (outer) and 1 (inner)
            let slot = 2 - from_end;
            batch[slot] = extent;
            let stride_of = |own: &[u64], rows: u64, cols: u64| -> u64 {
                match own.len().checked_sub(from_end) {
                    Some(i) if own[i] != 1 => rows * cols * own[i + 1..].iter().product::<u64>(),
                    _ => 0,
                }
            };
            strides[slot] = stride_of(a_batch, m, k);
            strides[2 + slot] = stride_of(b_batch, k, n);
        }
        let rank = batch_rank + 2;
        let mut out_dims = [1_u64; 4];
        out_dims[4 - rank..4 - 2].copy_from_slice(&batch[2 - batch_rank..]);
        out_dims[2] = m;
        out_dims[3] = n;
        let count = element_count(&out_dims)?;
        let divisor = |value: u64, what| -> Result<Divisor, GraphArgumentError> {
            Divisor::new(positive(value, what)?)
        };
        Ok(Self {
            dst,
            a,
            b,
            count: positive(count, "a MatMul count")?,
            divisors: [
                divisor(n, "a MatMul's N")?,
                divisor(m, "a MatMul's M")?,
                divisor(batch[1], "a MatMul's inner batch extent")?,
            ],
            k: positive(k, "a MatMul's K")?,
            strides: [
                word(strides[0], "a MatMul stride")?,
                word(strides[1], "a MatMul stride")?,
                word(strides[2], "a MatMul stride")?,
                word(strides[3], "a MatMul stride")?,
            ],
            out_dims,
            rank,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.a);
        put_u64(&mut block, 0x10, self.b);
        put_u32(&mut block, 0x18, self.count);
        for (k, divisor) in self.divisors.iter().enumerate() {
            for (j, word) in divisor.words().into_iter().enumerate() {
                put_u32(&mut block, 0x1c + 12 * k + 4 * j, word);
            }
        }
        put_u32(&mut block, 0x40, self.k);
        for (j, stride) in self.strides.iter().enumerate() {
            put_u32(&mut block, 0x44 + 4 * j, *stride);
        }
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        workgroups_for(self.count)
    }

    /// The result's dimensions, at the output's rank (the larger operand's).
    #[must_use]
    pub fn out_dims(&self) -> Vec<u64> {
        self.out_dims[4 - self.rank..].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The linear Resize's arguments and tap block are the words its program reads** (profile version 8): an entry of
    /// sixteen bytes a result row, then a result column, a row's offsets in whole rows of the input; the kernarg's
    /// count, extents, divisors, plane and the byte offset of the columns' entries; and the shapes the program's 32-bit
    /// words cannot carry are refused.
    #[test]
    fn the_linear_resize_arguments_and_taps_are_the_programs_words() {
        use tenta_schedule::graph::resize_linear_axis;
        let rows = resize_linear_axis(3, 6, 2.0).expect("rows");
        let columns = resize_linear_axis(5, 15, 3.0).expect("columns");
        let block = resize_linear_block(5, &rows, &columns).expect("the block");
        assert_eq!(block.len(), (6 + 15) * GRAPH_RESIZE_TAP_BYTES as usize);
        let word = |bytes: &[u8], at: usize| {
            u32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"))
        };
        for (taps, first, stride) in [(&rows, 0, 5), (&columns, 6, 1)] {
            for (index, tap) in taps.iter().enumerate() {
                let entry = &block[(first + index) * 16..][..16];
                assert_eq!(u64::from(word(entry, 0)), tap.first * stride);
                assert_eq!(u64::from(word(entry, 4)), tap.second * stride);
                assert_eq!(word(entry, 8), tap.first_weight.to_bits());
                assert_eq!(word(entry, 12), tap.second_weight.to_bits());
            }
        }
        // the taps are not all one: the interior of the axis reads a neighbour
        assert!(rows.iter().any(|tap| tap.second == tap.first + 1));

        let new = |dims: &[u64], rows, columns| {
            ResizeLinearArguments::new(0x1000, 0x2000, 0x3000, dims, rows, columns)
        };
        let args = new(&[2, 7, 3, 5], 6, 15).expect("arguments");
        assert_eq!(args.block_bytes(), block.len() as u64);
        assert_eq!(
            args.workgroups(),
            (2 * 7 * 6 * 15_u32).div_ceil(GRAPH_THREADS)
        );
        let kernarg = args.kernarg();
        assert_eq!(kernarg.len(), ResizeLinearArguments::BYTES);
        let quad = |at: usize| u64::from_le_bytes(kernarg[at..at + 8].try_into().expect("quad"));
        assert_eq!(
            [quad(0x00), quad(0x08), quad(0x10)],
            [0x1000, 0x2000, 0x3000]
        );
        assert_eq!(word(&kernarg, 0x18), 2 * 7 * 6 * 15);
        let (width, height) = (Divisor::new(15).expect("15"), Divisor::new(6).expect("6"));
        assert_eq!(
            [
                word(&kernarg, 0x1c),
                word(&kernarg, 0x20),
                word(&kernarg, 0x24)
            ],
            width.words()
        );
        assert_eq!(
            [
                word(&kernarg, 0x28),
                word(&kernarg, 0x2c),
                word(&kernarg, 0x30)
            ],
            height.words()
        );
        assert_eq!(word(&kernarg, 0x34), 3 * 5);
        assert_eq!(word(&kernarg, 0x38), 6 * 16);
        assert_eq!(word(&kernarg, 0x3c), 0);
        // an index splits as the program splits it: the last element of the second plane
        let index = 2 * 6 * 15 - 1;
        let row = width.quotient(index);
        assert_eq!(
            (index - row * 15, height.quotient(row), row % 6),
            (14, 1, 5)
        );

        assert!(new(&[2, 7, 3], 6, 15).is_err());
        assert!(new(&[2, 7, 0, 5], 6, 15).is_err());
        assert!(new(&[2, 7, 3, 5], 0, 15).is_err());
        assert!(new(&[1, 1, 3, 5], 1 << 15, 1 << 15).is_err());
        // a count the programs carry whose tap block they cannot address
        assert!(new(&[1, 1, 3, 5], 1, (1 << 26) - 2).is_ok());
        assert!(new(&[1, 1, 3, 5], 1, 1 << 26).is_err());
        assert!(new(&[1, 1, 3, 5], 1 << 26, 1).is_err());
    }

    /// The divisor is exact over every numerator the programs give it, checked against integer
    /// division over the edges of every divisor class and a dense sweep of small ones.
    #[test]
    fn every_divisor_divides_exactly_below_two_to_the_thirty_one() {
        let mut divisors: Vec<u32> = (1..=4096).collect();
        for bit in 12..31 {
            let power = 1_u32 << bit;
            divisors.extend([power - 1, power, power + 1]);
        }
        divisors.extend([
            6_400, 25_600, 102_400, 409_600, 3, 7, 10, 20, 40, 80, 160, 320,
        ]);
        let limit = (DIVIDEND_LIMIT - 1) as u32;
        for &divisor in &divisors {
            let d = Divisor::new(divisor).expect("a divisor");
            let mut values: Vec<u32> = vec![0, 1, limit, limit - 1, divisor - 1, divisor];
            for k in [1_u32, 2, 3, 1000] {
                let multiple = u64::from(divisor) * u64::from(k);
                if multiple < u64::from(limit) {
                    values.extend([multiple as u32 - 1, multiple as u32, multiple as u32 + 1]);
                }
            }
            let top = u64::from(limit) / u64::from(divisor) * u64::from(divisor);
            values.extend([top as u32, top as u32 - 1]);
            let mut state = u64::from(divisor) * 0x9E37_79B9;
            for _ in 0..64 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                values.push(((state >> 33) as u32) & limit);
            }
            for value in values.into_iter().filter(|value| *value <= limit) {
                assert_eq!(
                    d.quotient(value),
                    value / divisor,
                    "{value} / {divisor} with {d:?}"
                );
            }
        }
        assert!(Divisor::new(0).is_err());
        assert!(Divisor::new(1 << 31).is_err());
    }

    /// **The element limit is 2³⁰ for every operand and output**: the programs form byte offsets
    /// in 32 bits, so 2³⁰ elements would wrap and write element 2³⁰ at byte 0 (review HIGH-1).
    #[test]
    fn every_builder_refuses_two_to_the_thirty_elements() {
        let limit = GRAPH_ELEMENT_LIMIT;
        assert_eq!(limit, 1 << 30);
        assert!(UnaryArguments::new(0, 0, limit - 1, UnaryOperation::Relu).is_ok());
        assert!(UnaryArguments::new(0, 0, limit, UnaryOperation::Relu).is_err());
        assert!(UnaryArguments::new(0, 0, limit + 5, UnaryOperation::Sigmoid).is_err());
        assert!(GatherGeometry::contiguous(limit - 1).is_ok());
        assert!(GatherGeometry::contiguous(limit).is_err());
        let side = 1_u64 << 15;
        assert!(GatherGeometry::transpose(&[side, side - 1], &[1, 0]).is_ok());
        assert!(GatherGeometry::transpose(&[side, side], &[1, 0]).is_err());
        assert!(GatherGeometry::broadcast(&[side, 1], &[1, side - 1]).is_ok());
        assert!(GatherGeometry::broadcast(&[side, 1], &[1, side]).is_err());
        let pool = GraphPoolShape {
            kernel: [1, 1],
            pads: [0; 4],
            strides: [1, 1],
        };
        let accepted = PoolArguments::new(0, 0, &[1, 1, side, side - 1], pool).expect("below");
        assert_eq!(accepted.out_dims(), [1, 1, side, side - 1]);
        assert_eq!(u64::from(accepted.count()), limit - side);
        assert!(PoolArguments::new(0, 0, &[1, 1, side, side], pool).is_err());
        let pointwise = GraphConvShape {
            group: 1,
            kernel: [1, 1],
            pads: [0; 4],
            strides: [1, 1],
            dilations: [1, 1],
        };
        let conv = |x: &[u64]| {
            ConvArguments::new(
                GraphKernel::ConvPointwise,
                0,
                0,
                0,
                None,
                false,
                x,
                &[1, 1, 1, 1],
                pointwise,
            )
        };
        assert!(conv(&[1, 1, side, side - 1]).is_ok());
        assert!(conv(&[1, 1, side, side]).is_err());
        // A geometry whose operand reaches 2^30 is refused even when its count is small.
        let far = GatherGeometry::validated(
            vec![GatherAxis {
                extent: 2,
                reads: vec![AxisRead::Stride(limit)],
            }],
            1,
        );
        assert!(far.is_err());
        let near = GatherGeometry::validated(
            vec![GatherAxis {
                extent: 2,
                reads: vec![AxisRead::Stride(limit - 1)],
            }],
            1,
        )
        .expect("reach 2^30 - 1");
        assert_eq!((near.rank(), near.operands()), (1, 1));
    }

    /// Every kernarg word is checked, and the window arithmetic is checked (review MEDIUM-2):
    /// a pad, kernel or stride a program would read truncated is refused, never wrapped.
    #[test]
    fn every_kernarg_word_is_checked_rather_than_truncated() {
        let conv = |x: &[u64], pads: [u64; 4], strides: [u64; 2]| {
            ConvArguments::new(
                GraphKernel::ConvDirect,
                0,
                0,
                0,
                None,
                false,
                x,
                &[1, 1, 1, 1],
                GraphConvShape {
                    group: 1,
                    kernel: [1, 1],
                    pads,
                    strides,
                    dilations: [1, 1],
                },
            )
        };
        // Each pad below 2^30 but the padded extent at 2^30: refused by the window's own bound.
        assert_eq!(
            conv(&[1, 1, 4, 4], [1 << 29, 0, 1 << 29, 0], [1 << 29, 1]),
            Err(GraphArgumentError::Extent("a padded extent is past 2^30"))
        );
        // `2^32 as u32` was 0: this was admitted and padded nothing.
        assert!(conv(&[1, 1, 4, 4], [1 << 32, 0, 0, 0], [1 << 29, 1]).is_err());
        assert!(conv(&[1, 1, 4, 4], [u64::MAX, 0, 0, 0], [1, 1]).is_err());
        assert!(conv(&[1, 1, 4, 4], [0, 0, u64::MAX, 0], [1, 1]).is_err());
        assert!(conv(&[1, 1, 4, 4], [0; 4], [1 << 32, 1]).is_err());
        assert!(conv(&[0, 1, 4, 4], [0; 4], [1, 1]).is_err(), "a zero batch");
        assert!(conv(&[1, 1, 4, 4], [1, 1, 1, 1], [2, 1]).is_ok());
        let pool = |kernel: [u64; 2], pads: [u64; 4], strides: [u64; 2]| {
            PoolArguments::new(
                0,
                0,
                &[1, 1, 4, 4],
                GraphPoolShape {
                    kernel,
                    pads,
                    strides,
                },
            )
        };
        assert!(pool([2, 2], [0; 4], [(1 << 32) + 1, 1]).is_err());
        assert!(pool([(1 << 32) + 2, 1], [(1 << 32) + 1, 0, 0, 0], [1, 1]).is_err());
        assert!(pool([2, 2], [1, 1, 1, 1], [2, 2]).is_ok());
        assert!(pool([2, 2], [0; 4], [0, 1]).is_err());
    }

    /// An adversarial Resize scale is refused before any map is allocated (review MEDIUM-3): by
    /// the per-axis bound or by the product of the result extents, each its own refusal, so the
    /// later count check in `validated` cannot stand in for them.
    #[test]
    fn an_adversarial_resize_is_refused_before_its_maps_exist() {
        let total = Err(GraphArgumentError::Extent(
            "a Resize result count is past 2^30",
        ));
        let axis = Err(GraphArgumentError::Extent(
            "a Resize extent is out of range",
        ));
        assert_eq!(
            GatherGeometry::resize(&[1, 1, 4, 4], &[1.0, 1.0, 1.0e5, 1.0e5]),
            total
        );
        assert_eq!(
            GatherGeometry::resize(&[1, 1, 1, 8], &[1.0, 1.0, 1.0, 268_435_456.0]),
            axis
        );
        let side = 1_u64 << 14;
        assert_eq!(
            GatherGeometry::resize(&[1, 1, side, side], &[1.0, 1.0, 2.0, 2.0]),
            total
        );
        assert!(
            GatherGeometry::resize_add(
                &[1, 1, side, side],
                &[1.0, 1.0, 2.0, 2.0],
                &[1, 1, 2 * side, 2 * side]
            )
            .is_err()
        );
        assert!(GatherGeometry::resize(&[1, 2, 8, 8], &[1.0, 1.0, 2.0, 2.0]).is_ok());
    }

    /// **The whole block, not a table's start, stays below 2³⁰ words** (review round 2, HIGH):
    /// the programs address `(start + coordinate) · 4` in 32 bits. The reviewer's construction,
    /// `resize([993], [1081311])`, has 2³⁰ − 1 results and so passed every count check; its one
    /// table would start at word 8 and end past 2³⁰, wrapping to a record word. Host maps are
    /// capped at 2²⁴ entries a geometry (PM decision), before any map is allocated.
    #[test]
    fn the_geometry_block_and_its_maps_are_bounded_whole() {
        assert_eq!(993 * 1_081_311_u64, (1 << 30) - 1);
        assert_eq!(
            GatherGeometry::resize(&[993], &[1_081_311.0]),
            Err(GraphArgumentError::Extent("Resize maps past 2^24 entries"))
        );
        let block = Err(GraphArgumentError::Extent(
            "a geometry block is past 2^30 words",
        ));
        assert_eq!(block_words(1, &[(1 << 30) - 1]), block);
        assert_eq!(block_words(1, &[(1 << 30) - 8]), block);
        assert_eq!(block_words(1, &[(1 << 30) - 9]), Ok((1 << 30) - 1));
        assert_eq!(block_words(8, &[1 << 29, (1 << 29) - 64]), block);
        assert_eq!(block_words(2, &[u64::MAX]), block);
        // One past the map cap is refused; a scale of one needs no map, however long its axis.
        assert_eq!(
            GatherGeometry::resize(&[1, (1 << 23) + 1], &[1.0, 2.0]),
            Err(GraphArgumentError::Extent("Resize maps past 2^24 entries"))
        );
        let flat = GatherGeometry::resize(&[1 << 25], &[1.0]).expect("no map");
        assert_eq!(flat.block_bytes(), 32);
        // The encoded block is exactly the figure a caller funds.
        let f2 = GatherGeometry::resize_add(&[1, 4, 3, 5], &[1.0, 1.0, 2.0, 2.0], &[1, 4, 6, 10])
            .expect("F2");
        let encoded = f2.encode().expect("encodes");
        assert_eq!(encoded.len() as u64, f2.block_bytes());
        assert_eq!(f2.block_bytes(), (8 * 3 + 6 + 10) * 4);
    }

    /// A gather's operand count is the program's, and its flags are the program's.
    #[test]
    fn a_gather_takes_only_its_own_programs_operands_and_flags() {
        let one = GatherGeometry::contiguous(8).expect("geometry");
        let two = GatherGeometry::broadcast(&[8], &[8]).expect("geometry");
        let new = |program, geometry: &GatherGeometry, flags| {
            GatherArguments::new(program, 0, [1, 2], 3, geometry, flags)
        };
        assert!(new(GraphKernel::Add, &two, 0).is_ok());
        assert!(new(GraphKernel::Add, &one, 0).is_err());
        assert!(new(GraphKernel::CopyStrided, &two, 0).is_err());
        assert!(new(GraphKernel::CopyStrided, &one, GRAPH_COPY_SIGMOID).is_ok());
        assert!(new(GraphKernel::ResizeNearest, &one, GRAPH_COPY_SIGMOID).is_err());
        assert!(new(GraphKernel::Add, &two, GRAPH_COPY_SIGMOID).is_err());
        assert!(new(GraphKernel::Unary, &one, 0).is_err());
        // Version 2: Mul is the Add program's flag; a scatter copy reads two geometry columns and
        // one source, and neither flag is another program's.
        assert!(new(GraphKernel::Add, &two, GRAPH_ADD_MUL).is_ok());
        assert!(new(GraphKernel::Add, &two, GRAPH_COPY_SCATTER).is_err());
        assert!(new(GraphKernel::CopyStrided, &one, GRAPH_ADD_MUL).is_err());
        assert!(new(GraphKernel::CopyStrided, &one, GRAPH_COPY_SCATTER).is_err());
        assert!(new(GraphKernel::ResizeNearest, &one, GRAPH_ADD_MUL).is_err());
        let scatter = new(GraphKernel::CopyStrided, &two, GRAPH_COPY_SCATTER)
            .expect("scatter")
            .kernarg();
        assert_eq!(&scatter[0x10..0x18], &[0; 8]);
        assert_eq!(&scatter[0x24..0x28], &GRAPH_COPY_SCATTER.to_le_bytes());
        // A one-operand program never reads a second source.
        let copy = new(GraphKernel::CopyStrided, &one, 0)
            .expect("copy")
            .kernarg();
        assert_eq!(&copy[0x10..0x18], &[0; 8]);
    }

    /// Every graph program is listed once, at its own slot, and its slot fits the buffer.
    #[test]
    fn the_graph_list_is_whole_and_apart_from_the_shared_one() {
        let asm = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("asm");
        for (slot, program) in GraphKernel::ALL.iter().enumerate() {
            assert_eq!(program.index(), slot);
            assert!(
                asm.join(program.source()).is_file(),
                "{program:?} has its source of record"
            );
            let threads = match program {
                GraphKernel::ConvPointwiseTile => GRAPH_POINTWISE_THREADS,
                GraphKernel::ConvDirectTile
                | GraphKernel::ConvDirectTileNarrow
                | GraphKernel::ConvDirectTileStrided
                | GraphKernel::ConvDirectTileStridedNarrow => GRAPH_DIRECT_TILE_THREADS,
                GraphKernel::ConvPointwise | GraphKernel::ConvPointwiseNarrow => {
                    GRAPH_POINTWISE_WAVE_THREADS
                }
                _ => GRAPH_THREADS,
            };
            assert_eq!(u32::from(program.threads()), threads);
            // only the tiled pointwise Conv, the tiled Transpose and GlobalAveragePool's wave road stage
            // through local memory, within the 64 KiB a workgroup has
            match program {
                GraphKernel::ConvPointwiseTile => {
                    assert_eq!(program.group_segment(), GRAPH_POINTWISE_GROUP_SEGMENT);
                }
                GraphKernel::TransposeTile => {
                    assert_eq!(program.group_segment(), GRAPH_TRANSPOSE_GROUP_SEGMENT);
                }
                GraphKernel::GlobalAveragePool => {
                    assert_eq!(program.group_segment(), GRAPH_POOL_GROUP_SEGMENT);
                }
                _ => assert_eq!(program.group_segment(), 0),
            }
            assert!(program.group_segment() <= 65_536);
            assert!(usize::from(program.kernarg_bytes()) <= crate::kernels::program::KERNARG_BLOCK);
        }
        let mut modules: Vec<&str> = GraphKernel::ALL.iter().map(|p| p.module()).collect();
        modules.sort_unstable();
        modules.dedup();
        assert_eq!(modules.len(), GraphKernel::COUNT);
        // The shared list is untouched: none of its programs is a graph program.
        for program in crate::kernels::program::Program::ALL {
            assert!(!program.emitter().contains("graph"), "{program:?}");
        }
    }

    /// **C34, device-free**: the single-precision denormal bits of every graph program's built
    /// descriptor are `3` (kept), and the module validates. The decoders' `0xe00c_0014` family
    /// flushes them (bits 16–17 zero) and must never describe a graph program.
    #[test]
    fn c34_every_graph_descriptor_keeps_single_precision_denormals() {
        assert_eq!(
            0xe00c_0014_u32 & FLOAT_DENORM_MODE_32_MASK,
            0,
            "the decoder family flushes"
        );
        for program in GraphKernel::ALL {
            let module = program.build(Emitter::gfx1201()).expect("emits");
            module.validate().expect("validates");
            let at = module.descriptor_offset as usize;
            let rsrc1 = u32::from_le_bytes(
                module.image[at + 48..at + 52]
                    .try_into()
                    .expect("four bytes"),
            );
            assert_eq!(
                rsrc1 & FLOAT_DENORM_MODE_32_MASK,
                FLOAT_DENORM_MODE_32_KEEP,
                "{program:?} descriptor {rsrc1:#010x} flushes single-precision denormals"
            );
            // Round to nearest even in both precisions (bits 12–15 zero), and no DX10 clamp.
            assert_eq!(rsrc1 & 0x0000_f000, 0, "{program:?} rounding mode");
            assert_eq!(rsrc1 & (1 << 21), 0, "{program:?} DX10 clamp");
            let kernarg = u32::from_le_bytes(
                module.image[at + 8..at + 12]
                    .try_into()
                    .expect("four bytes"),
            );
            assert_eq!(kernarg, u32::from(program.kernarg_bytes()), "{program:?}");
            assert!(module.image.len() as u64 <= GRAPH_MODULE_BYTES);
        }
    }

    /// The emitted program bytes are the assembled source of record (the encodings): each
    /// module's code region starts with its program and is padded with `s_code_end`.
    #[test]
    fn every_graph_program_is_encoded_into_its_module() {
        for program in GraphKernel::ALL {
            let module = program.build(Emitter::gfx1201()).expect("emits");
            let code = program.code();
            assert!(!code.is_empty() && code.len() % 4 == 0, "{program:?}");
            let at = module.code_offset as usize;
            assert_eq!(
                &module.image[at..at + code.len()],
                code.as_slice(),
                "{program:?}"
            );
            // The last instruction is `s_endpgm`.
            assert_eq!(
                &code[code.len() - 4..],
                &[0x00, 0x00, 0xb0, 0xbf],
                "{program:?}"
            );
        }
    }

    fn reference_offsets(dims_out: &[u64], read: impl Fn(&[u64]) -> Vec<u64>) -> Vec<Vec<u64>> {
        let count: u64 = dims_out.iter().product();
        (0..count)
            .map(|mut index| {
                let mut coordinates = vec![0; dims_out.len()];
                for axis in (0..dims_out.len()).rev() {
                    coordinates[axis] = index % dims_out[axis];
                    index /= dims_out[axis];
                }
                read(&coordinates)
            })
            .collect()
    }

    /// A transpose's coalesced geometry reads exactly the elements the definition names.
    #[test]
    fn a_transpose_reads_the_permuted_element() {
        let dims = [2_u64, 3, 4, 5, 2];
        for perm in [
            vec![0_usize, 2, 3, 1, 4],
            vec![4, 3, 2, 1, 0],
            vec![0, 1, 2, 3, 4],
            vec![1, 0, 2, 3, 4],
        ] {
            let geometry = GatherGeometry::transpose(&dims, &perm).expect("geometry");
            let out: Vec<u64> = perm.iter().map(|&axis| dims[axis]).collect();
            let strides = row_major_strides(&dims);
            let expected = reference_offsets(&out, |c| {
                vec![
                    perm.iter()
                        .zip(c)
                        .map(|(&axis, &x)| x * strides[axis])
                        .sum(),
                ]
            });
            for (index, want) in expected.iter().enumerate() {
                assert_eq!(&geometry.offsets(index as u64), want, "{perm:?} at {index}");
            }
        }
        // The identity permutation coalesces to one contiguous axis.
        let flat = GatherGeometry::transpose(&dims, &[0, 1, 2, 3, 4]).expect("geometry");
        assert_eq!(flat.axes.len(), 1);
        assert!(GatherGeometry::transpose(&dims, &[0, 0, 1, 2, 3]).is_err());
    }

    /// **A Slice's geometry reads the element the definition names** (profile version 2), for
    /// positive and negative steps, negative and clamped bounds, and a base offset that a negative
    /// stride walks down from; the selection rule is the CPU oracle's own `slice_axis`.
    #[test]
    fn a_slice_reads_the_selected_element() {
        let dims = [2_u64, 5, 6, 7];
        let strides = row_major_strides(&dims);
        for selection in [
            vec![(2_usize, 0_i64, i64::MAX, 2_i64)],
            vec![(3, 1, 6, 2), (2, 0, i64::MAX, 2)],
            vec![(3, -1, i64::MIN, -1)],
            vec![(1, 4, 0, -2), (3, -2, -8, -3)],
            vec![(0, 1, 2, 1), (1, -100, 100, 1), (2, 5, -100, -1)],
            vec![(1, 2, 3, 1)],
            vec![(3, 6, -9, -7)],
        ] {
            let geometry = GatherGeometry::slice(&dims, &selection).expect("geometry");
            let mut first = [0_i64; 4];
            let mut step = [1_i64; 4];
            let mut out = dims;
            for &(axis, start, end, by) in &selection {
                let (s, len) =
                    tenta_backend_cpu::graph_kernels::slice_axis(dims[axis] as i64, start, end, by);
                assert_eq!(slice_axis(dims[axis] as i64, start, end, by), (s, len));
                first[axis] = s;
                step[axis] = by;
                out[axis] = len;
            }
            assert_eq!(geometry.count(), out.iter().product::<u64>());
            let expected = reference_offsets(&out, |c| {
                let at: i64 = c
                    .iter()
                    .enumerate()
                    .map(|(axis, &x)| (first[axis] + x as i64 * step[axis]) * strides[axis] as i64)
                    .sum();
                vec![at as u64]
            });
            let base: i64 = (0..4).map(|axis| first[axis] * strides[axis] as i64).sum();
            assert_eq!(geometry.base(), base as u64, "{selection:?}");
            for (index, want) in expected.iter().enumerate() {
                assert_eq!(
                    &geometry.offsets(index as u64),
                    want,
                    "{selection:?} at {index}"
                );
            }
            // The device's walk, as 32-bit wrapping sums from the encoded words, lands on the
            // same element.
            let block = geometry.encode().expect("block");
            let words: Vec<u32> = block
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            for (index, want) in expected.iter().enumerate() {
                let mut rest = index as u32;
                let mut offset = geometry.base() as u32;
                for axis in (0..geometry.rank()).rev() {
                    let record = &words[axis * 8..axis * 8 + 8];
                    let coordinate = rest % record[0];
                    rest /= record[0];
                    offset = offset.wrapping_add(coordinate.wrapping_mul(record[4]));
                }
                assert_eq!(u64::from(offset), want[0], "{selection:?} wraps at {index}");
            }
            let arguments =
                GatherArguments::new(GraphKernel::CopyStrided, 0, [1, 0], 2, &geometry, 0)
                    .expect("arguments");
            assert_eq!(
                &arguments.kernarg()[0x2c..0x30],
                &(geometry.base() as u32).to_le_bytes()
            );
        }
        // Refused: a zero step, a repeated axis, an empty selection, an axis past the rank.
        assert!(GatherGeometry::slice(&dims, &[(1, 0, 5, 0)]).is_err());
        assert!(GatherGeometry::slice(&dims, &[(1, 0, 5, 1), (1, 0, 5, 1)]).is_err());
        assert!(GatherGeometry::slice(&dims, &[(1, 3, 3, 1)]).is_err());
        assert!(GatherGeometry::slice(&dims, &[(4, 0, 1, 1)]).is_err());
    }

    /// **A Concat operand's scatter writes the element the definition names** (profile version
    /// 2): operand 0 walks the operand row-major, operand 1 the result's place for it.
    #[test]
    fn a_concat_part_writes_its_part_of_the_result() {
        for (shapes, axis) in [
            (vec![vec![2_u64, 3, 4], vec![2, 2, 4]], 1_usize),
            (vec![vec![1, 5], vec![2, 5], vec![3, 5]], 0),
            (vec![vec![2, 3, 2], vec![2, 3, 1], vec![2, 3, 5]], 2),
            (vec![vec![1, 16, 8, 8], vec![1, 16, 8, 8]], 1),
            (vec![vec![3, 4, 5]], 1),
        ] {
            let mut out = shapes[0].clone();
            out[axis] = shapes.iter().map(|s| s[axis]).sum();
            let total: u64 = out.iter().product();
            let mut written = vec![false; total as usize];
            let mut before = 0_u64;
            for shape in &shapes {
                let (geometry, start) =
                    GatherGeometry::concat_part(shape, &out, axis, before).expect("geometry");
                let outer: u64 = shape[..axis].iter().product();
                let inner: u64 = shape[axis..].iter().product();
                let row: u64 = out[axis..].iter().product();
                let after: u64 = out[axis + 1..].iter().product();
                assert_eq!(start, before * after);
                assert_eq!(geometry.count(), outer * inner);
                for index in 0..geometry.count() {
                    let offsets = geometry.offsets(index);
                    assert_eq!(offsets[0], index);
                    let place = start + offsets[1];
                    assert_eq!(
                        place,
                        (index / inner) * row + before * after + index % inner
                    );
                    assert!(!std::mem::replace(&mut written[place as usize], true));
                }
                before += shape[axis];
            }
            assert!(written.iter().all(|w| *w), "{shapes:?} covers its result");
        }
        // An operand that does not fit, or differs off the axis, is refused.
        assert!(GatherGeometry::concat_part(&[2, 3], &[2, 4], 1, 2).is_err());
        assert!(GatherGeometry::concat_part(&[2, 3], &[3, 6], 1, 0).is_err());
        assert!(GatherGeometry::concat_part(&[2, 3], &[2, 6], 2, 0).is_err());
    }

    /// Broadcasts read the right-aligned, stride-zero element; the two-sided case of `add04`.
    #[test]
    fn a_broadcast_reads_the_aligned_element() {
        for (a, b) in [
            (vec![1_u64, 4, 1, 3], vec![2_u64, 1, 5, 1]),
            (vec![1, 4, 3, 2], vec![4, 1, 1]),
            (vec![2, 3], vec![]),
            (vec![3, 2, 2], vec![3, 2, 2]),
        ] {
            let geometry = GatherGeometry::broadcast(&a, &b).expect("geometry");
            let rank = a.len().max(b.len());
            let pad = |dims: &[u64]| {
                let mut out = vec![1_u64; rank - dims.len()];
                out.extend_from_slice(dims);
                out
            };
            let (pa, pb) = (pad(&a), pad(&b));
            let out: Vec<u64> = pa.iter().zip(&pb).map(|(x, y)| *x.max(y)).collect();
            let (sa, sb) = (row_major_strides(&pa), row_major_strides(&pb));
            let expected = reference_offsets(&out, |c| {
                let at = |dims: &[u64], strides: &[u64]| -> u64 {
                    c.iter()
                        .zip(dims.iter().zip(strides))
                        .map(|(&x, (&e, &s))| if e == 1 { 0 } else { x * s })
                        .sum()
                };
                vec![at(&pa, &sa), at(&pb, &sb)]
            });
            assert_eq!(geometry.count(), expected.len() as u64);
            for (index, want) in expected.iter().enumerate() {
                assert_eq!(
                    &geometry.offsets(index as u64),
                    want,
                    "{a:?}+{b:?} at {index}"
                );
            }
        }
        assert!(GatherGeometry::broadcast(&[2, 3], &[3, 3]).is_err());
    }

    /// The Resize maps are the contract's binary64 rule, `f32(0.7)` included.
    #[test]
    fn a_resize_reads_the_floor_index() {
        for (dims, scales) in [
            (vec![1_u64, 2, 3, 4], vec![1.0_f32, 1.0, 2.0, 2.0]),
            (vec![1, 1, 10, 10], vec![1.0, 1.0, 0.7, 0.7]),
            (vec![1, 2, 4, 3], vec![1.0, 1.0, 1.5, 3.0]),
        ] {
            let geometry = GatherGeometry::resize(&dims, &scales).expect("geometry");
            let out: Vec<u64> = dims
                .iter()
                .zip(&scales)
                .map(|(&d, &s)| (d as f64 * f64::from(s)).floor() as u64)
                .collect();
            let strides = row_major_strides(&dims);
            let expected = reference_offsets(&out, |c| {
                vec![
                    c.iter()
                        .zip(dims.iter().zip(&scales))
                        .zip(&strides)
                        .map(|((&i, (&d, &s)), &stride)| {
                            let source = (i as f64 / f64::from(s)).floor() as u64;
                            source.min(d - 1) * stride
                        })
                        .sum(),
                ]
            });
            assert_eq!(geometry.count(), expected.len() as u64);
            for (index, want) in expected.iter().enumerate() {
                assert_eq!(&geometry.offsets(index as u64), want, "{dims:?} at {index}");
            }
            geometry.encode().expect("encodes");
        }
        assert_eq!(
            GatherGeometry::resize(&[1, 1, 10, 10], &[1.0, 1.0, 0.7, 0.7])
                .expect("geometry")
                .count(),
            36
        );
    }

    /// The encoded block holds every record and table where the programs look for them.
    #[test]
    fn the_encoded_block_is_what_the_programs_walk() {
        let geometry =
            GatherGeometry::resize_add(&[1, 4, 2, 2], &[1.0, 1.0, 2.0, 2.0], &[1, 4, 4, 4])
                .expect("geometry");
        let block = geometry.encode().expect("encodes");
        let words: Vec<u32> = block
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();
        // Walk it as the programs do.
        let rank = geometry.axes.len();
        for index in 0..geometry.count() as u32 {
            let mut rest = index;
            let mut offsets = [0_u32; 2];
            for axis in (0..rank).rev() {
                let record = &words[axis * 8..axis * 8 + 8];
                let divisor = Divisor {
                    divisor: record[0],
                    magic: record[1],
                    shift: record[2],
                };
                let quotient = divisor.quotient(rest);
                let coordinate = rest - quotient * record[0];
                rest = quotient;
                for (j, offset) in offsets.iter_mut().enumerate() {
                    *offset += if record[3] & (1 << j) != 0 {
                        words[(record[4 + j] + coordinate) as usize]
                    } else {
                        coordinate * record[4 + j]
                    };
                }
            }
            let want = geometry.offsets(u64::from(index));
            assert_eq!(offsets.map(u64::from).to_vec(), want, "element {index}");
        }
    }

    /// The Conv block's words are at the offsets the generator loads them from.
    #[test]
    fn the_conv_block_is_laid_out_as_the_programs_load_it() {
        let shape = GraphConvShape {
            group: 1,
            kernel: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [2, 2],
            dilations: [1, 1],
        };
        let arguments = ConvArguments::new(
            GraphKernel::ConvDirect,
            0x1000,
            0x2000,
            0x3000,
            Some(0x4000),
            true,
            &[1, 3, 640, 640],
            &[16, 3, 3, 3],
            shape,
        )
        .expect("the stem");
        assert_eq!(arguments.out_dims, [1, 16, 320, 320]);
        let block = arguments.kernarg();
        let word = |at: usize| u32::from_le_bytes(block[at..at + 4].try_into().expect("word"));
        assert_eq!(word(0x20), 3);
        assert_eq!(word(0x30), 16);
        assert_eq!(word(0x40), 2);
        assert_eq!(word(0x50), 320);
        assert_eq!(word(0x54), 320);
        assert_eq!(word(0x60), 400);
        assert_eq!(word(0x6c), 1);
        assert_eq!(word(0x78), 1);
        assert_eq!(word(0x84), GRAPH_CONV_RELU | GRAPH_CONV_BIAS);
        assert_eq!(arguments.workgroups(), 400);
        // The pointwise refuses a 3x3 kernel; the depthwise a dense one.
        assert!(
            ConvArguments::new(
                GraphKernel::ConvPointwise,
                0,
                0,
                0,
                None,
                false,
                &[1, 3, 8, 8],
                &[16, 3, 3, 3],
                shape
            )
            .is_err()
        );
        assert!(
            ConvArguments::new(
                GraphKernel::ConvDepthwise3,
                0,
                0,
                0,
                None,
                false,
                &[1, 3, 8, 8],
                &[16, 3, 3, 3],
                shape
            )
            .is_err()
        );
    }
}

// ---- the tiled Transpose (TF-P02-082 performance slice) -----------------------------------------

/// **Whether a permutation swaps the last two axes and keeps the others in place** (`[.., n − 1, n −
/// 2]`), the one the tiled Transpose runs: the source is then `[B, R, C]` with `B` the product of the
/// leading axes.
#[must_use]
pub(crate) fn swaps_last_two(perm: &[usize]) -> bool {
    let n = perm.len();
    n >= 2
        && perm[n - 1] == n - 2
        && perm[n - 2] == n - 1
        && perm[..n - 2].iter().enumerate().all(|(k, &axis)| axis == k)
}

/// `GraphKernel::TransposeTile`: `[B, R, C]` into `[B, C, R]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TransposeTileArguments {
    dst: u64,
    src: u64,
    rows: u32,
    columns: u32,
    column_tiles: Divisor,
    row_tiles: Divisor,
    batches: u32,
}

impl TransposeTileArguments {
    pub const BYTES: usize = 48;

    /// The source's dimensions (rank two or more) and a permutation that [`swaps_last_two`].
    ///
    /// # Errors
    /// Another permutation, a zero extent, or a count at or past [`GRAPH_ELEMENT_LIMIT`].
    pub fn new(
        dst: u64,
        src: u64,
        dims: &[u64],
        perm: &[usize],
    ) -> Result<Self, GraphArgumentError> {
        if dims.len() != perm.len() || !swaps_last_two(perm) {
            return Err(GraphArgumentError::Shape(
                "the tiled Transpose swaps the last two axes only",
            ));
        }
        let count = element_count(dims)?;
        if count == 0 {
            return Err(GraphArgumentError::Extent("a Transpose of nothing"));
        }
        let n = dims.len();
        let range = "a Transpose extent is zero or past 2^30";
        let (rows, columns) = (dims[n - 2], dims[n - 1]);
        let batches = dims[..n - 2].iter().product::<u64>();
        let tile = u64::from(GRAPH_TRANSPOSE_TILE);
        let (row_tiles, column_tiles) = (rows.div_ceil(tile), columns.div_ceil(tile));
        batches
            .checked_mul(row_tiles)
            .and_then(|w| w.checked_mul(column_tiles))
            .filter(|w| *w < GRAPH_ELEMENT_LIMIT)
            .ok_or(GraphArgumentError::Extent(
                "a Transpose's workgroups are past 2^30",
            ))?;
        Ok(Self {
            dst,
            src,
            rows: positive(rows, range)?,
            columns: positive(columns, range)?,
            column_tiles: Divisor::new(positive(column_tiles, range)?)?,
            row_tiles: Divisor::new(positive(row_tiles, range)?)?,
            batches: positive(batches, range)?,
        })
    }

    #[must_use]
    pub fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; Self::BYTES];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.src);
        put_u32(&mut block, 0x10, self.rows);
        put_u32(&mut block, 0x14, self.columns);
        for (k, word) in self.column_tiles.words().iter().enumerate() {
            put_u32(&mut block, 0x18 + 4 * k, *word);
        }
        for (k, word) in self.row_tiles.words().iter().enumerate() {
            put_u32(&mut block, 0x24 + 4 * k, *word);
        }
        block
    }

    #[must_use]
    pub fn workgroups(&self) -> u32 {
        let [row_tiles, _, _] = self.row_tiles.words();
        let [column_tiles, _, _] = self.column_tiles.words();
        self.batches * row_tiles * column_tiles
    }
}
