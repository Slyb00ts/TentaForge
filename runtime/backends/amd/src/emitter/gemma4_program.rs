// =============================================================================
// File: gemma4_program.rs
// Description: Gemma 4's program list on gfx1201 (ADR-0016 amendment of 2026-12-02, slice 5): the dense engine's products and activation tile it carries, the root-mean-square norm, the GELU-tanh gate (the rotary and the products' tile fused into them), the gathers, the key/value write and the tiled attention, each program's workgroup and argument block, and the argument blocks a caller dispatches Gemma's own with.
// Example: runner.push(Gemma4Kernel::of_dense(dispatch.program)?, dispatch.workgroups, &kernarg)?;
// =============================================================================

//! **The products are the dense engine's** (the amendment's slice 5 row as amended on 2026-12-03): `Q4_0`, `Q6_K`
//! and `F16` planes through `product::matrix_product` over the half-precision activation tile, the dense engine's
//! numerics, held by the engine's bound against the CPU oracle (`tenta_backend_cpu::gemma4_oracle`), solo equal to
//! batch bit for bit and a gfx1201 golden. A token's row is one column of the matrix steps whatever the pass's width.
//!
//! **The block kernels are the card's own** (the amendment's slice 5 row): the norm adds its squares in its own
//! order and roots by `v_sqrt_f32`, the GELU-tanh is binary32 over `v_exp_f32`; a step is held to the CPU's logits
//! within a stated tolerance, and solo to batch bit for bit (every program's row reads its own values alone).
//!
//! **Who dispatches them.** The engine that serves kind 16 (`kernels::gemma4`) and the card checks
//! (`kernels::gemma4_device_tests`).
//!
//! **Bounds.** Every program forms its byte offsets in 32 bits from a 64-bit base; the builders refuse an extent past
//! them before anything is dispatched.

use super::{Emitter, EmitterError, NativeModule};
use crate::kernels::program::Program;

/// One norm's block of arguments, and the blocks one dispatch chains ([`NormArguments::chained`]): a layer's key, value
/// and query head norms.
const NORM_BLOCK_BYTES: usize = 128;
const NORM_BLOCKS: usize = 3;
/// The norm's arguments (its chain's blocks), its workgroup (one segment) and the widest segment it takes.
const NORM_KERNARG_BYTES: u16 = (NORM_BLOCK_BYTES * NORM_BLOCKS) as u16;
/// **The widest row Muse Glimmer's norm takes** (kernel-forge's `NORM_MUSE_WIDEST`): its hidden width.
pub(crate) const MUSE_NORM_WIDEST: usize = 6_656;
/// Threads of a workgroup of Muse Glimmer's gates (kernel-forge's `muse_glimmer::GATE_THREADS`).
pub(crate) const MUSE_GATE_THREADS: u16 = 256;
/// The gates' argument block: three rows, the width, the mode, three strides, the count and its reciprocal.
const MUSE_GATE_KERNARG_BYTES: u16 = 56;
pub(crate) const GEMMA4_NORM_THREADS: u64 = 256;
/// **Gemma 4 31B's FP8 cache** (ADR-0050 amendment of 2026-12-07; kernel-forge's `GEMMA4_FP8_KEY_SCALE` and
/// `GEMMA4_FP8_VALUE_RUN`): the norm stores a key `k` as the E4M3 code of `16 · k` (the attention reads the scores
/// `1/16` of the products), a value as its own code, a head's values in runs of 32 bytes with element `e` of a run at
/// byte `2e` below 16 and `2(e − 16) + 1` from 16.
pub(crate) const GEMMA4_FP8_KEY_SCALE: u32 = 16;
#[cfg_attr(not(test), allow(dead_code))] // (the device tests lay their pools out by it)
pub(crate) const GEMMA4_FP8_VALUE_RUN: u32 = 32;
/// E4M3's largest finite magnitude: the codes clamp to it.
pub(crate) const GEMMA4_FP8_LARGEST: f32 = 448.0;
pub(crate) const GEMMA4_NORM_WIDEST: u64 = 3840;
/// The widest segment the wide norm takes (the 31B's hidden row): its own program, so the norm keeps eleven granules.
pub(crate) const GEMMA4_NORM_WIDE_WIDEST: u64 = 5376;
/// **The head norm's segments a workgroup** (one a wave) and the widest head it takes: heads of 256 and of 512.
pub(crate) const GEMMA4_HEAD_NORM_SEGMENTS: u64 = 8;
pub(crate) const GEMMA4_HEAD_NORM_WIDEST: u64 = 512;
/// **Rows a workgroup of the narrow planes' MXFP4 prompt product answers** ([`Gemma4Kernel::Mxfp4W4a8Rows`], kernel-forge's
/// `mxfp4_w4a8::ROWS_GROUP_ROWS`) and the group segment it declares (`ROWS_SEGMENT_BYTES`).
pub(crate) const GEMMA4_W4A8_ROWS: usize = 112;
pub(crate) const GEMMA4_W4A8_ROWS_SEGMENT: u32 = 14_592;
/// The GELU gate's argument block and workgroup.
const GELU_KERNARG_BYTES: u16 = 56;
pub(crate) const GEMMA4_GELU_THREADS: u64 = 256;
/// The gather's, the scaled sum's and the key/value write's workgroup, and their argument blocks.
pub(crate) const GEMMA4_ELEMENT_THREADS: u64 = 256;
const GATHER_KERNARG_BYTES: u16 = 40;
const SCALE_ADD_KERNARG_BYTES: u16 = 40;
/// The interleave's arguments: two addresses, the steps a row and the mode.
const INTERLEAVE_KERNARG_BYTES: u16 = 32;
/// Threads of the interleave's workgroup (kernel-forge's `INTERLEAVE_THREADS`).
pub(crate) const GEMMA4_INTERLEAVE_THREADS: u64 = 64;
/// Rows a group of the interleaved layout holds (kernel-forge's `INTERLEAVE_GROUP_ROWS`, the resident layout's).
pub(crate) const GEMMA4_INTERLEAVE_GROUP_ROWS: usize = 32;
/// Bytes of one 256-value step of a `Q4_0` row (kernel-forge's `INTERLEAVE_STEP_BYTES`).
pub(crate) const GEMMA4_INTERLEAVE_STEP_BYTES: usize = 144;
/// Halfwords the interleave moves a run on its halfword road (kernel-forge's `INTERLEAVE_HALFWORD_RUN`).
pub(crate) const GEMMA4_INTERLEAVE_HALFWORD_RUN: usize = 15;
/// The interleave's mode word that measures a `BF16` plane (kernel-forge's `INTERLEAVE_MEASURE`).
const GEMMA4_INTERLEAVE_MEASURE: u32 = 2;
/// Bytes of the `BF16` step the measuring mode reads (kernel-forge's `INTERLEAVE_MEASURE_STEP_BYTES`).
pub(crate) const GEMMA4_MEASURE_STEP_BYTES: usize = 512;
/// The interleave's mode word that narrows a `BF16` plane to its half copy in place (kernel-forge's `INTERLEAVE_NARROW`).
const GEMMA4_INTERLEAVE_NARROW: u32 = 3;
/// Where the narrowing mode reads its scale (kernel-forge's `INTERLEAVE_SCALE_ARGUMENT`).
const GEMMA4_INTERLEAVE_SCALE_ARGUMENT: usize = 28;
/// The soft-cap's argument block: the row, the count and the cap's bits.
const SOFT_CAP_KERNARG_BYTES: u16 = 16;
/// The tiled attention's arguments: its seat records, the spread region ([`GEMMA4_SPREAD_REGION_BYTES`]) and its
/// slot's shift ([`tiled_attention_arguments`]).
const TILED_KERNARG_BYTES: u16 = 24;
/// **A slice program's arguments** (ADR-0049 amendment of 2026-12-12): the tiled program's, then the slice, its
/// group's slices as a power of two and the wave's rows at [`GEMMA4_GRID_ARGUMENT`].
const GRID_KERNARG_BYTES: u16 = 32;
/// Where a slice program's three words lie in its arguments (kernel-forge's `GEMMA4_GRID_ARGUMENT`).
pub(crate) const GEMMA4_GRID_ARGUMENT: usize = 20;
/// **One row's entry of the row table** the attention and the key/value write read: the address of its seat's own
/// table row (`u32` block numbers from the seat's first block; a staged seat's is its stage's), its position, and the
/// position the head norm writes its pool row at (the position itself; a sliced group's row among its card's rows,
/// [`gemma4_slice_row_entry`]).
pub(crate) const GEMMA4_ROW_ENTRY_BYTES: usize = 16;

/// The row table's entry of one row (see [`GEMMA4_ROW_ENTRY_BYTES`]).
pub(crate) fn gemma4_row_entry(table_row: u64, position: u32) -> [u8; GEMMA4_ROW_ENTRY_BYTES] {
    let mut entry = [0_u8; GEMMA4_ROW_ENTRY_BYTES];
    entry[..8].copy_from_slice(&table_row.to_le_bytes());
    entry[8..12].copy_from_slice(&position.to_le_bytes());
    entry[12..16].copy_from_slice(&position.to_le_bytes());
    entry
}

/// **A row's entry on card `slice` of a group cut in `slices` sequence slices** (ADR-0049 amendment of 2026-12-12): a
/// table block holds `16 · slices` positions, this card its sixteen rows of slice `slice`'s every block. A row of its
/// slice writes its pool row at block `p / (16 · slices)`, row `p % 16`; any other row's entry names no table row, so
/// the head norm writes nothing of it, while its rotary reads its position as every row's.
pub(crate) fn gemma4_slice_row_entry(
    table_row: u64,
    position: u32,
    (slice, slices): (u32, u32),
) -> [u8; GEMMA4_ROW_ENTRY_BYTES] {
    // the shared map of a card's compact rows (`partition::slice_owns`, `partition::slice_compact_row`)
    let (at, of) = (position as usize, slices as usize);
    let own = tenta_tensor_parallel::partition::slice_owns(at, slice as usize, of);
    let mut entry = gemma4_row_entry(if own { table_row } else { 0 }, position);
    let row = tenta_tensor_parallel::partition::slice_compact_row(at, of) as u32;
    entry[12..16].copy_from_slice(&row.to_le_bytes());
    entry
}

/// **Gemma 4's programs.** The products and the activation tile they read are the dense engine's
/// ([`Self::dense`]): Gemma's runner carries them as its own entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Gemma4Kernel {
    /// The dense engine's lane-major half-precision activation tile (`Program::PrefillHalf`).
    Half,
    /// The dense engine's `Q4_0` products at its four tiles.
    Q40,
    Q40T128,
    /// The first 48 tokens of the 64-token tile: a step of 33 to 48 rows.
    Q40T48,
    Q40T32,
    Q40T16,
    /// The dense engine's `Q4_0` product of a one-row pass (token zero of the sixteen-token tile).
    Q40T1c,
    /// The dense engine's `Q6_K` products at its three tiles: the tied head.
    Q6,
    /// The first 48 tokens of the 64-token tile: a step of 33 to 48 rows.
    Q6T48,
    Q6T32,
    Q6T16,
    /// The dense engine's `Q6_K` product of a one-row pass (token zero of the sixteen-token tile): the head of a
    /// lone decode row.
    Q6T1c,
    /// The dense engine's `F16` products at its three tiles: the per-layer model projection.
    F16,
    F16T32,
    F16T16,
    /// The F16 product at its 128-token tile: the prompt of a release narrowed from BF16.
    F16T128,
    /// The dense engine's flat copy: the rows the head answered, from the card to the host's logits.
    CopyFlat,
    /// The dense engine's greedy, sampled and speculative picks (ADR-0063, ABI 45/46 group 42): a row the head
    /// answered, scanned, drawn or judging a draft's token on the card, only its word and its sixteen-byte record
    /// crossing to the host.
    ArgmaxPick,
    SampledPick,
    SpeculativePick,
    /// The dense engine's chained greedy prologue (ABI 44 group 41): a chained pass's ids from the pass before it.
    ChainIds,
    /// The drafter head's mask (ADR-0016 amendment of 2026-12-16): the words a draft never proposes out of its rows.
    MaskWords,
    Norm,
    GeluGate,
    Gather,
    ScaleAdd,
    AttentionTiledSliding,
    AttentionTiledFull,
    /// The sliding and the full layers' attention over two key heads (E4B), a pool row of 1,024 halves.
    AttentionTiledSlidingKv2,
    AttentionTiledFullKv2,
    /// The 12B's sliding layers' attention (sixteen heads over eight key heads, a window of 1,024) and its full
    /// layers' (sixteen heads over one key head), a pool row of 2,048 halves.
    AttentionTiledSlidingQ16Kv8,
    AttentionTiledFullQ16Kv1,
    /// The norm of segments past [`GEMMA4_NORM_WIDEST`] up to [`GEMMA4_NORM_WIDE_WIDEST`] (the 31B's hidden row): the
    /// norm's program with its lane's values in higher registers.
    NormWide,
    /// **The head norm** (a layer's query, key and value heads, their rotary and their pool write): one wave a head of
    /// 256 or 512 and [`GEMMA4_HEAD_NORM_SEGMENTS`] a workgroup, the norm's bits ([`NormArguments::head_chained`]).
    HeadNorm,
    /// The 31B's sliding layers' attention (thirty-two heads over sixteen key heads, a window of 1,024), a pool row of
    /// 4,096 halves.
    AttentionTiledSlidingQ32Kv16,
    /// **The shares a rank of a pair attends** (ADR-0049 amendment of 2026-12-06), a rank's pool row its widest owning
    /// layer's (`KvRows::of` of the rank's shape): the 31B's full layers' sixteen heads over two key heads (a row of
    /// 2,048, its sliding share the existing [`Self::AttentionTiledSlidingQ16Kv8`]) as a shared walk, each key head's
    /// tiles staged once for its eight query heads (2026-12-08, the per-head walk it replaced), the 12B's eight heads
    /// over four sliding key heads and over its one full key head (a row of 1,024), and E2B's and E4B's four heads over
    /// one key head of either kind (a row of 512).
    AttentionSharedFullQ16Kv2,
    AttentionTiledSlidingQ8Kv4,
    AttentionTiledFullQ8Kv1Row1024,
    AttentionTiledSlidingQ4Kv1,
    AttentionTiledFullQ4Kv1,
    /// The final logit soft-cap of a sampled row (ABI 71, ADR-0016 amendment of 2026-12-02 decision 8):
    /// `tenta_numerics::tenta_soft_cap` in place, before the row's sampled pick.
    SoftCap,
    /// A `Q4_0` plane's rows copied into the interleaved layout, or as they lie (the load's repack of the products'
    /// planes, [`InterleaveArguments`]): loads and stores alone, every bit kept.
    Interleave,
    Q4kInt8Repack,
    /// **A tensor group's exchange** (ADR-0049 amendment of 2026-12-06): the dense engine's elementwise sums of the
    /// partials (the pair's two-operand add, the rank tree's adds) and its list copies of a partial into the peers'
    /// slots (`kernels::group::frame`).
    Elementwise,
    CopyList,
    /// **The merge of a sliced group's records** (ADR-0049 amendment of 2026-12-12): the dense engine's grid merge.
    GridMerge,
    /// **A tensor group's in-kernel handoff** (`tenta_tensor_parallel::flags`): the dense engine's raise and wait over
    /// the group's uncached flags, which ends a segment in place of a handoff and a gate.
    ExchangeFlags,
    /// **AMD's Quark MXFP4 release** (ADR-0012 amendment of 2026-12-07): the dense engine's MXFP4 products at its four
    /// tiles over the resident MXFP4 planes, the in-place MX FP4 quantization of their activation tile (the release's
    /// dynamic activations), the `BF16` products of the tied head and the `BF16` word table's gather.
    Mxfp4,
    /// The first 48 tokens of the 64-token tile: a step of 33 to 48 rows.
    Mxfp4T48,
    Mxfp4T64,
    Mxfp4T16,
    Mxfp4T256,
    MxQuantize,
    Bf16,
    Bf16T32,
    Bf16T16,
    EmbedGatherBf16,
    /// **The FP8 prompt products** (the owner's word of 2026-12-07, ADR-0016 amendment of 2026-12-07): the dense
    /// engine's E4M3 quantization of a prompt pass's activation tile under one `f32` scale a token (its two halves) and
    /// Qwen's W4A8 product over the resident MXFP4 planes (their E8M0 block scales folded into the E4M3 codes).
    ActivationFp8Maximum,
    ActivationFp8,
    Mxfp4W4a8,
    /// The `Q4_0` prompt product on the eight-bit matrix instruction (the QAT release's FP8 prompt mode).
    Q40W4a8,
    /// **An MLX release's affine planes** (the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11):
    /// the dense engine's `mlx-affine` products at their three tiles over the 4- and 8-bit affine resident planes, their
    /// column forms for a one-row pass (the sixteen-token tile's program reading token zero, its bits; the single-token
    /// form reduces in another order), and the affine gather of the word table.
    AffineQ4,
    AffineQ4T32,
    AffineQ4T16,
    AffineQ8,
    AffineQ8T32,
    AffineQ8T16,
    AffineQ4T1c,
    AffineQ8T1c,
    AffineGather,
    /// **An MLX release's FP8 prompt product** (2026-12-11): the 4-bit, 64-group affine planes on the eight-bit matrix
    /// instruction, as `Q4_0`'s [`Self::Q40W4a8`].
    AffineQ4W4a8,
    /// **The 31B's full layers' attention, each key head's tiles shared by its eight query heads**: a workgroup a tile,
    /// key head and unit of the walk, sixteen waves staging each key and value tile once through local memory, the units'
    /// sums folded in a fixed order (2026-12-07: the switch from the per-head program moved no bit of 209 rows).
    AttentionSharedFullQ32Kv4,
    /// **The 31B's sliding layers and its full layers' shared walk over its FP8 cache** (ADR-0050 amendment of
    /// 2026-12-07): the programs above at a pool row of 4,096 bytes, the codes widened to half precision as they are
    /// read; over a cache that holds the same numbers, their bits.
    AttentionTiledSlidingQ32Kv16Fp8,
    AttentionSharedFullQ32Kv4Fp8,
    /// **The 31B's full layers' decode attention over its FP8 cache** (2026-12-07): the per-head program of the full
    /// layers' walk whose tile's sixteen rows are a key head's eight query heads over two tokens, so a decode wave reads
    /// each key and value tile once a key head in a workgroup of the walk's four pairs. Every row's bits are the shared
    /// walk's ([`Self::AttentionSharedFullQ32Kv4Fp8`]), which the backend's permanent test holds; a wave whose widest
    /// seat holds at most [`GEMMA4_HEAD_ROWS_WIDEST`] rows runs it.
    AttentionHeadRowsFullQ32Kv4Fp8,
    /// **The 31B's attention over its FP8 cache on a rank of a pair** (ADR-0049 amendment of 2026-12-07, the group's FP8
    /// cache): the rank's sliding layers' sixteen heads over eight key heads, its full layers' shared walk of sixteen
    /// heads over two, and the head-rows program for a decode or verify wave (every row the shared walk's bits), each
    /// over a pool row of 2,048 bytes; [`Self::AttentionTiledSlidingQ16Kv8`]'s and
    /// [`Self::AttentionSharedFullQ16Kv2`]'s programs reading the codes widened as they are read.
    AttentionTiledSlidingQ16Kv8Fp8,
    AttentionSharedFullQ16Kv2Fp8,
    AttentionHeadRowsFullQ16Kv2Fp8,
    /// **The gated activation's E4M3 quantization** (2026-12-08): the wide half-precision tile and the tokens' maxima the
    /// W4A8 product's gated mode wrote (Gemma's GELU-tanh form) become the down product's E4M3 operand, the codes and
    /// scales `ActivationFp8` writes from the GELU gate's tile, bit for bit.
    HalfFp8,
    /// **The MXFP4 prompt product over a plane too narrow for 128-row workgroups** (2026-12-08): the W4A8 product's
    /// mode 0 at [`GEMMA4_W4A8_ROWS`] rows by 256 tokens a workgroup, the 128-row product's bits (the 31B's 5,376-row
    /// down and output planes fill the card's workgroup processors evenly at 48 workgroups a token tile).
    Mxfp4W4a8Rows,
    /// **The 31B's full layers' decode attention over its FP8 cache, every unit of the walk a workgroup of its own**
    /// (2026-12-08): [`Self::AttentionHeadRowsFullQ32Kv4Fp8`]'s rows, its eight units of the walk eight workgroups of one
    /// pair a key head (four pairs over two workgroups there), so a lone deep decode row walks its keys on four times the
    /// compute units. Each unit publishes its raw sums and the last of a tile's units folds them in the per-head walk's
    /// order: every row the shared walk's bits, which the backend's permanent test holds. A wave runs it by
    /// [`attention_for_rows`].
    AttentionHeadRowsSpreadFullQ32Kv4Fp8,
    /// **The 31B's full layers' shared walk on the eight-bit matrix instruction** (ADR-0016 amendment of 2026-12-10, the
    /// model's FP8 prompt mode "like Qwen"): [`Self::AttentionSharedFullQ32Kv4Fp8`]'s workgroups, walk and fold over
    /// the same cache, the query narrowed to E4M3, both products on `v_wmma_f32_16x16x16_fp8_fp8`, a running maximum
    /// that moves only past eight binades, two staged tiles and one barrier a tile. Lossy: a prompt wave of the FP8
    /// prompt mode runs it ([`attention_for_wave`]); the exact prompt keeps the shared walk.
    AttentionSharedFullQ32Kv4Fp8Products,
    /// **The 31B's full layers' decode attention over its half-precision cache, a tile's rows a key head's query heads**
    /// (2026-12-10): [`Self::AttentionHeadRowsFullQ32Kv4Fp8`]'s program reading the default cache, so a decode or verify
    /// wave reads each key and value tile once a key head where the shared walk ran sixteen waves for one row. Every row
    /// the shared walk's bits, which the backend's permanent test holds. A wave runs it by [`attention_for_rows`].
    AttentionHeadRowsFullQ32Kv4,
    /// **[`Self::AttentionHeadRowsFullQ32Kv4`] with every unit of the walk a workgroup of its own** (2026-12-10): the
    /// half-precision cache's [`Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8`]; every row the shared walk's bits.
    AttentionHeadRowsSpreadFullQ32Kv4,
    /// **E2B's and E4B's full layers' decode attention, a tile's rows a key head's query heads, a row past the depth
    /// walked by the deep walk** (2026-12-11): [`Self::AttentionTiledFull`]'s and [`Self::AttentionTiledFullKv2`]'s
    /// rows, eight query heads over two tokens and four over four a tile, E4B's given [`GEMMA4_DEEP_UNITS`] units from
    /// [`GEMMA4_DEEP_FROM_POSITIONS`] on and E2B's [`GEMMA4_E2B_DEEP_UNITS`] from [`GEMMA4_E2B_DEEP_FROM_POSITIONS`] on
    /// (its own row, 2026-12-11), a row below the depth their bits. A decode or verify word's rows run them, a
    /// prompt word's rows the per-head programs ([`attention_for_wave`]).
    AttentionHeadRowsFullDeep,
    AttentionHeadRowsFullKv2Deep,
    /// **Their per-head form** (2026-12-11): a decode or verify word a seat of which holds more rows than
    /// [`GEMMA4_HEAD_ROWS_WIDEST`]; every row the head-rows programs' bits.
    AttentionTiledFullDeep,
    AttentionTiledFullKv2Deep,
    /// **The head-rows deep programs with every unit of the walk a workgroup of its own** (2026-12-11): a decode word of
    /// at most [`GEMMA4_E_SPREAD_SEATS`] seats, the deepest reaching [`GEMMA4_E_SPREAD_FROM`] positions, walks a key
    /// head's history on each unit's own compute unit; every row the head-rows programs' bits.
    AttentionHeadRowsSpreadFullDeep,
    AttentionHeadRowsSpreadFullKv2Deep,
    /// **The 12B's full layers' decode attention on head rows and the deep walk** (2026-12-11):
    /// [`Self::AttentionTiledFullQ16Kv1`]'s rows, a tile one token of its one key head's sixteen query heads, walked by
    /// E2B's row of the walk rule ([`GEMMA4_E2B_DEEP_UNITS`] units from [`GEMMA4_E2B_DEEP_FROM_POSITIONS`] on: one key
    /// head is few workgroups a seat), a row below the depth its bits; its per-head form for a seat wider than
    /// [`GEMMA4_HEAD_ROWS_WIDEST`] rows and its spread form for few seats deep in their keys, every row the same bits.
    /// A decode or verify word's rows run them, a prompt word's rows the per-head program ([`attention_for_wave`]).
    AttentionHeadRowsFullQ16Kv1Deep,
    AttentionTiledFullQ16Kv1Deep,
    AttentionHeadRowsSpreadFullQ16Kv1Deep,
    /// **A sequence slice of E2B's and the 12B's layers on a tensor group** (ADR-0049 amendment of 2026-12-12,
    /// kernel-forge's `GEMMA4_GRID_ATTENTION_PROGRAMS`): the one-card program of [`Self::slice_base`] over the slice's
    /// own tiles of every seat, its unnormalized records in place of its rows, the slice at
    /// [`GEMMA4_GRID_ARGUMENT`].
    AttentionGridSliding,
    AttentionGridFull,
    AttentionGridSlidingQ16Kv8,
    AttentionGridFullQ16Kv1,
    /// **The slices' decode programs of E2B's and the 12B's full layers** (ADR-0049 amendment of 2026-12-12,
    /// kernel-forge's `GEMMA4_GRID_DECODE_PROGRAMS`): the decode tables' three forms over the slice's own tiles, their
    /// records in place of their rows.
    AttentionGridHeadRowsFullDeep,
    AttentionGridTiledFullDeep,
    AttentionGridHeadRowsSpreadFullDeep,
    AttentionGridHeadRowsFullQ16Kv1Deep,
    AttentionGridTiledFullQ16Kv1Deep,
    AttentionGridHeadRowsSpreadFullQ16Kv1Deep,
    /// **Muse Glimmer's own programs** (ADR-0016 amendment of 2026-12-19, kind 18), run on Gemma's dense road: the
    /// 6,656-wide norm with its second epsilon, the head norm of 128 with its rotary over adjacent pairs, the gates, and
    /// the attention over 2 key heads (sliding and full, one card's and a pair rank's), the sliding walk's with no window
    /// on a full layer.
    /// **Muse Glimmer's `Q4_K` products and gather, the dense engine's** (ADR-0050 amendment of 2026-12-19): the
    /// per-token INT8 quantizer and its four tiles (`tenta_quant::token_int8`), the exact step product over the half tile
    /// at its three tiles, and the embedding gather.
    Q4kInt8Quantize,
    Q4kInt8T32,
    Q4kInt8C32,
    Q4kInt8T64,
    Q4kInt8C64,
    Q4kInt8T128,
    Q4kInt8C128,
    Q4kInt8D16,
    Q4kInt8Compact,
    Q4k,
    Q4kT32,
    Q4kT16,
    EmbedGatherQ4,
    MuseNorm,
    MuseHeadNorm,
    MuseGate,
    MuseAttentionSliding,
    MuseAttentionFull,
    MuseAttentionRankSliding,
    MuseAttentionRankFull,
}

impl Gemma4Kernel {
    pub(crate) const ALL: [Self; 123] = [
        Self::Half,
        Self::Q40,
        Self::Q40T128,
        Self::Q40T48,
        Self::Q40T32,
        Self::Q40T16,
        Self::Q40T1c,
        Self::Q6,
        Self::Q6T48,
        Self::Q6T32,
        Self::Q6T16,
        Self::Q6T1c,
        Self::F16,
        Self::F16T32,
        Self::F16T16,
        Self::F16T128,
        Self::CopyFlat,
        Self::ArgmaxPick,
        Self::SampledPick,
        Self::SpeculativePick,
        Self::ChainIds,
        Self::MaskWords,
        Self::Norm,
        Self::GeluGate,
        Self::Gather,
        Self::ScaleAdd,
        Self::AttentionTiledSliding,
        Self::AttentionTiledFull,
        Self::AttentionTiledSlidingKv2,
        Self::AttentionTiledFullKv2,
        Self::AttentionTiledSlidingQ16Kv8,
        Self::AttentionTiledFullQ16Kv1,
        Self::NormWide,
        Self::HeadNorm,
        Self::AttentionTiledSlidingQ32Kv16,
        Self::AttentionSharedFullQ16Kv2,
        Self::AttentionTiledSlidingQ8Kv4,
        Self::AttentionTiledFullQ8Kv1Row1024,
        Self::AttentionTiledSlidingQ4Kv1,
        Self::AttentionTiledFullQ4Kv1,
        Self::SoftCap,
        Self::Interleave,
        Self::Q4kInt8Repack,
        Self::Elementwise,
        Self::CopyList,
        Self::GridMerge,
        Self::ExchangeFlags,
        Self::Mxfp4,
        Self::Mxfp4T48,
        Self::Mxfp4T64,
        Self::Mxfp4T16,
        Self::Mxfp4T256,
        Self::MxQuantize,
        Self::Bf16,
        Self::Bf16T32,
        Self::Bf16T16,
        Self::EmbedGatherBf16,
        Self::ActivationFp8Maximum,
        Self::ActivationFp8,
        Self::Mxfp4W4a8,
        Self::Q40W4a8,
        Self::AffineQ4,
        Self::AffineQ4T32,
        Self::AffineQ4T16,
        Self::AffineQ8,
        Self::AffineQ8T32,
        Self::AffineQ8T16,
        Self::AffineQ4T1c,
        Self::AffineQ8T1c,
        Self::AffineGather,
        Self::AffineQ4W4a8,
        Self::AttentionSharedFullQ32Kv4,
        Self::AttentionTiledSlidingQ32Kv16Fp8,
        Self::AttentionSharedFullQ32Kv4Fp8,
        Self::AttentionHeadRowsFullQ32Kv4Fp8,
        Self::AttentionTiledSlidingQ16Kv8Fp8,
        Self::AttentionSharedFullQ16Kv2Fp8,
        Self::AttentionHeadRowsFullQ16Kv2Fp8,
        Self::HalfFp8,
        Self::Mxfp4W4a8Rows,
        Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8,
        Self::AttentionSharedFullQ32Kv4Fp8Products,
        Self::AttentionHeadRowsFullQ32Kv4,
        Self::AttentionHeadRowsSpreadFullQ32Kv4,
        Self::AttentionHeadRowsFullDeep,
        Self::AttentionHeadRowsFullKv2Deep,
        Self::AttentionTiledFullDeep,
        Self::AttentionTiledFullKv2Deep,
        Self::AttentionHeadRowsSpreadFullDeep,
        Self::AttentionHeadRowsSpreadFullKv2Deep,
        Self::AttentionHeadRowsFullQ16Kv1Deep,
        Self::AttentionTiledFullQ16Kv1Deep,
        Self::AttentionHeadRowsSpreadFullQ16Kv1Deep,
        Self::AttentionGridSliding,
        Self::AttentionGridFull,
        Self::AttentionGridSlidingQ16Kv8,
        Self::AttentionGridFullQ16Kv1,
        Self::AttentionGridHeadRowsFullDeep,
        Self::AttentionGridTiledFullDeep,
        Self::AttentionGridHeadRowsSpreadFullDeep,
        Self::AttentionGridHeadRowsFullQ16Kv1Deep,
        Self::AttentionGridTiledFullQ16Kv1Deep,
        Self::AttentionGridHeadRowsSpreadFullQ16Kv1Deep,
        Self::Q4kInt8Quantize,
        Self::Q4kInt8T32,
        Self::Q4kInt8C32,
        Self::Q4kInt8T64,
        Self::Q4kInt8C64,
        Self::Q4kInt8T128,
        Self::Q4kInt8C128,
        Self::Q4kInt8D16,
        Self::Q4kInt8Compact,
        Self::Q4k,
        Self::Q4kT32,
        Self::Q4kT16,
        Self::EmbedGatherQ4,
        Self::MuseNorm,
        Self::MuseHeadNorm,
        Self::MuseGate,
        Self::MuseAttentionSliding,
        Self::MuseAttentionFull,
        Self::MuseAttentionRankSliding,
        Self::MuseAttentionRankFull,
    ];

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// **The dense engine's program this entry is**, `None` for Gemma's own.
    pub(crate) const fn dense(self) -> Option<Program> {
        Some(match self {
            Self::Half => Program::PrefillHalf,
            Self::Q40 => Program::Q40GemmF16,
            Self::Q40T128 => Program::Q40GemmF16T128,
            Self::Q40T48 => Program::Q40GemmF16T48,
            Self::Q40T32 => Program::Q40GemmF16T32,
            Self::Q40T16 => Program::Q40GemmF16T16,
            Self::Q40T1c => Program::Q40GemmF16T1c,
            Self::Q6 => Program::Q6GemmF16,
            Self::Q6T48 => Program::Q6GemmF16T48,
            Self::Q6T32 => Program::Q6GemmF16T32,
            Self::Q6T16 => Program::Q6GemmF16T16,
            Self::Q6T1c => Program::Q6GemmF16T1c,
            Self::F16 => Program::F16GemmF16,
            Self::F16T32 => Program::F16GemmF16T32,
            Self::F16T16 => Program::F16GemmF16T16,
            Self::F16T128 => Program::F16GemmF16T128,
            Self::CopyFlat => Program::CopyFlat,
            Self::ArgmaxPick => Program::F32ArgmaxPick,
            Self::SampledPick => Program::F32SampledPick,
            Self::SpeculativePick => Program::F32SpeculativePick,
            Self::ChainIds => Program::ChainIds,
            Self::MaskWords => Program::F32MaskWords,
            Self::Elementwise => Program::Elementwise,
            Self::CopyList => Program::CopyList,
            Self::GridMerge => Program::AttentionGridMerge,
            Self::ExchangeFlags => Program::ExchangeFlags,
            Self::Mxfp4 => Program::Mxfp4GemmF16,
            Self::Mxfp4T48 => Program::Mxfp4GemmF16T48,
            Self::Mxfp4T64 => Program::Mxfp4GemmF16T64,
            Self::Mxfp4T16 => Program::Mxfp4GemmF16T16,
            Self::Mxfp4T256 => Program::Mxfp4GemmF16T256,
            Self::MxQuantize => Program::MxQuantizeHalf,
            Self::Bf16 => Program::Bf16GemmF16,
            Self::Bf16T32 => Program::Bf16GemmF16T32,
            Self::Bf16T16 => Program::Bf16GemmF16T16,
            Self::EmbedGatherBf16 => Program::EmbedGatherBf16,
            Self::ActivationFp8Maximum => Program::MxActivationFp8Maximum,
            Self::ActivationFp8 => Program::MxActivationFp8,
            Self::Mxfp4W4a8 => Program::Mxfp4W4a8T256,
            Self::Q40W4a8 => Program::Q40W4a8T256,
            Self::AffineQ4 => Program::MlxAffineQ4GemmF16,
            Self::AffineQ4T32 => Program::MlxAffineQ4GemmF16T32,
            Self::AffineQ4T16 => Program::MlxAffineQ4GemmF16T16,
            Self::AffineQ8 => Program::MlxAffineQ8GemmF16,
            Self::AffineQ8T32 => Program::MlxAffineQ8GemmF16T32,
            Self::AffineQ8T16 => Program::MlxAffineQ8GemmF16T16,
            Self::AffineQ4T1c => Program::MlxAffineQ4GemmF16T1c,
            Self::AffineQ8T1c => Program::MlxAffineQ8GemmF16T1c,
            Self::AffineGather => Program::MlxAffineGather,
            Self::AffineQ4W4a8 => Program::MlxAffineQ4W4a8T256,
            Self::HalfFp8 => Program::HalfFp8,
            Self::Q4kInt8Quantize => Program::Q4kInt8Quantize,
            Self::Q4kInt8T32 => Program::Q4kInt8T32,
            Self::Q4kInt8C32 => Program::Q4kInt8C32,
            Self::Q4kInt8T64 => Program::Q4kInt8T64,
            Self::Q4kInt8C64 => Program::Q4kInt8C64,
            Self::Q4kInt8T128 => Program::Q4kInt8T128,
            Self::Q4kInt8C128 => Program::Q4kInt8C128,
            Self::Q4kInt8D16 => Program::Q4kInt8D16,
            Self::Q4kInt8Compact => Program::Q4kInt8Compact,
            Self::Q4k => Program::Q4kStepGemmF16,
            Self::Q4kT32 => Program::Q4kStepGemmF16T32,
            Self::Q4kT16 => Program::Q4kStepGemmF16T16,
            Self::EmbedGatherQ4 => Program::EmbedGatherQ4,
            _ => return None,
        })
    }

    /// The entry of the dense engine's `program`, `None` for a program Gemma's runner does not carry.
    pub(crate) fn of_dense(program: Program) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kernel| kernel.dense() == Some(program))
    }

    pub(crate) const fn threads(self) -> u16 {
        if let Some(base) = self.slice_base() {
            return base.threads();
        }
        if let Some(program) = self.dense() {
            return program.threads();
        }
        match self {
            Self::Norm | Self::NormWide | Self::HeadNorm | Self::MuseNorm | Self::MuseHeadNorm => {
                GEMMA4_NORM_THREADS as u16
            }
            Self::MuseGate => MUSE_GATE_THREADS,
            Self::Mxfp4W4a8Rows => 256,
            Self::GeluGate => GEMMA4_GELU_THREADS as u16,
            Self::Gather | Self::ScaleAdd | Self::SoftCap => GEMMA4_ELEMENT_THREADS as u16,
            Self::Interleave => GEMMA4_INTERLEAVE_THREADS as u16,
            Self::Q4kInt8Repack => GEMMA4_INTERLEAVE_THREADS as u16,
            // a wave a head of 256, one wave each of the sliding walk's units; two split a head of 512, a pair of
            // them each of the full walk's pairs (`gemma4_walk_rule`)
            Self::AttentionTiledSliding
            | Self::AttentionTiledSlidingKv2
            | Self::AttentionTiledSlidingQ16Kv8
            | Self::AttentionTiledSlidingQ32Kv16
            | Self::AttentionTiledSlidingQ32Kv16Fp8
            | Self::AttentionTiledSlidingQ16Kv8Fp8
            | Self::AttentionTiledSlidingQ8Kv4
            | Self::AttentionTiledSlidingQ4Kv1
            | Self::MuseAttentionSliding
            | Self::MuseAttentionFull
            | Self::MuseAttentionRankSliding
            | Self::MuseAttentionRankFull => {
                32 * gemma4_walk_rule(GEMMA4_TARGET).sliding_waves as u16
            }
            Self::AttentionTiledFull
            | Self::AttentionTiledFullKv2
            | Self::AttentionHeadRowsFullDeep
            | Self::AttentionHeadRowsFullKv2Deep
            | Self::AttentionTiledFullDeep
            | Self::AttentionTiledFullKv2Deep
            | Self::AttentionHeadRowsFullQ16Kv1Deep
            | Self::AttentionTiledFullQ16Kv1Deep
            | Self::AttentionTiledFullQ16Kv1
            | Self::AttentionTiledFullQ8Kv1Row1024
            | Self::AttentionTiledFullQ4Kv1
            | Self::AttentionHeadRowsFullQ32Kv4Fp8
            | Self::AttentionHeadRowsFullQ32Kv4
            | Self::AttentionHeadRowsFullQ16Kv2Fp8 => {
                64 * gemma4_walk_rule(GEMMA4_TARGET).pairs as u16
            }
            // one pair of the walk
            Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8
            | Self::AttentionHeadRowsSpreadFullQ32Kv4
            | Self::AttentionHeadRowsSpreadFullDeep
            | Self::AttentionHeadRowsSpreadFullKv2Deep
            | Self::AttentionHeadRowsSpreadFullQ16Kv1Deep => 64,
            // a wave each of a key head's query heads' halves
            Self::AttentionSharedFullQ32Kv4
            | Self::AttentionSharedFullQ32Kv4Fp8
            | Self::AttentionSharedFullQ32Kv4Fp8Products
            | Self::AttentionSharedFullQ16Kv2
            | Self::AttentionSharedFullQ16Kv2Fp8 => 512,
            // the dense engine's, answered above
            _ => 0,
        }
    }

    pub(crate) const fn kernarg_bytes(self) -> u16 {
        match self {
            Self::Half => super::PrefillHalfKernelIr::V1.kernarg_bytes,
            Self::Q40 => super::Q40GemmF16KernelIr::V1.kernarg_bytes,
            Self::Q40T128 => super::Q40GemmF16T128KernelIr::V1.kernarg_bytes,
            Self::Q40T48 => super::Q40GemmF16T48KernelIr::V1.kernarg_bytes,
            Self::Q40T32 => super::Q40GemmF16T32KernelIr::V1.kernarg_bytes,
            Self::Q40T16 => super::Q40GemmF16T16KernelIr::V1.kernarg_bytes,
            Self::Q40T1c => super::Q40GemmF16T1cKernelIr::V1.kernarg_bytes,
            Self::Q6 => super::Q6GemmF16KernelIr::V1.kernarg_bytes,
            Self::Q6T48 => super::Q6GemmF16T48KernelIr::V1.kernarg_bytes,
            Self::Q6T32 => super::Q6GemmF16T32KernelIr::V1.kernarg_bytes,
            Self::Q6T16 => super::Q6GemmF16T16KernelIr::V1.kernarg_bytes,
            Self::Q6T1c => super::Q6GemmF16T1cKernelIr::V1.kernarg_bytes,
            Self::F16 => super::F16GemmF16KernelIr::V1.kernarg_bytes,
            Self::F16T32 => super::F16GemmF16T32KernelIr::V1.kernarg_bytes,
            Self::F16T16 => super::F16GemmF16T16KernelIr::V1.kernarg_bytes,
            Self::F16T128 => super::F16GemmF16T128KernelIr::V1.kernarg_bytes,
            Self::CopyFlat => super::CopyFlatKernelIr::V1.kernarg_bytes,
            Self::ArgmaxPick => super::ArgmaxPickKernelIr::V1.kernarg_bytes,
            Self::SampledPick => super::SampledPickKernelIr::V1.kernarg_bytes,
            Self::SpeculativePick => super::SpeculativePickKernelIr::V1.kernarg_bytes,
            Self::ChainIds => super::ChainIdsKernelIr::V1.kernarg_bytes,
            Self::MaskWords => super::MaskWordsKernelIr::V1.kernarg_bytes,
            Self::Elementwise => super::ElementwiseKernelIr::V1.kernarg_bytes,
            Self::CopyList => super::CopyListKernelIr::V1.kernarg_bytes,
            Self::GridMerge => super::AttentionGridMergeKernelIr::V1.kernarg_bytes,
            Self::ExchangeFlags => super::ExchangeFlagsKernelIr::V1.kernarg_bytes,
            Self::Mxfp4 => super::Mxfp4GemmF16KernelIr::V1.kernarg_bytes,
            Self::Mxfp4T48 => super::Mxfp4GemmF16T48KernelIr::V1.kernarg_bytes,
            Self::Mxfp4T64 => super::Mxfp4GemmF16T64KernelIr::V1.kernarg_bytes,
            Self::Mxfp4T16 => super::Mxfp4GemmF16T16KernelIr::V1.kernarg_bytes,
            Self::Mxfp4T256 => super::Mxfp4GemmF16T256KernelIr::V1.kernarg_bytes,
            Self::MxQuantize => super::MxQuantizeHalfKernelIr::V1.kernarg_bytes,
            Self::Bf16 => super::Bf16GemmF16KernelIr::V1.kernarg_bytes,
            Self::Bf16T32 => super::Bf16GemmF16T32KernelIr::V1.kernarg_bytes,
            Self::Bf16T16 => super::Bf16GemmF16T16KernelIr::V1.kernarg_bytes,
            Self::EmbedGatherBf16 => super::EmbedGatherBf16KernelIr::V1.kernarg_bytes,
            Self::ActivationFp8Maximum => super::MxActivationFp8MaximumKernelIr::V1.kernarg_bytes,
            Self::ActivationFp8 => super::MxActivationFp8KernelIr::V1.kernarg_bytes,
            // (the 128-row product's argument block)
            Self::Mxfp4W4a8 | Self::Mxfp4W4a8Rows => super::Mxfp4W4a8T256KernelIr::V1.kernarg_bytes,
            Self::Q40W4a8 => super::Q40W4a8T256KernelIr::V1.kernarg_bytes,
            Self::AffineQ4
            | Self::AffineQ4T32
            | Self::AffineQ4T16
            | Self::AffineQ8
            | Self::AffineQ8T32
            | Self::AffineQ8T16
            | Self::AffineQ4T1c
            | Self::AffineQ8T1c => super::MlxAffineKernelIr::GEMM_KERNARG_BYTES,
            Self::AffineGather => super::MlxAffineKernelIr::GATHER_KERNARG_BYTES,
            Self::AffineQ4W4a8 => super::MlxAffineQ4W4a8T256KernelIr::V1.kernarg_bytes,
            Self::HalfFp8 => super::HalfFp8KernelIr::V1.kernarg_bytes,
            Self::Q4kInt8Quantize => super::object::Q4K_INT8_QUANTIZE_KERNARG_BYTES,
            Self::Q4kInt8T32
            | Self::Q4kInt8C32
            | Self::Q4kInt8T64
            | Self::Q4kInt8C64
            | Self::Q4kInt8T128
            | Self::Q4kInt8C128
            | Self::Q4kInt8D16
            | Self::Q4kInt8Compact => super::object::Q4K_INT8_KERNARG_BYTES,
            Self::Q4k | Self::Q4kT32 | Self::Q4kT16 => {
                super::MlxAffineKernelIr::Q4K_STEP_KERNARG_BYTES
            }
            Self::EmbedGatherQ4 => super::EmbedGatherQ4KernelIr::V1.kernarg_bytes,
            Self::Norm | Self::NormWide | Self::HeadNorm | Self::MuseNorm | Self::MuseHeadNorm => {
                NORM_KERNARG_BYTES
            }
            Self::MuseGate => MUSE_GATE_KERNARG_BYTES,
            Self::MuseAttentionSliding
            | Self::MuseAttentionFull
            | Self::MuseAttentionRankSliding
            | Self::MuseAttentionRankFull => TILED_KERNARG_BYTES,
            Self::GeluGate => GELU_KERNARG_BYTES,
            Self::Gather => GATHER_KERNARG_BYTES,
            Self::ScaleAdd => SCALE_ADD_KERNARG_BYTES,
            Self::SoftCap => SOFT_CAP_KERNARG_BYTES,
            Self::Interleave => INTERLEAVE_KERNARG_BYTES,
            Self::Q4kInt8Repack => INTERLEAVE_KERNARG_BYTES,
            Self::AttentionTiledSliding
            | Self::AttentionTiledFull
            | Self::AttentionTiledSlidingKv2
            | Self::AttentionTiledFullKv2
            | Self::AttentionTiledSlidingQ16Kv8
            | Self::AttentionTiledFullQ16Kv1
            | Self::AttentionTiledSlidingQ32Kv16
            | Self::AttentionSharedFullQ16Kv2
            | Self::AttentionTiledSlidingQ8Kv4
            | Self::AttentionTiledFullQ8Kv1Row1024
            | Self::AttentionTiledSlidingQ4Kv1
            | Self::AttentionTiledFullQ4Kv1
            | Self::AttentionSharedFullQ32Kv4
            | Self::AttentionTiledSlidingQ32Kv16Fp8
            | Self::AttentionSharedFullQ32Kv4Fp8
            | Self::AttentionHeadRowsFullQ32Kv4Fp8
            | Self::AttentionTiledSlidingQ16Kv8Fp8
            | Self::AttentionSharedFullQ16Kv2Fp8
            | Self::AttentionHeadRowsFullQ16Kv2Fp8
            | Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8
            | Self::AttentionSharedFullQ32Kv4Fp8Products
            | Self::AttentionHeadRowsFullQ32Kv4
            | Self::AttentionHeadRowsSpreadFullQ32Kv4
            | Self::AttentionHeadRowsFullDeep
            | Self::AttentionHeadRowsFullKv2Deep
            | Self::AttentionTiledFullDeep
            | Self::AttentionTiledFullKv2Deep
            | Self::AttentionHeadRowsSpreadFullDeep
            | Self::AttentionHeadRowsSpreadFullKv2Deep
            | Self::AttentionHeadRowsFullQ16Kv1Deep
            | Self::AttentionTiledFullQ16Kv1Deep
            | Self::AttentionHeadRowsSpreadFullQ16Kv1Deep => TILED_KERNARG_BYTES,
            Self::AttentionGridSliding
            | Self::AttentionGridFull
            | Self::AttentionGridSlidingQ16Kv8
            | Self::AttentionGridFullQ16Kv1
            | Self::AttentionGridHeadRowsFullDeep
            | Self::AttentionGridTiledFullDeep
            | Self::AttentionGridHeadRowsSpreadFullDeep
            | Self::AttentionGridHeadRowsFullQ16Kv1Deep
            | Self::AttentionGridTiledFullQ16Kv1Deep
            | Self::AttentionGridHeadRowsSpreadFullQ16Kv1Deep => GRID_KERNARG_BYTES,
        }
    }

    /// The norm's eight wave sums and the segment it passes to the tile, and the attention's query head, tile weights
    /// and wave folds; no other program of the list holds local memory.
    pub(crate) const fn group_segment(self) -> u32 {
        if let Some(base) = self.slice_base() {
            return base.group_segment();
        }
        if let Some(program) = self.dense() {
            return program.group_segment();
        }
        match self {
            // (the sums, the tile's values, then the eight waves' largest magnitudes of the FP8 codes)
            Self::Norm => 64 + 4 * GEMMA4_NORM_WIDEST as u32 + 32,
            Self::NormWide => 64 + 4 * GEMMA4_NORM_WIDE_WIDEST as u32 + 32,
            Self::MuseNorm => 64 + 4 * MUSE_NORM_WIDEST as u32 + 32,
            // a workgroup's values on their way to the tile
            Self::GeluGate => 4 * GEMMA4_GELU_THREADS as u32,
            // two slab buffers of the workgroup's seven row tiles, then the fold table
            Self::Mxfp4W4a8Rows => GEMMA4_W4A8_ROWS_SEGMENT,
            // the walk's exchange of partial scores, then the fold, in the same bytes
            Self::AttentionTiledFull
            | Self::AttentionTiledFullKv2
            | Self::AttentionHeadRowsFullDeep
            | Self::AttentionHeadRowsFullKv2Deep
            | Self::AttentionTiledFullDeep
            | Self::AttentionTiledFullKv2Deep
            | Self::AttentionHeadRowsFullQ16Kv1Deep
            | Self::AttentionTiledFullQ16Kv1Deep
            | Self::AttentionTiledFullQ16Kv1
            | Self::AttentionTiledFullQ8Kv1Row1024
            | Self::AttentionTiledFullQ4Kv1
            | Self::AttentionHeadRowsFullQ32Kv4Fp8
            | Self::AttentionHeadRowsFullQ32Kv4
            | Self::AttentionHeadRowsFullQ16Kv2Fp8 => GEMMA4_FULL_GROUP_SEGMENT,
            // one pair's exchange of partial scores: its units fold through the spread region
            Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8
            | Self::AttentionHeadRowsSpreadFullQ32Kv4
            | Self::AttentionHeadRowsSpreadFullDeep
            | Self::AttentionHeadRowsSpreadFullKv2Deep
            | Self::AttentionHeadRowsSpreadFullQ16Kv1Deep => GEMMA4_EXCHANGE_SEGMENT,
            // the exchange of partial scores, then one staged tile of keys and values
            Self::AttentionSharedFullQ32Kv4
            | Self::AttentionSharedFullQ32Kv4Fp8
            | Self::AttentionSharedFullQ16Kv2
            | Self::AttentionSharedFullQ16Kv2Fp8 => GEMMA4_SHARED_GROUP_SEGMENT,
            // two exchanges of partial scores and two staged tiles of E4M3 keys and values
            Self::AttentionSharedFullQ32Kv4Fp8Products => GEMMA4_PRODUCTS_GROUP_SEGMENT,
            // the sliding walk's fold
            Self::AttentionTiledSliding
            | Self::AttentionTiledSlidingKv2
            | Self::AttentionTiledSlidingQ16Kv8
            | Self::AttentionTiledSlidingQ32Kv16
            | Self::AttentionTiledSlidingQ32Kv16Fp8
            | Self::AttentionTiledSlidingQ16Kv8Fp8
            | Self::AttentionTiledSlidingQ8Kv4
            | Self::AttentionTiledSlidingQ4Kv1
            | Self::MuseAttentionSliding
            | Self::MuseAttentionFull
            | Self::MuseAttentionRankSliding
            | Self::MuseAttentionRankFull => GEMMA4_SLIDING_GROUP_SEGMENT,
            _ => 0,
        }
    }

    /// The canonical 24-byte source record its manifest hashes.
    pub(super) fn source_ir(self) -> [u8; 24] {
        let name: &[u8] = match self {
            Self::Norm => b"tf.gemma4.norm",
            Self::NormWide => b"tf.gemma4.norm_wide",
            Self::HeadNorm => b"tf.gemma4.head_norm",
            Self::Mxfp4W4a8Rows => b"tf.gemma4.w4a8_r112",
            Self::GeluGate => b"tf.gemma4.gelu",
            Self::Gather => b"tf.gemma4.gather",
            Self::ScaleAdd => b"tf.gemma4.scale_add",
            Self::SoftCap => b"tf.gemma4.soft_cap",
            Self::Interleave => b"tf.gemma4.interleave",
            Self::Q4kInt8Repack => b"tf.q4k.int8.repack",
            Self::AttentionGridSliding => b"tf.gemma4.att_gslide",
            Self::AttentionTiledSliding => b"tf.gemma4.att_slide",
            Self::AttentionGridFull => b"tf.gemma4.att_gfull",
            Self::AttentionTiledFull => b"tf.gemma4.att_full",
            Self::AttentionTiledSlidingKv2 => b"tf.gemma4.att_slide2",
            Self::AttentionTiledFullKv2 => b"tf.gemma4.att_full2",
            Self::AttentionGridSlidingQ16Kv8 => b"tf.gemma4.att_gs16k8",
            Self::AttentionTiledSlidingQ16Kv8 => b"tf.gemma4.att_s16k8",
            Self::AttentionGridFullQ16Kv1 => b"tf.gemma4.att_gf16k1",
            Self::AttentionGridHeadRowsFullDeep => b"tf.gemma4.ag_hrfd",
            Self::AttentionGridTiledFullDeep => b"tf.gemma4.ag_tfd",
            Self::AttentionGridHeadRowsSpreadFullDeep => b"tf.gemma4.ag_hrsfd",
            Self::AttentionGridHeadRowsFullQ16Kv1Deep => b"tf.gemma4.ag_hr16k1d",
            Self::AttentionGridTiledFullQ16Kv1Deep => b"tf.gemma4.ag_tf16k1d",
            Self::AttentionGridHeadRowsSpreadFullQ16Kv1Deep => b"tf.gemma4.ag_hrs16k1d",
            Self::AttentionTiledFullQ16Kv1 => b"tf.gemma4.att_f16k1",
            Self::AttentionTiledSlidingQ32Kv16 => b"tf.gemma4.att_s32k16",
            Self::AttentionSharedFullQ16Kv2 => b"tf.gemma4.att_sf16k2",
            Self::AttentionTiledSlidingQ8Kv4 => b"tf.gemma4.att_s8k4",
            Self::AttentionTiledFullQ8Kv1Row1024 => b"tf.gemma4.att_f8k1r",
            Self::AttentionTiledSlidingQ4Kv1 => b"tf.gemma4.att_s4k1",
            Self::AttentionTiledFullQ4Kv1 => b"tf.gemma4.att_f4k1",
            Self::AttentionSharedFullQ32Kv4 => b"tf.gemma4.att_sf32k4",
            Self::AttentionTiledSlidingQ32Kv16Fp8 => b"tf.gemma4.as32k16e4",
            Self::AttentionSharedFullQ32Kv4Fp8 => b"tf.gemma4.asf32k4e4",
            Self::AttentionSharedFullQ32Kv4Fp8Products => b"tf.gemma4.asf32k4p8",
            Self::AttentionHeadRowsFullQ32Kv4Fp8 => b"tf.gemma4.ahr32k4e4",
            Self::AttentionTiledSlidingQ16Kv8Fp8 => b"tf.gemma4.as16k8e4",
            Self::AttentionSharedFullQ16Kv2Fp8 => b"tf.gemma4.asf16k2e4",
            Self::AttentionHeadRowsFullQ16Kv2Fp8 => b"tf.gemma4.ahr16k2e4",
            Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8 => b"tf.gemma4.ahs32k4e4",
            Self::AttentionHeadRowsFullQ32Kv4 => b"tf.gemma4.ahr32k4hf",
            Self::AttentionHeadRowsSpreadFullQ32Kv4 => b"tf.gemma4.ahs32k4hf",
            Self::AttentionHeadRowsFullDeep => b"tf.gemma4.ahr8k1dp",
            Self::AttentionHeadRowsFullKv2Deep => b"tf.gemma4.ahr8k2dp",
            Self::AttentionTiledFullDeep => b"tf.gemma4.att_fulldp",
            Self::AttentionTiledFullKv2Deep => b"tf.gemma4.att_full2d",
            Self::AttentionHeadRowsSpreadFullDeep => b"tf.gemma4.ahs8k1dp",
            Self::AttentionHeadRowsSpreadFullKv2Deep => b"tf.gemma4.ahs8k2dp",
            Self::AttentionHeadRowsFullQ16Kv1Deep => b"tf.gemma4.ahr16k1dp",
            Self::AttentionTiledFullQ16Kv1Deep => b"tf.gemma4.att_f16k1dp",
            Self::AttentionHeadRowsSpreadFullQ16Kv1Deep => b"tf.gemma4.ahs16k1dp",
            Self::MuseNorm => b"tf.muse.norm",
            Self::MuseHeadNorm => b"tf.muse.head_norm",
            Self::MuseGate => b"tf.muse.gate",
            Self::MuseAttentionSliding => b"tf.muse.att_slide",
            Self::MuseAttentionFull => b"tf.muse.att_full",
            Self::MuseAttentionRankSliding => b"tf.muse.att_rslide",
            Self::MuseAttentionRankFull => b"tf.muse.att_rfull",
            _ => unreachable!("a dense program's record is its own module's"),
        };
        let mut bytes = [0_u8; 24];
        bytes[..name.len()].copy_from_slice(name);
        bytes[20..22].copy_from_slice(&self.threads().to_le_bytes());
        bytes[22..24].copy_from_slice(&self.kernarg_bytes().to_le_bytes());
        bytes
    }

    /// Emits its code object.
    ///
    /// # Errors
    /// The emitter's own refusal; none is expected for a closed program.
    pub(crate) fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        if let Some(program) = self.dense() {
            return program.build(emitter);
        }
        match self {
            Self::Norm => emitter.emit_gemma4_norm(),
            Self::NormWide => emitter.emit_gemma4_norm_wide(),
            Self::HeadNorm => emitter.emit_gemma4_head_norm(),
            Self::MuseNorm => emitter.emit_muse_glimmer_norm(),
            Self::MuseHeadNorm => emitter.emit_muse_glimmer_head_norm(),
            Self::MuseGate => emitter.emit_muse_glimmer_gate(),
            Self::MuseAttentionSliding => emitter.emit_muse_glimmer_attention_sliding(),
            Self::MuseAttentionFull => emitter.emit_muse_glimmer_attention_full(),
            Self::MuseAttentionRankSliding => emitter.emit_muse_glimmer_attention_rank_sliding(),
            Self::MuseAttentionRankFull => emitter.emit_muse_glimmer_attention_rank_full(),
            Self::Mxfp4W4a8Rows => emitter.emit_gemma4_mxfp4_w4a8_rows(),
            Self::GeluGate => emitter.emit_gemma4_gelu_gate(),
            Self::Gather => emitter.emit_gemma4_gather(),
            Self::ScaleAdd => emitter.emit_gemma4_scale_add(),
            Self::SoftCap => emitter.emit_gemma4_soft_cap(),
            Self::Interleave => emitter.emit_gemma4_interleave(),
            Self::Q4kInt8Repack => emitter.emit_q4k_int8_repack(),
            Self::AttentionGridSliding => emitter.emit_gemma4_attention_grid_sliding(),
            Self::AttentionGridFull => emitter.emit_gemma4_attention_grid_full(),
            Self::AttentionGridSlidingQ16Kv8 => {
                emitter.emit_gemma4_attention_grid_sliding_q16_kv8()
            }
            Self::AttentionGridFullQ16Kv1 => emitter.emit_gemma4_attention_grid_full_q16_kv1(),
            Self::AttentionGridHeadRowsFullDeep => {
                emitter.emit_gemma4_attention_grid_head_rows_full_deep()
            }
            Self::AttentionGridTiledFullDeep => {
                emitter.emit_gemma4_attention_grid_tiled_full_deep()
            }
            Self::AttentionGridHeadRowsSpreadFullDeep => {
                emitter.emit_gemma4_attention_grid_head_rows_spread_full_deep()
            }
            Self::AttentionGridHeadRowsFullQ16Kv1Deep => {
                emitter.emit_gemma4_attention_grid_head_rows_full_q16_kv1_deep()
            }
            Self::AttentionGridTiledFullQ16Kv1Deep => {
                emitter.emit_gemma4_attention_grid_tiled_full_q16_kv1_deep()
            }
            Self::AttentionGridHeadRowsSpreadFullQ16Kv1Deep => {
                emitter.emit_gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep()
            }
            Self::AttentionTiledSliding => emitter.emit_gemma4_attention_tiled_sliding(),
            Self::AttentionTiledFull => emitter.emit_gemma4_attention_tiled_full(),
            Self::AttentionTiledSlidingKv2 => emitter.emit_gemma4_attention_tiled_sliding_kv2(),
            Self::AttentionTiledFullKv2 => emitter.emit_gemma4_attention_tiled_full_kv2(),
            Self::AttentionTiledSlidingQ16Kv8 => {
                emitter.emit_gemma4_attention_tiled_sliding_q16_kv8()
            }
            Self::AttentionTiledFullQ16Kv1 => emitter.emit_gemma4_attention_tiled_full_q16_kv1(),
            Self::AttentionTiledSlidingQ32Kv16 => {
                emitter.emit_gemma4_attention_tiled_sliding_q32_kv16()
            }
            Self::AttentionSharedFullQ16Kv2 => emitter.emit_gemma4_attention_shared_full_q16_kv2(),
            Self::AttentionTiledSlidingQ8Kv4 => {
                emitter.emit_gemma4_attention_tiled_sliding_q8_kv4()
            }
            Self::AttentionTiledFullQ8Kv1Row1024 => {
                emitter.emit_gemma4_attention_tiled_full_q8_kv1_row1024()
            }
            Self::AttentionTiledSlidingQ4Kv1 => {
                emitter.emit_gemma4_attention_tiled_sliding_q4_kv1()
            }
            Self::AttentionTiledFullQ4Kv1 => emitter.emit_gemma4_attention_tiled_full_q4_kv1(),
            Self::AttentionSharedFullQ32Kv4 => emitter.emit_gemma4_attention_shared_full_q32_kv4(),
            Self::AttentionTiledSlidingQ32Kv16Fp8 => {
                emitter.emit_gemma4_attention_tiled_sliding_q32_kv16_fp8()
            }
            Self::AttentionSharedFullQ32Kv4Fp8 => {
                emitter.emit_gemma4_attention_shared_full_q32_kv4_fp8()
            }
            Self::AttentionSharedFullQ32Kv4Fp8Products => {
                emitter.emit_gemma4_attention_shared_full_q32_kv4_fp8_products()
            }
            Self::AttentionHeadRowsFullQ32Kv4Fp8 => {
                emitter.emit_gemma4_attention_head_rows_full_q32_kv4_fp8()
            }
            Self::AttentionTiledSlidingQ16Kv8Fp8 => {
                emitter.emit_gemma4_attention_tiled_sliding_q16_kv8_fp8()
            }
            Self::AttentionSharedFullQ16Kv2Fp8 => {
                emitter.emit_gemma4_attention_shared_full_q16_kv2_fp8()
            }
            Self::AttentionHeadRowsFullQ16Kv2Fp8 => {
                emitter.emit_gemma4_attention_head_rows_full_q16_kv2_fp8()
            }
            Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8 => {
                emitter.emit_gemma4_attention_head_rows_spread_full_q32_kv4_fp8()
            }
            Self::AttentionHeadRowsFullQ32Kv4 => {
                emitter.emit_gemma4_attention_head_rows_full_q32_kv4()
            }
            Self::AttentionHeadRowsSpreadFullQ32Kv4 => {
                emitter.emit_gemma4_attention_head_rows_spread_full_q32_kv4()
            }
            Self::AttentionHeadRowsFullDeep => emitter.emit_gemma4_attention_head_rows_full_deep(),
            Self::AttentionTiledFullDeep => emitter.emit_gemma4_attention_tiled_full_deep(),
            Self::AttentionTiledFullKv2Deep => emitter.emit_gemma4_attention_tiled_full_kv2_deep(),
            Self::AttentionHeadRowsFullKv2Deep => {
                emitter.emit_gemma4_attention_head_rows_full_kv2_deep()
            }
            Self::AttentionHeadRowsSpreadFullDeep => {
                emitter.emit_gemma4_attention_head_rows_spread_full_deep()
            }
            Self::AttentionHeadRowsSpreadFullKv2Deep => {
                emitter.emit_gemma4_attention_head_rows_spread_full_kv2_deep()
            }
            Self::AttentionHeadRowsFullQ16Kv1Deep => {
                emitter.emit_gemma4_attention_head_rows_full_q16_kv1_deep()
            }
            Self::AttentionTiledFullQ16Kv1Deep => {
                emitter.emit_gemma4_attention_tiled_full_q16_kv1_deep()
            }
            Self::AttentionHeadRowsSpreadFullQ16Kv1Deep => {
                emitter.emit_gemma4_attention_head_rows_spread_full_q16_kv1_deep()
            }
            _ => unreachable!("a dense program is built above"),
        }
    }
}

/// A Gemma 4 argument refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4ArgumentError(pub &'static str);

fn put_u64(block: &mut [u8], at: usize, value: u64) {
    block[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(block: &mut [u8], at: usize, value: u32) {
    block[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn below_offsets(bytes: u64, what: &'static str) -> Result<(), Gemma4ArgumentError> {
    if bytes >= 1 << 32 {
        return Err(Gemma4ArgumentError(what));
    }
    Ok(())
}

fn size(value: u64) -> Result<u32, Gemma4ArgumentError> {
    u32::try_from(value).map_err(|_| Gemma4ArgumentError("a Gemma 4 size past 32 bits"))
}

/// **One norm's arguments**: `segments` segments of `width` values, each `(x · r) · w` (or `x · r` without a weight),
/// written into `out` or added into it, then multiplied by the scale at `scale` where one is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NormArguments {
    out: u64,
    x: u64,
    weight: u64,
    scale: u64,
    segments: u32,
    width: u32,
    epsilon_bits: u32,
    add: bool,
    tile: u64,
    /// The tile's halves MXFP4-quantized (flag bit 7), the W4A4 activation of the product that reads it.
    tile_mx: bool,
    /// **The FP8 prompt's codes and token scales of the tile** (flag bit 8, at the rotary's `0x50` and `0x60`), where
    /// asked ([`NormArguments::quantizing_codes`]).
    codes: Option<(u64, u64)>,
    /// The second norm's weight (or 0) and output, where one is asked.
    then: Option<(u64, u64)>,
    /// The rotary's angle table (a row a position), `log2` of the segments a row and the row table, where one is
    /// asked.
    rotary: Option<(u64, u32, u64)>,
    /// The paged pool the stored segments are also written into, its row's bytes, the place's element offset, `log2`
    /// of the segments a row and the row table, where asked.
    pool: Option<(u64, u32, u32, u32, u64, u32)>,
    /// The input's segments a row, where its rows carry other segments too (0: back to back).
    input_row: u32,
    /// **The pair's received partial and its forms** (flag bit 9, in the next block's words): the input is this card's
    /// partial and each value the norm reads is `own + received` ([`NormArguments::folding`]).
    fold: Option<(u64, u32)>,
    /// **Which program's norm this is**: Gemma 4's, or one of Muse Glimmer's two ([`NormForm`]).
    form: NormForm,
    /// `log2` of the heads a row of a head norm with no rotary and no pool ([`Self::heads_a_row`]: Muse Glimmer's full
    /// layers' query heads, which rotate nothing).
    row_heads: Option<u32>,
}

/// **The program a norm's arguments run** (ADR-0016 amendment of 2026-12-19, kind 18): Gemma 4's norms, Muse Glimmer's
/// row norm (its 6,656-wide rows, the second norm's own epsilon at `0x7c`: the post norms' `1e-8` before the next
/// pre-norm's `1e-5`), or Muse Glimmer's head norm (a head of 128, a wave a head; `plain` the value head, flag bit 11:
/// stored and pooled as it is, no norm).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NormForm {
    Gemma,
    MuseRow { second_epsilon_bits: u32 },
    MuseHead { plain: bool },
}

/// The widest row Muse Glimmer's row norm takes, as the arguments count it.
const MUSE_ROW_NORM_WIDEST: u64 = MUSE_NORM_WIDEST as u64;
/// **Muse Glimmer's head width**, the only segment its head norm takes.
pub(crate) const MUSE_HEAD_WIDTH: u64 = 128;
/// Heads of Muse Glimmer's head norm a workgroup (kernel-forge's `muse_glimmer::HEAD_NORM_SEGMENTS`).
const MUSE_HEAD_NORM_SEGMENTS: u32 = 8;
/// **Muse Glimmer 1.5 30B's sliding window** (`muse-glimmer.attention.sliding_window`): the one its sliding programs walk.
pub(crate) const MUSE_SLIDING_WINDOW: u32 = 2048;

impl NormArguments {
    /// **The program these arguments run**: the norm up to [`GEMMA4_NORM_WIDEST`], the wide norm past it.
    pub(crate) const fn kernel(&self) -> Gemma4Kernel {
        match self.form {
            NormForm::MuseRow { .. } => return Gemma4Kernel::MuseNorm,
            NormForm::MuseHead { .. } => return Gemma4Kernel::MuseHeadNorm,
            NormForm::Gemma => {}
        }
        if self.width as u64 > GEMMA4_NORM_WIDEST {
            Gemma4Kernel::NormWide
        } else {
            Gemma4Kernel::Norm
        }
    }

    /// # Errors
    /// No segment, a width that is not a multiple of 256 up to [`GEMMA4_NORM_WIDE_WIDEST`], or rows past 32-bit
    /// offsets.
    pub(crate) fn new(
        out: u64,
        x: u64,
        weight: Option<u64>,
        segments: u64,
        width: u64,
        epsilon: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        if segments == 0
            || width == 0
            || !width.is_multiple_of(GEMMA4_NORM_THREADS)
            || width > GEMMA4_NORM_WIDE_WIDEST
        {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm of no segment or of a width not a multiple of 256 up to 5376",
            ));
        }
        below_offsets(
            segments * width * 4,
            "a Gemma 4 norm's rows past 32-bit offsets",
        )?;
        Ok(Self {
            out,
            x,
            weight: weight.unwrap_or(0),
            scale: 0,
            segments: size(segments)?,
            width: size(width)?,
            epsilon_bits: epsilon.to_bits(),
            add: false,
            tile: 0,
            tile_mx: false,
            codes: None,
            then: None,
            rotary: None,
            pool: None,
            input_row: 0,
            fold: None,
            form: NormForm::Gemma,
            row_heads: None,
        })
    }

    /// **Muse Glimmer's row norm** (`x` of `segments` rows of `width` values, a multiple of 256 up to its hidden width):
    /// [`Self::new`]'s, run by [`Gemma4Kernel::MuseNorm`], the second norm's epsilon `epsilon` until
    /// [`Self::second_epsilon`] names another.
    ///
    /// # Errors
    /// [`Self::new`]'s, at Muse Glimmer's widest row.
    pub(crate) fn muse_row(
        out: u64,
        x: u64,
        weight: Option<u64>,
        segments: u64,
        width: u64,
        epsilon: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        if width == 0 || !width.is_multiple_of(GEMMA4_NORM_THREADS) || width > MUSE_ROW_NORM_WIDEST
        {
            return Err(Gemma4ArgumentError(
                "a Muse Glimmer norm of a width not a multiple of 256 up to 6656",
            ));
        }
        let mut args = Self::new(out, x, weight, segments, GEMMA4_NORM_THREADS, epsilon)?;
        below_offsets(
            segments * width * 4,
            "a Muse Glimmer norm's rows past 32-bit offsets",
        )?;
        args.width = size(width)?;
        args.form = NormForm::MuseRow {
            second_epsilon_bits: epsilon.to_bits(),
        };
        Ok(args)
    }

    /// **Muse Glimmer's head norm** over `segments` heads of [`MUSE_HEAD_WIDTH`] (a query's or a key's, `weight` its
    /// gain), run by [`Gemma4Kernel::MuseHeadNorm`] alone or in [`Self::head_chained`].
    ///
    /// # Errors
    /// No segment, or heads past 32-bit offsets.
    pub(crate) fn muse_head(
        out: u64,
        x: u64,
        weight: Option<u64>,
        segments: u64,
        epsilon: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        let mut args = Self::new(out, x, weight, segments, GEMMA4_NORM_THREADS, epsilon)?;
        args.width = size(MUSE_HEAD_WIDTH)?;
        args.form = NormForm::MuseHead { plain: false };
        Ok(args)
    }

    /// **The head stored and pooled as it is** (Muse Glimmer's value head, flag bit 11): no norm and no weight.
    ///
    /// # Errors
    /// A norm that is not Muse Glimmer's head norm, or one with a weight.
    pub(crate) fn plain(mut self) -> Result<Self, Gemma4ArgumentError> {
        if !matches!(self.form, NormForm::MuseHead { .. }) || self.weight != 0 {
            return Err(Gemma4ArgumentError(
                "a plain head that is not Muse Glimmer's weightless head norm",
            ));
        }
        self.form = NormForm::MuseHead { plain: true };
        Ok(self)
    }

    /// **The second norm's own epsilon** (Muse Glimmer's row norm: the post norm's `1e-8`, then the next pre-norm's).
    ///
    /// # Errors
    /// A norm that is not Muse Glimmer's row norm.
    pub(crate) fn second_epsilon(mut self, epsilon: f32) -> Result<Self, Gemma4ArgumentError> {
        if !matches!(self.form, NormForm::MuseRow { .. }) {
            return Err(Gemma4ArgumentError(
                "a second epsilon of a norm that is not Muse Glimmer's row norm",
            ));
        }
        self.form = NormForm::MuseRow {
            second_epsilon_bits: epsilon.to_bits(),
        };
        Ok(self)
    }

    /// **Segment `t` is head `t % heads` of row `t / heads`** where no rotary and no pool says so (a query that rotates
    /// nothing), so [`Self::reading_rows`] can read its heads out of a product's wider rows.
    ///
    /// # Errors
    /// A head count that is not a power of two or does not divide the segments.
    pub(crate) fn heads_a_row(mut self, heads: u64) -> Result<Self, Gemma4ArgumentError> {
        if !heads.is_power_of_two() || !u64::from(self.segments).is_multiple_of(heads) {
            return Err(Gemma4ArgumentError(
                "a norm's heads a row not a power of two, or not dividing its segments",
            ));
        }
        self.row_heads = Some(heads.trailing_zeros());
        Ok(self)
    }

    /// The result added into `out` (`h += norm(x) · w`).
    pub(crate) const fn adding(mut self) -> Self {
        self.add = true;
        self
    }

    /// `out` multiplied by the binary32 at `scale` after (`layer_output_scale`).
    pub(crate) const fn scaled_by(mut self, scale: u64) -> Self {
        self.scale = scale;
        self
    }

    /// Each stored segment also rounded to half precision at its place in the lane-major tile at `tile` (the
    /// products' activation, `PrefillHalf`'s layout and bits): segment `t` is the tile's token `t`.
    ///
    /// # Errors
    /// A tile past 32-bit offsets, or beside a rotary.
    pub(crate) fn tiling(mut self, tile: u64) -> Result<Self, Gemma4ArgumentError> {
        if self.rotary.is_some() || self.pool.is_some() {
            return Err(Gemma4ArgumentError("a Gemma 4 norm's tile beside a rotary"));
        }
        below_offsets(
            u64::from(self.segments).next_multiple_of(16) * u64::from(self.width) * 2,
            "a Gemma 4 norm's tile past 32-bit offsets",
        )?;
        self.tile = tile;
        Ok(self)
    }

    /// **The tile's halves MXFP4-quantized** as the dense engine's `MxQuantizeHalf` leaves them over the plain tile, bit
    /// for bit (the W4A4 profile's activation of an MXFP4 product, folded into the tile's writer).
    ///
    /// # Errors
    /// No tile, or a tile whose FP8 codes are written.
    pub(crate) fn quantizing_tile(mut self) -> Result<Self, Gemma4ArgumentError> {
        if self.tile == 0 || self.codes.is_some() {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's MXFP4 tile without a tile",
            ));
        }
        self.tile_mx = true;
        Ok(self)
    }

    /// **The tile also quantized to the FP8 prompt products' operand** in the same dispatch: each token's E4M3 codes
    /// into `codes` (the eight-bit tile, half the half tile's bytes) and its scale into `scales` (`f32` a token), bit
    /// for bit what `MxActivationFp8Maximum` and `MxActivationFp8` write from the plain tile, for the tokens the norm
    /// stores (a token past them keeps what the buffers held).
    ///
    /// # Errors
    /// No tile, or a tile the MXFP4 quantization rewrites.
    pub(crate) fn quantizing_codes(
        mut self,
        codes: u64,
        scales: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if self.tile == 0 || self.tile_mx {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's FP8 codes without a plain tile",
            ));
        }
        self.codes = Some((codes, scales));
        Ok(self)
    }

    /// The stored segment normed again in the same dispatch, `out2 = norm(out) · w2` (`norm(out)` without a weight),
    /// with the first norm's bits of a norm that read `out` from memory; a tile is then the second norm's.
    ///
    /// # Errors
    /// A second norm after a rotary.
    pub(crate) fn then_norm(
        mut self,
        weight: Option<u64>,
        out: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if self.rotary.is_some() || self.pool.is_some() {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's second norm beside a rotary",
            ));
        }
        self.then = Some((weight.unwrap_or(0), out));
        Ok(self)
    }

    /// Each stored segment, a head, rotated in place after its norm by the angle row of its row's position (the CPU
    /// oracle's `rotate_halves` bits over the stored head): segment `t` is head `t % heads` of row `t / heads`, whose
    /// position is its entry's in `row_table` ([`gemma4_row_entry`]), and `angles` holds a row of the head's width a
    /// position, for `positions` positions.
    ///
    /// # Errors
    /// A head count that is not a power of two or does not divide the segments, a rotary beside a tile or a second
    /// norm, or a table past 32-bit offsets.
    pub(crate) fn rotating(
        mut self,
        angles: u64,
        positions: u64,
        row_table: u64,
        heads: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if !heads.is_power_of_two()
            || !u64::from(self.segments).is_multiple_of(heads)
            || self.tile != 0
            || self.then.is_some()
            || self.pool.is_some()
        {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's rotary over heads not a power of two, or beside a tile or a second norm",
            ));
        }
        below_offsets(
            positions.saturating_mul(u64::from(self.width) * 4),
            "a Gemma 4 rotary's angle table past 32-bit offsets",
        )?;
        self.rotary = Some((angles, heads.trailing_zeros(), row_table));
        Ok(self)
    }

    /// **Each stored segment also written into the paged pool** as the key/value write writes it (its rounding and its
    /// place): segment `t` is head `t % heads` of row `t / heads`, whose seat's table row and position are its entry's
    /// in `row_table`; the head's `width` halves at the place's element `offset + head · width` of the pool row its
    /// position names, rows of `row_bytes` from `pool`. The key/value write then has nothing left to do.
    ///
    /// # Errors
    /// A head count that is not a power of two or does not divide the segments, a rotary over another row table or
    /// head count, a pool beside a tile or a second norm, or an offset past 32 bits.
    pub(crate) fn pooling(
        mut self,
        pool: PoolPlace,
        values: bool,
        row_table: u64,
        heads: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        let shift = heads.trailing_zeros();
        if !heads.is_power_of_two()
            || !u64::from(self.segments).is_multiple_of(heads)
            || self.tile != 0
            || self.then.is_some()
            || self
                .rotary
                .is_some_and(|(_, rotary_shift, table)| rotary_shift != shift || table != row_table)
        {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's pool over heads not a power of two, another row table, or beside a tile or a second norm",
            ));
        }
        let offset = u32::try_from(pool.offset)
            .map_err(|_| Gemma4ArgumentError("a pool place's offset past 32 bits"))?;
        let row_bytes = u32::try_from(pool.row_bytes)
            .map_err(|_| Gemma4ArgumentError("a pool row past 32 bits"))?;
        if (pool.offset + heads * u64::from(self.width)) * pool.element_bytes() > pool.row_bytes {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's pool write past its pool row",
            ));
        }
        let base = if values { pool.values } else { pool.keys };
        // (the FP8 cache's writer, ADR-0050 amendment of 2026-12-07: bit 5 keys, bit 6 values)
        let codes = match (pool.codes, values) {
            (false, _) => 0,
            (true, false) => 1 << 5,
            (true, true) => 1 << 6,
        };
        self.pool = Some((base, row_bytes, offset, shift, row_table, codes));
        Ok(self)
    }

    /// **The input's rows carry `segments_a_row` segments**, of which this norm's are each row's first `heads` (its
    /// rotary's or its pool's): segment `t` reads segment `(t / heads) · segments_a_row + t % heads` of `x` and is
    /// stored as segment `t` (a layer's query heads, or its key's or value's at their own `x`, of one product's rows).
    /// Rows that carry the norm's segments alone read as they lie.
    ///
    /// # Errors
    /// No rotary and no pool to say the segments a row, fewer segments a row than they, or a count past 32 bits.
    pub(crate) fn reading_rows(mut self, segments_a_row: u64) -> Result<Self, Gemma4ArgumentError> {
        let shift = match (self.rotary, self.pool, self.row_heads) {
            (Some((_, shift, _)), _, _) | (None, Some((_, _, _, shift, _, _)), _) => shift,
            (None, None, Some(shift)) => shift,
            (None, None, None) => {
                return Err(Gemma4ArgumentError(
                    "a Gemma 4 norm's rows of other segments without a rotary or a pool",
                ));
            }
        };
        if segments_a_row < 1 << shift {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's rows of fewer segments than its own",
            ));
        }
        below_offsets(
            u64::from(self.segments >> shift) * segments_a_row * u64::from(self.width) * 4,
            "a Gemma 4 norm's input rows past 32-bit offsets",
        )?;
        if segments_a_row != 1 << shift {
            self.input_row = size(segments_a_row)?;
        }
        Ok(self)
    }

    /// **The input made a pair's sum in the norm** (the pair scaling series of 2026-12-12, the mixed engine's `RmsRow`
    /// fold): the input is this card's partial, `received` the peer's (stored as BF16 where `received_bf16`), and each
    /// value the norm reads is `own + received`, this card's own rounded to BF16 where `own_rounded`, as the pair's
    /// all-reduce add reads them; the norm answers the bits it answers over that add's sum, and the add is not run.
    ///
    /// # Errors
    /// No received partial, or a fold beside a rotary or a pool (a sum is a residual input, never a head).
    pub(crate) fn folding(
        mut self,
        received: u64,
        (own_rounded, received_bf16): (bool, bool),
    ) -> Result<Self, Gemma4ArgumentError> {
        if received == 0 || self.rotary.is_some() || self.pool.is_some() || self.input_row != 0 {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm's fold of no received partial, or beside a rotary or a pool",
            ));
        }
        self.fold = Some((
            received,
            u32::from(own_rounded) | (u32::from(received_bf16) << 1),
        ));
        Ok(self)
    }

    /// The dispatch's arguments: this norm's block, alone (and a fold's words in the next block's place).
    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = self.block(false);
        block.resize(usize::from(NORM_KERNARG_BYTES), 0);
        if let Some((received, forms)) = self.fold {
            put_u64(&mut block, NORM_BLOCK_BYTES, received);
            put_u32(&mut block, NORM_BLOCK_BYTES + 8, forms);
        }
        block
    }

    /// **Up to three norms as one dispatch** (the program's chain, flag bit 4): each block's workgroups after the one
    /// before's, every workgroup the program a dispatch of its own block alone would run, bit for bit. Answers the
    /// arguments and the workgroups.
    ///
    /// # Errors
    /// No norm, more than three, or workgroups past 32 bits.
    pub(crate) fn chained(norms: &[Self]) -> Result<(Vec<u8>, u32), Gemma4ArgumentError> {
        if norms.is_empty() || norms.len() > NORM_BLOCKS {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm chain of no norm or of more than three",
            ));
        }
        // (a chain runs the norm's program: the head norms, never a wide segment)
        if norms.iter().any(|norm| {
            norm.width as u64 > GEMMA4_NORM_WIDEST || matches!(norm.form, NormForm::MuseRow { .. })
        }) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 norm chain of a segment past the norm's width",
            ));
        }
        // (a fold's words take the next block's place)
        if norms.iter().any(|norm| norm.fold.is_some()) {
            return Err(Gemma4ArgumentError("a Gemma 4 norm chain of a folded norm"));
        }
        let mut arguments = Vec::with_capacity(usize::from(NORM_KERNARG_BYTES));
        let mut workgroups = 0_u32;
        for (index, norm) in norms.iter().enumerate() {
            arguments.extend(norm.block(index + 1 < norms.len()));
            workgroups = workgroups
                .checked_add(norm.workgroups())
                .ok_or(Gemma4ArgumentError(
                    "a Gemma 4 norm chain past 32-bit workgroups",
                ))?;
        }
        arguments.resize(usize::from(NORM_KERNARG_BYTES), 0);
        Ok((arguments, workgroups))
    }

    /// **Up to three head norms as one dispatch of the head norm** ([`Gemma4Kernel::HeadNorm`]): [`Self::chained`]'s
    /// blocks, one wave a segment and [`GEMMA4_HEAD_NORM_SEGMENTS`] a workgroup, every segment bit for bit what the
    /// norm's chain answers (`the_head_norm_answers_the_norms_bits`). `None` where a norm is not a head norm the program
    /// takes: a width other than 256 or 512, or an add, a scale, a second norm or a tile.
    ///
    /// # Errors
    /// [`Self::chained`]'s.
    pub(crate) fn head_chained(
        norms: &[Self],
    ) -> Result<Option<(Vec<u8>, u32)>, Gemma4ArgumentError> {
        // (Muse Glimmer's heads: its own head norm's chain, never mixed with Gemma's)
        let muse = |norm: &Self| matches!(norm.form, NormForm::MuseHead { .. });
        if norms.iter().any(muse) {
            if !norms.iter().all(muse) {
                return Err(Gemma4ArgumentError(
                    "a head norm chain of Muse Glimmer's heads beside Gemma 4's",
                ));
            }
            let (arguments, segments) = Self::chained(norms)?;
            return Ok(Some((
                arguments,
                segments.div_ceil(MUSE_HEAD_NORM_SEGMENTS),
            )));
        }
        let takes = |norm: &Self| {
            (norm.width == 256 || u64::from(norm.width) == GEMMA4_HEAD_NORM_WIDEST)
                && !norm.add
                && norm.scale == 0
                && norm.then.is_none()
                && norm.tile == 0
        };
        if !norms.iter().all(takes) {
            return Ok(None);
        }
        let (arguments, segments) = Self::chained(norms)?;
        Ok(Some((
            arguments,
            segments.div_ceil(GEMMA4_HEAD_NORM_SEGMENTS as u32),
        )))
    }

    /// One block of arguments; `followed` sets flag bit 4 (another block follows).
    fn block(&self, followed: bool) -> Vec<u8> {
        let mut block = vec![0_u8; NORM_BLOCK_BYTES];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.weight);
        put_u64(&mut block, 0x18, self.scale);
        put_u32(&mut block, 0x20, self.segments);
        put_u32(&mut block, 0x24, self.width);
        put_u32(&mut block, 0x28, self.epsilon_bits);
        put_u32(
            &mut block,
            0x2c,
            u32::from(self.add)
                | (u32::from(self.then.is_some()) << 1)
                | (u32::from(self.rotary.is_some()) << 2)
                | (u32::from(self.pool.is_some()) << 3)
                | (u32::from(followed) << 4)
                | self.pool.map_or(0, |(.., codes)| codes)
                | (u32::from(self.tile_mx) << 7)
                | (u32::from(self.codes.is_some()) << 8)
                | (u32::from(self.fold.is_some()) << 9)
                | (u32::from(matches!(self.form, NormForm::MuseHead { plain: true })) << 11),
        );
        #[allow(clippy::cast_precision_loss)]
        put_u32(&mut block, 0x30, (self.width as f32).to_bits());
        put_u64(&mut block, 0x38, self.tile);
        if let Some((weight, out)) = self.then {
            put_u64(&mut block, 0x40, weight);
            put_u64(&mut block, 0x48, out);
        }
        if let Some((angles, shift, row_table)) = self.rotary {
            put_u64(&mut block, 0x50, angles);
            put_u32(&mut block, 0x58, shift);
            put_u64(&mut block, 0x60, row_table);
        }
        if let Some((pool, row_bytes, offset, shift, row_table, _)) = self.pool {
            put_u32(&mut block, 0x58, shift);
            put_u64(&mut block, 0x60, row_table);
            put_u64(&mut block, 0x68, pool);
            put_u32(&mut block, 0x70, row_bytes);
            put_u32(&mut block, 0x74, offset);
        }
        // (a tile has no rotary and no pool: the codes take their words)
        if let Some((codes, scales)) = self.codes {
            put_u64(&mut block, 0x50, codes);
            put_u64(&mut block, 0x60, scales);
        }
        if let (None, None, Some(shift)) = (self.rotary, self.pool, self.row_heads) {
            put_u32(&mut block, 0x58, shift);
        }
        put_u32(&mut block, 0x78, self.input_row);
        if let NormForm::MuseRow {
            second_epsilon_bits,
        } = self.form
        {
            put_u32(&mut block, 0x7c, second_epsilon_bits);
        }
        block
    }

    pub(crate) const fn workgroups(&self) -> u32 {
        self.segments
    }

    /// **The addresses it reads and writes** (zero where an argument is absent), and whether it writes the paged pool:
    /// the input, the weights, the scale, the angle table and the row table read, the output read where it adds into it
    /// or a second norm reads it, the second norm's weight; the output, the tile, the FP8 codes and token scales and
    /// the second norm's output written.
    pub(crate) fn addresses(&self) -> Addresses {
        let (then_weight, then_out) = self.then.unwrap_or((0, 0));
        let (angles, rotary_table) = self
            .rotary
            .map_or((0, 0), |(angles, _, table)| (angles, table));
        let pool_table = self.pool.map_or(0, |(.., table, _)| table);
        let (codes, scales) = self.codes.unwrap_or((0, 0));
        let out_read = if self.add || self.then.is_some() {
            self.out
        } else {
            0
        };
        let received = self.fold.map_or(0, |(received, _)| received);
        Addresses {
            reads: vec![
                self.x,
                received,
                self.weight,
                self.scale,
                out_read,
                then_weight,
                angles,
                rotary_table,
                pool_table,
            ],
            writes: vec![self.out, self.tile, codes, scales, then_out],
            pool: self.pool.is_some(),
        }
    }
}

/// **What one dispatch's arguments name** (`kernels::fences`): the addresses it reads and writes, zero where an
/// argument is absent, and whether it writes the paged key/value pool (reached through a row table, which the reads
/// name).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Addresses {
    pub(crate) reads: Vec<u64>,
    pub(crate) writes: Vec<u64>,
    pub(crate) pool: bool,
}

/// **One of Muse Glimmer's gates** ([`Gemma4Kernel::MuseGate`], kernel-forge's `muse_glimmer::gate`): over `rows` rows
/// of `width` values (a multiple of 256), `out = y · σ(g)` (the attention's output gate) or, SwiGLU, `out = (g · σ(g)) ·
/// y`, `σ(g) = 1 / (1 + 2^(−log2(e) · g))` by the IEEE division; each operand's rows `stride` values apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MuseGateArguments {
    out: u64,
    gate: u64,
    other: u64,
    width: u32,
    swiglu: bool,
    strides: [u32; 3],
    rows: u32,
}

impl MuseGateArguments {
    /// `strides` the gate's, the other operand's and the output's rows, in values.
    ///
    /// # Errors
    /// No row, a width not a multiple of 256 or past a stride, or values past 32-bit offsets.
    pub(crate) fn new(
        out: u64,
        (gate, other): (u64, u64),
        (rows, width): (u64, u64),
        strides: [u64; 3],
        swiglu: bool,
    ) -> Result<Self, Gemma4ArgumentError> {
        if rows == 0
            || width == 0
            || !width.is_multiple_of(256)
            || strides.iter().any(|stride| *stride < width)
        {
            return Err(Gemma4ArgumentError(
                "a Muse Glimmer gate of no row, a width not a multiple of 256, or a stride below it",
            ));
        }
        for stride in strides {
            below_offsets(
                rows * stride * 4,
                "a Muse Glimmer gate's rows past 32-bit offsets",
            )?;
        }
        Ok(Self {
            out,
            gate,
            other,
            width: size(width)?,
            swiglu,
            strides: [size(strides[0])?, size(strides[1])?, size(strides[2])?],
            rows: size(rows)?,
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(MUSE_GATE_KERNARG_BYTES)];
        let per_row = self.width / 256;
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.gate);
        put_u64(&mut block, 0x10, self.other);
        put_u32(&mut block, 0x18, self.width);
        put_u32(&mut block, 0x1c, u32::from(self.swiglu));
        put_u32(&mut block, 0x20, self.strides[0]);
        put_u32(&mut block, 0x24, self.strides[1]);
        put_u32(&mut block, 0x28, self.strides[2]);
        put_u32(&mut block, 0x2c, per_row);
        // (⌈2^32 / n⌉, zero where a row is one workgroup)
        let reciprocal = if per_row == 1 {
            0
        } else {
            u32::try_from((1_u64 << 32).div_ceil(u64::from(per_row))).unwrap_or(0)
        };
        put_u32(&mut block, 0x30, reciprocal);
        block
    }

    pub(crate) const fn workgroups(&self) -> u32 {
        self.rows * (self.width / 256)
    }

    pub(crate) fn addresses(&self) -> Addresses {
        Addresses {
            reads: vec![self.gate, self.other],
            writes: vec![self.out],
            pool: false,
        }
    }
}

/// **One GELU gate's arguments**: `out[i] = gelu(gate[i]) · other[j]` over `count` values, `j = i` or, with
/// [`GeluArguments::with_other_rows`], row `i / width` of the other operand `stride` values apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GeluArguments {
    out: u64,
    gate: u64,
    other: u64,
    count: u32,
    /// `log2` of the other operand's row; 31 reads it whole.
    shift: u32,
    stride: u32,
    tile: u64,
    /// Workgroups a row of the output where a tile is written.
    row_groups: u32,
    /// The tile's halves MXFP4-quantized (the word at `0x24`).
    tile_mx: bool,
}

impl GeluArguments {
    /// # Errors
    /// No value, or values past 32-bit offsets.
    pub(crate) fn new(
        out: u64,
        gate: u64,
        other: u64,
        count: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if count == 0 {
            return Err(Gemma4ArgumentError("a Gemma 4 GELU gate of no value"));
        }
        below_offsets(count * 4, "a Gemma 4 GELU gate past 32-bit offsets")?;
        Ok(Self {
            out,
            gate,
            other,
            count: size(count)?,
            shift: 31,
            stride: 0,
            tile: 0,
            row_groups: 0,
            tile_mx: false,
        })
    }

    /// The other operand read a row of `width` values (a power of two) at a time, its rows `stride` values apart: one
    /// layer's per-layer input inside rows of every layer's.
    ///
    /// # Errors
    /// A width that is not a power of two, a count that is not whole rows, a stride below the width, or rows past
    /// 32-bit offsets.
    pub(crate) fn with_other_rows(
        mut self,
        width: u64,
        stride: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        let count = u64::from(self.count);
        if !width.is_power_of_two() || !count.is_multiple_of(width) || stride < width {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 GELU gate's other rows not whole powers of two inside their stride",
            ));
        }
        below_offsets(
            (count / width) * stride * 4,
            "a Gemma 4 GELU gate's other rows past 32-bit offsets",
        )?;
        self.shift = width.trailing_zeros();
        self.stride = size(stride)?;
        Ok(self)
    }

    /// Each value also rounded to half precision at its place in the lane-major tile at `tile` (the next product's
    /// activation, `PrefillHalf`'s layout and bits), the output read as rows of `width` values: row `t` is the
    /// tile's token `t`.
    ///
    /// # Errors
    /// A width that is not a multiple of 256 or does not divide the count, or a tile past 32-bit offsets.
    pub(crate) fn tiling(mut self, tile: u64, width: u64) -> Result<Self, Gemma4ArgumentError> {
        let count = u64::from(self.count);
        if width == 0 || !width.is_multiple_of(GEMMA4_GELU_THREADS) || !count.is_multiple_of(width)
        {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 GELU gate's tile of rows not whole workgroups",
            ));
        }
        below_offsets(
            (count / width).next_multiple_of(16) * width * 2,
            "a Gemma 4 GELU gate's tile past 32-bit offsets",
        )?;
        self.tile = tile;
        self.row_groups = size(width / GEMMA4_GELU_THREADS)?;
        Ok(self)
    }

    /// **The tile's halves MXFP4-quantized** as [`NormArguments::quantizing_tile`] writes them.
    ///
    /// # Errors
    /// No tile.
    pub(crate) fn quantizing_tile(mut self) -> Result<Self, Gemma4ArgumentError> {
        if self.tile == 0 {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 GELU gate's MXFP4 tile without a tile",
            ));
        }
        self.tile_mx = true;
        Ok(self)
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(GELU_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.gate);
        put_u64(&mut block, 0x10, self.other);
        put_u32(&mut block, 0x18, self.count);
        put_u32(&mut block, 0x1c, self.shift);
        put_u32(&mut block, 0x20, self.stride);
        put_u32(&mut block, 0x24, u32::from(self.tile_mx));
        put_u64(&mut block, 0x28, self.tile);
        put_u32(&mut block, 0x30, self.row_groups);
        // ⌈2³² / n⌉: the row of workgroup g is the high word of g times it, exact for every g of a 32-bit count
        let reciprocal = if self.row_groups > 1 {
            u32::try_from((1_u64 << 32).div_ceil(u64::from(self.row_groups))).unwrap_or(u32::MAX)
        } else {
            0
        };
        put_u32(&mut block, 0x34, reciprocal);
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.count.div_ceil(GEMMA4_GELU_THREADS as u32)
    }

    /// **The addresses it reads and writes** (zero where an argument is absent): the gate and the other operand read,
    /// the output and the tile written.
    pub(crate) fn addresses(&self) -> Addresses {
        Addresses {
            reads: vec![self.gate, self.other],
            writes: vec![self.out, self.tile],
            pool: false,
        }
    }
}

/// **One gather's arguments**: the rows of a `Q6_K` table of `table_rows` rows of `columns` values named by the tokens,
/// each value times `scale`, into one binary32 row a token. The tokens the card reads at `tokens` are the host's
/// `held`, every one of them below `table_rows`; the program bounds them again and writes a NaN row for a token past
/// the table, reading nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GatherArguments {
    out: u64,
    table: u64,
    tokens: u64,
    scale_bits: u32,
    steps: u32,
    count: u32,
    table_rows: u32,
    group_shift: u32,
}

impl GatherArguments {
    /// # Errors
    /// No token, a token at or past the table's rows, a width that is not whole 256-value steps, or a table or rows
    /// past 32-bit offsets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        out: u64,
        table: u64,
        tokens: u64,
        held: &[u32],
        table_rows: u64,
        columns: u64,
        scale: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        let count = held.len() as u64;
        if count == 0 || columns == 0 || !columns.is_multiple_of(256) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 gather of no token, or of a row not whole 256-value steps",
            ));
        }
        if held.iter().any(|token| u64::from(*token) >= table_rows) {
            return Err(Gemma4ArgumentError("a Gemma 4 token past its table"));
        }
        below_offsets(
            // a `Q6_K` row: a 210-byte block of 256 values
            table_rows * (columns / 256 * 210),
            "a Gemma 4 gathered table past 32-bit offsets",
        )?;
        below_offsets(
            count * columns * 4,
            "a Gemma 4 gather's rows past 32-bit offsets",
        )?;
        Ok(Self {
            out,
            table,
            tokens,
            scale_bits: scale.to_bits(),
            steps: size(columns / 256)?,
            count: size(count)?,
            table_rows: size(table_rows)?,
            group_shift: 0,
        })
    }

    /// **The table laid out interleaved** (rows in groups of [`GEMMA4_INTERLEAVE_GROUP_ROWS`] whose steps lie together,
    /// `resident::interleaved`), where the gather read it row-major.
    ///
    /// # Errors
    /// A table that is not whole groups of rows.
    pub(crate) fn interleaved(mut self) -> Result<Self, Gemma4ArgumentError> {
        if !self
            .table_rows
            .is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS as u32)
        {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 gathered table laid out interleaved that is not whole groups of rows",
            ));
        }
        self.group_shift = GEMMA4_INTERLEAVE_GROUP_ROWS.trailing_zeros();
        Ok(self)
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(GATHER_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.table);
        put_u64(&mut block, 0x10, self.tokens);
        put_u32(&mut block, 0x18, self.scale_bits);
        put_u32(&mut block, 0x1c, self.steps);
        put_u32(&mut block, 0x20, self.table_rows);
        put_u32(&mut block, 0x24, self.group_shift);
        block
    }

    pub(crate) const fn workgroups(&self) -> u32 {
        self.count
    }
}

/// **One scaled sum's arguments**: `out[i] = (x[i] + y[i]) · s`, or `x[i] · s` with no `y`, over `count` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScaleAddArguments {
    out: u64,
    x: u64,
    y: Option<u64>,
    count: u32,
    scale_bits: u32,
}

impl ScaleAddArguments {
    /// # Errors
    /// No value, or values past 32-bit offsets.
    pub(crate) fn new(
        out: u64,
        x: u64,
        y: Option<u64>,
        count: u64,
        scale: f32,
    ) -> Result<Self, Gemma4ArgumentError> {
        if count == 0 {
            return Err(Gemma4ArgumentError("a Gemma 4 scaled sum of no value"));
        }
        below_offsets(count * 4, "a Gemma 4 scaled sum past 32-bit offsets")?;
        Ok(Self {
            out,
            x,
            y,
            count: size(count)?,
            scale_bits: scale.to_bits(),
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(SCALE_ADD_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.y.unwrap_or(0));
        put_u32(&mut block, 0x18, self.count);
        put_u32(&mut block, 0x1c, self.scale_bits);
        put_u32(&mut block, 0x20, u32::from(self.y.is_some()));
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.count.div_ceil(GEMMA4_ELEMENT_THREADS as u32)
    }
}

/// **One soft-cap's arguments** (ABI 71): `tenta_numerics::tenta_soft_cap(x, cap)` in place over the `count` values
/// of a run of adjacent sampled rows under one cap, a cap that is finite and above zero (a cap of zero is no dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SoftCapArguments {
    row: u64,
    count: u32,
    cap_bits: u32,
}

impl SoftCapArguments {
    /// # Errors
    /// No value, values past 32-bit offsets, or a cap that is not finite and above zero.
    pub(crate) fn new(row: u64, count: u64, cap: f32) -> Result<Self, Gemma4ArgumentError> {
        if count == 0 {
            return Err(Gemma4ArgumentError("a Gemma 4 soft-cap of no value"));
        }
        if !(cap.is_finite() && cap > 0.0) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 soft-cap that is not finite and above zero",
            ));
        }
        below_offsets(count * 4, "a Gemma 4 soft-cap past 32-bit offsets")?;
        Ok(Self {
            row,
            count: size(count)?,
            cap_bits: cap.to_bits(),
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(SOFT_CAP_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.row);
        put_u32(&mut block, 0x08, self.count);
        put_u32(&mut block, 0x0c, self.cap_bits);
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.count.div_ceil(GEMMA4_ELEMENT_THREADS as u32)
    }
}

/// **One interleave's arguments**: `rows` rows of `steps` 256-value `Q4_0` steps read row-major at `source` and written
/// at `destination` in the interleaved layout (rows in groups of [`GEMMA4_INTERLEAVE_GROUP_ROWS`] whose steps lie together,
/// `resident::interleaved`), or as they lie where `interleaved` is false. A dispatch's bytes stay below 2^32 and its
/// steps below 2^24 (the program's offsets), and an interleaved run is whole groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InterleaveArguments {
    destination: u64,
    source: u64,
    rows: u32,
    steps: u32,
    step_bytes: u32,
    mode: u32,
    scale: u32,
}

impl InterleaveArguments {
    /// # Errors
    /// No row or step, a step's bytes the program does not move (not the `Q4_0` step's quads, nor whole halfword runs),
    /// an interleaved run of a part of a group, or a run past the program's offsets.
    pub(crate) fn new(
        destination: u64,
        source: u64,
        rows: u64,
        steps: u64,
        step_bytes: u64,
        interleaved: bool,
    ) -> Result<Self, Gemma4ArgumentError> {
        if step_bytes != GEMMA4_INTERLEAVE_STEP_BYTES as u64
            && (step_bytes == 0
                || !step_bytes.is_multiple_of(2 * GEMMA4_INTERLEAVE_HALFWORD_RUN as u64))
        {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 interleave of a step whose bytes are neither quads nor halfword runs",
            ));
        }
        if rows == 0 || steps == 0 {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 interleave of no row or step",
            ));
        }
        if interleaved && !rows.is_multiple_of(GEMMA4_INTERLEAVE_GROUP_ROWS as u64) {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 interleave of a part of a group of rows",
            ));
        }
        let units = rows
            .checked_mul(steps)
            .filter(|units| *units < 1 << 24)
            .ok_or(Gemma4ArgumentError(
                "a Gemma 4 interleave past 24-bit steps",
            ))?;
        below_offsets(
            units * step_bytes,
            "a Gemma 4 interleave past 32-bit offsets",
        )?;
        Ok(Self {
            destination,
            source,
            rows: size(rows)?,
            steps: size(steps)?,
            step_bytes: size(step_bytes)?,
            mode: u32::from(interleaved),
            scale: 0,
        })
    }

    /// **The measure of `rows` rows of `steps` `BF16` steps at `source`** (2026-12-16): nothing moves; the program stores
    /// each lane's packed sixteen-bit maximum of `|bits|` over its steps at `out`'s dword `64 · r + lane`
    /// ([`Self::measured_words`] of them).
    ///
    /// # Errors
    /// No row or step, or a run past the program's offsets.
    pub(crate) fn measure(
        out: u64,
        source: u64,
        rows: u64,
        steps: u64,
    ) -> Result<Self, Gemma4ArgumentError> {
        if rows == 0 || steps == 0 {
            return Err(Gemma4ArgumentError("a Gemma 4 measure of no row or step"));
        }
        let units = rows
            .checked_mul(steps)
            .filter(|units| *units < 1 << 24)
            .ok_or(Gemma4ArgumentError("a Gemma 4 measure past 24-bit steps"))?;
        below_offsets(
            units * GEMMA4_MEASURE_STEP_BYTES as u64,
            "a Gemma 4 measure past 32-bit offsets",
        )?;
        below_offsets(
            rows * GEMMA4_INTERLEAVE_THREADS * 4,
            "a Gemma 4 measure's words past 32-bit offsets",
        )?;
        Ok(Self {
            destination: out,
            source,
            rows: size(rows)?,
            steps: size(steps)?,
            step_bytes: GEMMA4_MEASURE_STEP_BYTES as u32,
            mode: GEMMA4_INTERLEAVE_MEASURE,
            scale: 0,
        })
    }

    /// **The narrowing of `rows` rows of `steps` `BF16` steps at `plane` to their half copy, in place** (the half copy
    /// of 2026-12-16): each value `w` written as `w · 2^k` narrowed toward zero, `scale` the bits of `2^k`, in the `F16`
    /// product's row-major step order, the half value the `BF16` product forms in its tile at the same scale.
    ///
    /// # Errors
    /// No row or step, a scale that is not a power of two the product takes (`2^0` to `2^16`), or a run past the
    /// program's offsets.
    pub(crate) fn narrow(
        plane: u64,
        rows: u64,
        steps: u64,
        scale: u32,
    ) -> Result<Self, Gemma4ArgumentError> {
        if !(0x3f80_0000..=0x4780_0000).contains(&scale) || scale & 0x007f_ffff != 0 {
            return Err(Gemma4ArgumentError(
                "a Gemma 4 narrowing at a scale that is not 2^0 to 2^16",
            ));
        }
        let mut narrow = Self::measure(plane, plane, rows, steps)?;
        narrow.mode = GEMMA4_INTERLEAVE_NARROW;
        narrow.scale = scale;
        Ok(narrow)
    }

    /// The dwords a measure stores: one a lane of every row's workgroup.
    pub(crate) fn measured_words(&self) -> usize {
        self.rows as usize * GEMMA4_INTERLEAVE_THREADS as usize
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(INTERLEAVE_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.destination);
        put_u64(&mut block, 0x08, self.source);
        put_u32(&mut block, 0x10, self.steps);
        put_u32(&mut block, 0x14, self.mode);
        put_u32(&mut block, 0x18, self.step_bytes);
        put_u32(&mut block, GEMMA4_INTERLEAVE_SCALE_ARGUMENT, self.scale);
        block
    }

    /// One workgroup a row.
    pub(crate) fn workgroups(&self) -> u32 {
        self.rows
    }
}

/// **Where a layer's keys and values lie in the pool** for the attention and the key/value write: the key and value
/// arenas of its producer's pool row (`KvRows`' place, so a shared layer reads its producer's), a position's row
/// `row_bytes` apart, the layer's key heads from element `offset`, one head width apart. `codes`: the pool is the FP8
/// cache (ADR-0050 amendment of 2026-12-07), a byte an element; otherwise half precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolPlace {
    pub(crate) keys: u64,
    pub(crate) values: u64,
    pub(crate) row_bytes: u64,
    pub(crate) offset: u64,
    pub(crate) codes: bool,
}

impl PoolPlace {
    /// Bytes an element of the pool takes: one for the FP8 cache, two for half precision.
    pub(crate) const fn element_bytes(&self) -> u64 {
        if self.codes { 1 } else { 2 }
    }
}

/// **Query tiles of sixteen rows one seat's slot of the tiled attention holds** (kernel-forge's
/// `GEMMA4_TILED_SLOT_TILES`): a wave's rows of one seat.
pub(crate) const GEMMA4_TILED_SLOT_TILES: u32 = 16;
/// **The cards Gemma 4's attention programs are written for**, each a row of [`gemma4_walk_rule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gemma4Target {
    /// RDNA4 (the R9700): 64 compute units.
    Gfx1201,
}

/// The card this backend's programs are written for.
pub(crate) const GEMMA4_TARGET: Gemma4Target = Gemma4Target::Gfx1201;

/// **How a card shares a full layer's key walk** (2026-12-03, the coordinator's lever after the dense products).
/// A workgroup of the full layers' attention is `pairs` pairs of the split head's two waves; the key grid is cut
/// into ranges of `range_positions` from position zero, range `k` walked by pair `k mod pairs` as one running softmax
/// over its ranges in ascending order, and the first pair folds the pairs in pair order. Part of the numerics of a
/// row on that card (its golden carries them): a function of the row's own position and the target, never of its
/// batch, its chunk or the seats beside it. A row within the first range is the one-pair walk's bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4WalkRule {
    /// Pairs of waves a workgroup holds.
    pub(crate) pairs: u32,
    /// Positions of one range.
    pub(crate) range_positions: u32,
    /// **Waves a workgroup of the sliding layers' attention holds**, each a unit of the same walk over ranges of
    /// `sliding_range_positions` (a sliding head is one wave's; the window only moves where the walk starts).
    pub(crate) sliding_waves: u32,
    /// Positions of one range of the sliding walk.
    pub(crate) sliding_range_positions: u32,
    /// **Workgroups a full layer's walk is spread over** (2026-12-04): workgroup `g`'s pairs are the walk's pairs
    /// `g · pairs` onward, range `k` walked by pair `k mod (groups · pairs)`; each workgroup folds its pairs, and the
    /// last of a tile's workgroups to finish folds the workgroups in workgroup order. A row within the first
    /// workgroup's ranges is the one-workgroup walk's bits.
    pub(crate) groups: u32,
    /// Workgroups a sliding layer's walk is spread over, by the same rule over its waves.
    pub(crate) sliding_groups: u32,
    /// **Positions from which a row of the 31B's full layers walks its keys by [`Self::deep_units`] units** (2026-12-08):
    /// range `k` below `deep_from_positions / range_positions` is unit `k mod (groups · pairs)`'s, range `k` from it unit
    /// `k mod deep_units`'s, the units past the first folded as workgroups of `pairs` after the first workgroups. A row
    /// shorter than it is the walk's bits without it; every program of the 31B's full layers walks a row by its own
    /// length, never by its seat count or its wave.
    pub(crate) deep_from_positions: u32,
    /// Units of the 31B's full layers' walk past [`Self::deep_from_positions`].
    pub(crate) deep_units: u32,
    /// **E2B's own row of the decode walk** (2026-12-11): positions from which its full layers' decode rows walk by
    /// [`Self::e2b_deep_units`] units; E4B's decode walk is the 31B's row.
    pub(crate) e2b_deep_from_positions: u32,
    /// Units of E2B's full layers' decode walk past [`Self::e2b_deep_from_positions`].
    pub(crate) e2b_deep_units: u32,
}

impl Gemma4WalkRule {
    /// **The units a row of the 31B's full layers of `length` positions walks its keys by**: the walk's units, or past
    /// the depth the deep walk's. A function of the row's own length alone (the programs carry it as emitted
    /// constants; the tests read it here).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn full_units_of_row(self, length: u32) -> u32 {
        if length > self.deep_from_positions {
            self.deep_units
        } else {
            self.pairs * self.groups
        }
    }

    /// **The units a decode row of E2B's full layers of `length` positions walks its keys by**: its own row's
    /// ([`Self::e2b_deep_from_positions`], [`Self::e2b_deep_units`]).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn e2b_full_units_of_row(self, length: u32) -> u32 {
        if length > self.e2b_deep_from_positions {
            self.e2b_deep_units
        } else {
            self.pairs * self.groups
        }
    }
}

/// **The rule of `target`.** gfx1201: four pairs over ranges of 128 positions (256 until 2026-12-04: measured again on
/// E4B's two key heads and on E2B, alternated over three rounds, 128 took the full layers' 32K prompt from 542.6 to
/// 530.7 ms on E4B and from 418.1 to 409.8 on E2B, its 8K from 39.5 to 37.0 and from 30.2 to 28.6, the decode of 1, 8
/// and 32 seats level; pairs 2 and 8, ranges 512, and one workgroup were slower or lost the one seat's decode,
/// `evidence/TF-P02-104/gemma4-e4b-amd-walk-rule-20261204.md`; one row serves both shapes). A prompt wave of one seat is 64
/// workgroups of the full layers, which at two waves each left one wave a SIMD of the card's 128 and the walk of a
/// 32K prompt 1,216 ms of its 2,902 (`evidence/TF-P02-104/gemma4-amd-dense-products-20261203.md`). Measured over the
/// pairs and the range (the full layers' stamped time at an 8K and a 32K prompt and 32 decode steps of one and of eight
/// seats past 2K): four over 256 took 30, 417, 14 and 24 ms where one pair took 81, 1,216, 45 and 60; four over 512,
/// 1,024 and 2,048 took 32 to 45 ms at 8K and 424 to 485 at 32K, two over 2,048 782 at 32K, eight over 256 418 at 32K
/// (and 10 ms at one seat's decode) (`evidence/TF-P02-104/gemma4-amd-shared-walk-20261203.md`).
///
/// The sliding layers: four waves over ranges of 64. One seat's decode had one wave a head walk its whole window of 512
/// keys, 1.4 ms of an 8 ms step. Stamped over the same phases (2K, 8K and 32K prompts; 32 decode steps of 1, 8 and 32
/// seats), the sliding attention took 5.2, 19.0, 75.1, 44.9, 58.9 and 80.3 ms with one wave; four over 64 took 2.8,
/// 10.5, 41.5, 18.4, 28.3 and 65.5, four over 128 3.0, 10.8, 42.8, 18.1, 28.2 and 65.1, eight over 64 3.4, 12.6,
/// 50.5, 15.2, 25.9 and 70.6, eight over 32 about the same, sixteen over 32 5.7, 22.1, 88.0, 16.3, 35.8 and more. Served,
/// four over 64 and eight over 64 decode one client within 1 % of each other and four is ahead at 32 clients
/// (`evidence/TF-P02-104/gemma4-amd-sliding-walk-20261203.md`).
#[must_use]
pub(crate) const fn gemma4_walk_rule(target: Gemma4Target) -> Gemma4WalkRule {
    match target {
        Gemma4Target::Gfx1201 => Gemma4WalkRule {
            pairs: GEMMA4_FULL_WALK_PAIRS,
            range_positions: GEMMA4_FULL_RANGE_POSITIONS,
            sliding_waves: GEMMA4_SLIDING_WALK_WAVES,
            sliding_range_positions: GEMMA4_SLIDING_RANGE_POSITIONS,
            groups: GEMMA4_FULL_WALK_GROUPS,
            sliding_groups: GEMMA4_SLIDING_WALK_GROUPS,
            deep_from_positions: GEMMA4_DEEP_FROM_POSITIONS,
            deep_units: GEMMA4_DEEP_UNITS,
            e2b_deep_from_positions: GEMMA4_E2B_DEEP_FROM_POSITIONS,
            e2b_deep_units: GEMMA4_E2B_DEEP_UNITS,
        },
    }
}

/// gfx1201's depth of the 31B's deep walk (kernel-forge's `GEMMA4_DEEP_FROM_POSITIONS`, emitted into the programs),
/// 2026-12-08: a lone decode row's full layers at 64K and 120K walked eight chains of 64 and 120 ranges, each tile's loads
/// waiting one after another (`evidence/TF-P02-104/gemma4-31b-amd-lone-decode-walk-20261208.md`); past 8,192 positions
/// sixteen chains walk them. Below it every row keeps its bits (the goldens' rows all lie there).
pub(crate) const GEMMA4_DEEP_FROM_POSITIONS: u32 = 8192;
/// gfx1201's units of the deep walk (kernel-forge's `GEMMA4_DEEP_UNITS`).
pub(crate) const GEMMA4_DEEP_UNITS: u32 = 16;
/// **gfx1201's units of the 31B's full layers' eight-bit prompt walk past the depth** (kernel-forge's
/// `GEMMA4_PRODUCTS_DEEP_UNITS`, 2026-12-11): the FP8 prompt mode's walk
/// ([`Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products`]) keeps its eight units past
/// [`GEMMA4_DEEP_FROM_POSITIONS`], half the deep walk's workgroups a tile, each walking twice its ranges. One wave of one
/// layer at 130,560 positions took 20.93 ms where sixteen units took 27.54, at 65,280 11.09 against 14.34, at 32,512 5.82
/// against 6.07 (diagnostic, `evidence/TF-P02-104/amd-gemma4-prompt-walk-units-20261211.md`). A row's units are a
/// function of its own length, so a row alone answers its bits in any wave; the decode programs and the exact walk keep
/// [`GEMMA4_DEEP_UNITS`].
pub(crate) const GEMMA4_PRODUCTS_DEEP_UNITS: u32 = 8;

/// gfx1201's pairs (kernel-forge's `GEMMA4_FULL_WALK_PAIRS`, emitted into the program).
pub(crate) const GEMMA4_FULL_WALK_PAIRS: u32 = 4;
/// gfx1201's range (kernel-forge's `GEMMA4_FULL_RANGE_POSITIONS`, emitted into the program).
pub(crate) const GEMMA4_FULL_RANGE_POSITIONS: u32 = 128;
/// Local memory of the full layers' attention (kernel-forge's `GEMMA4_FULL_GROUP_SEGMENT`): the fold's maxima and totals
/// of every wave (2 KiB) and one pair's accumulators (32 KiB). The walk's exchange of partial scores, 2 KiB a pair (8 KiB),
/// uses the same bytes before the fold.
pub(crate) const GEMMA4_FULL_GROUP_SEGMENT: u32 = 34816;
/// Local memory of a workgroup of one pair of the full layers' walk ([`Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8`]):
/// the pair's exchange of partial scores, 32 bytes a lane of its two waves; its units fold through the spread region.
pub(crate) const GEMMA4_EXCHANGE_SEGMENT: u32 = 2048;

/// gfx1201's full layers' workgroups a walk (kernel-forge's `GEMMA4_FULL_WALK_GROUPS`, emitted into the program).
pub(crate) const GEMMA4_FULL_WALK_GROUPS: u32 = 2;
/// gfx1201's sliding layers' workgroups a walk (kernel-forge's `GEMMA4_SLIDING_WALK_GROUPS`, emitted into the program).
pub(crate) const GEMMA4_SLIDING_WALK_GROUPS: u32 = 2;
/// **Bytes a query head takes of the region the spread walks publish through** (kernel-forge's
/// `gemma4_spread_region_bytes(1)`): each workgroup's sums at its wave rows, their maxima and totals, and a counter a
/// tile, head and half, the larger of a model's two programs' layouts. Every part is a multiple of the heads, so a
/// model's region is [`gemma4_spread_region_bytes`]. The card's memory; the counters zero when a dispatch starts (the
/// last arrival sets its counter back).
pub(crate) const GEMMA4_SPREAD_REGION_BYTES_A_HEAD: u64 = 1058816;
/// **Bytes of E2B's region** (kernel-forge's `gemma4_decode_deep_region_bytes(8, GEMMA4_E2B_DEEP_UNITS)`): its decode
/// programs' deep walk's workgroups and the spread form's units.
pub(crate) const GEMMA4_E2B_REGION_BYTES: u64 = 135282688;
/// **Bytes of E4B's region** (kernel-forge's `gemma4_decode_deep_region_bytes(8, GEMMA4_DEEP_UNITS)`).
pub(crate) const GEMMA4_E4B_REGION_BYTES: u64 = 67649536;
/// **Bytes of the 12B's region** (kernel-forge's `gemma4_decode_deep_region_bytes(16, GEMMA4_E2B_DEEP_UNITS)`): its
/// decode programs' deep walk's workgroups and the spread form's units at its sixteen heads.
pub(crate) const GEMMA4_12B_REGION_BYTES: u64 = 270565376;
/// gfx1201's E2B decode depth (kernel-forge's `GEMMA4_E2B_DEEP_FROM_POSITIONS`, emitted into the programs).
pub(crate) const GEMMA4_E2B_DEEP_FROM_POSITIONS: u32 = 1024;
/// gfx1201's E2B decode units (kernel-forge's `GEMMA4_E2B_DEEP_UNITS`, emitted into the programs).
pub(crate) const GEMMA4_E2B_DEEP_UNITS: u32 = 32;

/// Local memory of the shared full walk (kernel-forge's `GEMMA4_SHARED_GROUP_SEGMENT`): the exchange of partial scores
/// (16 KiB), then one staged tile of keys and of values (16 KiB each).
pub(crate) const GEMMA4_SHARED_GROUP_SEGMENT: u32 = 49152;
/// Local memory of the shared full walk on the eight-bit matrix instruction (kernel-forge's
/// `GEMMA4_PRODUCTS_GROUP_SEGMENT`): two exchanges of partial scores (16 KiB each) and two staged tiles of E4M3 keys and
/// values (8 KiB each).
pub(crate) const GEMMA4_PRODUCTS_GROUP_SEGMENT: u32 = 65536;
/// **Bytes of the shared full walk's region** (kernel-forge's `gemma4_shared_layout(32, 512, 16)`'s end, the deep walk's units): the counters,
/// then every unit's maxima and totals and its sums at a wave's rows.
pub(crate) const GEMMA4_SHARED_REGION_BYTES: u64 = 270_598_144;

/// **Bytes of the spread region of a model of `heads` query heads**: E2B's and E4B's eight take 16,924,672, the 12B's
/// sixteen twice that; the 31B's thirty-two the shared full walk's region, the larger.
///
/// `decode` is the region a model's full layers' decode programs take ([`decode_region_bytes`], zero for a model that
/// runs none): only E2B, E4B and the 12B are sized for their workgroups and units.
pub(crate) const fn gemma4_spread_region_bytes(heads: u32, decode: u64) -> u64 {
    let spread = heads as u64 * GEMMA4_SPREAD_REGION_BYTES_A_HEAD;
    if heads == 32 && spread < GEMMA4_SHARED_REGION_BYTES {
        GEMMA4_SHARED_REGION_BYTES
    } else if spread < decode {
        decode
    } else {
        spread
    }
}

/// **The region a layer's program's decode programs take** ([`attention_for_wave`]): E2B's and the 12B's full layers'
/// E2B's row's at their heads, E4B's the 31B's row's; zero for every other program.
pub(crate) const fn decode_region_bytes(kernel: Gemma4Kernel) -> u64 {
    match kernel {
        Gemma4Kernel::AttentionTiledFull => GEMMA4_E2B_REGION_BYTES,
        Gemma4Kernel::AttentionTiledFullKv2 => GEMMA4_E4B_REGION_BYTES,
        Gemma4Kernel::AttentionTiledFullQ16Kv1 => GEMMA4_12B_REGION_BYTES,
        _ => 0,
    }
}

/// gfx1201's sliding waves (kernel-forge's `GEMMA4_SLIDING_WALK_WAVES`, emitted into the program).
pub(crate) const GEMMA4_SLIDING_WALK_WAVES: u32 = 4;
/// gfx1201's sliding range (kernel-forge's `GEMMA4_SLIDING_RANGE_POSITIONS`, emitted into the program).
pub(crate) const GEMMA4_SLIDING_RANGE_POSITIONS: u32 = 64;
/// Local memory of the sliding layers' attention (kernel-forge's `GEMMA4_SLIDING_GROUP_SEGMENT`): the fold's maxima and
/// totals of every wave (2 KiB) and one wave's accumulators (16 KiB).
pub(crate) const GEMMA4_SLIDING_GROUP_SEGMENT: u32 = 18432;

/// Bytes of one seat's record of the tiled attention (kernel-forge's `SEAT_RECORD_BYTES`).
pub(crate) const GEMMA4_SEAT_RECORD_BYTES: usize = 64;

/// **One seat's record of the tiled attention** (`gemma4_attention_tiled_*`): the argument block a dispatch of that
/// seat's rows alone carries. `rows` consecutive query rows of one seat from position `first`, its table row of `u32`
/// blocks, the layer's keys and values at `place`, the queries and the answers at their first row.
///
/// **The program trusts the record as the key/value write trusts its row table**: the engine promises every row's
/// position within its seat's mapped blocks before the dispatch, in its admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TiledAttentionRecord {
    out: u64,
    queries: u64,
    place: PoolPlace,
    table: u64,
    first: u32,
    rows: u32,
    /// The products' tile the rows are also stored into and the tile's token of the seat's first row, where asked. The
    /// spread walk reads the token as the seat's first row of the wave (its rows' place in the spread region), so
    /// every record the engine dispatches is tiled.
    tile: Option<(u64, u32)>,
}

impl TiledAttentionRecord {
    /// # Errors
    /// No row, more rows than a seat's slot, a pool row no program reads (512 halves a key head of one or two, see
    /// [`tiled_attention`]), or a first position past 32 bits.
    pub(crate) fn new(
        out: u64,
        queries: u64,
        place: PoolPlace,
        table: u64,
        first: usize,
        rows: usize,
    ) -> Result<Self, Gemma4ArgumentError> {
        if rows == 0 || rows > (GEMMA4_TILED_SLOT_TILES * 16) as usize {
            return Err(Gemma4ArgumentError(
                "a tiled attention record of one to a slot's rows",
            ));
        }
        if !(Gemma4Kernel::ALL.into_iter().any(|kernel| {
            kernel.tiled_shape().is_some_and(|shape| {
                u64::from(shape.row_halves) * place.element_bytes() == place.row_bytes
            })
        })) {
            return Err(Gemma4ArgumentError(
                "a tiled attention over a pool row a program reads",
            ));
        }
        let first = u32::try_from(first)
            .map_err(|_| Gemma4ArgumentError("a first position past 32 bits"))?;
        Ok(Self {
            out,
            queries,
            place,
            table,
            first,
            rows: rows as u32,
            tile: None,
        })
    }

    /// **The rows also stored as the products' half-precision tile** at `tile` (`PrefillHalf`'s layout and bits over
    /// the rows' width), the seat's first row as the tile's token `token`: the output projection reads it with no
    /// `PrefillHalf` pass of its own.
    ///
    /// # Errors
    /// A null tile, or a token past 32 bits.
    pub(crate) fn tiling(mut self, tile: u64, token: usize) -> Result<Self, Gemma4ArgumentError> {
        let token =
            u32::try_from(token).map_err(|_| Gemma4ArgumentError("a tile token past 32 bits"))?;
        if tile == 0 {
            return Err(Gemma4ArgumentError("a tiled attention's tile at null"));
        }
        self.tile = Some((tile, token));
        Ok(self)
    }

    /// The record's bytes: out `0x00`, queries `0x08`, keys `0x10`, values `0x18`, the table row `0x20`, the first
    /// position `0x30`, the layer's first element `0x34`, the rows `0x38`; the tile `0x28` (null for none) and its token
    /// of the first row `0x3c`.
    pub(crate) fn bytes(&self) -> [u8; GEMMA4_SEAT_RECORD_BYTES] {
        let mut block = [0_u8; GEMMA4_SEAT_RECORD_BYTES];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.queries);
        put_u64(&mut block, 0x10, self.place.keys);
        put_u64(&mut block, 0x18, self.place.values);
        put_u64(&mut block, 0x20, self.table);
        put_u32(&mut block, 0x30, self.first);
        put_u32(&mut block, 0x34, self.place.offset as u32);
        put_u32(&mut block, 0x38, self.rows);
        if let Some((tile, token)) = self.tile {
            put_u64(&mut block, 0x28, tile);
            put_u32(&mut block, 0x3c, token);
        }
        block
    }
}

/// **The shape a tiled attention program is written for** (a row of kernel-forge's `GEMMA4_ATTENTION_PROGRAMS`): the
/// query heads, the layer's key heads, a sliding layer's window (`None` a full layer's) and the halves of a
/// `tenta_pool_runtime::KvRows` row, the layer's key heads at the record's element offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TiledShape {
    pub(crate) heads: u32,
    pub(crate) key_heads: u32,
    pub(crate) window: Option<u32>,
    pub(crate) row_halves: u32,
}

impl Gemma4Kernel {
    /// **The half-precision program a program of the FP8 cache is** (ADR-0050 amendment of 2026-12-07): its shape, its
    /// walk and its workgroups; every other program is itself.
    pub(crate) const fn over_half(self) -> Self {
        match self {
            Self::AttentionTiledSlidingQ32Kv16Fp8 => Self::AttentionTiledSlidingQ32Kv16,
            Self::AttentionSharedFullQ32Kv4Fp8 | Self::AttentionSharedFullQ32Kv4Fp8Products => {
                Self::AttentionSharedFullQ32Kv4
            }
            Self::AttentionTiledSlidingQ16Kv8Fp8 => Self::AttentionTiledSlidingQ16Kv8,
            Self::AttentionSharedFullQ16Kv2Fp8 => Self::AttentionSharedFullQ16Kv2,
            other => other,
        }
    }

    /// **The program of the FP8 cache that reads as this half-precision attention**; `None` where none is written
    /// (every shape but the 31B's).
    pub(crate) const fn over_codes(self) -> Option<Self> {
        match self {
            Self::AttentionTiledSlidingQ32Kv16 => Some(Self::AttentionTiledSlidingQ32Kv16Fp8),
            Self::AttentionSharedFullQ32Kv4 => Some(Self::AttentionSharedFullQ32Kv4Fp8),
            Self::AttentionTiledSlidingQ16Kv8 => Some(Self::AttentionTiledSlidingQ16Kv8Fp8),
            Self::AttentionSharedFullQ16Kv2 => Some(Self::AttentionSharedFullQ16Kv2Fp8),
            _ => None,
        }
    }

    /// **The one-card program a slice program walks as** (ADR-0049 amendment of 2026-12-12): its shape, its walk, its
    /// workgroups and its local memory; `None` for every other program.
    pub(crate) const fn slice_base(self) -> Option<Self> {
        Some(match self {
            Self::AttentionGridSliding => Self::AttentionTiledSliding,
            Self::AttentionGridFull => Self::AttentionTiledFull,
            Self::AttentionGridSlidingQ16Kv8 => Self::AttentionTiledSlidingQ16Kv8,
            Self::AttentionGridFullQ16Kv1 => Self::AttentionTiledFullQ16Kv1,
            Self::AttentionGridHeadRowsFullDeep => Self::AttentionHeadRowsFullDeep,
            Self::AttentionGridTiledFullDeep => Self::AttentionTiledFullDeep,
            Self::AttentionGridHeadRowsSpreadFullDeep => Self::AttentionHeadRowsSpreadFullDeep,
            Self::AttentionGridHeadRowsFullQ16Kv1Deep => Self::AttentionHeadRowsFullQ16Kv1Deep,
            Self::AttentionGridTiledFullQ16Kv1Deep => Self::AttentionTiledFullQ16Kv1Deep,
            Self::AttentionGridHeadRowsSpreadFullQ16Kv1Deep => {
                Self::AttentionHeadRowsSpreadFullQ16Kv1Deep
            }
            _ => return None,
        })
    }

    /// **The slice program of a one-card tiled attention** ([`Self::slice_base`] the other way); `None` where no slice
    /// program is written (a shape no group cuts in slices).
    pub(crate) const fn slice_program(self) -> Option<Self> {
        Some(match self {
            Self::AttentionTiledSliding => Self::AttentionGridSliding,
            Self::AttentionTiledFull => Self::AttentionGridFull,
            Self::AttentionTiledSlidingQ16Kv8 => Self::AttentionGridSlidingQ16Kv8,
            Self::AttentionTiledFullQ16Kv1 => Self::AttentionGridFullQ16Kv1,
            Self::AttentionHeadRowsFullDeep => Self::AttentionGridHeadRowsFullDeep,
            Self::AttentionTiledFullDeep => Self::AttentionGridTiledFullDeep,
            Self::AttentionHeadRowsSpreadFullDeep => Self::AttentionGridHeadRowsSpreadFullDeep,
            Self::AttentionHeadRowsFullQ16Kv1Deep => Self::AttentionGridHeadRowsFullQ16Kv1Deep,
            Self::AttentionTiledFullQ16Kv1Deep => Self::AttentionGridTiledFullQ16Kv1Deep,
            Self::AttentionHeadRowsSpreadFullQ16Kv1Deep => {
                Self::AttentionGridHeadRowsSpreadFullQ16Kv1Deep
            }
            _ => return None,
        })
    }

    /// **The shape a tiled attention program computes**, as kernel-forge's table writes it; `None` for every other
    /// program.
    pub(crate) const fn tiled_shape(self) -> Option<TiledShape> {
        let (heads, key_heads, window, row_halves) = match self {
            Self::AttentionTiledSliding => (8, 1, Some(512), 512),
            Self::AttentionTiledFull
            | Self::AttentionHeadRowsFullDeep
            | Self::AttentionTiledFullDeep
            | Self::AttentionHeadRowsSpreadFullDeep => (8, 1, None, 512),
            Self::AttentionTiledSlidingKv2 => (8, 2, Some(512), 1024),
            Self::AttentionTiledFullKv2
            | Self::AttentionHeadRowsFullKv2Deep
            | Self::AttentionTiledFullKv2Deep
            | Self::AttentionHeadRowsSpreadFullKv2Deep => (8, 2, None, 1024),
            Self::AttentionTiledSlidingQ16Kv8 => (16, 8, Some(1024), 2048),
            Self::AttentionTiledFullQ16Kv1
            | Self::AttentionHeadRowsFullQ16Kv1Deep
            | Self::AttentionTiledFullQ16Kv1Deep
            | Self::AttentionHeadRowsSpreadFullQ16Kv1Deep => (16, 1, None, 2048),
            Self::AttentionTiledSlidingQ32Kv16 => (32, 16, Some(1024), 4096),
            Self::AttentionSharedFullQ32Kv4
            | Self::AttentionHeadRowsFullQ32Kv4Fp8
            | Self::AttentionHeadRowsSpreadFullQ32Kv4Fp8
            | Self::AttentionHeadRowsFullQ32Kv4
            | Self::AttentionHeadRowsSpreadFullQ32Kv4 => (32, 4, None, 4096),
            Self::AttentionSharedFullQ16Kv2 | Self::AttentionHeadRowsFullQ16Kv2Fp8 => {
                (16, 2, None, 2048)
            }
            Self::AttentionTiledSlidingQ8Kv4 => (8, 4, Some(1024), 1024),
            Self::AttentionTiledFullQ8Kv1Row1024 => (8, 1, None, 1024),
            Self::AttentionTiledSlidingQ4Kv1 => (4, 1, Some(512), 512),
            Self::AttentionTiledFullQ4Kv1 => (4, 1, None, 512),
            // Muse Glimmer's (heads of 128): a pool row of its two key heads, a pair rank's of its one
            Self::MuseAttentionSliding => (32, 2, Some(MUSE_SLIDING_WINDOW), 256),
            Self::MuseAttentionFull => (32, 2, None, 256),
            Self::MuseAttentionRankSliding => (16, 1, Some(MUSE_SLIDING_WINDOW), 128),
            Self::MuseAttentionRankFull => (16, 1, None, 128),
            _ => return None,
        };
        Some(TiledShape {
            heads,
            key_heads,
            window,
            row_halves,
        })
    }
}

/// **The tiled attention a layer of `shape` is read by**, `None` for a shape no program computes (a decode word's
/// deep programs are chosen by the wave, [`attention_for_wave`]).
pub(crate) fn tiled_attention(shape: TiledShape) -> Option<Gemma4Kernel> {
    Gemma4Kernel::ALL.into_iter().find(|kernel| {
        !matches!(
            kernel,
            Gemma4Kernel::AttentionHeadRowsFullDeep
                | Gemma4Kernel::AttentionHeadRowsFullKv2Deep
                | Gemma4Kernel::AttentionTiledFullDeep
                | Gemma4Kernel::AttentionTiledFullKv2Deep
                | Gemma4Kernel::AttentionHeadRowsSpreadFullDeep
                | Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep
                | Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep
                | Gemma4Kernel::AttentionTiledFullQ16Kv1Deep
                | Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep
        ) && kernel.tiled_shape() == Some(shape)
    })
}

/// **Tiles of a wave's slot**: the tiles of the wave's widest seat (`widest_rows` rows) rounded up to a power of two,
/// one to [`GEMMA4_TILED_SLOT_TILES`] (2026-12-07). A decode wave's seats are a row each, so its slot is one tile, where
/// a slot of sixteen dispatched fifteen workgroups a seat that end at their first test (`.Lseat_tile`): 8,736 of the
/// 31B's full layers' workgroups at 18 seats, 576 of which answer.
pub(crate) const fn tiled_slot_tiles(kernel: Gemma4Kernel, widest_rows: u32) -> u32 {
    let tiles = widest_rows.div_ceil(rows_a_tile(kernel));
    if tiles <= 1 {
        1
    } else if tiles >= GEMMA4_TILED_SLOT_TILES {
        GEMMA4_TILED_SLOT_TILES
    } else {
        tiles.next_power_of_two()
    }
}

/// **The widest seat a wave runs the full layers' head-rows program for** (2026-12-07): sixteen rows, a decode row or a
/// verify block, eight tiles of two tokens; a wider wave runs the shared walk, whose rows' bits are the same.
pub(crate) const GEMMA4_HEAD_ROWS_WIDEST: usize = 16;

/// **The 31B's full layers' program over the FP8 cache for a wave whose widest seat holds `widest_rows`**: the head-rows
/// program up to [`GEMMA4_HEAD_ROWS_WIDEST`], the shared walk past it; every other program is itself.
///
/// **A wave of few seats deep in their keys runs the spread program** (2026-12-08): at most
/// [`GEMMA4_HEAD_ROWS_SPREAD_SEATS`] seats, the deepest reaching [`GEMMA4_HEAD_ROWS_SPREAD_FROM`] positions or more, run
/// [`Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8`], whose eight units of the walk are workgroups of their own;
/// every choice is the same bits (the backend's permanent test holds the three programs to them), so the choice follows
/// the wave. `seats` and `deepest` are the wave's seats and the most positions any of them reaches.
pub(crate) const fn attention_for_rows(
    kernel: Gemma4Kernel,
    widest_rows: usize,
    (seats, deepest): (usize, usize),
) -> Gemma4Kernel {
    if widest_rows > GEMMA4_HEAD_ROWS_WIDEST {
        return kernel;
    }
    match kernel {
        Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8
            if seats <= GEMMA4_HEAD_ROWS_SPREAD_SEATS
                && deepest >= GEMMA4_HEAD_ROWS_SPREAD_FROM =>
        {
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8
        }
        Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8 => Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8,
        // (the half-precision cache's: the same choice over its own programs, the same bits)
        Gemma4Kernel::AttentionSharedFullQ32Kv4
            if seats <= GEMMA4_HEAD_ROWS_SPREAD_SEATS
                && deepest >= GEMMA4_HEAD_ROWS_SPREAD_FROM =>
        {
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4
        }
        Gemma4Kernel::AttentionSharedFullQ32Kv4 => Gemma4Kernel::AttentionHeadRowsFullQ32Kv4,
        // (a pair's rank: its head-rows program, the rank's shared walk's bits)
        Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8 => Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8,
        other => other,
    }
}

/// **The 31B's full layers' program for a wave of the engine**: [`attention_for_rows`]'s choice, and where that is the
/// shared walk over the FP8 cache on a prompt wave of the FP8 prompt mode (`fp8_prompt`, the wave's products on the
/// eight-bit matrix instruction), the same walk on it ([`Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products`], ADR-0016
/// amendment of 2026-12-10). The exact prompt (`--prompt-precision exact`) and every other wave keep their programs.
///
/// **A decode or verify word** (`prompt_word` false) of E2B's and E4B's full layers runs the deep walk's head-rows
/// programs ([`Gemma4Kernel::AttentionHeadRowsFullDeep`], [`Gemma4Kernel::AttentionHeadRowsFullKv2Deep`], 2026-12-11),
/// their per-head form where a seat holds more than [`GEMMA4_HEAD_ROWS_WIDEST`] rows (the same bits), and a prompt word
/// the per-head programs: a token is a prompt token or a decode token, never both, so a row's bits are a function of
/// its own position and kind, alone and in any wave.
pub(crate) const fn attention_for_wave(
    kernel: Gemma4Kernel,
    widest_rows: usize,
    (seats, deepest): (usize, usize),
    (fp8_prompt, prompt_word): (bool, bool),
) -> Gemma4Kernel {
    match attention_for_rows(kernel, widest_rows, (seats, deepest)) {
        Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8 if fp8_prompt => {
            Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products
        }
        Gemma4Kernel::AttentionTiledFull if !prompt_word => {
            if widest_rows > GEMMA4_HEAD_ROWS_WIDEST {
                Gemma4Kernel::AttentionTiledFullDeep
            } else if seats <= GEMMA4_E_SPREAD_SEATS && deepest >= GEMMA4_E_SPREAD_FROM {
                Gemma4Kernel::AttentionHeadRowsSpreadFullDeep
            } else {
                Gemma4Kernel::AttentionHeadRowsFullDeep
            }
        }
        Gemma4Kernel::AttentionTiledFullKv2 if !prompt_word => {
            if widest_rows > GEMMA4_HEAD_ROWS_WIDEST {
                Gemma4Kernel::AttentionTiledFullKv2Deep
            } else if seats <= GEMMA4_E_SPREAD_SEATS && deepest >= GEMMA4_E_SPREAD_FROM {
                Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep
            } else {
                Gemma4Kernel::AttentionHeadRowsFullKv2Deep
            }
        }
        Gemma4Kernel::AttentionTiledFullQ16Kv1 if !prompt_word => {
            if widest_rows > GEMMA4_HEAD_ROWS_WIDEST {
                Gemma4Kernel::AttentionTiledFullQ16Kv1Deep
            } else if seats <= GEMMA4_E_SPREAD_SEATS && deepest >= GEMMA4_E_SPREAD_FROM {
                Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep
            } else {
                Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep
            }
        }
        other => other,
    }
}

/// **The most seats a wave runs the spread program for** (gfx1201, measured again 2026-12-08 on card 0 after the deep
/// walk, one call of the full layers' decode attention, seats one row each at a depth, diagnostic:
/// `evidence/TF-P02-104/gemma4-31b-amd-deep-walk-20261208.md`): one seat 0.0319 against 0.0392 ms at 2,047 positions and
/// 0.886 against 1.071 at 122,879; two seats 0.940 against 1.074 there and 0.0674 against 0.0673 at 4,095; four 0.118
/// against 0.112 at 4,095, 0.579 against 0.539 at 32,767 and 2.029 against 1.717 at 122,879 (past the depth the head-rows
/// program's sixteen workgroups a seat fill the card from four seats on, where the spread program's units pay their fold).
pub(crate) const GEMMA4_HEAD_ROWS_SPREAD_SEATS: usize = 2;
/// **Positions from which the deepest seat of such a wave runs the spread program** (gfx1201, the same measurement:
/// ahead from the shallowest depth measured, 2,047; a shallower walk is a few ranges, where every unit's publication
/// and the fold are most of the call).
pub(crate) const GEMMA4_HEAD_ROWS_SPREAD_FROM: usize = 2048;
/// **The most seats a decode word of E2B or E4B runs the spread form for** (gfx1201, 2026-12-11, the 31B's row).
pub(crate) const GEMMA4_E_SPREAD_SEATS: usize = 2;
/// **Positions from which the deepest seat of such a word runs the spread form** (gfx1201, 2026-12-11, served on card 1,
/// E2B one client under its 32-unit walk from 1,024 positions, the head-rows form against the spread form from 2,048:
/// 228.8 against 224.0 t/s at 8K and 198.7 against 197.3 at 32K, 170.3 against 171.8 at 64K and 133.1 against 136.5 at
/// 128K): a unit a workgroup pays its global fold, which the head-rows form's four pairs a workgroup fold in local memory,
/// and is ahead only where each unit walks many ranges. `evidence/TF-P02-104/amd-gemma4-e2b-decode-units-20261211.md`.
pub(crate) const GEMMA4_E_SPREAD_FROM: usize = 49152;

/// **Whether a program is a head-rows program**: a tile's sixteen rows a key head's query heads over its tokens.
const fn head_rows(kernel: Gemma4Kernel) -> bool {
    matches!(
        kernel,
        Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8
            | Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8
            | Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8
            | Gemma4Kernel::AttentionHeadRowsFullQ32Kv4
            | Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4
            | Gemma4Kernel::AttentionHeadRowsFullDeep
            | Gemma4Kernel::AttentionHeadRowsFullKv2Deep
            | Gemma4Kernel::AttentionHeadRowsSpreadFullDeep
            | Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep
            | Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep
            | Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep
    )
}

/// **Tokens one tile of a tiled attention holds**: sixteen, or a head-rows program's sixteen rows over a key head's
/// query heads (two tokens of eight query heads, four of E4B's four).
const fn rows_a_tile(kernel: Gemma4Kernel) -> u32 {
    // (a slice program's tile is its one-card program's)
    let kernel = match kernel.slice_base() {
        Some(base) => base,
        None => kernel,
    };
    if !head_rows(kernel) {
        return 16;
    }
    match kernel.tiled_shape() {
        Some(shape) => 16 / (shape.heads / shape.key_heads),
        None => 16,
    }
}

/// **Workgroups one tile of a seat's slot takes**: the program's heads times its walk's workgroups, or a shared walk's
/// key heads times its units; zero for a program that is not a tiled attention.
const fn tile_workgroups(kernel: Gemma4Kernel) -> u32 {
    // (a slice program's workgroups are its one-card program's)
    let kernel = match kernel.slice_base() {
        Some(base) => base,
        None => kernel,
    };
    let rule = gemma4_walk_rule(GEMMA4_TARGET);
    // (the head-rows programs: a tile's key heads times the walk's workgroups, or its units where each is one)
    if head_rows(kernel) {
        // (the 31B's and a pair's rank's: the deep walk's units, or their workgroups of the walk's pairs)
        let groups = match kernel {
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8
            | Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4 => rule.deep_units,
            Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8
            | Gemma4Kernel::AttentionHeadRowsFullQ32Kv4
            | Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8
            | Gemma4Kernel::AttentionHeadRowsFullKv2Deep => rule.deep_units / rule.pairs,
            // (one key head's, E2B's and the 12B's: E2B's row's units, a workgroup each in the spread form)
            Gemma4Kernel::AttentionHeadRowsFullDeep
            | Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep => rule.e2b_deep_units / rule.pairs,
            Gemma4Kernel::AttentionHeadRowsSpreadFullDeep
            | Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep => rule.e2b_deep_units,
            Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep => rule.deep_units,
            _ => rule.groups,
        };
        return match kernel.tiled_shape() {
            Some(shape) => shape.key_heads * groups,
            None => 0,
        };
    }
    // (the eight-bit prompt walk: its key heads times its own units)
    if matches!(kernel, Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products) {
        return match kernel.over_half().tiled_shape() {
            Some(shape) => shape.key_heads * GEMMA4_PRODUCTS_DEEP_UNITS,
            None => 0,
        };
    }
    // (a program of the FP8 cache dispatches as its half-precision program)
    let kernel = kernel.over_half();
    if matches!(
        kernel,
        Gemma4Kernel::AttentionSharedFullQ32Kv4 | Gemma4Kernel::AttentionSharedFullQ16Kv2
    ) {
        return match kernel.tiled_shape() {
            Some(shape) => shape.key_heads * rule.deep_units,
            None => 0,
        };
    }
    // (E2B's and E4B's per-head decode programs: a head's deep walk's workgroups, those past the first two ending at once
    // where they hold no range of the tile)
    if matches!(
        kernel,
        Gemma4Kernel::AttentionTiledFullDeep | Gemma4Kernel::AttentionTiledFullQ16Kv1Deep
    ) {
        return match kernel.tiled_shape() {
            Some(shape) => shape.heads * (rule.e2b_deep_units / rule.pairs),
            None => 0,
        };
    }
    if matches!(kernel, Gemma4Kernel::AttentionTiledFullKv2Deep) {
        return match kernel.tiled_shape() {
            Some(shape) => shape.heads * (rule.deep_units / rule.pairs),
            None => 0,
        };
    }
    // (Muse Glimmer's full layers run the sliding walk with no window: its workgroups)
    if matches!(
        kernel,
        Gemma4Kernel::MuseAttentionFull | Gemma4Kernel::MuseAttentionRankFull
    ) {
        return match kernel.tiled_shape() {
            Some(shape) => shape.heads * rule.sliding_groups,
            None => 0,
        };
    }
    match kernel.tiled_shape() {
        Some(shape) => {
            shape.heads
                * if shape.window.is_some() {
                    rule.sliding_groups
                } else {
                    rule.groups
                }
        }
        None => 0,
    }
}

/// **The tiled attention's workgroups over `seats` records in slots of `slot_tiles` tiles, the last of `last_rows`
/// rows** ([`tiled_slot_tiles`] of the wave's widest seat): a slot of tiles times [`tile_workgroups`] for every seat but
/// the last, and the last seat's tiles up to its rows; zero for a program that is not a tiled attention. Within a
/// seat's slot a workgroup's tile is its outermost figure (kernel-forge's decode: the walk's workgroup, then the head,
/// then the tile), so the workgroups past the last seat's rows are the dispatch's tail, each of which would end at its
/// first test (`.Lseat_tile`); they are not dispatched. A shared walk numbers a seat's tiles within their power of two,
/// its lowest bits. What every dispatched workgroup computes is unchanged, and so is every bit.
pub(crate) const fn tiled_attention_workgroups(
    kernel: Gemma4Kernel,
    seats: u32,
    slot_tiles: u32,
    last_rows: u32,
) -> u32 {
    let tile = tile_workgroups(kernel);
    if seats == 0 || tile == 0 {
        return 0;
    }
    let tiles = if matches!(
        kernel.over_half(),
        Gemma4Kernel::AttentionSharedFullQ32Kv4 | Gemma4Kernel::AttentionSharedFullQ16Kv2
    ) {
        tiled_slot_tiles(kernel, last_rows)
    } else {
        last_rows.div_ceil(rows_a_tile(kernel))
    };
    let last_tiles = if tiles < slot_tiles {
        tiles
    } else {
        slot_tiles
    };
    (seats - 1) * slot_tiles * tile + last_tiles * tile
}

/// **The tiled attention's arguments**: the seat records, the spread region, then the slot's shift (kernel-forge's
/// `GEMMA4_SLOT_SHIFT_ARGUMENT`): the workgroups of a seat's slot of `slot_tiles` tiles, as a shift.
pub(crate) fn tiled_attention_arguments(
    kernel: Gemma4Kernel,
    records: u64,
    spread: u64,
    slot_tiles: u32,
) -> [u8; 24] {
    let mut bytes = [0_u8; 24];
    bytes[..8].copy_from_slice(&records.to_le_bytes());
    bytes[8..16].copy_from_slice(&spread.to_le_bytes());
    let shift = (slot_tiles * tile_workgroups(kernel)).trailing_zeros();
    bytes[16..20].copy_from_slice(&shift.to_le_bytes());
    bytes
}

/// **A slice program's arguments** (ADR-0049 amendment of 2026-12-12): [`tiled_attention_arguments`], then at
/// [`GEMMA4_GRID_ARGUMENT`] the card's slice, its group's slices as a power of two and the wave's rows (the records'
/// rows a run of 256 columns).
pub(crate) fn slice_attention_arguments(
    kernel: Gemma4Kernel,
    (records, spread): (u64, u64),
    slot_tiles: u32,
    (slice, slices, rows): (u32, u32, u32),
) -> [u8; GRID_KERNARG_BYTES as usize] {
    let mut bytes = [0_u8; GRID_KERNARG_BYTES as usize];
    bytes[..24].copy_from_slice(&tiled_attention_arguments(
        kernel, records, spread, slot_tiles,
    ));
    let at = GEMMA4_GRID_ARGUMENT;
    bytes[at..at + 4].copy_from_slice(&slice.to_le_bytes());
    bytes[at + 4..at + 8].copy_from_slice(&slices.trailing_zeros().to_le_bytes());
    bytes[at + 8..at + 12].copy_from_slice(&rows.to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(block: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(block[at..at + 4].try_into().expect("4"))
    }

    /// **A shape a program cannot take is refused before anything runs**, and the blocks carry the words the programs
    /// read.
    #[test]
    fn the_grid_and_the_blocks_follow_the_shape() {
        // a token at or past the table's rows is refused before any dispatch
        assert!(GatherArguments::new(1, 2, 3, &[0, 9], 10, 256, 1.0).is_ok());
        assert!(GatherArguments::new(1, 2, 3, &[0, 10], 10, 256, 1.0).is_err());
        assert!(GatherArguments::new(1, 2, 3, &[], 10, 256, 1.0).is_err());
        let block = GatherArguments::new(1, 2, 3, &[4], 10, 512, 2.0)
            .expect("the arguments")
            .kernarg();
        assert_eq!((word(&block, 0x1c), word(&block, 0x20)), (2, 10));
        let norm = NormArguments::new(1, 2, None, 24, 256, 1e-6).expect("heads");
        assert_eq!(norm.workgroups(), 24);
        assert_eq!(word(&norm.kernarg(), 0x2c), 0);
        assert_eq!(word(&norm.adding().scaled_by(9).kernarg(), 0x2c), 1);
        assert_eq!(word(&norm.kernarg(), 0x30), 256.0_f32.to_bits());
        assert!(NormArguments::new(1, 2, None, 1, 2560, 1e-6).is_ok());
        assert!(NormArguments::new(1, 2, None, 1, 3840, 1e-6).is_ok());
        assert!(NormArguments::new(1, 2, None, 1, 5376, 1e-6).is_ok());
        assert!(NormArguments::new(1, 2, None, 1, 5632, 1e-6).is_err());
        assert!(NormArguments::new(1, 2, None, 1, 100, 1e-6).is_err());
        assert_eq!(
            GeluArguments::new(1, 2, 3, 257).expect("gelu").workgroups(),
            2
        );
    }

    /// **A seat's record of the tiled attention is the argument block kernel-forge's all-seats program reads**, and a
    /// record the program cannot take is refused before anything runs.
    ///
    /// **Mutation caught:** a field at another offset, the slot's rows bound by anything but its eight tiles, or the
    /// grid other than eight tiles of eight heads a seat.
    #[test]
    fn a_tiled_attention_record_is_the_programs_argument_block() {
        let place = PoolPlace {
            keys: 0x1000,
            values: 0x2000,
            row_bytes: 1024,
            offset: 256,
            codes: false,
        };
        let record =
            TiledAttentionRecord::new(0x10, 0x20, place, 0x30, 700, 256).expect("a record");
        let bytes = record.bytes();
        let long = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8"));
        assert_eq!(
            [long(0x00), long(0x08), long(0x10), long(0x18), long(0x20)],
            [0x10, 0x20, 0x1000, 0x2000, 0x30]
        );
        assert_eq!(long(0x28), 0);
        assert_eq!(
            [word(&bytes, 0x30), word(&bytes, 0x34), word(&bytes, 0x38)],
            [700, 256, 256]
        );
        assert!(TiledAttentionRecord::new(0x10, 0x20, place, 0x30, 0, 0).is_err());
        assert!(TiledAttentionRecord::new(0x10, 0x20, place, 0x30, 0, 257).is_err());
        // E4B's row of two key heads, the 12B's of 2,048 halves and the 31B's of 4,096 are read; a row no program reads
        // is refused
        for (row_bytes, read) in [
            (2048, true),
            (4096, true),
            (8192, true),
            (16384, false),
            (3072, false),
        ] {
            let row = PoolPlace { row_bytes, ..place };
            assert_eq!(
                TiledAttentionRecord::new(0x10, 0x20, row, 0x30, 0, 1).is_ok(),
                read,
                "a row of {row_bytes} bytes"
            );
        }
        let shape = |heads, key_heads, window, row_halves| TiledShape {
            heads,
            key_heads,
            window,
            row_halves,
        };
        assert_eq!(
            [
                shape(8, 1, Some(512), 512),
                shape(8, 1, None, 512),
                shape(8, 2, Some(512), 1024),
                shape(8, 2, None, 1024),
                shape(16, 8, Some(1024), 2048),
                shape(16, 1, None, 2048),
                shape(32, 16, Some(1024), 4096),
                shape(32, 4, None, 4096),
                shape(16, 2, None, 2048),
                shape(8, 4, Some(1024), 1024),
                shape(8, 1, None, 1024),
                shape(4, 1, Some(512), 512),
                shape(4, 1, None, 512),
            ]
            .map(tiled_attention),
            [
                Some(Gemma4Kernel::AttentionTiledSliding),
                Some(Gemma4Kernel::AttentionTiledFull),
                Some(Gemma4Kernel::AttentionTiledSlidingKv2),
                Some(Gemma4Kernel::AttentionTiledFullKv2),
                Some(Gemma4Kernel::AttentionTiledSlidingQ16Kv8),
                Some(Gemma4Kernel::AttentionTiledFullQ16Kv1),
                Some(Gemma4Kernel::AttentionTiledSlidingQ32Kv16),
                Some(Gemma4Kernel::AttentionSharedFullQ32Kv4),
                Some(Gemma4Kernel::AttentionSharedFullQ16Kv2),
                Some(Gemma4Kernel::AttentionTiledSlidingQ8Kv4),
                Some(Gemma4Kernel::AttentionTiledFullQ8Kv1Row1024),
                Some(Gemma4Kernel::AttentionTiledSlidingQ4Kv1),
                Some(Gemma4Kernel::AttentionTiledFullQ4Kv1),
            ]
        );
        // a window, a group or a row the table does not hold is no program's
        for missing in [
            shape(8, 1, Some(1024), 512),
            shape(16, 8, Some(512), 2048),
            shape(16, 2, None, 1024),
            shape(16, 1, None, 4096),
            shape(32, 16, Some(1024), 2048),
            shape(32, 8, None, 4096),
        ] {
            assert_eq!(tiled_attention(missing), None, "{missing:?}");
        }
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledSlidingKv2, 3, 16, 256),
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledSliding, 3, 16, 256)
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledSlidingQ16Kv8, 3, 16, 256),
            2 * tiled_attention_workgroups(Gemma4Kernel::AttentionTiledSliding, 3, 16, 256)
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFullQ16Kv1, 3, 16, 256),
            3 * 256 * GEMMA4_FULL_WALK_GROUPS
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::Norm, 3, 16, 256),
            0
        );
        // the shared full walk: a tile's four key heads times its deep walk's sixteen units, a seat's slot of sixteen
        // tiles (a unit with no range of its tile ends at once)
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionSharedFullQ32Kv4, 2, 16, 17),
            16 * 64 + 2 * 64
        );
        // its last seat's tiles rounded up to a power of two, the lowest bits of a workgroup's number
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionSharedFullQ32Kv4, 1, 16, 33),
            4 * 64
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionSharedFullQ32Kv4, 1, 16, 129),
            16 * 64
        );
        let tile = 8 * GEMMA4_FULL_WALK_GROUPS;
        // the last seat's slot cut at its rows' tiles: one row a tile, seventeen two, thirty-three three, a whole slot
        // past 240
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 1, 16, 33),
            3 * tile
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 1, 16, 1),
            tile
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 3, 16, 17),
            2 * 16 * tile + 2 * tile
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 2, 16, 241),
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 2, 16, 256)
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 0, 16, 0),
            0
        );
        // a decode wave's slot is one tile: eighteen one-row seats of the 31B's full walk take 18 · 32 workgroups
        // where a slot of sixteen took 17 · 16 · 32 + 32
        let full = Gemma4Kernel::AttentionTiledFull;
        assert_eq!(tiled_slot_tiles(full, 1), 1);
        assert_eq!(tiled_slot_tiles(full, 17), 2);
        assert_eq!(tiled_slot_tiles(full, 33), 4);
        assert_eq!(tiled_slot_tiles(full, 256), 16);
        // the head-rows program: two tokens a tile, a tile's key heads times the deep walk's workgroups (those past the
        // first two end at once where they hold no range); a one-row wave of eighteen seats is 18 · 16 workgroups of
        // four pairs where the shared walk's is 18 · 64 of sixteen waves
        let rows = Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8;
        let shared = Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8;
        let spread = Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8;
        let deep = GEMMA4_HEAD_ROWS_SPREAD_FROM;
        assert_eq!(attention_for_rows(shared, 1, (18, 2048)), rows);
        assert_eq!(attention_for_rows(shared, 17, (1, 2048)), shared);
        assert_eq!(attention_for_rows(full, 1, (1, deep)), full);
        // few seats deep in their keys: every unit of the walk a workgroup of its own (the same bits)
        assert_eq!(attention_for_rows(shared, 1, (1, deep)), spread);
        assert_eq!(
            attention_for_rows(shared, 16, (GEMMA4_HEAD_ROWS_SPREAD_SEATS, deep)),
            spread
        );
        assert_eq!(attention_for_rows(shared, 1, (1, deep - 1)), rows);
        assert_eq!(
            attention_for_rows(shared, 1, (GEMMA4_HEAD_ROWS_SPREAD_SEATS + 1, deep)),
            rows
        );
        assert_eq!(attention_for_rows(shared, 17, (1, deep)), shared);
        // the half-precision cache's walk takes the same choice over its own programs, the same grids
        let half = Gemma4Kernel::AttentionSharedFullQ32Kv4;
        let half_rows = Gemma4Kernel::AttentionHeadRowsFullQ32Kv4;
        let half_spread = Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4;
        assert_eq!(attention_for_rows(half, 1, (18, 2048)), half_rows);
        assert_eq!(attention_for_rows(half, 1, (1, deep)), half_spread);
        assert_eq!(attention_for_rows(half, 1, (1, deep - 1)), half_rows);
        assert_eq!(attention_for_rows(half, 17, (1, deep)), half);
        assert_eq!(tiled_attention_workgroups(half_spread, 1, 1, 1), 64);
        assert_eq!(tiled_attention_workgroups(half_rows, 18, 1, 1), 18 * 16);
        assert_eq!(tiled_slot_tiles(half_rows, 16), 8);
        assert_eq!(tiled_attention_workgroups(spread, 1, 1, 1), 64);
        assert_eq!(tiled_slot_tiles(spread, 16), 8);
        assert_eq!(tiled_slot_tiles(rows, 1), 1);
        assert_eq!(tiled_slot_tiles(rows, 3), 2);
        assert_eq!(tiled_slot_tiles(rows, 16), 8);
        assert_eq!(tiled_attention_workgroups(rows, 18, 1, 1), 18 * 16);
        assert_eq!(tiled_attention_workgroups(rows, 2, 8, 5), 8 * 16 + 3 * 16);
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8, 18, 1, 1),
            18 * 64
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledSlidingQ32Kv16Fp8, 18, 1, 1),
            18 * 64
        );
        // a slot of four tiles: the seats but the last four tiles each, the last its own
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 3, 4, 17),
            2 * 4 * tile + 2 * tile
        );
        // the shift names a slot's workgroups: a tile's times the slot's tiles
        let shift = |kernel, slot| {
            u32::from_le_bytes(
                tiled_attention_arguments(kernel, 0, 0, slot)[16..20]
                    .try_into()
                    .expect("4"),
            )
        };
        assert_eq!(shift(Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8, 1), 6);
        assert_eq!(shift(Gemma4Kernel::AttentionSharedFullQ32Kv4, 16), 10);
        assert_eq!(shift(Gemma4Kernel::AttentionTiledSlidingQ32Kv16Fp8, 1), 6);
        assert_eq!(shift(Gemma4Kernel::AttentionTiledFull, 16), 8);
        // E2B's and E4B's decode programs: a tile's key heads times the deep walk's workgroups (E2B's eight of its own
        // row's 32 units, E4B's four), a decode wave's slot one tile, a tile two tokens of E2B's eight query heads and
        // four of E4B's four; a prompt word keeps the per-head programs
        assert_eq!(shift(Gemma4Kernel::AttentionHeadRowsFullDeep, 1), 3);
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionHeadRowsFullKv2Deep, 3, 1, 1),
            3 * 8
        );
        assert_eq!(rows_a_tile(Gemma4Kernel::AttentionHeadRowsFullDeep), 2);
        assert_eq!(rows_a_tile(Gemma4Kernel::AttentionHeadRowsFullKv2Deep), 4);
        assert_eq!(rows_a_tile(Gemma4Kernel::AttentionHeadRowsFullQ32Kv4), 2);
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionHeadRowsFullKv2Deep, 1, 4, 7),
            2 * 8
        );
        // few seats deep in their keys run the spread form (the same bits), more seats or a shallow one the head rows
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFullKv2,
                1,
                (GEMMA4_E_SPREAD_SEATS + 1, 100_000),
                (false, false)
            ),
            Gemma4Kernel::AttentionHeadRowsFullKv2Deep
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFull,
                1,
                (1, GEMMA4_E_SPREAD_FROM - 1),
                (false, false)
            ),
            Gemma4Kernel::AttentionHeadRowsFullDeep
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFull,
                1,
                (GEMMA4_E_SPREAD_SEATS, GEMMA4_E_SPREAD_FROM),
                (false, false)
            ),
            Gemma4Kernel::AttentionHeadRowsSpreadFullDeep
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFullKv2,
                16,
                (1, 100_000),
                (false, false)
            ),
            Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep
        );
        // the spread form: a workgroup a unit of the deep walk, E2B's by its own row
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionHeadRowsSpreadFullDeep, 2, 1, 1),
            2 * GEMMA4_E2B_DEEP_UNITS
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep, 1, 1, 1),
            2 * GEMMA4_DEEP_UNITS
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFull,
                16,
                (1, 100_000),
                (false, true)
            ),
            Gemma4Kernel::AttentionTiledFull
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFull,
                17,
                (1, 100_000),
                (false, false)
            ),
            Gemma4Kernel::AttentionTiledFullDeep
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFullKv2Deep, 2, 2, 17),
            2 * 2 * 32
        );
        assert_eq!(shift(rows, 1), 4);
        assert_eq!(shift(rows, 8), 7);
        // the deep walk keyed by a row's own length: its keys from 8,192 on walked by sixteen units
        let rule = gemma4_walk_rule(GEMMA4_TARGET);
        assert_eq!(rule.full_units_of_row(8192), 8);
        assert_eq!(rule.full_units_of_row(8193), 16);
        assert_eq!(rule.full_units_of_row(122_880), 16);
        // a model's region by the programs it runs: E2B's, E4B's and the 12B's decode programs take theirs
        assert_eq!(gemma4_spread_region_bytes(8, 0), 8_470_528);
        assert_eq!(gemma4_spread_region_bytes(16, 0), 2 * 8_470_528);
        for kernel in [
            Gemma4Kernel::AttentionTiledFull,
            Gemma4Kernel::AttentionTiledFullKv2,
            Gemma4Kernel::AttentionTiledFullQ16Kv1,
        ] {
            assert_eq!(
                gemma4_spread_region_bytes(16, decode_region_bytes(kernel)),
                decode_region_bytes(kernel).max(2 * 8_470_528)
            );
        }
        assert_eq!(
            decode_region_bytes(Gemma4Kernel::AttentionTiledFullQ16Kv1),
            2 * decode_region_bytes(Gemma4Kernel::AttentionTiledFull)
        );
        // the 12B's decode rows: one token of its sixteen heads a tile, E2B's row of the walk
        assert_eq!(
            rows_a_tile(Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep),
            1
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFullQ16Kv1,
                1,
                (1, 100),
                (false, false)
            ),
            Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFullQ16Kv1,
                1,
                (1, 100),
                (false, true)
            ),
            Gemma4Kernel::AttentionTiledFullQ16Kv1
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFullQ16Kv1,
                1,
                (1, 60_000),
                (false, false)
            ),
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep
        );
        assert_eq!(
            attention_for_wave(
                Gemma4Kernel::AttentionTiledFullQ16Kv1,
                17,
                (1, 100),
                (false, false)
            ),
            Gemma4Kernel::AttentionTiledFullQ16Kv1Deep
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep, 2, 1, 1),
            2 * rule.e2b_deep_units / rule.pairs
        );
        // a pair's rank's full layers: its shared walk's sixteen units a key head, its head rows' four workgroups
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8, 1, 1, 1),
            2 * 16
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8, 1, 1, 1),
            2 * 4
        );
        assert_eq!(
            attention_for_rows(Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8, 1, (1, 100_000)),
            Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8
        );
        assert_eq!(GEMMA4_SEAT_RECORD_BYTES, 64);
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledFull, 3, 16, 256),
            3 * 128 * GEMMA4_FULL_WALK_GROUPS
        );
        assert_eq!(
            tiled_attention_workgroups(Gemma4Kernel::AttentionTiledSliding, 3, 16, 256),
            3 * 128 * GEMMA4_SLIDING_WALK_GROUPS
        );
    }

    #[test]
    fn every_program_states_its_block_and_workgroup() {
        for kernel in Gemma4Kernel::ALL {
            // (the tiled attention's block is the address of its seats' records; the norm's is its chain's three)
            assert!(kernel.kernarg_bytes() >= 8 && kernel.kernarg_bytes() <= 384);
            assert!(kernel.threads() > 0);
            assert_eq!(Gemma4Kernel::ALL[kernel.index()], kernel);
        }
    }
}
