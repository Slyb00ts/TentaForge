// =============================================================================
// File: dense_gemma4.rs
// Description: Gemma 4's text forward pass (E2B, E4B, the 12B and the 31B: GGUF `gemma4`, Q4_0 layers, the Q6_K word
//              table, and where the block has them the Q6_K per-layer table and the F16 per-layer projection) as a program
//              of the dense engine on sm_86 and sm_121a: every layer's key and value heads at its place of the pool's rows
//              (`tenta_pool_runtime::KvRows`) and its attention read there (the sliding layers through their window, the
//              full layers' heads of 512 over every position), a full layer's values from its keys where the block says
//              so, and the prefill skip past the last layer that owns keys and values.
// Example: let engine = DenseEngine::from_gemma4(&card, &metadata, &(&weights[..], &constants[..]), limits, false)?;
// =============================================================================

//! **The step** (`tenta_backend_cpu`'s Gemma 4 engine is the definition, ADR-0016 amendment of 2026-12-02, row 6): the
//! word table's rows gathered from the one interleaved copy the tied head reads, scaled by the embedding scale; the
//! per-layer inputs where the block has them (the `F16` projection of the scaled rows, the per-layer table's rows, normed,
//! scaled and summed; the 12B and the 31B have none); per layer the attention norm, the query (and an owning layer's key
//! and value: none where its values are its keys, the 12B's and 31B's full layers) products, the head norms and the
//! rotary from the host's angle tables, an owning layer's keys and values written at its place, the attention at the
//! producer's place (unscaled scores, a sliding layer through its window), the output product and the sandwich norm,
//! the tanh `GeGLU` feed-forward and its sandwich, the per-layer gate against the layer's input, its projection, the
//! last sandwich and the layer's output scale (without per-layer inputs the feed-forward's sandwich is the last, scaled);
//! then the output norm and the tied `Q6_K` head. The logits are the raw
//! head: the soft cap is the host's pick definition.
//!
//! **The prefill skip (decision 7).** From the first layer past the last owning one a pass carries only the rows whose
//! output is read ([`RowsRead`]): each seat's last row of a prompt pass, every row of a decode step or a verify
//! segment, none of a chunk before a prompt's last. The rows kept are gathered once; every operation of a row is its
//! own, so a row read answers the bits a pass carrying every row answers. The per-layer inputs of the layers past the
//! skip are projected and normed only for the rows that reach them: none of a chunk before a prompt's last, each seat's
//! last row of the last (a second launch of the projection and of the inputs over those rows alone, pitched a seat
//! apart).
//!
//! **Launches a pass**: the word gather, the entry norm, the per-layer projection (the matrix-vector product in
//! launches of at most eight tokens below 17 tokens, one launch of the tiled product from 17, the same bits), the
//! per-layer table's gather, the per-layer inputs and the two angle gathers. **A layer**: the query product (and the
//! key and value products), the head preparation (an owning layer's keys and values written at its place of the pools),
//! the attention (the split kernels and their combine, which writes the output product's activations where the pass
//! has no ring; else the quantiser after it) and the output product, the sandwich, the gate and up products, the
//! `GeGLU`, the down product, the plain sandwich, the per-layer gate product, its `GeGLU`, the projection product and
//! the scaled sandwich. **The cut** (a prompt pass reading each seat's last row): five row gathers, two angle gathers,
//! the cut rows' norm, and the second per-layer projection and inputs over the layers past the skip (more than one row
//! a seat). **The head**: the output norm and the `Q6_K` product in launches of at most eight rows.

use std::collections::BTreeMap;
use std::sync::Arc;

use tenta_core_types::encoding_code::{
    BF16_RESIDENT, MLX_AFFINE_RESIDENT, MXFP4_RESIDENT, NVFP4_RESIDENT,
};
use tenta_core_types::encoding_code::{Q4_0_BLOCK_BYTES, Q4_0_SOURCE};
use tenta_execution_artifact::{
    GEMMA4_BF16, GEMMA4_F16, GEMMA4_F32, GEMMA4_FULL_ATTENTION, GEMMA4_Q6_K, GEMMA4_TABLE_SOURCE,
    GEMMA4_VALUES_FROM_KEYS, Gemma4Metadata, ResidentMetadata, ResidentMetadataSource,
};
use tenta_pool_runtime::{KvLanes, KvRows, ring_blocks};
use tenta_schedule::rotary::{
    PerLayerScales, divided_frequencies, half_frequencies, rotary_angles,
};
use tenta_schedule::shared_kv::{RowsRead, skip_from};

use super::{DenseBuffers, DenseEngine, DenseProgram, DenseShape, R, dense_pool, dense_pools};
use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, Function, LoadedModule, Stream};
use crate::emitter::kernels::gemma4_kernels::{self, ActivationBlocks, SandwichThen};
use crate::emitter::kernels::{
    bf16_gemm, elementwise, embedding_gather, gemma4_head, gemma4_projection, greedy_pick,
    k_slices, kquant_gemm, mxfp4_gemm, mxfp4_quantize, paged_flash_decode, paged_flash_split,
    q4_0_gemm, q8_gemm,
};
use crate::engine::pass_attention::{PassAttention, QuantisedRows, SliceAttention, WindowedPlace};
use crate::engine::{
    BlockScaledKernel, CUDA_POOL_BLOCK_POSITIONS, DECODE_UNROLLS, EngineError, EngineLimits,
    FlashDecode, block_scaled_kernel, block_scaled_launch, e, f, fail, flash_decode_allocation,
    flash_decode_bytes, flash_decode_plan, held, load_kernel, target_of, unserved_attention,
};
use crate::kernel::LaunchConfig;
use crate::kernel::Target;
use crate::weight_fill::{EngineCut, Pull, Pulled, WeightFill, WeightForm};
use tenta_device::plugin::repr::precision_role::{WEIGHT_COPY_HEAD, WEIGHT_COPY_LAYER_MATRICES};
use tenta_quant::Q6_K_BLOCK_BYTES;

/// **The refusal of a staged pass of Gemma 4's program** (a request past the card and the host store, staged from the
/// key/value disk tier): the program reads no stage window, so the host offers it no store
/// (`backend::gemma4_text_takes_stores`) and a seat staged anyway is refused before anything moves, as AMD's is.
pub(crate) const GEMMA4_STAGED_PASS_REFUSED: &str = "a Gemma 4 pass over a seat staged from the key/value disk tier \
     is not run yet: the program reads no stage window";

/// The most rows a launch of the per-layer projection's matrix-vector product carries (the head's: `gemma4_head::HEAD_MOST_TOKENS`).
const ROWS_A_LAUNCH: u32 = 8;
/// **The rows a window of the head starts at a multiple of** ([`Gemma4Part::head_rows`]): the `Q6_K` table's interleave
/// groups (`gemma4_head`'s 32 rows), a whole number of the `Q8_0` copy's 16-row tiles and of every product's row tiles.
pub(super) const HEAD_WINDOW_ALIGN: u32 = 32;

/// The `f16` elements of the 16-byte piece a layer's place and the pool's pitch are whole multiples of: the key/value
/// write copies 32-bit words and the attention reads its keys and values in 16-byte pieces from the pools' bases.
const KV_ALIGN_ELEMENTS: u32 = 8;

/// **Why a Gemma 4 file's keys are refused an E4M3 pool** (ADR-0050 amendment of 2026-12-15): a layer's key norm lets
/// `16 k` pass E4M3's 448; the file is served with `--kv-cache f16`.
/// **How far 16 times an RMS-normed key head of `head` under `gain` reaches** (`sqrt(head) max |w| 16`), `None` where a
/// gain is NaN (`f32::max` would pass it over).
fn fp8_key_reach(gain: &[f32], head: u32) -> Option<f32> {
    if gain.iter().any(|w| w.is_nan()) {
        return None;
    }
    let peak = gain.iter().fold(0.0_f32, |peak, w| peak.max(w.abs()));
    Some((head as f32).sqrt() * peak * 16.0)
}

pub const GEMMA4_FP8_KEY_BOUND_REFUSED: &str = "a Gemma 4 layer's key norm lets 16 times a key pass E4M3's 448: the \
     E4M3 pool would clamp it; serve the file with --kv-cache f16";

/// **A matrix on the card**, `n` rows of `k` columns, in its file's own encoding.
struct Gemma4Matrix {
    weights: MatrixWeights,
    k: u32,
    n: u32,
}

/// **A matrix's weights as its products read them.**
enum MatrixWeights {
    /// A GGUF file's `Q4_0` blocks, split once at the load (`q4_0_gemm::q4_0_split`).
    Q4_0 {
        nibbles: DeviceBuffer,
        scales: DeviceBuffer,
    },
    /// An MLX release's affine matrix as it packs it (`q4_0_gemm::affine_gemv`): codes of `bits` (4 or 8) and a word
    /// a 64-column group, its `bfloat16` scale and bias.
    Affine {
        codes: DeviceBuffer,
        pairs: DeviceBuffer,
        bits: u32,
    },
    /// A Quark release's MXFP4 matrix (W4A4): its E2M1 codes tile-major (`mxfp4_gemm::tile_major_repack`) and its E8M0
    /// scales as rows, every code and scale as released; its products read MXFP4 activations.
    Mxfp4 {
        data: DeviceBuffer,
        scale: DeviceBuffer,
    },
    /// A ModelOpt release's NVFP4 matrix (W4A4, ADR-0012 amendment of 2026-12-11): its E2M1 codes tile-major and its E4M3
    /// group scales as rows, as the mixed engine's NVFP4 matrices lie; its product's tensor scale the matrix's global
    /// scale times its activations' (`weight_scale_2 * input_scale`, one `f32` rounding), and its activations quantised
    /// under `input_scale` (`mxfp4_quantize::nvfp4_quantize_global_f32`).
    Nvfp4 {
        data: DeviceBuffer,
        scale: DeviceBuffer,
        product_scale: f32,
        input_scale: f32,
    },
    /// A layer matrix a release keeps in 16 bits (ModelOpt's attention): `BF16` rows of `k` values, which `bf16_gemm`
    /// reads against the `f32` rows.
    Bf16(DeviceBuffer),
    /// **The load-time `Q8_0` copy of a `BF16` matrix** (plan role 26 `weight-copy`, ADR-0050 amendment of 2026-12-12):
    /// its rows' blocks of 32 ggml's `block_q8_0` (`tenta_quant::encode_q8_0_block`), the codes tile-major and the
    /// blocks' `f16` scales as rows (`weight_fill::WeightForm::Q8CopyTiles`); its products quantise the `f32` rows to
    /// `Q8_0` blocks (`q8_gemm::q8_quantize_f32`) and run the integer products over the half scales ([`CopyKernels`]).
    Q8Copy {
        codes: DeviceBuffer,
        scales: DeviceBuffer,
    },
}

impl MatrixWeights {
    /// The activation blocks the matrix's products read: an NVFP4 or a `BF16` program's row kernels write `f32` rows,
    /// which a `BF16` product reads as they are and an NVFP4 product quantises under its own scale.
    const fn activations(&self) -> ActivationBlocks {
        match self {
            Self::Q4_0 { .. } | Self::Affine { .. } => ActivationBlocks::Q8,
            Self::Mxfp4 { .. } => ActivationBlocks::Mxfp4,
            Self::Nvfp4 { .. } | Self::Bf16(_) | Self::Q8Copy { .. } => ActivationBlocks::F32,
        }
    }
}

/// **The word table**: a GGUF file's `Q6_K` table in the head's interleaved layout (`gemma4_head::q6_k_interleave`), an
/// MLX release's affine table, which its gather and the head's affine product read, or a Quark release's `BF16` table
/// (rows of `hidden` values), which `embedding_gather_bf16_f32` and the head's `bf16_gemm` read.
enum WordTable {
    Q6K(DeviceBuffer),
    Affine(Gemma4Matrix),
    Bf16(DeviceBuffer),
}

/// One layer of the program.
struct Gemma4Layer {
    sliding: bool,
    /// The width of its attention's heads.
    head: u32,
    /// Its key/value heads (the block's row: one count an attention kind).
    kv_heads: u32,
    /// **Its producer's row's lane and slot** ([`layer_lanes`]): the layer reads the slot's pool pair and the lane's table
    /// and origins.
    lane: usize,
    slot: usize,
    /// Its producer's offset in elements in the row (its own where it owns its keys and values), in its tiles' rows
    /// (the place's offset over [`Self::tiles`]).
    offset: u32,
    /// **The tiles of the group's table block its lane is read in** (ADR-0049 amendment of 2026-12-12, each kind by its
    /// own rule): one, or `s` for a layer a rank of a group cut in `s` sequence slices holds by key heads (the 12B's
    /// sliding layers), whose rows are `1/s` of the pool's pitch, `s` of them a pool row
    /// (`tenta_pool_runtime::tiled_entries`).
    tiles: u32,
    /// Whether the layer is cut in sequence slices: it attends every query head over its slice and its records are folded
    /// over the slices.
    sliced: bool,
    feed_forward: u32,
    query: Gemma4Matrix,
    /// An owning layer's key and value matrices and its key norm; no value matrix where its values are read from its
    /// keys (the 12B's and 31B's full layers, `GEMMA4_VALUES_FROM_KEYS`).
    key_value: Option<(Gemma4Matrix, Option<Gemma4Matrix>, DeviceBuffer)>,
    query_norm: DeviceBuffer,
    output: Gemma4Matrix,
    gate: Gemma4Matrix,
    up: Gemma4Matrix,
    down: Gemma4Matrix,
    /// The per-layer input's gate, projection and post norm; none on a block without per-layer inputs (the 12B, the
    /// 31B).
    per_layer_input: Option<(Gemma4Matrix, Gemma4Matrix, DeviceBuffer)>,
    attention_norm: DeviceBuffer,
    post_attention_norm: DeviceBuffer,
    feed_forward_norm: DeviceBuffer,
    post_feed_forward_norm: DeviceBuffer,
    output_scale: f32,
}

/// The kernels of the program.
struct Gemma4Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    /// The activation blocks every product of the program reads (one form a program: its matrices' one encoding).
    blocks: ActivationBlocks,
    /// True where every attention matrix of an `f32` program is `BF16` (not a layer `Q8_0` copy): the entry norm, the
    /// plain norm, the scaled sandwich and the attention combine write `BF16` rows (`ActivationBlocks::Bf16`) directly
    /// into `codes` and `attention`, and `bf16_product` reads them without launching `round_rows_bf16`.
    bf16_attention: bool,
    /// True on the BF16 activation road (ADR-0050 amendment of 2026-12-13): updates `u`, Q/K/V, normed rows and
    /// combine output are stored as BF16 while the residual stream `x` stays `f32` and every sum inside a kernel stays
    /// `f32`. One-card NVFP4 + BF16 attention + BF16 word table only.
    bf16_activations: bool,
    /// **The pool holds E4M3 codes** (ADR-0050 amendment of 2026-12-15, AMD's layout of 2026-12-07): a byte an element,
    /// a key the code of `16 k`, a value its own code; the owning head preparation writes them and the windowed
    /// attention widens them to the half kernels' numbers (sm_121a in one conversion, sm_86 and sm_89 by the portable
    /// placement, the same halves).
    codes: bool,
    quantize: Function,
    /// The block-scaled W4A4 products of an MXFP4 program, one for each [`BlockScaledKernel`].
    mxfp4: Option<Mxfp4Kernels>,
    /// The NVFP4 products and their quantiser of an NVFP4 program.
    nvfp4: Option<Nvfp4Kernels>,
    /// The `BF16` products of a program with `BF16` layer matrices.
    bf16: Option<Bf16Kernels>,
    /// The `Q8_0` products of a program that reads a load-time copy (its layer matrices' or its head's).
    copy: Option<CopyKernels>,
    /// The matrix-vector products of up to eight tokens by `(bits, tokens, width, rows)`, and the tile products by
    /// `(bits, row_tiles, groups)`: each of [`super::Q40_TILINGS`] for every code width the matrices take, `bits` zero
    /// for `Q4_0` ([`q4_0_gemm::q4_0_gemv`], [`kquant_gemm::q40_gemm`]) and 4 or 8 for an affine matrix
    /// ([`q4_0_gemm::affine_gemv`], [`kquant_gemm::affine_gemm`]), on the card's target.
    gemv: BTreeMap<(u32, u32, u32, u32), Function>,
    tiles: Vec<((u32, u32, usize), Function)>,
    target: Target,
    entry_norm: Function,
    norm: Function,
    sandwich: Function,
    sandwich_scaled: Function,
    sandwich_plain: Function,
    geglu: Function,
    /// The head preparation by `(head width, owning)`.
    head_prep: BTreeMap<(u32, bool), Function>,
    /// The per-layer inputs' kernels, none on a block without them.
    per_layer: Option<PerLayerKernels>,
    word_gather: Function,
    gather_rows: Function,
    gather_last: Function,
    head_norm: Function,
    /// The head's product for `tokens` rows at index `tokens - 1`.
    head: Vec<Function>,
    greedy_pick: Function,
    chain_ids: Function,
    /// The split attention of the sliding layers (the windowed builds) and of the full layers.
    sliding: FlashDecode,
    full: FlashDecode,
    /// **A sliced rank's fold of its slices' records by head width** (`paged_flash_split::paged_flash_fold_slices_f32`,
    /// ADR-0049 amendment of 2026-12-12); empty off a group cut in sequence slices.
    fold: BTreeMap<u32, Function>,
}

/// **The block-scaled MXFP4 products** the mixed engine's MXFP4 matrices run (`engine::block_scaled_kernel` picks one a
/// pass), each the same bits for a row.
struct Mxfp4Kernels {
    decode: [Function; DECODE_UNROLLS.len()],
    tiled: Function,
    deep: Function,
    wide: Function,
    k256: Function,
    pipelined: [Function; 3],
    /// The feed-forward's `gate` and `up` products with the GeGLU and the down product's quantiser in one kernel
    /// ([`mxfp4_gemm::mxfp4_w4a4_gemm_pipelined_geglu`]) in `engine::PIPELINED_FUSED`'s shapes: the bytes of the two
    /// products followed by `gemma4_geglu_mx_f32`.
    geglu: [Function; 2],
}

impl Mxfp4Kernels {
    /// The function of `kernel`.
    const fn of(&self, kernel: BlockScaledKernel) -> &Function {
        match kernel {
            BlockScaledKernel::Pipelined(i) => &self.pipelined[i],
            BlockScaledKernel::Wide => &self.wide,
            BlockScaledKernel::K256 => &self.k256,
            BlockScaledKernel::Deep => &self.deep,
            BlockScaledKernel::Tiled => &self.tiled,
            BlockScaledKernel::Decode(deep) => &self.decode[deep],
        }
    }
}

/// **The NVFP4 products** the mixed engine's NVFP4 matrices run (`engine::block_scaled_kernel` without the MXFP4-only
/// kernels, and the 128-token pipelined tile where `engine::nvfp4_pipelined_for` names it), each the same bits for a row
/// (`tests/nvfp4_gemm_identity.rs`), and the quantiser of their activations under a release's global scale.
struct Nvfp4OutputKernels {
    decode: [Function; DECODE_UNROLLS.len()],
    tiled: Function,
    deep: Function,
    wide: Function,
    pipelined: Function,
}

struct Nvfp4Kernels {
    f32_out: Nvfp4OutputKernels,
    /// BF16-output variants used for the `down` product on the `bf16_activations` road (`b.update` in BF16).
    bf16_out: Option<Nvfp4OutputKernels>,
    /// The feed-forward's `gate` and `up` on the pipelined tile with the GeGLU quantised for `down` in its epilogue
    /// (`mxfp4_gemm::nvfp4_w4a4_gemm_pipelined_geglu`): the bytes of the two products, the GeGLU and the quantiser.
    geglu: Function,
    quantize: Function,
    /// NVFP4 quantiser reading BF16 normed rows from `b.codes` on the `bf16_activations` road.
    quantize_bf16: Option<Function>,
}

/// **The `BF16` products** of a program's `BF16` layer matrices, the Stream engine's road (`stream::step`'s `bf16`): up
/// to [`crate::stream::SLICED_DECODE_ROWS`] rows `bf16_gemm_sliced` over the `f32` rows, its slices
/// ([`k_slices::k_slices`], the matrix's) summed by `sum_slices`; more rows rounded to `BF16` by `round_rows_bf16` and
/// `bf16_gemm_tiled` of the block the matrix's rows choose, which sums the slices in the block: a row's same bits at
/// every row count (`k_slices`' card tests).
/// The stages of the copy's tile ring on `target`: the Stream engine's (four on sm_121a, measured there; the tile's
/// default elsewhere), the same bits at every depth.
const fn copy_tiled_stages(target: Target) -> u32 {
    match target {
        Target::Sm121a => 4,
        _ => crate::emitter::kernels::mxfp4_gemm::TILED_STAGES,
    }
}

/// **The products of a load-time `Q8_0` copy** (plan role 26): the token quantiser (`Q8_0` blocks, `f32` scales), the
/// decode product of up to [`crate::stream::SLICED_DECODE_ROWS`] rows over a matrix of one slice
/// (`q8_gemm_s8_decode_f16_scales`), the sliced one where [`k_slices::k_slices`] cuts the contraction
/// (`q8_gemm_s8_sliced_g1_f16_scales`, its planes summed in order) and the tile past them
/// (`q8_gemm_s8_tiled_sliced_f16_scales`, the same slices summed in the block): the same bits for a row at every row
/// count, as the Stream engine runs them over its `Q8_0` matrices.
struct CopyKernels {
    quantize: Function,
    decode: Function,
    sliced: Function,
    tiled: Function,
    sum: Function,
}

struct Bf16Kernels {
    sliced: Function,
    /// Single-slice BF16-output decode product (`slices == 1` on the `bf16_activations` road; multi-slice uses
    /// `sliced` into `f32` `b.records` followed by `sum` = `sum_slices_bf16`).
    sliced_one: Option<Function>,
    sum: Function,
    /// Loaded only when `bf16_attention` is false (when `bf16_product` still receives `f32` rows).
    round: Option<Function>,
    /// One a [`bf16_gemm::TiledBlock::ALL`] block, in its order.
    tiled: Vec<Function>,
}

/// The kernels of the per-layer inputs.
struct PerLayerKernels {
    inputs: Function,
    /// The per-layer projection for `tokens` rows at index `tokens - 1`: its lanes, its rows a thread and the kernel.
    projection: Vec<(u32, u32, Function)>,
    /// The per-layer projection of [`gemma4_projection::TILED_FROM_TOKENS`] rows or more; none where the projection is
    /// an MLX release's affine matrix, which the program's affine product runs (and no matrix-vector build either).
    projection_tiled: Option<Function>,
    /// The per-layer table's gather: `Q6_K` rows, or an MLX release's affine rows.
    table_gather: Function,
}

/// The per-layer inputs' weights: the per-layer token table (one row a token of every layer's input), the projection
/// and its norm.
struct PerLayerWeights {
    table: PerLayerTable,
    projection: PerLayerProjection,
    norm: DeviceBuffer,
}

/// **The per-layer token table**: a GGUF file's `Q6_K` rows as stored (`kquant_gemm::q6k_embedding_gather`), or an MLX
/// release's affine table (`q4_0_gemm::affine_gather_f32`).
enum PerLayerTable {
    Q6K(DeviceBuffer),
    Affine(Gemma4Matrix),
}

/// **The per-layer projection**: a GGUF file's `F16` matrix (`gemma4_projection`'s exact products over the pass's
/// `f32` rows), or an MLX release's affine matrix, the program's affine product over the rows' `Q8` blocks.
enum PerLayerProjection {
    F16(DeviceBuffer),
    Affine(Gemma4Matrix),
}

#[path = "dense_gemma4_dflash.rs"]
mod dflash;
pub(crate) use dflash::drafter_table_registration_bytes;
#[cfg(test)]
pub(crate) use dflash::test_drafter;
pub(crate) use dflash::{Gemma4Drafter, drafter_allocations};
pub use dflash::{
    gemma4_drafter_buffer_sizes, gemma4_drafter_device_bytes, gemma4_drafter_table_bytes,
};

/// The step buffers of the program, `max_rows` rows each.
struct Gemma4Buffers {
    x: DeviceBuffer,
    /// The rows kept past the cut, and their per-layer inputs, positions, lengths and table rows.
    x_cut: DeviceBuffer,
    inputs_cut: DeviceBuffer,
    positions_cut: DeviceBuffer,
    lens_cut: DeviceBuffer,
    table_cut: DeviceBuffer,
    projected: DeviceBuffer,
    table_rows: DeviceBuffer,
    inputs: DeviceBuffer,
    sliding_angles: DeviceBuffer,
    full_angles: DeviceBuffer,
    query: DeviceBuffer,
    key: DeviceBuffer,
    value: DeviceBuffer,
    /// The head preparation's queries in `f16`, the windowed attention's read.
    query_half: DeviceBuffer,
    attention: DeviceBuffer,
    update: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    gated: DeviceBuffer,
    codes: DeviceBuffer,
    records: DeviceBuffer,
    head_codes: DeviceBuffer,
    head_scales: DeviceBuffer,
    head_sums: DeviceBuffer,
    work: DeviceBuffer,
    /// One a row: the entry its table row begins at, zero for every row while the pool is laid out as one lane.
    origins: DeviceBuffer,
    /// The origins of the rows kept past the cut.
    origins_cut: DeviceBuffer,
}

/// **A lane's own table and origins past the first** ([`KvRows::lanes`]): lane 0 reads the engine's table
/// ([`DenseBuffers::table`]), [`Gemma4Buffers::table_cut`], [`Gemma4Buffers::origins`] and
/// [`Gemma4Buffers::origins_cut`]; each further lane these, `max_rows` rows each, in [`lane_buffer_sizes`]' order.
struct Gemma4LaneBuffers {
    table: DeviceBuffer,
    table_cut: DeviceBuffer,
    origins: DeviceBuffer,
    origins_cut: DeviceBuffer,
}

impl Gemma4Layer {
    /// **Every matrix of the layer**, the products' own: the query, output and feed-forward matrices, the per-layer
    /// input's gate and projection, the key and the value where the layer holds its own.
    fn matrices(&self) -> Vec<&Gemma4Matrix> {
        let mut matrices = vec![&self.query, &self.output, &self.gate, &self.up, &self.down];
        if let Some((gate, projection, _)) = &self.per_layer_input {
            matrices.extend([gate, projection]);
        }
        if let Some((key, value, _)) = &self.key_value {
            matrices.push(key);
            matrices.extend(value);
        }
        matrices
    }
}

impl Gemma4Part {
    /// **The scopes of plan role 26 this program reads from a load-time `Q8_0` copy**: what the load copied, never what the
    /// plan asked (a release that keeps no `BF16` layer matrix copies none of the layers' scope, a table that is not
    /// `BF16` no head).
    pub(super) fn copied_scope(&self) -> u64 {
        let layers = self.layers.iter().any(|layer| {
            layer
                .matrices()
                .iter()
                .any(|matrix| matches!(matrix.weights, MatrixWeights::Q8Copy { .. }))
        });
        let head = if self.head_copy.is_some() {
            WEIGHT_COPY_HEAD
        } else {
            0
        };
        head | if layers {
            WEIGHT_COPY_LAYER_MATRICES
        } else {
            0
        }
    }
}

impl DenseEngine {
    /// **The scopes of plan role 26 the engine's program copied at its load** ([`Gemma4Part::copied_scope`]), zero for a
    /// program that copies nothing.
    pub(crate) fn weight_copied(&self) -> u64 {
        match &self.program {
            DenseProgram::Gemma4(gemma) => gemma.copied_scope(),
            _ => 0,
        }
    }
}

/// **Gemma 4's own part of a dense engine** ([`DenseProgram::Gemma4`]).
pub(super) struct Gemma4Part {
    /// The pool's figures the engine's shared roads read: a lane's slot (a pool pair) a "layer", one key/value head of
    /// the row's elements, the widest feed-forward.
    shape: DenseShape,
    kernels: Gemma4Kernels,
    layers: Vec<Gemma4Layer>,
    /// The word table: the head and the token embedding's gather read this one copy.
    word_table: WordTable,
    /// **The head's load-time `Q8_0` copy of a `BF16` word table** (plan role 26's head scope): the head reads it, the
    /// gather keeps the table's own rows; none elsewhere.
    head_copy: Option<Gemma4Matrix>,
    /// The per-layer inputs' weights, none on a block without them.
    per_layer_weights: Option<PerLayerWeights>,
    output_norm: DeviceBuffer,
    /// The angle rows of every position the table reaches, the sliding layers' and the full layers' (the cosines then
    /// the sines, `tenta_schedule::rotary`), in host memory the card reads in place ([`AngleTable`]).
    sliding_table: AngleTable,
    full_table: AngleTable,
    sliding_width: u32,
    full_width: u32,
    query_heads: u32,
    window: u32,
    per_layer: u32,
    /// The elements of a pool row a position.
    pitch: u32,
    embedding_scale: f32,
    epsilon: f32,
    scales: PerLayerScales,
    /// The layer the prefill skip starts at, the layer count where none does.
    skip_from: usize,
    buffers: Gemma4Buffers,
    /// One a lane past the first, in lane order; none while the pool is one lane.
    lane_buffers: Vec<Gemma4LaneBuffers>,
    /// **The lanes the pool is laid out by** ([`KvRows::lanes`]): what the seat pool cuts a seat's regions by.
    kv_lanes: KvLanes,
    /// **The tiles of the table block each lane is read in** ([`Gemma4Layer::tiles`]), one a lane; its step table rows
    /// hold that many entries a table entry ([`lane_table_blocks`]).
    lane_tiles: Vec<u32>,
    /// **Gemma 4's DFlash drafter** where one is attached ([`DenseEngine::attach_gemma4_drafter`]): the pass captures the
    /// layers it reads and the engine appends each pass's rows behind it.
    drafter: Option<Box<Gemma4Drafter>>,
    /// **A rank's slice and its record arrays** where the group is cut in sequence slices (ADR-0049 amendment of
    /// 2026-12-12); `None` on one card and on a group cut by key heads.
    slice: Option<Gemma4SliceRecords>,
}

/// **A sliced rank's record arrays** ([`slice_buffer_sizes`]): each layer's attention leaves every (row, head)'s record of
/// the rank's slice, its own heads' in `own` (`[row][own_heads][record]`) and the others' in `peer`; the pair's gather by
/// columns lays both ranks' `peer` rows side by side in `whole` (rank `r`'s at `r` times a `peer` row), and the fold
/// reads the rank's own heads of each slice in slice order.
struct Gemma4SliceRecords {
    rank: super::RankSlice,
    own: DeviceBuffer,
    peer: DeviceBuffer,
    whole: DeviceBuffer,
}

/// **The bytes of a sliced rank's record arrays for `rows` rows** ([`Gemma4SliceRecords`]: `own`, `peer`, `whole`), a
/// record the widest head's (`paged_flash_split::slice_record_floats`), the query heads `widths`' over `slices` ranks;
/// what the build allocates and the working set prices beside [`buffer_sizes`].
fn slice_buffer_sizes(widths: &Gemma4Widths, slices: u32, rows: usize) -> [u64; 3] {
    let record = 4 * u64::from(paged_flash_split::slice_record_floats(widths.widest()));
    let own = u64::from(widths.query_heads / slices.max(1));
    let peer = u64::from(widths.query_heads).saturating_sub(own);
    let rows = rows as u64;
    [
        rows * own * record,
        rows * peer * record,
        rows * peer * record * u64::from(slices),
    ]
}

impl Gemma4Part {
    /// **The positions a block of the engine's table holds**: sixteen, `16 · s` on a rank cut in sequence slices.
    pub(super) fn table_block_positions(&self) -> usize {
        self.slice
            .as_ref()
            .map_or(1, |slice| slice.rank.slices as usize)
            * CUDA_POOL_BLOCK_POSITIONS as usize
    }

    /// **The slices of the widest kind's cut** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): `s` where
    /// the layer of the most key/value elements in the model's rows is cut in sequence slices (E2B's full layers), one
    /// where it is cut by key heads (the 12B's sliding layers) or on one card; the layout a group answers, as its
    /// placement (`plugin::span`'s `gemma4_tensor_placement`) and AMD's ranks answer it.
    pub(super) fn widest_slices(&self) -> usize {
        let Some(records) = &self.slice else {
            return 1;
        };
        self.layers
            .iter()
            .enumerate()
            .max_by_key(|(index, layer)| {
                (
                    layer.kv_heads * layer.tiles.max(1) * layer.head,
                    std::cmp::Reverse(*index),
                )
            })
            .map_or(1, |(_, layer)| {
                if layer.sliced {
                    records.rank.slices as usize
                } else {
                    1
                }
            })
    }

    /// **A pool element's bytes**: 1 where the pool holds E4M3 codes ([`Gemma4Kernels::codes`]), else 2.
    pub(super) const fn element_bytes(&self) -> usize {
        if self.kernels.codes { 1 } else { 2 }
    }

    /// Whether the pool holds E4M3 codes ([`Gemma4Kernels::codes`]).
    pub(super) const fn codes(&self) -> bool {
        self.kernels.codes
    }

    /// The pool's figures ([`Self::shape`]'s field).
    pub(super) const fn shape(&self) -> &DenseShape {
        &self.shape
    }

    /// **The lanes the pool is laid out by** ([`KvRows::lanes`]): a seat holds a table region a lane.
    pub(super) fn lanes(&self) -> usize {
        self.kv_lanes.lanes().len()
    }

    /// **The lanes themselves** ([`KvRows::lanes`]), each lane's window and rows.
    pub(super) const fn kv_lanes(&self) -> &KvLanes {
        &self.kv_lanes
    }

    /// The query heads of every layer.
    pub(super) const fn query_heads(&self) -> u32 {
        self.query_heads
    }

    /// **The full layers' lane and pool pair, their key heads and head width** (the layers that see every position, whose
    /// blocks a store read in place holds past the card, `staged_reads`): the first full layer's; `None` for none.
    pub(super) fn full_lane(&self) -> Option<(usize, usize, u32, u32)> {
        self.layers
            .iter()
            .find(|layer| !layer.sliding)
            .map(|layer| (layer.lane, layer.slot, layer.kv_heads, layer.head))
    }

    /// **The entries a row of lane `lane`'s step table takes under `limits`** ([`lane_table_blocks`]), as the kernels'
    /// row stride.
    ///
    /// # Errors
    /// A lane past the pool's lanes, or a stride past 32 bits.
    pub(super) fn table_blocks(&self, lane: usize, limits: &EngineLimits) -> R<u32> {
        let blocks = lane_table_blocks(&self.kv_lanes, lane, limits, self.lane_tile(lane))
            .ok_or_else(|| EngineError(format!("lane {lane} is past the pool's lanes")))?;
        u32::try_from(blocks).map_err(fail)
    }

    /// **The tiles of the table block lane `lane` is read in** ([`Gemma4Layer::tiles`]): one past the lanes.
    pub(super) fn lane_tile(&self, lane: usize) -> u32 {
        self.lane_tiles.get(lane).copied().unwrap_or(1)
    }

    /// **The tables and origins a step's rows are written into**, lane 0's table `table` (the engine's own,
    /// [`DenseBuffers::table`]).
    pub(super) fn step_lanes<'a>(&'a self, table: &'a DeviceBuffer) -> LaneRows<'a> {
        LaneRows {
            table,
            origins: &self.buffers.origins,
            further: &self.lane_buffers,
            kept: false,
        }
    }

    /// **The rows of a pass of `m` rows of `per_seat` a seat** before the cut of decision 7: the step's state, per-layer
    /// inputs, positions, lengths and every lane's table rows (`io`, the engine's buffers).
    fn rows_of<'a>(
        &'a self,
        io: &'a DenseBuffers,
        m: u32,
        per_seat: usize,
        groups: Option<&'a [RunGroup]>,
    ) -> R<Rows<'a>> {
        Ok(Rows {
            m,
            per_seat: u32::try_from(per_seat).map_err(fail)?,
            groups,
            x: &self.buffers.x,
            inputs: &self.buffers.inputs,
            positions: &io.pos,
            lens: &io.lens,
            runs: (groups.is_none() && per_seat == 1).then_some(&io.runs),
            lanes: self.step_lanes(&io.table),
        })
    }

    /// **Whether the program runs a prompt pass over runs of different lengths** (`DenseEngine::step_prompt_runs`): a
    /// program with no per-layer inputs (the 12B, the 31B), whose only launches that read a run as a whole are the
    /// attention and the cut, both taken by group.
    pub(super) const fn packs_prompt_runs(&self) -> bool {
        self.per_layer == 0
    }

    /// **The state and per-layer inputs of a cut pass's `m` rows, and the bytes of each** (ABI 80): what a segment's end
    /// keeps and the next segment's start puts back.
    fn kept_parts(&self, m: u32) -> [(&DeviceBuffer, &DeviceBuffer, usize); 2] {
        let b = &self.buffers;
        let width = self.layers.len() * self.per_layer as usize;
        [
            (&b.x, &b.x_cut, m as usize * self.shape.hidden as usize * 4),
            (&b.inputs, &b.inputs_cut, m as usize * width * 4),
        ]
    }

    /// **Keeps a cut prompt pass's rows** (ABI 80): its `m` rows of state, and of per-layer inputs where the block has
    /// them, copied on `stream` into the rows the cut of decision 7 gathers into ([`Gemma4Buffers::x_cut`],
    /// [`Gemma4Buffers::inputs_cut`]), as wide as the pass's. Nothing between two segments writes them: only a pass of more
    /// than one row a seat reading each seat's last row gathers into them, and every such pass gives the cut up; a pass of
    /// one row a seat keeps its rows (a decode step, and a verify, which steps its rows one a seat), and one that names the
    /// kept seat gives the cut up too ([`pass_gives_up_cut`]).
    /// So the kept rows take no memory of their own, and the pass scratch's rows hold them as long as the scratch's epoch
    /// stands ([`PromptCut::scratch_moved`]).
    fn keep_rows(&self, m: u32, stream: &Stream) -> R<()> {
        for (from, to, bytes) in self.kept_parts(m) {
            if bytes > 0 {
                copy_rows(from, to, bytes, stream)?;
            }
        }
        Ok(())
    }

    /// **Puts a cut prompt pass's kept rows back** (ABI 80) for its next segment: [`Self::keep_rows`]' copies reversed.
    fn rows_back(&self, m: u32, stream: &Stream) -> R<()> {
        for (to, from, bytes) in self.kept_parts(m) {
            if bytes > 0 {
                copy_rows(from, to, bytes, stream)?;
            }
        }
        Ok(())
    }

    /// **The decode grid of a step whose longest row holds `longest` positions**: the larger of the two attentions'
    /// grids, each its own plan's at its own key/value heads.
    pub(super) fn decode_grid(&self, longest: u32) -> u32 {
        let (sliding, full) = layers_heads_of_kinds(&self.layers);
        [(&self.kernels.sliding, sliding), (&self.kernels.full, full)]
            .into_iter()
            .map(|(fd, kv_heads)| crate::engine::flash_decode_grid(&fd.plan, kv_heads, longest))
            .max()
            .unwrap_or(0)
    }

    /// The full layers' attention (heads of 512), the engine's one-row attention for what it reads of a plan's
    /// accumulation; the decode grid is [`Self::decode_grid`], both attentions'.
    pub(super) const fn full_attention(&self) -> &FlashDecode {
        &self.kernels.full
    }

    pub(super) const fn greedy_pick(&self) -> &Function {
        &self.kernels.greedy_pick
    }

    pub(super) const fn chain_ids(&self) -> &Function {
        &self.kernels.chain_ids
    }

    /// An MXFP4 matrix's product over the MXFP4 activations `x` (codes, scales): the mixed engine's block-scaled
    /// product of the pass's row count.
    fn mxfp4_product(
        &self,
        matrix: &Gemma4Matrix,
        [x_codes, x_scales]: [Arg<'_>; 2],
        out: &DeviceBuffer,
        m: u32,
        stream: &Stream,
    ) -> R<()> {
        let MatrixWeights::Mxfp4 { data, scale } = &matrix.weights else {
            return Err("an MXFP4 product of a matrix of another encoding".into());
        };
        let kernels = self
            .kernels
            .mxfp4
            .as_ref()
            .ok_or("an MXFP4 matrix of a program without its products")?;
        let kernel = block_scaled_kernel(matrix.k, m, true);
        launch(
            kernels.of(kernel),
            block_scaled_launch(kernel, [matrix.k, matrix.n, m], false)?,
            &[
                Arg::Ptr(data),
                Arg::Ptr(scale),
                x_codes,
                x_scales,
                Arg::Ptr(out),
                Arg::U32(matrix.k),
                Arg::U32(matrix.n),
                Arg::U32(m),
            ],
            stream,
        )
    }

    /// **An NVFP4 matrix's product of `m` rows of `f32` values `x`** into `out`: the rows quantised under the matrix's
    /// input scale into `(codes, scales)` (`k / 2` and `k / 16` bytes a row, from byte 0 of `scratch`), then the NVFP4
    /// product the pass's row count names (`nvfp4_pipelined_for`'s tile, else `block_scaled_kernel`'s), times the
    /// matrix's product scale. `quantised` names the input scale `scratch` already holds `x` quantised under (the up
    /// product after the gate's over the same rows), so it is not quantised again.
    fn nvfp4_product(
        &self,
        matrix: &Gemma4Matrix,
        (x, scratch, quantised): (&DeviceBuffer, &DeviceBuffer, Option<f32>),
        out: &DeviceBuffer,
        m: u32,
        (bf16_in, bf16_out): (bool, bool),
        stream: &Stream,
    ) -> R<()> {
        let MatrixWeights::Nvfp4 { input_scale, .. } = &matrix.weights else {
            return Err("an NVFP4 product of a matrix of another encoding".into());
        };
        let kernels = self
            .kernels
            .nvfp4
            .as_ref()
            .ok_or("an NVFP4 matrix of a program without its products")?;
        let k = matrix.k;
        let in_elem = if bf16_in { 2 } else { 4 };
        let (codes_len, scales_len) = (m as usize * k as usize / 2, m as usize * k as usize / 16);
        if codes_len + scales_len > scratch.len() || m as usize * k as usize * in_elem > x.len() {
            return Err("an NVFP4 product's activations pass their buffers".into());
        }
        if quantised.map(f32::to_bits) != Some(input_scale.to_bits()) {
            let (codes, scales) = (
                view(scratch, 0, codes_len)?,
                view(scratch, codes_len, scales_len)?,
            );
            let quantize = if bf16_in {
                kernels
                    .quantize_bf16
                    .as_ref()
                    .ok_or("the BF16 NVFP4 quantiser not loaded")?
            } else {
                &kernels.quantize
            };
            launch(
                quantize,
                mxfp4_quantize::launch_config(k, m)
                    .map_err(|refusal| EngineError(format!("the NVFP4 quantiser: {refusal:?}")))?,
                &[
                    Arg::View(&view(x, 0, m as usize * k as usize * in_elem)?),
                    Arg::View(&codes),
                    Arg::View(&scales),
                    Arg::U32(k),
                    Arg::U32(m),
                    f(*input_scale),
                ],
                stream,
            )?;
        }
        self.nvfp4_quantised_product(matrix, scratch, out, m, bf16_out, stream)
    }

    /// **The NVFP4 product of a pass of `m` rows** whose activations `scratch` holds quantised (`k / 2` code bytes a row
    /// from byte 0, then `k / 16` scale bytes a row), into `out`: the kernel the pass's row count names
    /// (`nvfp4_pipelined_for`'s tile, its last tile partial, else `block_scaled_kernel`'s). Every NVFP4 product kernel
    /// gives a row the same bits (`tests/nvfp4_gemm_identity.rs`).
    fn nvfp4_quantised_product(
        &self,
        matrix: &Gemma4Matrix,
        scratch: &DeviceBuffer,
        out: &DeviceBuffer,
        m: u32,
        bf16_out: bool,
        stream: &Stream,
    ) -> R<()> {
        let MatrixWeights::Nvfp4 {
            data,
            scale,
            product_scale,
            ..
        } = &matrix.weights
        else {
            return Err("an NVFP4 product of a matrix of another encoding".into());
        };
        let kernels = self
            .kernels
            .nvfp4
            .as_ref()
            .ok_or("an NVFP4 matrix of a program without its products")?;
        let outputs = if bf16_out {
            kernels
                .bf16_out
                .as_ref()
                .ok_or("the BF16-output NVFP4 products not loaded")?
        } else {
            &kernels.f32_out
        };
        let (k, n) = (matrix.k, matrix.n);
        let (code_row, scale_row) = (k as usize / 2, k as usize / 16);
        let codes = view(scratch, 0, m as usize * code_row)?;
        let scales = view(scratch, m as usize * code_row, m as usize * scale_row)?;
        let out_row_bytes = n * if bf16_out { 2 } else { 4 };
        let rows_out = rows_view(out, out_row_bytes, 0, m)?;
        let shown = |refusal| EngineError(format!("an NVFP4 product: {refusal}"));
        let (function, config) = if crate::engine::nvfp4_pipelined_for(k, m) {
            let (tokens, stages, _) = crate::engine::NVFP4_PIPELINED;
            (
                &outputs.pipelined,
                mxfp4_gemm::launch_config_nvfp4_pipelined(k, n, m, tokens, stages)
                    .map_err(|refusal| shown(format!("{refusal:?}")))?,
            )
        } else {
            let kernel = block_scaled_kernel(k, m, false);
            let function = match kernel {
                BlockScaledKernel::Wide => &outputs.wide,
                BlockScaledKernel::Deep => &outputs.deep,
                BlockScaledKernel::Tiled => &outputs.tiled,
                BlockScaledKernel::Decode(deep) => &outputs.decode[deep],
                BlockScaledKernel::Pipelined(_) | BlockScaledKernel::K256 => {
                    return Err("an MXFP4-only product for an NVFP4 matrix".into());
                }
            };
            (
                function,
                block_scaled_launch(kernel, [k, n, m], true).map_err(shown)?,
            )
        };
        launch(
            function,
            config,
            &[
                Arg::Ptr(data),
                Arg::Ptr(scale),
                Arg::View(&codes),
                Arg::View(&scales),
                Arg::View(&rows_out),
                Arg::U32(k),
                Arg::U32(n),
                Arg::U32(m),
                f(*product_scale),
            ],
            stream,
        )
    }

    /// **The feed-forward of a layer whose `gate`, `up` and `down` are NVFP4** (a ModelOpt release's), over the whole
    /// pass of `m` rows whose `f32` rows the feed-forward norm wrote into the step's codes: `gate` and `up` from those
    /// rows quantised into the records, the GeGLU's `f32` rows written over the gate's (each element read and written by
    /// one thread), then `down` from those quantised into the codes, into the update's rows.
    ///
    /// **A pass on the pipelined tile runs `gate` and `up` as one kernel** where both read their activations under one
    /// input scale (`nvfp4_pipelined_for`, 2026-12-13): its epilogue writes the GeGLU's codes and block scales under
    /// `down`'s input scale straight into the codes `down` reads, the bytes the two products, the GeGLU and the quantiser
    /// write (`tests/nvfp4_gemm_identity.rs`), with no `f32` row and no launch of either between.
    fn nvfp4_feed_forward(&self, layer: &Gemma4Layer, m: u32, stream: &Stream) -> R<()> {
        let b = &self.buffers;
        let (gate, up, down) = (&layer.gate, &layer.up, &layer.down);
        let MatrixWeights::Nvfp4 { input_scale, .. } = &gate.weights else {
            return Err("an NVFP4 feed-forward of a gate of another encoding".into());
        };
        if let (
            MatrixWeights::Nvfp4 {
                data: gate_data,
                scale: gate_scale,
                product_scale: gate_product,
                ..
            },
            MatrixWeights::Nvfp4 {
                data: up_data,
                scale: up_scale,
                product_scale: up_product,
                input_scale: up_input,
            },
            MatrixWeights::Nvfp4 {
                input_scale: down_input,
                ..
            },
        ) = (&gate.weights, &up.weights, &down.weights)
            && up_input.to_bits() == input_scale.to_bits()
            && crate::engine::nvfp4_pipelined_for(gate.k, m)
            && gate.n == up.n
            && gate.k == up.k
            && down.k == gate.n
        {
            let kernels = self
                .kernels
                .nvfp4
                .as_ref()
                .ok_or("an NVFP4 matrix of a program without its products")?;
            let (k, ffn) = (gate.k, gate.n);
            let (x_codes, x_scales) = (m as usize * k as usize / 2, m as usize * k as usize / 16);
            let (a_codes, a_scales) = (
                m as usize * ffn as usize / 2,
                m as usize * ffn as usize / 16,
            );
            let bf16_act = self.kernels.bf16_activations;
            let x_elem = if bf16_act { 2 } else { 4 };
            if x_codes + x_scales > b.records.len()
                || a_codes + a_scales > b.codes.len()
                || m as usize * k as usize * x_elem > b.codes.len()
            {
                return Err("an NVFP4 feed-forward's activations pass their buffers".into());
            }
            let (xd, xs) = (
                view(&b.records, 0, x_codes)?,
                view(&b.records, x_codes, x_scales)?,
            );
            let quantize = if bf16_act {
                kernels
                    .quantize_bf16
                    .as_ref()
                    .ok_or("the BF16 NVFP4 quantiser not loaded")?
            } else {
                &kernels.quantize
            };
            launch(
                quantize,
                mxfp4_quantize::launch_config(k, m)
                    .map_err(|refusal| EngineError(format!("the NVFP4 quantiser: {refusal:?}")))?,
                &[
                    Arg::View(&view(&b.codes, 0, m as usize * k as usize * x_elem)?),
                    Arg::View(&xd),
                    Arg::View(&xs),
                    Arg::U32(k),
                    Arg::U32(m),
                    f(*input_scale),
                ],
                stream,
            )?;
            let (ad, scales) = (
                view(&b.codes, 0, a_codes)?,
                view(&b.codes, a_codes, a_scales)?,
            );
            let (tokens, stages, _) = crate::engine::NVFP4_PIPELINED;
            launch(
                &kernels.geglu,
                mxfp4_gemm::launch_config_nvfp4_pipelined_silu(k, ffn, m, tokens, stages)
                    .map_err(|refusal| EngineError(format!("an NVFP4 GeGLU: {refusal:?}")))?,
                &[
                    Arg::Ptr(gate_data),
                    Arg::Ptr(gate_scale),
                    Arg::Ptr(up_data),
                    Arg::Ptr(up_scale),
                    Arg::View(&xd),
                    Arg::View(&xs),
                    Arg::View(&ad),
                    Arg::View(&scales),
                    Arg::U32(k),
                    Arg::U32(ffn),
                    Arg::U32(m),
                    f(*gate_product),
                    f(*up_product),
                    f(*down_input),
                ],
                stream,
            )?;
            return self.nvfp4_product(
                down,
                (&b.gate, &b.codes, Some(*down_input)),
                &b.update,
                m,
                (false, self.kernels.bf16_activations),
                stream,
            );
        }
        let bf16_act = self.kernels.bf16_activations;
        self.nvfp4_product(
            gate,
            (&b.codes, &b.records, None),
            &b.gate,
            m,
            (bf16_act, false),
            stream,
        )?;
        self.nvfp4_product(
            up,
            (&b.codes, &b.records, Some(*input_scale)),
            &b.up,
            m,
            (bf16_act, false),
            stream,
        )?;
        let ffn = layer.feed_forward;
        let gated = rows_view(&b.gate, ffn * 4, 0, m)?;
        launch(
            &self.kernels.geglu,
            gemma4_kernels::geglu_launch_config(ffn, m, ffn, ffn).ok_or("a GeGLU's launch")?,
            &[
                Arg::View(&gated),
                Arg::View(&rows_view(&b.up, ffn * 4, 0, m)?),
                Arg::View(&gated),
                Arg::View(&gated),
                Arg::U32(ffn),
                Arg::U32(ffn),
                Arg::U32(ffn),
                Arg::U32(m),
            ],
            stream,
        )?;
        self.nvfp4_product(
            down,
            (&b.gate, &b.codes, None),
            &b.update,
            m,
            (false, bf16_act),
            stream,
        )
    }

    /// The feed-forward of a layer whose `gate`, `up` and `down` are MXFP4, over a pass the fused product takes
    /// (`engine::pipelined_fused_for`): `gate` and `up` with the GeGLU and the down's quantiser in one kernel, its codes
    /// and scales written over the `gate` buffer (its `f32` rows are not formed on this road), then the down product
    /// from them into `update`. The bytes of the products, the GeGLU and the down product one after another. `false`,
    /// with nothing launched, where the layer or the pass is not one it takes.
    fn fused_feed_forward(&self, layer: &Gemma4Layer, m: u32, stream: &Stream) -> R<bool> {
        let (gate, up, down) = (&layer.gate, &layer.up, &layer.down);
        let (
            Some(kernels),
            MatrixWeights::Mxfp4 {
                data: gate_data,
                scale: gate_scale,
            },
            MatrixWeights::Mxfp4 {
                data: up_data,
                scale: up_scale,
            },
            MatrixWeights::Mxfp4 { .. },
        ) = (
            self.kernels.mxfp4.as_ref(),
            &gate.weights,
            &up.weights,
            &down.weights,
        )
        else {
            return Ok(false);
        };
        if (up.k, up.n) != (gate.k, gate.n) || down.k != gate.n {
            return Ok(false);
        }
        let Some(i) = crate::engine::pipelined_fused_for(gate.k, gate.n, m) else {
            return Ok(false);
        };
        let b = &self.buffers;
        let (codes_len, scales_len) = (
            m as usize * gate.n as usize / 2,
            m as usize * gate.n as usize / 32,
        );
        if codes_len + scales_len > b.gate.len() {
            return Err("the fused feed-forward's activations pass the gate buffer".into());
        }
        let (codes, scales) = (
            view(&b.gate, 0, codes_len)?,
            view(&b.gate, codes_len, scales_len)?,
        );
        let (tokens, stages, ksteps) = crate::engine::PIPELINED_FUSED[i];
        // a shape the launch refuses keeps the two products and the GeGLU (nothing is launched yet)
        let Ok(config) =
            mxfp4_gemm::launch_config_pipelined_silu(gate.k, gate.n, m, tokens, stages, ksteps)
        else {
            return Ok(false);
        };
        launch(
            &kernels.geglu[i],
            config,
            &[
                Arg::Ptr(gate_data),
                Arg::Ptr(gate_scale),
                Arg::Ptr(up_data),
                Arg::Ptr(up_scale),
                Arg::Ptr(&b.codes),
                Arg::Ptr(&b.records),
                Arg::View(&codes),
                Arg::View(&scales),
                Arg::U32(gate.k),
                Arg::U32(gate.n),
                Arg::U32(m),
            ],
            stream,
        )?;
        self.mxfp4_product(
            down,
            [Arg::View(&codes), Arg::View(&scales)],
            &b.update,
            m,
            stream,
        )?;
        Ok(true)
    }

    /// **The raw word rows of `m` ids** (`ids`, `u32` each) into `out`, through the gather of the word table in the encoding
    /// the release holds (`Q6_K`, affine or `BF16`), no embedding scale: the pass's entry and Gemma 4's drafter's block.
    pub(super) fn word_rows(
        &self,
        ids: &DeviceBuffer,
        out: &DeviceBuffer,
        m: u32,
        stream: &Stream,
    ) -> R<()> {
        let (k, shape) = (&self.kernels, &self.shape);
        let (hidden, vocabulary) = (shape.hidden, shape.vocabulary);
        let gather = |rows: u32, k: u32| {
            kquant_gemm::gather_launch_config(rows, k)
                .map_err(|refusal| EngineError(format!("a table gather: {refusal:?}")))
        };
        match &self.word_table {
            WordTable::Q6K(table) => launch(
                &k.word_gather,
                gather(m, hidden)?,
                &[
                    Arg::Ptr(table),
                    Arg::Ptr(ids),
                    Arg::Ptr(out),
                    Arg::U32(hidden),
                    Arg::U32(vocabulary),
                ],
                stream,
            )?,
            WordTable::Affine(Gemma4Matrix {
                weights: MatrixWeights::Affine { codes, pairs, .. },
                ..
            }) => launch(
                &k.word_gather,
                gather(m, hidden)?,
                &[
                    Arg::Ptr(codes),
                    Arg::Ptr(pairs),
                    Arg::Ptr(ids),
                    Arg::Ptr(out),
                    Arg::U32(hidden),
                    Arg::U32(vocabulary),
                ],
                stream,
            )?,
            WordTable::Bf16(table) => launch(
                &k.word_gather,
                embedding_gather::launch_config(m, hidden).ok_or("the word gather's launch")?,
                &[
                    Arg::Ptr(table),
                    Arg::Ptr(ids),
                    Arg::Ptr(out),
                    Arg::U32(hidden),
                    Arg::U32(vocabulary),
                ],
                stream,
            )?,
            WordTable::Affine(_) => return Err("an affine word table of other weights".into()),
        }
        Ok(())
    }

    /// **The tied head's logits of `m` rows** (`x`), a window of `window` words of the vocabulary at a time (the last
    /// one what is left): the rows normed by `norm` under `eps` (and quantised) once, then for each window the word
    /// table's product in the encoding the release holds (`Q6_K`, affine, `BF16` or its load-time `Q8_0` copy) into the
    /// first `m` rows of `words` of `logits`, and `each(from, words)` before the next window takes them. A window
    /// starts at a whole number of every table's row groups ([`HEAD_WINDOW_ALIGN`]: the `Q6_K` interleave's 32 rows,
    /// the copy's 16-row tiles), its weights the view of the table's rows from its first, and every product computes
    /// an output from its input row and its weight row alone: a window's logits are the whole head's columns, bit for
    /// bit. The pass's head is one window of the whole vocabulary; Gemma 4's drafter reads the head once for every
    /// proposal row of a draft, a window at a time, and picks each window before the next.
    pub(super) fn head_rows(
        &self,
        (x, norm, eps): (Arg<'_>, Arg<'_>, f32),
        (logits, window): (&DeviceBuffer, u32),
        m: u32,
        stream: &Stream,
        each: impl FnMut(u32, u32) -> R<()>,
    ) -> R<()> {
        self.head_rows_in((x, norm, eps), (logits, window), m, stream, each)
    }

    fn head_rows_in(
        &self,
        (x, norm, eps): (Arg<'_>, Arg<'_>, f32),
        (logits, window): (&DeviceBuffer, u32),
        m: u32,
        stream: &Stream,
        mut each: impl FnMut(u32, u32) -> R<()>,
    ) -> R<()> {
        let (k, b) = (&self.kernels, &self.buffers);
        let (hidden, vocabulary) = (self.shape.hidden, self.shape.vocabulary);
        if window == 0 || (window < vocabulary && !window.is_multiple_of(HEAD_WINDOW_ALIGN)) {
            return Err(EngineError(format!(
                "a head window of {window} words (a multiple of {HEAD_WINDOW_ALIGN})"
            )));
        }
        let windows = || {
            (0..vocabulary)
                .step_by(window as usize)
                .map(move |from| (from, (vocabulary - from).min(window)))
        };
        let norm_into = |function: &Function, outputs: &[Arg<'_>]| {
            let mut args = vec![x, norm];
            args.extend_from_slice(outputs);
            args.extend([Arg::U32(hidden), f(eps)]);
            launch(
                function,
                gemma4_kernels::row_launch_config(hidden, m).ok_or("the output norm's launch")?,
                &args,
                stream,
            )
        };
        match &self.word_table {
            WordTable::Affine(matrix) => {
                // the output norm's rows quantised as every product's input, then the table's affine product
                norm_into(&k.norm, &[Arg::Ptr(&b.codes), Arg::Ptr(&b.records)])?;
                for (from, words) in windows() {
                    self.product_window(matrix, logits, m, (from, words), stream)?;
                    each(from, words)?;
                }
            }
            WordTable::Bf16(table) => {
                // the output norm's `f32` rows (into the update's rows, free past the last layer), then the table's
                // `BF16` product (the rows rounded to `BF16` as it loads them), or its load-time `Q8_0` copy's where the
                // plan asked it (role 26's head scope) over the rows quantised once
                norm_into(&k.head_norm, &[Arg::Ptr(&b.update), Arg::Ptr(&b.records)])?;
                if let Some(copy) = &self.head_copy {
                    let quantised =
                        self.copy_quantise(copy.k, &b.update, Span::whole(m), stream)?;
                    for (from, words) in windows() {
                        self.copy_window(copy, &quantised, logits, m, (from, words), stream)?;
                        each(from, words)?;
                    }
                    return Ok(());
                }
                for (from, words) in windows() {
                    let rows = view(
                        table,
                        from as usize * hidden as usize * 2,
                        words as usize * hidden as usize * 2,
                    )?;
                    launch(
                        k.head.first().ok_or("the BF16 head not loaded")?,
                        bf16_gemm::launch_config(hidden, words, m)
                            .map_err(|refusal| EngineError(format!("the head: {refusal:?}")))?,
                        &[
                            Arg::View(&rows),
                            Arg::Ptr(&b.update),
                            Arg::Ptr(logits),
                            Arg::U32(hidden),
                            Arg::U32(words),
                            Arg::U32(m),
                        ],
                        stream,
                    )?;
                    each(from, words)?;
                }
            }
            WordTable::Q6K(table) => {
                norm_into(
                    &k.head_norm,
                    &[
                        Arg::Ptr(&b.head_codes),
                        Arg::Ptr(&b.head_scales),
                        Arg::Ptr(&b.head_sums),
                    ],
                )?;
                for (from, words) in windows() {
                    let rows = view_from(
                        table,
                        gemma4_head::interleaved_bytes(from as usize, hidden as usize),
                    )?;
                    for at in (0..m).step_by(gemma4_head::HEAD_MOST_TOKENS as usize) {
                        let count = (m - at).min(gemma4_head::HEAD_MOST_TOKENS);
                        let (codes, scales, sums, logits) = (
                            rows_view(&b.head_codes, hidden, at, count)?,
                            rows_view(&b.head_scales, hidden / 256 * 4, at, count)?,
                            rows_view(&b.head_sums, hidden / 16 * 4, at, count)?,
                            rows_view(logits, words * 4, at, count)?,
                        );
                        launch(
                            &k.head[count as usize - 1],
                            gemma4_head::head_launch_config(hidden, words, count, count)
                                .ok_or("the head's launch")?,
                            &[
                                Arg::View(&rows),
                                Arg::View(&codes),
                                Arg::View(&scales),
                                Arg::View(&sums),
                                Arg::View(&logits),
                                Arg::U32(hidden),
                                Arg::U32(words),
                                Arg::U32(count),
                            ],
                            stream,
                        )?;
                    }
                    each(from, words)?;
                }
            }
        }
        Ok(())
    }

    /// The product of `matrix` by the quantised rows `span` of the step's codes into the same rows of `out`. An MXFP4
    /// matrix's is [`Self::mxfp4_product`], of a whole pass. A `Q4_0` or affine matrix's is the matrix-vector build of up
    /// to eight tokens, or the dense engine's tile product at the tiling [`super::q40_decode_tiling`] or past eight tokens
    /// [`super::q40_tiling`] picks, the same bits either way: a row's products are the same bits in any span.
    fn product(
        &self,
        matrix: &Gemma4Matrix,
        out: &DeviceBuffer,
        span: Span,
        stream: &Stream,
    ) -> R<()> {
        self.product_from(matrix, &self.buffers.codes, out, span, stream)
    }

    /// **A `BF16` matrix's product** of rows `span` of `x` into the same rows of `out`, by [`Bf16Kernels`]. Where
    /// `bf16_attention` holds, the norms and the attention combine already wrote `BF16` rows into `x`, so both the
    /// tiled prompt product and `bf16_gemm_sliced_bf16` read `x` directly without launching `round_rows_bf16`.
    /// Otherwise `x` holds `f32` rows, rounded into `query_half` past eight rows; a pass of up to eight rows with a
    /// split contraction writes its slices' planes into the step's records (an `f32` program's quantised blocks, free
    /// outside its feed-forward).
    fn bf16_product(
        &self,
        weights: &DeviceBuffer,
        matrix: &Gemma4Matrix,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        span: Span,
        stream: &Stream,
    ) -> R<()> {
        let kernels = self
            .kernels
            .bf16
            .as_ref()
            .ok_or("a BF16 matrix of a program without its products")?;
        let b = &self.buffers;
        let (k, n, m) = (matrix.k, matrix.n, span.m);
        let refused = |refusal| EngineError(format!("a BF16 product: {refusal:?}"));
        let slices = k_slices::k_slices(self.kernels.target, k, n);
        let row_bytes = if self.kernels.bf16_attention {
            k * 2
        } else {
            k * 4
        };
        let out_row_bytes = if self.kernels.bf16_activations {
            n * 2
        } else {
            n * 4
        };
        let rows = rows_view(x, row_bytes, span.from, m)?;
        let into = rows_view(out, out_row_bytes, span.from, m)?;
        if m > crate::stream::SLICED_DECODE_ROWS {
            let block = bf16_gemm::TiledBlock::of_rows(n);
            let at = bf16_gemm::TiledBlock::ALL
                .iter()
                .position(|each| *each == block)
                .ok_or("a tiled block the program did not load")?;
            let c = bf16_gemm::launch_config_tiled(k, n, m, block).map_err(refused)?;
            if self.kernels.bf16_attention {
                return launch(
                    &kernels.tiled[at],
                    c,
                    &[
                        Arg::Ptr(weights),
                        Arg::View(&rows),
                        Arg::View(&into),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m),
                        Arg::U32(k / 64 / slices),
                    ],
                    stream,
                );
            }
            let round = kernels
                .round
                .as_ref()
                .ok_or("a BF16 product's rounding kernel not loaded")?;
            let pairs = k * m / 2;
            if u64::from(k) * u64::from(m) * 2 > b.query_half.len() as u64 {
                return Err("a BF16 product's rounded rows past the step's queries".into());
            }
            let rc = bf16_gemm::round_rows_launch_config(pairs).ok_or("a BF16 rounding launch")?;
            launch(
                round,
                rc,
                &[Arg::View(&rows), Arg::Ptr(&b.query_half), Arg::U32(pairs)],
                stream,
            )?;
            return launch(
                &kernels.tiled[at],
                c,
                &[
                    Arg::Ptr(weights),
                    Arg::Ptr(&b.query_half),
                    Arg::View(&into),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m),
                    Arg::U32(k / 64 / slices),
                ],
                stream,
            );
        }
        let c = bf16_gemm::launch_config_sliced(k, n, m, slices).map_err(refused)?;
        if slices == 1 {
            let sliced = if self.kernels.bf16_activations {
                kernels
                    .sliced_one
                    .as_ref()
                    .ok_or("the BF16-output sliced product not loaded")?
            } else {
                &kernels.sliced
            };
            return launch(
                sliced,
                c,
                &[
                    Arg::Ptr(weights),
                    Arg::View(&rows),
                    Arg::View(&into),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m),
                ],
                stream,
            );
        }
        if u64::from(slices) * u64::from(n) * u64::from(m) * 4 > b.records.len() as u64 {
            return Err("a BF16 product's slices past the step's records".into());
        }
        launch(
            &kernels.sliced,
            c,
            &[
                Arg::Ptr(weights),
                Arg::View(&rows),
                Arg::Ptr(&b.records),
                Arg::U32(k),
                Arg::U32(n),
                Arg::U32(m),
            ],
            stream,
        )?;
        let c = k_slices::sum_launch_config(n * m).ok_or("a slices' sum launch")?;
        launch(
            &kernels.sum,
            c,
            &[
                Arg::Ptr(&b.records),
                Arg::View(&into),
                Arg::U32(n * m),
                Arg::U32(slices),
            ],
            stream,
        )
    }

    /// **The product of a `BF16` matrix's load-time `Q8_0` copy** (plan role 26's `weight-copy`) by the `f32` rows `span`
    /// of `x` into the same rows of `out`: the rows quantised by [`Self::copy_quantise`], then [`Self::copy_window`] of
    /// every output row of the matrix.
    fn copy_product(
        &self,
        copy: &Gemma4Matrix,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        span: Span,
        stream: &Stream,
    ) -> R<()> {
        let quantised = self.copy_quantise(copy.k, x, span, stream)?;
        let at = span.from as usize * copy.n as usize * 4;
        self.copy_launch(copy, &quantised, (out, at), span.m, (0, copy.n), stream)
    }

    /// **The `f32` rows `span` of `x` (of `k` values) quantised to `Q8_0` blocks** for a copy's products, into the
    /// step's `f16` queries' bytes (`query_half`, free while the products before the head preparation, the output
    /// product after the attention and the head run: the codes first, the scales past them); their two views.
    fn copy_quantise(
        &self,
        k: u32,
        x: &DeviceBuffer,
        span: Span,
        stream: &Stream,
    ) -> R<[DeviceView<'_>; 2]> {
        let kernels = self
            .kernels
            .copy
            .as_ref()
            .ok_or("a Q8_0 copy of a program without its products")?;
        let b = &self.buffers;
        let m = span.m;
        let rows = rows_view(x, k * 4, span.from, m)?;
        let code_bytes = u64::from(k) * u64::from(m);
        let scale_at = code_bytes.next_multiple_of(256);
        let scale_bytes = u64::from(k / 32) * u64::from(m) * 4;
        if scale_at + scale_bytes > b.query_half.len() as u64 {
            return Err("a Q8_0 product's quantised rows past the step's queries".into());
        }
        let x_codes = view(&b.query_half, 0, code_bytes as usize)?;
        let x_scales = view(&b.query_half, scale_at as usize, scale_bytes as usize)?;
        launch(
            &kernels.quantize,
            q8_gemm::quantize_launch_config(k, m).ok_or("a Q8_0 quantiser launch")?,
            &[
                Arg::View(&rows),
                Arg::View(&x_codes),
                Arg::View(&x_scales),
                Arg::U32(k),
                Arg::U32(m),
            ],
            stream,
        )?;
        Ok([x_codes, x_scales])
    }

    /// **The copy's output rows `[from, from + words)` of `m` quantised rows** into the first `m` rows of `words` of
    /// `out`, by the products of [`CopyKernels`] in the slices of [`k_slices::k_slices`] of the whole matrix (never the
    /// window's or the pass's): the rows' views of the copy's 16-row tiles and its scales, every output the whole
    /// product's.
    fn copy_window(
        &self,
        copy: &Gemma4Matrix,
        quantised: &[DeviceView<'_>; 2],
        out: &DeviceBuffer,
        m: u32,
        window: (u32, u32),
        stream: &Stream,
    ) -> R<()> {
        self.copy_launch(copy, quantised, (out, 0), m, window, stream)
    }

    /// [`copy_launches`] of the copy's output rows `[from, from + words)` into `out` from byte `at`.
    fn copy_launch(
        &self,
        copy: &Gemma4Matrix,
        [x_codes, x_scales]: &[DeviceView<'_>; 2],
        (out, at): (&DeviceBuffer, usize),
        m: u32,
        (from, words): (u32, u32),
        stream: &Stream,
    ) -> R<()> {
        let kernels = self
            .kernels
            .copy
            .as_ref()
            .ok_or("a Q8_0 copy of a program without its products")?;
        let MatrixWeights::Q8Copy { codes, scales } = &copy.weights else {
            return Err("a copy's product of another matrix".into());
        };
        let (k, n) = (copy.k, copy.n);
        if !from.is_multiple_of(16) || from + words > n {
            return Err(EngineError(format!(
                "rows {from} + {words} of a copy of {n} rows"
            )));
        }
        let (code_row, scale_row) = (k as usize, (k / 32 * 2) as usize);
        let codes = view(codes, from as usize * code_row, words as usize * code_row)?;
        let scales = view(
            scales,
            from as usize * scale_row,
            words as usize * scale_row,
        )?;
        let into = view(out, at, m as usize * words as usize * 4)?;
        copy_launches(
            kernels,
            self.kernels.target,
            (&codes, &scales),
            (x_codes, x_scales),
            &into,
            &self.buffers.records,
            (k, words, m),
            k_slices::k_slices(self.kernels.target, k, n),
            stream,
        )
    }

    /// [`Self::product`] of the rows `x`: a `BF16` matrix's product reads the `f32` rows `span` of `x` (the step's codes,
    /// or the attention's rows for the output product); every other encoding reads the step's codes whatever `x`.
    fn product_from(
        &self,
        matrix: &Gemma4Matrix,
        x: &DeviceBuffer,
        out: &DeviceBuffer,
        span: Span,
        stream: &Stream,
    ) -> R<()> {
        let b = &self.buffers;
        let m = span.m;
        // a `Q4_0` matrix's nibbles and scales, or an affine one's codes and group words, and the builds' code width
        let (weights, scales, bits) = match &matrix.weights {
            MatrixWeights::Q4_0 { nibbles, scales } => {
                (view_from(nibbles, 0)?, view_from(scales, 0)?, 0)
            }
            MatrixWeights::Affine { codes, pairs, bits } => {
                (view_from(codes, 0)?, view_from(pairs, 0)?, *bits)
            }
            MatrixWeights::Mxfp4 { .. } if span.from == 0 => {
                return self.mxfp4_product(
                    matrix,
                    [Arg::Ptr(&b.codes), Arg::Ptr(&b.records)],
                    out,
                    m,
                    stream,
                );
            }
            MatrixWeights::Mxfp4 { .. } => {
                return Err("an MXFP4 product of a span of a pass's rows".into());
            }
            MatrixWeights::Bf16(weights) => {
                return self.bf16_product(weights, matrix, x, out, span, stream);
            }
            MatrixWeights::Q8Copy { .. } => {
                return self.copy_product(matrix, x, out, span, stream);
            }
            MatrixWeights::Nvfp4 { .. } => {
                return Err("an NVFP4 product outside the feed-forward".into());
            }
        };
        self.packed_product(
            (&weights, &scales, bits),
            (matrix.k, matrix.n, matrix.n),
            out,
            span,
            stream,
        )
    }

    /// **The affine word table's output rows `[from, from + words)`** of the step's quantised rows `0..m` into the
    /// first `m` rows of `words` of `out`: [`Self::packed_product`] of the views of those rows (an affine matrix's rows
    /// lie in order, `k * bits / 8` code bytes and a group word a 64 columns each), every output the whole product's.
    fn product_window(
        &self,
        matrix: &Gemma4Matrix,
        out: &DeviceBuffer,
        m: u32,
        (from, words): (u32, u32),
        stream: &Stream,
    ) -> R<()> {
        let MatrixWeights::Affine { codes, pairs, bits } = &matrix.weights else {
            return Err("a window of a word table that is not affine".into());
        };
        let k = matrix.k as usize;
        let (code_row, pair_row) = (k * *bits as usize / 8, k / 64 * 4);
        let codes = view(codes, from as usize * code_row, words as usize * code_row)?;
        let pairs = view(pairs, from as usize * pair_row, words as usize * pair_row)?;
        self.packed_product(
            (&codes, &pairs, *bits),
            (matrix.k, words, matrix.n),
            out,
            Span::whole(m),
            stream,
        )
    }

    /// **A `Q4_0` or affine product** (code width `bits`, zero for `Q4_0`) of `n` weight rows of `k` (`weights` and
    /// `scales`) by the quantised rows `span` of the step's codes into the same rows of `out` (`n` outputs a row).
    /// The kernel is chosen by the whole matrix's `whole` rows, so a window of it runs the kernel the load chose and
    /// loaded for the matrix, whatever the window's width (the review's Medium of 2026-12-13).
    fn packed_product(
        &self,
        (weights, scales, bits): (&DeviceView<'_>, &DeviceView<'_>, u32),
        (k, n, whole): (u32, u32, u32),
        out: &DeviceBuffer,
        span: Span,
        stream: &Stream,
    ) -> R<()> {
        let b = &self.buffers;
        let m = span.m;
        let target = self.kernels.target;
        let tiling = if m <= q4_0_gemm::GEMV_MOST_TOKENS {
            super::q40_decode_tiling(target, k, whole, m)
        } else {
            Some(super::q40_tiling(target, whole, span.pass))
        };
        let (function, config) = if let Some(tiling) = tiling {
            (
                &self
                    .kernels
                    .tiles
                    .iter()
                    .find(|(loaded, _)| *loaded == (bits, tiling.0, tiling.1))
                    .ok_or("a tiling the program did not load")?
                    .1,
                kquant_gemm::product_launch_config(k, n, m, tiling.0, tiling.1).ok(),
            )
        } else {
            let (width, rows) = q4_0_gemm::gemv_shape(target, k, m);
            (
                self.kernels
                    .gemv
                    .get(&(bits, m, width, rows))
                    .ok_or("a matrix-vector product the program did not load")?,
                q4_0_gemm::gemv_launch_config(target, k, n, m, m, width, rows),
            )
        };
        let config = config.ok_or("a product's launch")?;
        launch(
            function,
            config,
            &[
                Arg::View(weights),
                Arg::View(scales),
                Arg::View(&rows_view(&b.codes, k, span.from, m)?),
                Arg::View(&rows_view(&b.records, k / 4, span.from, m)?),
                Arg::View(&rows_view(out, n * 4, span.from, m)?),
                Arg::U32(k),
                Arg::U32(n),
                Arg::U32(m),
            ],
            stream,
        )
    }

    /// **The per-layer projection of `shape`**: the weight rows from byte `w_at` of the projection, the tokens'
    /// activations from byte `x_at` of the pass's rows and their outputs from byte `out_at` of the projected rows. The
    /// tiled product from [`gemma4_projection::TILED_FROM_TOKENS`] tokens, launches of at most [`ROWS_A_LAUNCH`] of the
    /// matrix-vector product below: the module's arithmetic either way, so the same bits.
    fn project(
        &self,
        shape: gemma4_projection::ProjectionShape,
        [w_at, x_at, out_at]: [usize; 3],
        stream: &Stream,
    ) -> R<()> {
        let b = &self.buffers;
        let (Some(k), Some(weights)) = (&self.kernels.per_layer, &self.per_layer_weights) else {
            return Err("a per-layer projection of a block without per-layer inputs".into());
        };
        let PerLayerProjection::F16(projection) = &weights.projection else {
            return Err("the F16 projection of an affine per-layer projection".into());
        };
        let w = view_from(projection, w_at)?;
        let launch_on = |function: &Function,
                         config: Option<LaunchConfig>,
                         m: u32,
                         (x_at, out_at): (usize, usize)| {
            let (x, out) = (view_from(&b.x, x_at)?, view_from(&b.projected, out_at)?);
            launch(
                function,
                config.ok_or("the per-layer projection's launch")?,
                &[
                    Arg::View(&w),
                    Arg::View(&x),
                    Arg::View(&out),
                    Arg::U32(shape.k),
                    Arg::U32(shape.n),
                    Arg::U32(m),
                    Arg::U32(shape.x_pitch),
                    Arg::U32(shape.out_pitch),
                ],
                stream,
            )
        };
        if shape.m >= gemma4_projection::TILED_FROM_TOKENS {
            return launch_on(
                k.projection_tiled
                    .as_ref()
                    .ok_or("the F16 projection not loaded")?,
                gemma4_projection::tiled_launch_config(shape),
                shape.m,
                (x_at, out_at),
            );
        }
        for from in (0..shape.m).step_by(ROWS_A_LAUNCH as usize) {
            let count = (shape.m - from).min(ROWS_A_LAUNCH);
            let (lanes, rows, function) = &k.projection[count as usize - 1];
            launch_on(
                function,
                gemma4_projection::gemv_launch_config(
                    gemma4_projection::ProjectionShape { m: count, ..shape },
                    count,
                    *lanes,
                    *rows,
                ),
                count,
                (
                    x_at + from as usize * shape.x_pitch as usize * 4,
                    out_at + from as usize * shape.out_pitch as usize * 4,
                ),
            )?;
        }
        Ok(())
    }

    /// The per-layer inputs of `slices` layers from layer `first` of `rows` rows, `pitch` rows of the pass apart from
    /// row `row`: the projection's slices normed and summed with the table's.
    fn per_layer_inputs(
        &self,
        rows: u32,
        [row, pitch]: [u32; 2],
        [first, slices]: [u32; 2],
        stream: &Stream,
    ) -> R<()> {
        let b = &self.buffers;
        let (Some(k), Some(weights)) = (&self.kernels.per_layer, &self.per_layer_weights) else {
            return Err("the per-layer inputs of a block without them".into());
        };
        let layers = self.layers.len() as u32;
        let at = (row as usize * layers as usize + first as usize) * self.per_layer as usize * 4;
        let (projected, table, inputs) = (
            view_from(&b.projected, at)?,
            view_from(&b.table_rows, at)?,
            view_from(&b.inputs, at)?,
        );
        launch(
            &k.inputs,
            gemma4_kernels::per_layer_launch_config(rows, slices, self.per_layer, pitch * layers)
                .ok_or("the per-layer inputs' launch")?,
            &[
                Arg::View(&projected),
                Arg::View(&table),
                Arg::Ptr(&weights.norm),
                Arg::View(&inputs),
                f(self.epsilon),
                f(self.scales.projection),
                f(self.scales.table),
                f(self.scales.sum),
                Arg::U32(pitch * layers),
            ],
            stream,
        )
    }

    /// The `Q4_0` activation blocks of `m` rows of `k` values of `x` into the step's codes.
    fn quantize(&self, x: &DeviceBuffer, k: u32, m: u32, stream: &Stream) -> R<()> {
        let b = &self.buffers;
        let config = match self.kernels.blocks {
            ActivationBlocks::Mxfp4 => mxfp4_quantize::launch_config(k, m).ok(),
            ActivationBlocks::F32 | ActivationBlocks::Bf16 => {
                return Err("an `f32` program's rows are read as they are, never quantised".into());
            }
            ActivationBlocks::Q8 => q4_0_gemm::quantize_launch_config(k, m),
        };
        launch(
            &self.kernels.quantize,
            config.ok_or("the quantiser's launch")?,
            &[
                Arg::Ptr(x),
                Arg::Ptr(&b.codes),
                Arg::Ptr(&b.records),
                Arg::U32(k),
                Arg::U32(m),
            ],
            stream,
        )
    }

    /// The angle rows of `rows`' positions from the tables.
    fn angles(&self, rows: &Rows<'_>, stream: &Stream) -> R<()> {
        let b = &self.buffers;
        for (table, out, width) in [
            (&self.sliding_table, &b.sliding_angles, self.sliding_width),
            (&self.full_table, &b.full_angles, self.full_width),
        ] {
            let n = rows.m * width;
            launch(
                &self.kernels.gather_rows,
                elementwise_config(n),
                &[
                    Arg::U64(table.address),
                    Arg::Ptr(rows.positions),
                    Arg::Ptr(out),
                    Arg::U32(width),
                    Arg::U32(n),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

/// **Each of `layers` model layers' lane and slot under `lanes`**: the lane and the slot [`KvLanes::of_row`] names for
/// the row of the layer's place in `rows` (its producer's), the slot one of the `lanes.width()` pool pairs the engine
/// holds. One lane is every layer at `(0, row)`.
///
/// # Errors
/// A layer with no place in `rows`, or a row no lane holds, refused by name.
fn layer_lanes(rows: &KvRows, lanes: &KvLanes, layers: usize) -> R<Vec<(usize, usize)>> {
    (0..layers)
        .map(|layer| {
            let place = rows.place(layer).ok_or_else(|| {
                EngineError(format!("layer {layer} has no place in the pool's rows"))
            })?;
            lanes.of_row(place.row).ok_or_else(|| {
                EngineError(format!(
                    "layer {layer}: row {} of the pool lies in no lane",
                    place.row
                ))
            })
        })
        .collect()
}

/// **How Gemma 4's programs place a pool block** (ADR-0069 amendment of 2026-12-05): its attention (the windowed decode
/// and prompt tile builds) and its owning head preparation take a table entry's bytes as one 64-bit product, so a pool reaches the
/// table's every block whatever its rows' pitch; `the_gemma4_programs_place_a_block_in_64_bits` reads their PTX for it.
pub(crate) const GEMMA4_BLOCK_OFFSET: tenta_pool_runtime::BlockOffset =
    tenta_pool_runtime::BlockOffset::Bits64;

/// **The rows a pass carries through a layer**: before the cut every row of the pass, past it the rows read.
#[derive(Clone, Copy)]
struct Rows<'a> {
    m: u32,
    per_seat: u32,
    /// A packed prompt pass's groups of runs of one length ([`RunGroup`]) before the cut; `None` where every seat
    /// carries `per_seat` rows.
    groups: Option<&'a [RunGroup]>,
    x: &'a DeviceBuffer,
    inputs: &'a DeviceBuffer,
    positions: &'a DeviceBuffer,
    lens: &'a DeviceBuffer,
    /// The rows' run words (`DenseBuffers::runs`) of a pass of one row a seat before the cut, `None` elsewhere.
    runs: Option<&'a DeviceBuffer>,
    lanes: LaneRows<'a>,
}

/// **A group of a packed prompt pass's runs of one length** (`DenseEngine::step_prompt_runs`): `seats` consecutive runs of
/// `len` rows from the pass's row `row`, the first of them the pass's `seat`-th run. A group takes the attention as a pass
/// of its runs alone would (its own rows, length and first positions), the cut gathers each group's last rows in run
/// order, and every other launch of the pass is a row's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RunGroup {
    pub(super) row: u32,
    pub(super) len: u32,
    pub(super) seats: u32,
    pub(super) seat: u32,
}

impl RunGroup {
    /// The groups of `runs` (each run's rows, in row order): consecutive runs of one length share a group.
    ///
    /// # Errors
    /// A run past `u32`.
    pub(super) fn of_runs(runs: &[usize]) -> R<Vec<Self>> {
        let mut groups: Vec<Self> = Vec::new();
        let (mut row, mut seat) = (0_u32, 0_u32);
        for &run in runs {
            let len = u32::try_from(run).map_err(fail)?;
            match groups.last_mut() {
                Some(group) if group.len == len => group.seats += 1,
                _ => groups.push(Self {
                    row,
                    len,
                    seats: 1,
                    seat,
                }),
            }
            row += len;
            seat += 1;
        }
        Ok(groups)
    }

    /// **The logit row of the pass's row `row`**: its run's place where it is that run's last row, else `None`.
    pub(super) fn logit_row(groups: &[Self], row: usize) -> Option<usize> {
        groups.iter().find_map(|group| {
            let (len, rel) = (group.len as usize, row.checked_sub(group.row as usize)?);
            (rel < group.seats as usize * len && rel % len == len - 1)
                .then_some(group.seat as usize + rel / len)
        })
    }
}

/// **Each lane's table rows and origins for a pass's rows** (one a row: the entry its table row begins at,
/// `WindowedPlace::origins`): lane 0's in `table` and `origins`, a further lane's its [`Gemma4LaneBuffers`]; before the
/// cut, or past it (`kept`) the rows the cut gathered.
#[derive(Clone, Copy)]
pub(super) struct LaneRows<'a> {
    table: &'a DeviceBuffer,
    origins: &'a DeviceBuffer,
    further: &'a [Gemma4LaneBuffers],
    kept: bool,
}

impl<'a> LaneRows<'a> {
    /// The buffers of lane `lane` past the first.
    fn further(&self, lane: usize) -> R<&'a Gemma4LaneBuffers> {
        self.further
            .get(lane - 1)
            .ok_or_else(|| EngineError(format!("lane {lane} is past the pool's lanes")))
    }

    /// **Lane `lane`'s table rows.**
    pub(super) fn table(&self, lane: usize) -> R<&'a DeviceBuffer> {
        if lane == 0 {
            return Ok(self.table);
        }
        let buffers = self.further(lane)?;
        Ok(if self.kept {
            &buffers.table_cut
        } else {
            &buffers.table
        })
    }

    /// **Lane `lane`'s origins**, one a row.
    pub(super) fn origins(&self, lane: usize) -> R<&'a DeviceBuffer> {
        if lane == 0 {
            return Ok(self.origins);
        }
        let buffers = self.further(lane)?;
        Ok(if self.kept {
            &buffers.origins_cut
        } else {
            &buffers.origins
        })
    }
}

/// Queues `function` at `config` on `stream`.
/// **The products of a load-time `Q8_0` copy over its quantised rows** (plan role 26; `Gemma4Part::copy_product`'s route):
/// past [`crate::stream::SLICED_DECODE_ROWS`] rows the tile, else the decode product where [`k_slices::k_slices`] does not
/// cut the contraction and the sliced product with its planes summed in order where it does: every choice a function of the
/// matrix's shape and the row count alone, and every one a row's own bits
/// (`a_copied_rows_product_is_its_own_alone_and_in_every_row_count`). `codes` and `scales` are `n` of the matrix's rows
/// (all of them, or a window of the head from a whole tile) and `slices` the whole matrix's [`k_slices::k_slices`]: a
/// window's outputs are the whole matrix's columns, bit for bit (the same test).
#[allow(clippy::too_many_arguments)]
fn copy_launches(
    kernels: &CopyKernels,
    target: Target,
    (codes, scales): (&DeviceView<'_>, &DeviceView<'_>),
    (x_codes, x_scales): (&DeviceView<'_>, &DeviceView<'_>),
    into: &DeviceView<'_>,
    records: &DeviceBuffer,
    (k, n, m): (u32, u32, u32),
    slices: u32,
    stream: &Stream,
) -> R<()> {
    let operands = |out| {
        vec![
            Arg::View(codes),
            Arg::View(scales),
            Arg::View(x_codes),
            Arg::View(x_scales),
            out,
        ]
    };
    if m > crate::stream::SLICED_DECODE_ROWS {
        let c = q8_gemm::tiled_stages_launch_config(k, n, m, copy_tiled_stages(target))
            .ok_or("a Q8_0 tile launch")?;
        let mut args = operands(Arg::View(into));
        args.extend([
            Arg::U32(k),
            Arg::U32(n),
            Arg::U32(m),
            Arg::U32(k / 64 / slices),
        ]);
        return launch(&kernels.tiled, c, &args, stream);
    }
    if slices == 1 {
        let c = q8_gemm::decode_launch_config(k, n, m, n).ok_or("a Q8_0 decode launch")?;
        let mut args = operands(Arg::View(into));
        args.extend([
            Arg::View(into),
            Arg::U32(k),
            Arg::U32(n),
            Arg::U32(m),
            Arg::U32(n),
        ]);
        return launch(&kernels.decode, c, &args, stream);
    }
    if u64::from(slices) * u64::from(n) * u64::from(m) * 4 > records.len() as u64 {
        return Err("a Q8_0 product's slices past the step's records".into());
    }
    let c = q8_gemm::sliced_launch_config(k, n, m, 1, slices).ok_or("a Q8_0 sliced launch")?;
    let mut args = operands(Arg::Ptr(records));
    args.extend([Arg::U32(k), Arg::U32(n), Arg::U32(m)]);
    launch(&kernels.sliced, c, &args, stream)?;
    let c = k_slices::sum_launch_config(n * m).ok_or("a slices' sum launch")?;
    launch(
        &kernels.sum,
        c,
        &[
            Arg::Ptr(records),
            Arg::View(into),
            Arg::U32(n * m),
            Arg::U32(slices),
        ],
        stream,
    )
}

fn launch(function: &Function, config: LaunchConfig, args: &[Arg<'_>], stream: &Stream) -> R<()> {
    function.launch(
        config.grid,
        config.block,
        config.dynamic_shared_bytes,
        args,
        Some(stream),
    )?;
    Ok(())
}

/// The launch of an element kernel over `n` values (256 a block).
const fn elementwise_config(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// The bytes `[at, at + len)` of `buffer`.
fn view(buffer: &DeviceBuffer, at: usize, len: usize) -> R<DeviceView<'_>> {
    buffer.view(at, len).map_err(fail)
}

/// The bytes of `buffer` from byte `at` to its end.
fn view_from(buffer: &DeviceBuffer, at: usize) -> R<DeviceView<'_>> {
    view(buffer, at, buffer.len().saturating_sub(at))
}

/// **The rows `[from, from + m)` of a pass**: a whole pass's, or a span of them whose exchange runs beside the next
/// span's product (`super::ExchangeOverlap`).
#[derive(Clone, Copy, Debug)]
struct Span {
    from: u32,
    m: u32,
    /// The rows of the whole pass, whose count picks a product's tiling (every tiling answers the same bits).
    pass: u32,
}

impl Span {
    /// Every row of a pass of `m`.
    const fn whole(m: u32) -> Self {
        Self {
            from: 0,
            m,
            pass: m,
        }
    }

    /// **The spans a pass of `m` rows is cut into**: [`crate::tp::OVERLAP_SPANS`] runs of whole rows, every one but the
    /// last of `m / spans` rows rounded up.
    fn cut(m: u32) -> Vec<Self> {
        let each = m.div_ceil(crate::tp::OVERLAP_SPANS as u32);
        (0..m)
            .step_by(each as usize)
            .map(|from| Self {
                from,
                m: each.min(m - from),
                pass: m,
            })
            .collect()
    }
}

/// The rows `[from, from + count)` of `buffer`, `row_bytes` bytes a row.
/// **The load-time `Q8_0` copy of the `BF16` matrix `name`** (plan role 26 `weight-copy`): `rows` rows of `columns`
/// codes tile-major and the blocks' `f16` scales as rows, allocated unwritten and named in `fill` to arrive from the
/// release's `BF16` rows (`WeightForm::Q8CopyTiles`). The matrix is held to its record by the caller.
fn q8_copy(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    name: &str,
    rows: usize,
    columns: usize,
) -> R<Gemma4Matrix> {
    let (code_bytes, scale_bytes) = (rows * columns, rows * columns / 32 * 2);
    let (codes, scales) = (
        held::weight_of(card, code_bytes)?,
        held::weight_of(card, scale_bytes)?,
    );
    let k = u32::try_from(columns).map_err(fail)?;
    fill.name_split(
        name,
        (&codes, &scales),
        (code_bytes, scale_bytes),
        (WeightForm::Q8CopyTiles { k }, Pull::Bf16),
    )?;
    Ok(Gemma4Matrix {
        weights: MatrixWeights::Q8Copy { codes, scales },
        k,
        n: u32::try_from(rows).map_err(fail)?,
    })
}

fn rows_view(buffer: &DeviceBuffer, row_bytes: u32, from: u32, count: u32) -> R<DeviceView<'_>> {
    view(
        buffer,
        from as usize * row_bytes as usize,
        count as usize * row_bytes as usize,
    )
}

/// **Where a Gemma 4 image's bytes are read from**, one range at a time: span 0 the weights, span 1 the constants, each
/// offset in its span. A plugin load's cut reads its constants span alone (`plugin::span::cut_engine`, over the load's
/// view) and its weights arrive into the cut's fill; a pair of slices reads in the tests.
pub trait Gemma4Source {
    /// Reads `into.len()` bytes of span `span` from `offset` into `into`.
    ///
    /// # Errors
    ///
    /// A span the image does not hold, or a range past its end.
    fn read(&self, span: u32, offset: u64, into: &mut [u8]) -> R<()>;
}

impl Gemma4Source for (&[u8], &[u8]) {
    fn read(&self, span: u32, offset: u64, into: &mut [u8]) -> R<()> {
        let bytes = match span {
            0 => self.0,
            1 => self.1,
            _ => return Err(EngineError(format!("a Gemma 4 image holds no span {span}"))),
        };
        let start = usize::try_from(offset).map_err(fail)?;
        let held = start
            .checked_add(into.len())
            .and_then(|end| bytes.get(start..end))
            .ok_or_else(|| EngineError(format!("a read past span {span}")))?;
        into.copy_from_slice(held);
        Ok(())
    }
}

/// The rows of a Gemma 4 image, each held to its span, encoding and dimensions.
struct Image<'a> {
    metadata: &'a ResidentMetadata,
    source: &'a dyn Gemma4Source,
    /// The scope of the load-time `Q8_0` copy the load was asked (plan role 26 `weight-copy`'s bits), zero for none.
    copy: u64,
}

impl Image<'_> {
    fn source(&self, name: &str) -> R<&ResidentMetadataSource> {
        self.metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| EngineError(format!("the Gemma 4 image has no `{name}`")))
    }

    /// **The length of the matrix `name`**, held to its record: `rows` rows of `columns` columns in `encoding`,
    /// row-major in the weights span.
    fn planned(&self, name: &str, encoding: u32, rows: usize, columns: usize) -> R<usize> {
        let source = self.source(name)?;
        let length = match encoding {
            Q4_0_SOURCE => rows * columns / 32 * Q4_0_BLOCK_BYTES,
            GEMMA4_Q6_K => rows * columns / 256 * Q6_K_BLOCK_BYTES,
            GEMMA4_F16 => rows * columns * 2,
            _ => {
                return Err(EngineError(format!(
                    "`{name}`: an encoding the program does not read"
                )));
            }
        };
        if source.destination_span != 0
            || source.destination_encoding != encoding
            || source.destination_rows as usize != rows
            || source.destination_columns as usize != columns
            || source.destination_row_padding != 0
            || (encoding != GEMMA4_F16 && !columns.is_multiple_of(256))
            || source.destination_length != length as u64
        {
            return Err(EngineError(format!(
                "`{name}` is not {rows} rows of {columns} columns in encoding {encoding}, row-major in whole steps"
            )));
        }
        Ok(length)
    }

    /// **The record of the vector `name` of `count` values in the constants span**, `F32` (a GGUF file's) or `BF16` (a
    /// release's), held to it.
    fn vector_record(&self, name: &str, count: usize) -> R<&ResidentMetadataSource> {
        let source = self.source(name)?;
        let width = match source.destination_encoding {
            GEMMA4_F32 => 4,
            GEMMA4_BF16 => 2,
            _ => 0,
        };
        if source.destination_span != 1 || source.destination_length != (count * width) as u64 {
            return Err(EngineError(format!(
                "`{name}` is not {count} F32 or BF16 values in the constants span"
            )));
        }
        Ok(source)
    }

    /// **The vector `name`'s values as `f32` bytes**: an `F32` record as it is, a `BF16` record widened (exact).
    fn vector_bytes(&self, name: &str) -> R<Vec<u8>> {
        let bytes = self.record_bytes(name)?;
        Ok(if self.source(name)?.destination_encoding == GEMMA4_BF16 {
            widened_bf16(&bytes)
        } else {
            bytes
        })
    }

    /// **The resident matrix `name` of `rows` rows of `columns` columns in `encoding`** (a Quark release's MXFP4 matrix or
    /// its `BF16` word table: 256-column steps, rows interleaved in 32s, no padding row), held to its record.
    fn planned_resident(&self, name: &str, encoding: u32, rows: usize, columns: usize) -> R<()> {
        let source = self.source(name)?;
        if source.destination_span != 0
            || source.destination_encoding != encoding
            || source.destination_rows as usize != rows
            || source.destination_columns as usize != columns
            || source.destination_row_padding != 0
            || !columns.is_multiple_of(256)
        {
            return Err(EngineError(format!(
                "`{name}` is not {rows} rows of {columns} columns in resident encoding {encoding} without padding"
            )));
        }
        Ok(())
    }

    /// **The affine matrix `name` of `rows` rows of `columns` columns**, held to its record (an MLX release's, in the
    /// affine resident layout): its code width, 4 or 8 bits in groups of 64.
    fn planned_affine(&self, name: &str, rows: usize, columns: usize) -> R<u32> {
        let source = self.source(name)?;
        let setting = crate::plugin::resident_weights::affine_setting(
            source.destination_block_bytes as usize,
        );
        match setting {
            // a step's size alone does not name its width (a 3-bit step of groups of 32 is a 4-bit one's 80 bytes): a
            // row's packed words do
            Some((bits @ (4 | 8), 64))
                if source.source_dimensions.first().copied()
                    == Some((columns * bits as usize / 32) as u64)
                    && source.destination_span == 0
                    && source.destination_group_shift == 5
                    && source.destination_rows as usize == rows
                    && source.destination_row_padding == 0
                    && source.destination_columns as usize == columns
                    && columns.is_multiple_of(256) =>
            {
                Ok(bits)
            }
            _ => Err(EngineError(format!(
                "`{name}` is not {rows} rows of {columns} columns of an affine matrix of 4 or 8 bits in groups of 64, \
                 the settings Gemma 4's program reads"
            ))),
        }
    }

    /// **The bytes of the record `name`** as the image stores them, from its own span (what the fill pulls).
    fn record_bytes(&self, name: &str) -> R<Vec<u8>> {
        let source = self.source(name)?;
        let mut bytes = vec![0_u8; usize::try_from(source.destination_length).map_err(fail)?];
        self.source
            .read(
                source.destination_span,
                source.destination_offset,
                &mut bytes,
            )
            .map_err(|error| EngineError(format!("`{name}`: {error}")))?;
        Ok(bytes)
    }

    /// The `F32` vector `name` of `count` values, read on the host.
    fn vector(&self, name: &str, count: usize) -> R<Vec<f32>> {
        self.vector_record(name, count)?;
        Ok(self
            .vector_bytes(name)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    /// **The vector `name` of `count` values on the card**, allocated unwritten and named in `fill`.
    fn vector_on(
        &self,
        card: &Arc<Card>,
        fill: &mut WeightFill,
        name: &str,
        count: usize,
    ) -> R<DeviceBuffer> {
        self.vector_record(name, count)?;
        let buffer = held::weight_of(card, count * 4)?;
        // `F32s`: its values as `f32` bytes, a release's `BF16` widened
        fill.name(
            name,
            &buffer,
            (0, count * 4),
            (WeightForm::Copy, Pull::F32s),
        )?;
        Ok(buffer)
    }

    /// **The matrix `name` of `rows` rows of `columns` columns on the card** in its record's encoding: a `Q4_0` one
    /// split for the product (its nibbles and its scales), an affine one as its release packs it (its codes and its
    /// group words); allocated unwritten and named in `fill`.
    fn matrix(
        &self,
        card: &Arc<Card>,
        fill: &mut WeightFill,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> R<Gemma4Matrix> {
        if self.source(name)?.destination_encoding == MLX_AFFINE_RESIDENT {
            let bits = self.planned_affine(name, rows, columns)?;
            let (code_bytes, pair_bytes) =
                (rows * columns * bits as usize / 8, rows * columns / 64 * 4);
            let (codes, pairs) = (
                held::weight_of(card, code_bytes)?,
                held::weight_of(card, pair_bytes)?,
            );
            let k = u32::try_from(columns).map_err(fail)?;
            fill.name_split(
                name,
                (&codes, &pairs),
                (code_bytes, pair_bytes),
                (WeightForm::AffinePacked { k, bits }, Pull::Affine),
            )?;
            return Ok(Gemma4Matrix {
                weights: MatrixWeights::Affine { codes, pairs, bits },
                k,
                n: u32::try_from(rows).map_err(fail)?,
            });
        }
        if self.source(name)?.destination_encoding == MXFP4_RESIDENT {
            self.planned_resident(name, MXFP4_RESIDENT, rows, columns)?;
            if !rows.is_multiple_of(16) || !columns.is_multiple_of(64) {
                return Err(EngineError(format!(
                    "`{name}`: an MXFP4 matrix of {rows} rows by {columns} columns"
                )));
            }
            let (data_bytes, scale_bytes) = (rows * columns / 2, rows * columns / 32);
            let (data, scale) = (
                held::weight_of(card, data_bytes)?,
                held::weight_of(card, scale_bytes)?,
            );
            let k = u32::try_from(columns).map_err(fail)?;
            fill.name_split(
                name,
                (&data, &scale),
                (data_bytes, scale_bytes),
                (WeightForm::Mxfp4Tiles { k }, Pull::Mxfp4),
            )?;
            return Ok(Gemma4Matrix {
                weights: MatrixWeights::Mxfp4 { data, scale },
                k,
                n: u32::try_from(rows).map_err(fail)?,
            });
        }
        if self.source(name)?.destination_encoding == NVFP4_RESIDENT {
            return self.nvfp4_matrix(card, fill, name, rows, columns);
        }
        if self.source(name)?.destination_encoding == BF16_RESIDENT {
            self.planned_resident(name, BF16_RESIDENT, rows, columns)?;
            if !rows.is_multiple_of(16) || !columns.is_multiple_of(64) {
                return Err(EngineError(format!(
                    "`{name}`: a BF16 matrix of {rows} rows by {columns} columns"
                )));
            }
            if self.copy & WEIGHT_COPY_LAYER_MATRICES != 0 {
                return q8_copy(card, fill, name, rows, columns);
            }
            let bytes = rows * columns * 2;
            let weights = held::weight_of(card, bytes)?;
            let k = u32::try_from(columns).map_err(fail)?;
            fill.name(
                name,
                &weights,
                (0, bytes),
                (WeightForm::Bf16Tiles { k }, Pull::Bf16),
            )?;
            return Ok(Gemma4Matrix {
                weights: MatrixWeights::Bf16(weights),
                k,
                n: u32::try_from(rows).map_err(fail)?,
            });
        }
        self.planned(name, Q4_0_SOURCE, rows, columns)?;
        let (nibbles_bytes, scales_bytes) = (rows * columns / 2, rows * columns / 16);
        let (nibbles, scales) = (
            held::weight_of(card, nibbles_bytes)?,
            held::weight_of(card, scales_bytes)?,
        );
        fill.name_split(
            name,
            (&nibbles, &scales),
            (nibbles_bytes, scales_bytes),
            (
                WeightForm::Q4_0Rows {
                    k: u32::try_from(columns).map_err(fail)?,
                },
                Pull::Record,
            ),
        )?;
        Ok(Gemma4Matrix {
            weights: MatrixWeights::Q4_0 { nibbles, scales },
            k: u32::try_from(columns).map_err(fail)?,
            n: u32::try_from(rows).map_err(fail)?,
        })
    }

    /// **The NVFP4 matrix `name`** (a ModelOpt release's, ADR-0012 amendment of 2026-12-11): its codes tile-major and its
    /// E4M3 scales as rows, as the mixed engine's NVFP4 matrices lie, and its two companions read on the host, the
    /// matrix's global scale (`<m>.scale`, refused where absent) and its activations' static scale (`<m>.input_scale`,
    /// 1.0 where the file carries none).
    fn nvfp4_matrix(
        &self,
        card: &Arc<Card>,
        fill: &mut WeightFill,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> R<Gemma4Matrix> {
        self.planned_resident(name, NVFP4_RESIDENT, rows, columns)?;
        if !rows.is_multiple_of(16) || !columns.is_multiple_of(128) {
            return Err(EngineError(format!(
                "`{name}`: an NVFP4 matrix of {rows} rows by {columns} columns"
            )));
        }
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let scalar = |companion: &str| -> R<Option<f32>> {
            let companion = format!("{stem}.{companion}");
            if !self
                .metadata
                .sources
                .iter()
                .any(|source| source.name == companion)
            {
                return Ok(None);
            }
            Ok(self.vector(&companion, 1)?.first().copied())
        };
        let weight_scale = scalar("scale")?.ok_or_else(|| {
            EngineError(format!(
                "`{name}`: an NVFP4 matrix without its global scale `{stem}.scale`"
            ))
        })?;
        let input_scale = scalar("input_scale")?.unwrap_or(1.0);
        if !(weight_scale.is_finite()
            && weight_scale > 0.0
            && input_scale.is_normal()
            && input_scale > 0.0)
        {
            return Err(EngineError(format!(
                "`{name}`: an NVFP4 matrix's scales {weight_scale} and {input_scale} are not finite and positive"
            )));
        }
        let (data_bytes, scale_bytes) = (rows * columns / 2, rows * columns / 16);
        let (data, scale) = (
            held::weight_of(card, data_bytes)?,
            held::weight_of(card, scale_bytes)?,
        );
        let k = u32::try_from(columns).map_err(fail)?;
        fill.name_split(
            name,
            (&data, &scale),
            (data_bytes, scale_bytes),
            (WeightForm::Nvfp4Tiles { k }, Pull::Nvfp4),
        )?;
        Ok(Gemma4Matrix {
            weights: MatrixWeights::Nvfp4 {
                data,
                scale,
                product_scale: weight_scale * input_scale,
                input_scale,
            },
            k,
            n: u32::try_from(rows).map_err(fail)?,
        })
    }

    /// **The matrix `name` on the card as its record stores it**, allocated unwritten and named in `fill`.
    fn plane_on(
        &self,
        card: &Arc<Card>,
        fill: &mut WeightFill,
        name: &str,
        (encoding, rows, columns): (u32, usize, usize),
    ) -> R<DeviceBuffer> {
        let length = self.planned(name, encoding, rows, columns)?;
        let buffer = held::weight_of(card, length)?;
        fill.name(name, &buffer, (0, length), (WeightForm::Copy, Pull::Record))?;
        Ok(buffer)
    }
}

/// **`BF16` values' bytes widened to `f32` bytes**, exactly.
fn widened_bf16(bytes: &[u8]) -> Vec<u8> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|half| (u32::from(u16::from_le_bytes(*half)) << 16).to_le_bytes())
        .collect()
}

/// The little-endian bytes of `values`.
fn words(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// **An angle table in host memory the card reads in place**: page-locked and mapped into the card's address space at the
/// load (written once, never while serving), so the window's angle rows hold no card memory; a pass gathers its rows'
/// angles over the link at `address`, the same words the card's copy held.
struct AngleTable {
    /// The pages, registered for the engine's life.
    _pages: crate::driver::PinnedBuffer,
    /// Their address in the card's address space.
    address: u64,
}

impl AngleTable {
    /// The table of `words` in mapped host memory.
    fn mapped(card: &Arc<Card>, words: &[u8]) -> R<Self> {
        let (mut pages, address) = card.alloc_pinned_mapped(words.len()).map_err(fail)?;
        pages.copy_in(0, words).map_err(fail)?;
        Ok(Self {
            _pages: pages,
            address,
        })
    }
}

/// The angle rows of `positions` positions for `frequencies`: a row of a cosine and a sine of each, a position a row.
fn angle_table(frequencies: &[f64], positions: usize) -> Vec<f32> {
    let width = 2 * frequencies.len();
    let mut table = vec![0.0_f32; positions * width];
    for (position, row) in table.chunks_exact_mut(width.max(1)).enumerate() {
        rotary_angles(frequencies, position, row);
    }
    table
}

impl DenseEngine {
    /// **Loads the Gemma 4 text image** (`metadata`, its weights and constants spans read from `source` one tensor at a
    /// time, each source where the image's metadata puts it) onto `card` with `limits`: the layers' `Q4_0` matrices split for the
    /// product, the word table interleaved once for the head and the gather, the per-layer table and projection as
    /// stored, the angle tables of every position the block table reaches, and a pair of pools a slot of the pool's lanes
    /// ([`KvRows::lanes`], a slot one of a lane's rows): allocated whole, or under the one byte budget
    /// (`one_budget`, ABI 50) reserved whole with physical memory mapped as table rows name blocks, as the Llama-family
    /// program's are. **With `scratch_floor`** (under the one budget, a word narrower than `limits.max_rows`) the step
    /// buffers whose bytes follow the rows are mapped at the floor's rows and grow to a wider pass's from `P`
    /// ([`held::StepTails`], the pass scratch record of the coordinator's design of 2026-12-08); a pass is never wider
    /// than the rows mapped.
    ///
    /// # Errors
    /// A card without the program's `F16` projection (sm_86 and sm_121a have it; refused by name at the load's admission
    /// and its placement, `plugin::placement::gemma4_card_refusal`), metadata that is not a Gemma 4 text block this
    /// program reads (one head width and key/value head count an attention kind, a place of whole 16-byte pieces, whole
    /// 256-column steps, per-layer inputs of 256 or none), a source missing or of
    /// another encoding or size, limits that hold no step, or a driver refusal.
    #[allow(clippy::too_many_lines)]
    /// Whether this Gemma 4 engine runs the BF16 intermediate activation road (ADR-0050 amendment of 2026-12-13).
    #[must_use]
    pub(crate) fn bf16_activations(&self) -> bool {
        match &self.program {
            DenseProgram::Gemma4(gemma) => gemma.kernels.bf16_activations,
            _ => false,
        }
    }

    pub fn from_gemma4(
        card: &Arc<Card>,
        metadata: &ResidentMetadata,
        source: &dyn Gemma4Source,
        limits: EngineLimits,
        (one_budget, scratch_floor): (bool, Option<usize>),
        copy: u64,
    ) -> R<Self> {
        Self::from_gemma4_with_activations(
            card,
            metadata,
            source,
            limits,
            (one_budget, scratch_floor),
            copy,
            (false, false),
        )
    }

    /// As [`Self::from_gemma4`], with explicit control over the BF16 activation road (`bf16_activations`) and the E4M3
    /// pool (`codes`, [`Gemma4Kernels::codes`]).
    #[allow(clippy::too_many_lines)]
    pub fn from_gemma4_with_activations(
        card: &Arc<Card>,
        metadata: &ResidentMetadata,
        source: &dyn Gemma4Source,
        limits: EngineLimits,
        (one_budget, scratch_floor): (bool, Option<usize>),
        copy: u64,
        (bf16_activations, codes): (bool, bool),
    ) -> R<Self> {
        let image = Image {
            metadata,
            source,
            copy,
        };
        Self::cut_gemma4(
            card,
            metadata,
            source,
            limits,
            (one_budget, scratch_floor),
            None,
            copy,
            (bf16_activations, codes),
        )?
        .filled_with(&mut |name, pull| match pull {
            Pull::F32s => image.vector_bytes(name).map(Pulled::Bytes),
            // a release's NVFP4 matrix and `BF16` records as a load's source answers them: their resident steps
            // un-relayed to rows, an NVFP4 matrix's split into codes and scales
            Pull::Nvfp4 | Pull::Bf16 => {
                let source = image.source(name)?;
                let bytes = image.record_bytes(name)?;
                let mut read = |offset: u64, group: &mut [u8]| -> R<()> {
                    let at = usize::try_from(offset).map_err(fail)?;
                    group.copy_from_slice(
                        bytes
                            .get(at..at + group.len())
                            .ok_or("a record's group past its bytes")?,
                    );
                    Ok(())
                };
                use crate::plugin::resident_weights as resident;
                if matches!(pull, Pull::Bf16) {
                    return resident::interleaved_rows(
                        source,
                        tenta_execution_artifact::BF16_STEP_BYTES,
                        tenta_execution_artifact::BF16_STEP_BYTES,
                        resident::unrelay_bf16_step,
                        &mut read,
                    )
                    .map(Pulled::Bytes);
                }
                let blocks = resident::interleaved_rows(
                    source,
                    tenta_execution_artifact::NVFP4_STEP_BYTES,
                    tenta_execution_artifact::NVFP4_STEP_BYTES,
                    resident::unrelay_nvfp4_step,
                    &mut read,
                )?;
                let (data, scale) = crate::loader::split_nvfp4(&blocks);
                let [k, n] = [0, 1].map(|axis| source.source_dimensions[axis]);
                Ok(Pulled::Split {
                    data,
                    scale,
                    k: u32::try_from(k).map_err(fail)?,
                    n: u32::try_from(n).map_err(fail)?,
                })
            }
            Pull::Affine => Err(EngineError(format!(
                "`{name}`: an affine matrix is read from a load's records, not from a test's image"
            ))),
            _ => image.record_bytes(name).map(Pulled::Bytes),
        })
    }

    /// **Gemma 4's program cut, for its weights to be placed as they arrive** ([`EngineCut`]): what
    /// [`Self::from_gemma4`] builds, every buffer allocated and the engine assembled, its matrices and vectors named in
    /// the cut's fill as their records store them, row-major. `source` is read for the constants alone (the layers'
    /// output scales and the rotary factors): a load cuts it over its constants span before its first weights write.
    ///
    /// A rank keeps its scratch whole (no `scratch_floor`).
    ///
    /// **A rank of a tensor group** (`place`, `crate::tp::gemma4_group`): `metadata` is the rank's (its query heads, each
    /// layer's key heads and feed-forward rows its share's, its split records the pieces it holds), its pools ranges of
    /// one allocation cut whole for the seats, the partial sums of every layer's output projection and down product
    /// all-reduced at `place`'s exchange, and the output norm and head run on the head rank alone.
    ///
    /// # Errors
    /// As [`Self::from_gemma4`], but a source's weights; a rank under one budget, or one whose attended rows a pair would
    /// gather (a Gemma 4 rank projects its own columns of every layer's output).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cut_gemma4(
        card: &Arc<Card>,
        metadata: &ResidentMetadata,
        source: &dyn Gemma4Source,
        limits: EngineLimits,
        (one_budget, scratch_floor): (bool, Option<usize>),
        place: Option<super::DenseRankPlace>,
        copy: u64,
        (bf16_activations, codes): (bool, bool),
    ) -> R<EngineCut<Self>> {
        if place.as_ref().is_some_and(|place| {
            one_budget || scratch_floor.is_some() || place.whole_attention.is_some()
        }) {
            return Err(EngineError(
                "a Gemma 4 rank holds its pools whole for the seats and projects its own columns of every layer's \
                 output: no one-budget pool and no gathered attention"
                    .into(),
            ));
        }
        // **a rank cut in sequence slices** (ADR-0049 amendment of 2026-12-12): a pair's, each rank half of every layer's
        // query heads to project
        let slice = place.as_ref().and_then(|place| place.slice);
        if let Some(rank) = slice {
            let heads = metadata
                .gemma4
                .as_ref()
                .map_or(0, |block| block.query_heads);
            if rank.slices != 2
                || rank.slice >= rank.slices
                || rank.own_heads * rank.slices != heads
                || rank.own_first + rank.own_heads > heads
            {
                return Err(EngineError(format!(
                    "a Gemma 4 rank cut in sequence slices is one of a pair projecting half of the {heads} query heads, \
                     not {rank:?}"
                )));
            }
        }
        let weights_held = held::Held::open(card, held::HeldKind::Weights);
        let steps_held = held::Held::open(card, held::HeldKind::Steps);
        let t = target_of(card)?;
        if limits.seats == 0 || limits.max_rows == 0 || limits.max_blocks == 0 {
            return Err(EngineError(format!("limits {limits:?} hold no step")));
        }
        let block = metadata
            .gemma4
            .as_ref()
            .ok_or("a Gemma 4 image carries the Gemma 4 text block")?;
        block
            .admit()
            .map_err(|error| EngineError(format!("the Gemma 4 block: {error}")))?;
        let image = Image {
            metadata,
            source,
            copy,
        };
        let mut fill = WeightFill::default();
        let (hidden, query_heads) = (block.hidden, block.query_heads);
        let (vocabulary, per_layer) = (block.vocabulary, block.per_layer_input);
        let size = |value: u32| value as usize;
        let count = block.layers.len();
        // a rank cut in sequence slices lays its pool by the model's own rows (`layered_pool_shape`, AMD's): a kind cut by
        // key heads holds `s` shares a row, its rank's read in tiles of the group's table block
        let pool_shape = match slice {
            Some(rank) => {
                let mut whole = block.clone();
                for layer in &mut whole.layers {
                    if !rank.slices_kind(layer.attention != GEMMA4_FULL_ATTENTION) {
                        layer.kv_heads *= rank.slices;
                    }
                }
                whole
                    .model_shape()
                    .map_err(|error| EngineError(format!("a sliced rank's pool shape: {error}")))?
            }
            None => metadata.shape,
        };
        let rows = KvRows::of(&pool_shape).ok_or("the Gemma 4 shape states no key/value rows")?;
        let lanes = rows.lanes();
        let lane_slots = layer_lanes(&rows, &lanes, count)?;
        // the lanes a sliced rank reads in tiles (`tenta_pool_runtime::tiled_lanes`, the rule AMD's ranks read)
        let lane_tiles: Vec<u32> = match slice {
            Some(rank) => {
                let sliced: Vec<bool> = block
                    .layers
                    .iter()
                    .map(|layer| rank.slices_kind(layer.attention != GEMMA4_FULL_ATTENTION))
                    .collect();
                let tiled = tenta_pool_runtime::tiled_lanes(&sliced, &rows, &lanes)
                    .map_err(|why| EngineError(why.into()))?;
                (0..lanes.lanes().len())
                    .map(|lane| {
                        if tiled.get(lane).copied().unwrap_or(false) {
                            rank.slices
                        } else {
                            1
                        }
                    })
                    .collect()
            }
            None => vec![1; lanes.lanes().len()],
        };
        if let Some(lane) = (0..lanes.lanes().len())
            .find(|&lane| lane_tiles[lane] > 1 && lanes.lanes()[lane].window.is_none())
        {
            return Err(EngineError(format!(
                "lane {lane}: a lane cut by key heads in a group cut in sequence slices is read in tiles only as a ring"
            )));
        }
        let pitch = u32::try_from(rows.row_elements()).map_err(fail)?;
        // a block is placed in 64 bits ([`GEMMA4_BLOCK_OFFSET`]): its bytes, `16 * pitch` halves, are one 32-bit word, and
        // the pool's blocks are the table's
        if !pitch.is_multiple_of(KV_ALIGN_ELEMENTS)
            || u64::from(pitch) * CUDA_POOL_BLOCK_POSITIONS as u64 * 2 >= 1 << 32
            || limits.pool_blocks > GEMMA4_BLOCK_OFFSET.addressable_blocks(&[])
        {
            return Err(EngineError(format!(
                "Gemma 4's pool rows take a pitch of whole {KV_ALIGN_ELEMENTS}-element pieces, a block under 2^32 \
                 bytes and the blocks a table addresses, not a pitch of {pitch} over {} blocks",
                limits.pool_blocks
            )));
        }
        // a pool of codes is read 16 bytes a copy: its pitch and every layer's place (below) in whole 16 bytes
        if codes && !pitch.is_multiple_of(16) {
            return Err(EngineError(format!(
                "{}: Gemma 4's pool of codes takes a pitch of {pitch} bytes",
                crate::engine::pass_attention::CODE_POOL_OFF_16_BYTES
            )));
        }
        if (per_layer != 0 && per_layer != gemma4_kernels::PER_LAYER_WIDTH)
            || !hidden.is_multiple_of(256)
            || block.sliding_window == 0
        {
            return Err(EngineError(format!(
                "Gemma 4's program reads per-layer inputs of {} (or none) and a hidden width of whole 256-column steps \
                 beside a window, not {per_layer} and {hidden}",
                gemma4_kernels::PER_LAYER_WIDTH
            )));
        }
        // **the E4M3 pool's key bound** (ADR-0050 amendment of 2026-12-15, AMD's of 2026-12-07), over every owning layer
        // before anything is placed: an RMS-normed key head of `n` is at most `sqrt(n) max |w|`, so `16 k` stays inside
        // E4M3's 448 where that times 16 does; a file whose keys could pass it, or whose gain holds a NaN, is refused by
        // name, never clamped silently
        if codes {
            for (index, row) in block.layers.iter().enumerate() {
                if size(row.producer) != index {
                    continue;
                }
                let gain = image.vector(
                    &format!("blk.{index}.attn_k_norm.weight"),
                    size(row.head_width),
                )?;
                let reach = fp8_key_reach(&gain, row.head_width);
                if reach.is_none_or(|reach| reach > 448.0) {
                    return Err(EngineError(format!(
                        "{GEMMA4_FP8_KEY_BOUND_REFUSED}: layer {index}'s keys reach {reach:?} at the scale of 16"
                    )));
                }
            }
        }
        let epsilon = f32::from_bits(block.epsilon_bits);
        let mut layers = Vec::with_capacity(count);
        let (mut sliding_width, mut full_width) = (None, None);
        let (mut sliding_kv, mut full_kv) = (None, None);
        for ((index, row), &(lane, slot)) in block.layers.iter().enumerate().zip(&lane_slots) {
            let name = |suffix: &str| format!("blk.{index}.{suffix}");
            let (head, kv_heads) = (row.head_width, row.kv_heads);
            let sliding = row.attention != GEMMA4_FULL_ATTENTION;
            let tiles = lane_tiles[lane];
            let sliced = slice.is_some_and(|rank| rank.slices_kind(sliding));
            let place = rows
                .place(index)
                .filter(|place| place.width == size(kv_heads * head * tiles))
                .ok_or("a Gemma 4 layer has no place of its width in the pool's rows")?;
            // a tiled layer's rows are `1/tiles` of the pitch, its place's offset in them
            if !place.offset.is_multiple_of(size(tiles))
                || !(pitch / tiles).is_multiple_of(KV_ALIGN_ELEMENTS)
                || !(place.offset / size(tiles)).is_multiple_of(KV_ALIGN_ELEMENTS as usize)
            {
                return Err(EngineError(format!(
                    "layer {index}: its place at element {} of a pitch of {pitch} is no whole \
                     {KV_ALIGN_ELEMENTS}-element piece in {tiles} tiles",
                    place.offset
                )));
            }
            if codes
                && (!place.offset.is_multiple_of(16 * size(tiles))
                    || !(pitch / tiles).is_multiple_of(16))
            {
                return Err(EngineError(format!(
                    "{}: layer {index}'s codes at byte {} of a pitch of {pitch} bytes in {tiles} tiles",
                    crate::engine::pass_attention::CODE_POOL_OFF_16_BYTES,
                    place.offset
                )));
            }
            if !place.offset.is_multiple_of(KV_ALIGN_ELEMENTS as usize) {
                return Err(EngineError(format!(
                    "layer {index}: its place begins at element {}, not at a whole {KV_ALIGN_ELEMENTS}-element piece",
                    place.offset
                )));
            }
            let previous = if sliding {
                sliding_width.replace(head)
            } else {
                full_width.replace(head)
            };
            if previous.is_some_and(|width| width != head) {
                return Err(EngineError(format!(
                    "layer {index}: every sliding (or full) layer has one head width here"
                )));
            }
            let previous = if sliding {
                sliding_kv.replace(kv_heads)
            } else {
                full_kv.replace(kv_heads)
            };
            if previous.is_some_and(|heads| heads != kv_heads) {
                return Err(EngineError(format!(
                    "layer {index}: every sliding (or full) layer has one key/value head count here"
                )));
            }
            let owns = size(row.producer) == index;
            // a sliced rank's layer cut by key heads attends its own query heads; a sliced layer every head
            let attending = match slice {
                Some(rank) if !sliced => rank.own_heads,
                _ => query_heads,
            };
            let (queries, keys) = (size(attending * head), size(kv_heads * head));
            // a sliced rank projects its own query heads' columns of the output (`ShardModel::split_runs`)
            let projected = size(slice.map_or(query_heads, |rank| rank.own_heads) * head);
            let (hidden_columns, feed_forward) = (size(hidden), size(row.feed_forward));
            let key_value = if owns {
                Some((
                    image.matrix(
                        card,
                        &mut fill,
                        &name("attn_k.weight"),
                        keys,
                        hidden_columns,
                    )?,
                    if row.values == GEMMA4_VALUES_FROM_KEYS {
                        None
                    } else {
                        Some(image.matrix(
                            card,
                            &mut fill,
                            &name("attn_v.weight"),
                            keys,
                            hidden_columns,
                        )?)
                    },
                    image.vector_on(card, &mut fill, &name("attn_k_norm.weight"), size(head))?,
                ))
            } else {
                None
            };
            layers.push(Gemma4Layer {
                sliding,
                head,
                kv_heads,
                lane,
                slot,
                offset: u32::try_from(place.offset / size(tiles)).map_err(fail)?,
                tiles,
                sliced,
                feed_forward: row.feed_forward,
                query: image.matrix(
                    card,
                    &mut fill,
                    &name("attn_q.weight"),
                    queries,
                    hidden_columns,
                )?,
                key_value,
                query_norm: image.vector_on(
                    card,
                    &mut fill,
                    &name("attn_q_norm.weight"),
                    size(head),
                )?,
                output: image.matrix(
                    card,
                    &mut fill,
                    &name("attn_output.weight"),
                    hidden_columns,
                    projected,
                )?,
                gate: image.matrix(
                    card,
                    &mut fill,
                    &name("ffn_gate.weight"),
                    feed_forward,
                    hidden_columns,
                )?,
                up: image.matrix(
                    card,
                    &mut fill,
                    &name("ffn_up.weight"),
                    feed_forward,
                    hidden_columns,
                )?,
                down: image.matrix(
                    card,
                    &mut fill,
                    &name("ffn_down.weight"),
                    hidden_columns,
                    feed_forward,
                )?,
                per_layer_input: if per_layer > 0 {
                    Some((
                        image.matrix(
                            card,
                            &mut fill,
                            &name("inp_gate.weight"),
                            size(per_layer),
                            hidden_columns,
                        )?,
                        image.matrix(
                            card,
                            &mut fill,
                            &name("proj.weight"),
                            hidden_columns,
                            size(per_layer),
                        )?,
                        image.vector_on(
                            card,
                            &mut fill,
                            &name("post_norm.weight"),
                            hidden_columns,
                        )?,
                    ))
                } else {
                    None
                },
                attention_norm: image.vector_on(
                    card,
                    &mut fill,
                    &name("attn_norm.weight"),
                    hidden_columns,
                )?,
                post_attention_norm: image.vector_on(
                    card,
                    &mut fill,
                    &name("post_attention_norm.weight"),
                    hidden_columns,
                )?,
                feed_forward_norm: image.vector_on(
                    card,
                    &mut fill,
                    &name("ffn_norm.weight"),
                    hidden_columns,
                )?,
                post_feed_forward_norm: image.vector_on(
                    card,
                    &mut fill,
                    &name("post_ffw_norm.weight"),
                    hidden_columns,
                )?,
                output_scale: image.vector(&name("layer_output_scale.weight"), 1)?[0],
            });
        }
        let (Some(sliding_width), Some(full_width)) = (sliding_width, full_width) else {
            return Err("Gemma 4's program reads sliding and full layers both".into());
        };
        let (vocabulary_rows, hidden_columns) = (size(vocabulary), size(hidden));
        let table_encoding = image.source("token_embd.weight")?.destination_encoding;
        // a `BF16` table's head reads its load-time `Q8_0` copy where the plan asked the head scope (role 26): the same
        // arriving rows fill both
        let head_copy = if table_encoding == BF16_RESIDENT && image.copy & WEIGHT_COPY_HEAD != 0 {
            Some(q8_copy(
                card,
                &mut fill,
                "token_embd.weight",
                size(vocabulary),
                size(hidden),
            )?)
        } else {
            None
        };
        let word_table = if table_encoding == BF16_RESIDENT {
            image.planned_resident(
                "token_embd.weight",
                BF16_RESIDENT,
                size(vocabulary),
                size(hidden),
            )?;
            let bytes = size(vocabulary) * size(hidden) * 2;
            let table = held::weight_of(card, bytes)?;
            fill.name(
                "token_embd.weight",
                &table,
                (0, bytes),
                (
                    WeightForm::Plain {
                        step: 512,
                        k: hidden,
                    },
                    Pull::Bf16,
                ),
            )?;
            WordTable::Bf16(table)
        } else if table_encoding == MLX_AFFINE_RESIDENT {
            WordTable::Affine(image.matrix(
                card,
                &mut fill,
                "token_embd.weight",
                vocabulary_rows,
                hidden_columns,
            )?)
        } else {
            image.planned(
                "token_embd.weight",
                GEMMA4_Q6_K,
                vocabulary_rows,
                hidden_columns,
            )?;
            let table = held::weight_of(
                card,
                gemma4_head::interleaved_bytes(vocabulary_rows, hidden_columns),
            )?;
            fill.name(
                "token_embd.weight",
                &table,
                (
                    0,
                    gemma4_head::interleaved_bytes(vocabulary_rows, hidden_columns),
                ),
                (WeightForm::Q6kInterleave { k: hidden }, Pull::Record),
            )?;
            WordTable::Q6K(table)
        };
        let width = count * size(per_layer);
        let affine = |name: &str| -> R<bool> {
            Ok(image.source(name)?.destination_encoding == MLX_AFFINE_RESIDENT)
        };
        let per_layer_weights = if per_layer > 0 {
            Some(PerLayerWeights {
                table: if affine(GEMMA4_TABLE_SOURCE)? {
                    PerLayerTable::Affine(image.matrix(
                        card,
                        &mut fill,
                        GEMMA4_TABLE_SOURCE,
                        vocabulary_rows,
                        width,
                    )?)
                } else {
                    PerLayerTable::Q6K(image.plane_on(
                        card,
                        &mut fill,
                        GEMMA4_TABLE_SOURCE,
                        (GEMMA4_Q6_K, vocabulary_rows, width),
                    )?)
                },
                projection: if affine("per_layer_model_proj.weight")? {
                    PerLayerProjection::Affine(image.matrix(
                        card,
                        &mut fill,
                        "per_layer_model_proj.weight",
                        width,
                        hidden_columns,
                    )?)
                } else {
                    PerLayerProjection::F16(image.plane_on(
                        card,
                        &mut fill,
                        "per_layer_model_proj.weight",
                        (GEMMA4_F16, width, hidden_columns),
                    )?)
                },
                norm: image.vector_on(
                    card,
                    &mut fill,
                    "per_layer_proj_norm.weight",
                    size(per_layer),
                )?,
            })
        } else {
            None
        };
        let output_norm = image.vector_on(card, &mut fill, "output_norm.weight", size(hidden))?;
        let positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        let sliding_frequencies = half_frequencies(
            size(sliding_width),
            f32::from_bits(block.sliding_rope_base_bits),
        );
        let factors = image.vector("rope_freqs.weight", size(full_width) / 2)?;
        let full_frequencies = divided_frequencies(
            size(full_width),
            f32::from_bits(block.full_rope_base_bits),
            &factors,
        );
        let kernels = Gemma4Kernels::load(
            card,
            (
                &layers,
                &word_table,
                head_copy.is_some(),
                bf16_activations && place.is_none(),
                codes,
                slice.map_or([false, false], |rank| rank.kinds),
            ),
            (sliding_width, full_width),
            hidden,
            per_layer_weights.as_ref(),
            &limits,
        )?;
        let activation_blocks = kernels.blocks;
        let feed_forward = layers
            .iter()
            .map(|layer| layer.feed_forward)
            .max()
            .unwrap_or(0);
        let widths = Gemma4Widths::of(block).ok_or("the Gemma 4 block's widths")?;
        let stride = |lane: usize| {
            lane_table_blocks(&lanes, lane, &limits, lane_tiles[lane])
                .ok_or_else(|| EngineError(format!("lane {lane} is past the pool's lanes")))
        };
        // **the pass scratch's tails** (the coordinator's design of 2026-12-08): every buffer whose bytes follow the rows
        // is reserved at the widest word and mapped at the floor, its rows past the floor mapped from `P` while a seat
        // seated wider writes its prompt
        let mut tails =
            held::StepTails::new(scratch_floor.unwrap_or(limits.max_rows), limits.max_rows);
        let floor = EngineLimits {
            max_rows: tails.floor_rows().min(limits.max_rows),
            ..limits
        };
        let lane_stride = stride(0)?;
        let at = |rows: usize| buffer_sizes(&widths, &limits, Some(t), lane_stride, rows);
        let buffers =
            Gemma4Buffers::new(card, &at(floor.max_rows), &at(limits.max_rows), &mut tails)?;
        let lane_buffers = (1..lanes.lanes().len())
            .map(|lane| {
                Gemma4LaneBuffers::new(
                    card,
                    &lane_buffer_sizes(&floor, stride(lane)?),
                    &lane_buffer_sizes(&limits, stride(lane)?),
                    &mut tails,
                )
            })
            .collect::<R<Vec<_>>>()?;
        let slice = slice
            .map(|rank| -> R<Gemma4SliceRecords> {
                let (low, high) = (
                    slice_buffer_sizes(&widths, rank.slices, floor.max_rows),
                    slice_buffer_sizes(&widths, rank.slices, limits.max_rows),
                );
                let mut each = low
                    .iter()
                    .zip(&high)
                    .map(|(low, bytes)| tails.zeros(card, *low, *bytes));
                let mut next =
                    || -> R<DeviceBuffer> { each.next().ok_or("a record array past the sizes")? };
                Ok(Gemma4SliceRecords {
                    rank,
                    own: next()?,
                    peer: next()?,
                    whole: next()?,
                })
            })
            .transpose()?;
        let shape = DenseShape {
            layers: lanes.width(),
            hidden,
            q_heads: query_heads,
            kv_heads: 1,
            head_dim: pitch,
            rope_base: f32::from_bits(block.full_rope_base_bits),
            eps: epsilon,
            feed_forward,
            vocabulary,
        };
        let part = Gemma4Part {
            kernels,
            word_table,
            head_copy,
            per_layer_weights,
            output_norm,
            sliding_table: AngleTable::mapped(
                card,
                &words(&angle_table(&sliding_frequencies, positions)),
            )?,
            full_table: AngleTable::mapped(
                card,
                &words(&angle_table(&full_frequencies, positions)),
            )?,
            sliding_width,
            full_width,
            query_heads,
            window: block.sliding_window,
            per_layer,
            pitch,
            embedding_scale: f32::from_bits(block.embedding_scale_bits),
            epsilon,
            scales: PerLayerScales::of(size(hidden), size(per_layer)),
            skip_from: skip_from(&metadata.shape).unwrap_or(count),
            layers,
            buffers,
            lane_buffers,
            kv_lanes: lanes.clone(),
            lane_tiles: lane_tiles.clone(),
            drafter: None,
            slice,
            shape,
        };
        let block_bytes = size(pitch) * CUDA_POOL_BLOCK_POSITIONS as usize * part.element_bytes();
        let pool_bytes = limits.pool_blocks * block_bytes;
        let mut maps = Vec::new();
        let mut pools = Vec::with_capacity(lanes.width());
        // a rank's pools are ranges of one allocation (`dense_pools`), priced as the dense group's ranks are
        let pool_arena = if place.is_some() {
            let (cut, arena) = dense_pools(
                card,
                lanes.width(),
                (pool_bytes, block_bytes),
                false,
                &mut maps,
            )?;
            pools = cut;
            arena
        } else {
            for _ in 0..lanes.width() {
                pools.push([
                    dense_pool(card, pool_bytes, block_bytes, one_budget, &mut maps)?,
                    dense_pool(card, pool_bytes, block_bytes, one_budget, &mut maps)?,
                ]);
            }
            None
        };
        let target = target_of(card)?;
        let attention_blocks = if part.kernels.bf16_attention {
            ActivationBlocks::Bf16
        } else {
            activation_blocks
        };
        let group = place
            .map(|place| -> R<super::DenseRank> {
                let mut rank = super::DenseRank::of(
                    card,
                    place,
                    (0, &part.buffers.gate, limits.max_rows),
                    ("u", &|prelude| {
                        [
                            (SandwichThen::Norm, false),
                            (SandwichThen::Norm, true),
                            (SandwichThen::Plain, false),
                        ]
                        .into_iter()
                        .map(|(then, scaled)| {
                            e(gemma4_kernels::gemma4_sandwich_f32(
                                target,
                                then,
                                scaled,
                                gemma4_kernels::register_columns(hidden),
                                if scaled {
                                    attention_blocks
                                } else {
                                    activation_blocks
                                },
                                Some(prelude),
                            ))
                        })
                        .collect()
                    }),
                )?;
                // a pair's prompt passes run their exchanges beside their products where the activations are `Q8`
                // blocks of whole rows (`Span`)
                if rank.exchange.borrow().ranks() == 2
                    && activation_blocks == ActivationBlocks::Q8
                    && part.slice.is_none()
                {
                    rank.overlap = Some(super::ExchangeOverlap::on(card)?);
                }
                Ok(rank)
            })
            .transpose()?;
        let buffers = DenseBuffers::new(card, &limits, vocabulary, stride(0)?, &mut tails)?;
        // every buffer is cut and nothing is launched: the weights are written into `fill` before anything reads them
        let mut engine = Self::assemble(
            card,
            limits,
            DenseProgram::Gemma4(Box::new(part)),
            (pools, maps),
            (buffers, None, tails),
            (weights_held, steps_held),
        )?;
        engine.group = group;
        engine.pool_arena = pool_arena;
        Ok(EngineCut::of(engine, fill))
    }

    /// **Queues Gemma 4's forward pass** for `m` rows of `per_seat` a seat on the engine's stream, the logits of the rows
    /// [`Self::read`] names; nothing a launch takes depends on more than `m`, `per_seat` and that reading, so a recorded
    /// decode graph serves every decode step of `m` rows.
    pub(super) fn gemma4_launches(&self, gemma: &Gemma4Part, m: u32, per_seat: usize) -> R<()> {
        let (k, b, io, stream) = (&gemma.kernels, &gemma.buffers, &self.buffers, &self.stream);
        let shape = &gemma.shape;
        let (hidden, vocabulary, eps) = (shape.hidden, shape.vocabulary, gemma.epsilon);
        let width = gemma.layers.len() as u32 * gemma.per_layer;
        let gather = |rows: u32, k: u32| {
            kquant_gemm::gather_launch_config(rows, k)
                .map_err(|refusal| EngineError(format!("a table gather: {refusal:?}")))
        };
        let (from, to) = self.prompt_cut.segment.unwrap_or((0, gemma.layers.len()));
        if self.packed_groups().is_some() && !gemma.packs_prompt_runs() {
            return Err("a packed prompt pass of a program with per-layer inputs".into());
        }
        if from > 0 {
            gemma.rows_back(m, stream)?;
            let rows = gemma.rows_of(&self.buffers, m, per_seat, self.packed_groups())?;
            gemma.angles(&rows, stream)?;
            return self.gemma4_layers_from(gemma, rows, (from, to));
        }
        gemma.word_rows(&io.ids, &b.x, m, stream)?;
        let first = gemma.layers.first().ok_or("a program of no layer")?;
        launch(
            &k.entry_norm,
            gemma4_kernels::row_launch_config(hidden, m).ok_or("the entry norm's launch")?,
            &[
                Arg::Ptr(&b.x),
                Arg::Ptr(&first.attention_norm),
                Arg::Ptr(&b.codes),
                Arg::Ptr(&b.records),
                Arg::U32(hidden),
                f(eps),
                f(gemma.embedding_scale),
            ],
            stream,
        )?;
        // the layers whose per-layer inputs every row takes, and those only a seat's last row takes: no other row reaches
        // a layer past the cut (decision 7), so its slices of those layers are neither projected nor normed
        let layers = gemma.layers.len() as u32;
        let skip = u32::try_from(gemma.skip_from.min(gemma.layers.len())).map_err(fail)?;
        let per = u32::try_from(per_seat).map_err(fail)?;
        let (every_row, last_row) = match self.read {
            RowsRead::None => (skip, 0),
            RowsRead::Last if per > 1 => (skip, layers - skip),
            RowsRead::Last | RowsRead::Every => (layers, 0),
        };
        let row_bytes = |values: u32| values as usize * 4;
        let affine_projection = gemma
            .per_layer_weights
            .as_ref()
            .and_then(|weights| match &weights.projection {
                PerLayerProjection::Affine(matrix) => Some(matrix),
                PerLayerProjection::F16(_) => None,
            });
        if let Some(matrix) = affine_projection {
            // an MLX release's affine projection: every layer's slices of every row, the affine product over the rows'
            // `Q8` blocks (the program's one product of an affine matrix); the first layer's attention norm's blocks
            // written again after, the entry norm's bits (the state it read is the one it wrote)
            gemma.quantize(&b.x, hidden, m, stream)?;
            gemma.product(matrix, &b.projected, Span::whole(m), stream)?;
            launch(
                &k.norm,
                gemma4_kernels::row_launch_config(hidden, m).ok_or("the first norm's launch")?,
                &[
                    Arg::Ptr(&b.x),
                    Arg::Ptr(&first.attention_norm),
                    Arg::Ptr(&b.codes),
                    Arg::Ptr(&b.records),
                    Arg::U32(hidden),
                    f(eps),
                ],
                stream,
            )?;
        } else if gemma.per_layer == 0 {
            // no per-layer input (the 12B, the 31B): nothing to project or gather
        } else if every_row > 0 {
            gemma.project(
                gemma4_projection::ProjectionShape {
                    k: hidden,
                    n: every_row * gemma.per_layer,
                    m,
                    x_pitch: hidden,
                    out_pitch: width,
                },
                [0, 0, 0],
                stream,
            )?;
        }
        if gemma.per_layer > 0 && last_row > 0 && affine_projection.is_none() {
            let first = skip * gemma.per_layer;
            gemma.project(
                gemma4_projection::ProjectionShape {
                    k: hidden,
                    n: last_row * gemma.per_layer,
                    m: m / per,
                    x_pitch: per * hidden,
                    out_pitch: per * width,
                },
                [
                    first as usize * hidden as usize * 2,
                    row_bytes((per - 1) * hidden),
                    row_bytes((per - 1) * width + first),
                ],
                stream,
            )?;
        }
        if let Some(weights) = &gemma.per_layer_weights {
            match &weights.table {
                PerLayerTable::Q6K(table) => launch(
                    &k.per_layer
                        .as_ref()
                        .ok_or("the per-layer kernels")?
                        .table_gather,
                    gather(m, width)?,
                    &[
                        Arg::Ptr(table),
                        Arg::Ptr(&io.ids),
                        Arg::Ptr(&b.table_rows),
                        Arg::U32(width),
                        Arg::U32(vocabulary),
                    ],
                    stream,
                )?,
                PerLayerTable::Affine(Gemma4Matrix {
                    weights: MatrixWeights::Affine { codes, pairs, .. },
                    ..
                }) => launch(
                    &k.per_layer
                        .as_ref()
                        .ok_or("the per-layer kernels")?
                        .table_gather,
                    gather(m, width)?,
                    &[
                        Arg::Ptr(codes),
                        Arg::Ptr(pairs),
                        Arg::Ptr(&io.ids),
                        Arg::Ptr(&b.table_rows),
                        Arg::U32(width),
                        Arg::U32(vocabulary),
                    ],
                    stream,
                )?,
                PerLayerTable::Affine(_) => {
                    return Err("an affine per-layer table of other weights".into());
                }
            }
            if every_row > 0 {
                gemma.per_layer_inputs(m, [0, 1], [0, every_row], stream)?;
            }
            if last_row > 0 {
                gemma.per_layer_inputs(m / per, [per - 1, per], [skip, last_row], stream)?;
            }
        }
        let rows = gemma.rows_of(&self.buffers, m, per_seat, self.packed_groups())?;
        gemma.angles(&rows, stream)?;
        self.gemma4_layers_from(gemma, rows, (0, to))
    }

    /// **Layers `from..to` of Gemma 4's forward pass over `rows`** (every layer where the pass is not cut), whose first
    /// layer's attention norm's quantised rows the step's codes hold: the cut of decision 7 at the skip's layer, the
    /// drafter's captures, and, where `to` is the last layer, the output norm and the head; where it is not (a prompt pass
    /// cut at a layer's end, ABI 80), the rows the next segment goes on with are kept ([`Gemma4Part::keep_rows`]).
    fn gemma4_layers_from<'a>(
        &'a self,
        gemma: &'a Gemma4Part,
        mut rows: Rows<'a>,
        (from, to): (usize, usize),
    ) -> R<()> {
        let (io, stream) = (&self.buffers, &self.stream);
        if from > 0 {
            // a segment's first layer norms the state the last segment kept: the bits of the norm the layer before it
            // ends with (the chained norm reads the state it wrote)
            let layer = gemma.layers.get(from).ok_or("a segment past the layers")?;
            launch(
                &gemma.kernels.norm,
                gemma4_kernels::row_launch_config(gemma.shape.hidden, rows.m)
                    .ok_or("a segment's first norm")?,
                &[
                    Arg::Ptr(rows.x),
                    Arg::Ptr(&layer.attention_norm),
                    Arg::Ptr(&gemma.buffers.codes),
                    Arg::Ptr(&gemma.buffers.records),
                    Arg::U32(gemma.shape.hidden),
                    f(gemma.epsilon),
                ],
                stream,
            )?;
        }
        for index in from..to {
            let layer = &gemma.layers[index];
            if index == gemma.skip_from {
                let Some(kept) = self.gemma4_cut(gemma, rows, Some(&layer.attention_norm))? else {
                    return Ok(());
                };
                rows = kept;
            }
            self.gemma4_layer(gemma, index, &rows)?;
            if let Some(drafter) = gemma.drafter.as_deref() {
                drafter.capture(index, rows.x, rows.m, stream)?;
            }
        }
        if to < gemma.layers.len() {
            return gemma.keep_rows(rows.m, stream);
        }
        if gemma.skip_from >= gemma.layers.len() {
            let Some(kept) = self.gemma4_cut(gemma, rows, None)? else {
                return Ok(());
            };
            rows = kept;
        }
        gemma.head_rows_in(
            (
                Arg::Ptr(rows.x),
                Arg::Ptr(&gemma.output_norm),
                gemma.epsilon,
            ),
            (&io.logits, gemma.shape.vocabulary),
            rows.m,
            stream,
            |_, _| Ok(()),
        )?;
        // the model's suppressed tokens out of every row the head answered, before any pick reads one (ABI 85)
        if let Some(mask) = self.suppressed.as_ref() {
            mask.apply(&io.logits, rows.m, stream)?;
        }
        Ok(())
    }

    /// **The cut of decision 7**: the rows the pass carries on, `None` where it reads none. A prompt pass reading each
    /// seat's last row gathers those rows' state, per-layer inputs, positions, lengths and every lane's table rows and
    /// origins, their angles, and (`next_norm`, the next layer's attention norm) their quantised norm; every other
    /// reading keeps its rows.
    fn gemma4_cut<'a>(
        &'a self,
        gemma: &'a Gemma4Part,
        rows: Rows<'a>,
        next_norm: Option<&DeviceBuffer>,
    ) -> R<Option<Rows<'a>>> {
        match self.read {
            RowsRead::None => return Ok(None),
            RowsRead::Every => return Ok(Some(rows)),
            RowsRead::Last if rows.per_seat == 1 => return Ok(Some(rows)),
            RowsRead::Last => {}
        }
        let (b, stream) = (&gemma.buffers, &self.stream);
        let seats = match rows.groups {
            Some(groups) => groups.iter().map(|group| group.seats).sum(),
            None => rows.m / rows.per_seat,
        };
        let hidden = gemma.shape.hidden;
        let width = gemma.layers.len() as u32 * gemma.per_layer;
        let kept_lanes = LaneRows {
            table: &b.table_cut,
            origins: &b.origins_cut,
            further: &gemma.lane_buffers,
            kept: true,
        };
        let mut gathers = vec![
            (rows.x, &b.x_cut, hidden),
            (rows.inputs, &b.inputs_cut, width),
            (rows.positions, &b.positions_cut, 1),
            (rows.lens, &b.lens_cut, 1),
        ];
        for lane in 0..gemma.lanes() {
            gathers.push((
                rows.lanes.table(lane)?,
                kept_lanes.table(lane)?,
                gemma.table_blocks(lane, &self.limits)?,
            ));
            gathers.push((rows.lanes.origins(lane)?, kept_lanes.origins(lane)?, 1));
        }
        for (from, to, row_width) in gathers {
            // no per-layer input: no inputs' rows to gather
            if row_width == 0 {
                continue;
            }
            let Some(groups) = rows.groups else {
                let n = seats * row_width;
                launch(
                    &gemma.kernels.gather_last,
                    elementwise_config(n),
                    &[
                        Arg::Ptr(from),
                        Arg::Ptr(to),
                        Arg::U32(rows.per_seat),
                        Arg::U32(row_width),
                        Arg::U32(n),
                    ],
                    stream,
                )?;
                continue;
            };
            // a packed pass: each group's runs' last rows, into their runs' places (every row a 32-bit word wide)
            let bytes = row_width as usize * 4;
            for group in groups {
                let source = from
                    .alias(
                        group.row as usize * bytes,
                        (group.seats * group.len) as usize * bytes,
                    )
                    .map_err(fail)?;
                let place = to
                    .alias(group.seat as usize * bytes, group.seats as usize * bytes)
                    .map_err(fail)?;
                let n = group.seats * row_width;
                launch(
                    &gemma.kernels.gather_last,
                    elementwise_config(n),
                    &[
                        Arg::Ptr(&source),
                        Arg::Ptr(&place),
                        Arg::U32(group.len),
                        Arg::U32(row_width),
                        Arg::U32(n),
                    ],
                    stream,
                )?;
            }
        }
        let kept = Rows {
            m: seats,
            per_seat: 1,
            groups: None,
            x: &b.x_cut,
            inputs: &b.inputs_cut,
            positions: &b.positions_cut,
            lens: &b.lens_cut,
            runs: None,
            lanes: kept_lanes,
        };
        gemma.angles(&kept, stream)?;
        if let Some(gain) = next_norm {
            launch(
                &gemma.kernels.norm,
                gemma4_kernels::row_launch_config(hidden, seats).ok_or("the cut's norm")?,
                &[
                    Arg::Ptr(&b.x_cut),
                    Arg::Ptr(gain),
                    Arg::Ptr(&b.codes),
                    Arg::Ptr(&b.records),
                    Arg::U32(hidden),
                    f(gemma.epsilon),
                ],
                stream,
            )?;
        }
        Ok(Some(kept))
    }

    /// **The group's sum of a rank's partial `elements` values** in place (`partial`, a product over the rank's own
    /// columns of a split contraction: an output projection's or a down product's), queued behind the step's launches at
    /// the rank's exchange; nothing on one card.
    fn gemma4_group_sum(&self, partial: &DeviceBuffer, elements: u32) -> R<()> {
        match &self.group {
            Some(rank) => {
                rank.exchange
                    .borrow_mut()
                    .all_reduce(partial, elements, Some(&self.stream))
            }
            None => Ok(()),
        }
    }

    /// **A sliced rank's fold of a layer's attention** (ADR-0049 amendment of 2026-12-12) over `m` rows of heads of
    /// `head`: the pair's gather by columns of each rank's records of the other's heads, then the fold of the rank's own
    /// heads' records of both slices in slice order (`paged_flash_split::paged_flash_fold_slices_f32`) into its attended
    /// rows (`[m][own_heads · head]` of the attention buffer), the bits of the shared rule's
    /// `partition::combine_slice_records` over the base-2 maxima.
    fn gemma4_fold_slices(
        &self,
        gemma: &Gemma4Part,
        records: &Gemma4SliceRecords,
        head: u32,
        m: u32,
    ) -> R<()> {
        let group = self
            .group
            .as_ref()
            .ok_or("a layer cut in sequence slices off a tensor group")?;
        let words = paged_flash_split::slice_record_floats(head);
        let own_heads = records.rank.own_heads;
        let peer_heads = gemma.query_heads - own_heads;
        let peer_bytes = peer_heads * words * 4;
        group.exchange.borrow_mut().gather_columns(
            &[crate::engine::ColumnField {
                own: &records.peer,
                whole: &records.whole,
                bytes: peer_bytes,
            }],
            m,
            Some(&self.stream),
        )?;
        // the other rank's records of this rank's heads: its block of each gathered row
        let other = 1 - group.rank.min(1);
        let theirs = view_from(&records.whole, other * peer_bytes as usize)?;
        let own = view_from(&records.own, 0)?;
        let (own_pitch, whole_pitch) = (own_heads * words, 2 * peer_heads * words);
        let ((first, first_pitch), (second, second_pitch)) = if records.rank.slice == 0 {
            ((&own, own_pitch), (&theirs, whole_pitch))
        } else {
            ((&theirs, whole_pitch), (&own, own_pitch))
        };
        let fold = gemma
            .kernels
            .fold
            .get(&head)
            .ok_or("a fold of slices the program did not load")?;
        let config = paged_flash_split::paged_flash_combine_launch_config(m, own_heads, head)
            .ok_or("the fold of slices' launch")?;
        fold.launch(
            config.grid,
            config.block,
            0,
            &[
                Arg::View(first),
                Arg::View(second),
                Arg::Ptr(&gemma.buffers.attention),
                Arg::U32(first_pitch),
                Arg::U32(second_pitch),
                Arg::U32(own_heads),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **Layer `index` of Gemma 4's forward pass** over `rows`, whose attention norm's quantised rows the step's codes
    /// hold; leaves the next layer's (or the output norm's) there.
    #[allow(clippy::too_many_lines)]
    fn gemma4_layer(&self, gemma: &Gemma4Part, index: usize, rows: &Rows<'_>) -> R<()> {
        let (k, b, stream) = (&gemma.kernels, &gemma.buffers, &self.stream);
        let layer = &gemma.layers[index];
        let (m, hidden, eps) = (rows.m, gemma.shape.hidden, gemma.epsilon);
        let (head, kv_heads) = (layer.head, layer.kv_heads);
        // a sliced rank's layer cut by key heads attends its own query heads (ADR-0049 amendment of 2026-12-12, each kind
        // by its own rule), read in tiles of `1/tiles` of the pitch
        let q_heads = match &gemma.slice {
            Some(records) if !layer.sliced => records.rank.own_heads,
            _ => gemma.query_heads,
        };
        let pitch = gemma.pitch / layer.tiles.max(1);
        let width = gemma.layers.len() as u32 * gemma.per_layer;
        let table_blocks = gemma.table_blocks(layer.lane, &self.limits)?;
        gemma.product(&layer.query, &b.query, Span::whole(m), stream)?;
        if let Some((key, value, _)) = &layer.key_value {
            gemma.product(key, &b.key, Span::whole(m), stream)?;
            if let Some(value) = value {
                gemma.product(value, &b.value, Span::whole(m), stream)?;
            }
        }
        // a layer whose values are its keys (`GEMMA4_VALUES_FROM_KEYS`) prepares them from the key product, before its
        // norm and rotary: each value head normed without a gain, as every layer's values are
        let values = match &layer.key_value {
            Some((_, None, _)) => &b.key,
            _ => &b.value,
        };
        let owns = layer.key_value.is_some();
        let key_norm = layer
            .key_value
            .as_ref()
            .map_or(&layer.query_norm, |(_, _, norm)| norm);
        let angles = if layer.sliding {
            &b.sliding_angles
        } else {
            &b.full_angles
        };
        let (table, origins) = (
            rows.lanes.table(layer.lane)?,
            rows.lanes.origins(layer.lane)?,
        );
        let [k_pool, v_pool] = &self.pools[layer.slot];
        // an owning layer's keys and values written at its place of the pools (a shared layer reads none of it): the
        // pools from the layer's offset, every layer's heads side by side at its place of a position-major row
        // (`KvRows`), the placed attention's read
        let element_bytes = gemma.element_bytes();
        let at = if owns {
            layer.offset as usize * element_bytes
        } else {
            0
        };
        let (keys, values_pool) = (
            view(k_pool, at, k_pool.len() - at)?,
            view(v_pool, at, v_pool.len() - at)?,
        );
        let (head_stride, slot_stride) = (head, pitch);
        // a sliced layer's forms read its slice's two words ([`paged_flash_split::slice_words`])
        let words = gemma
            .slice
            .as_ref()
            .filter(|_| layer.sliced)
            .map(|records| {
                paged_flash_split::slice_words(records.rank.slice, records.rank.slices)
                    .ok_or("a slice of no power of two")
            })
            .transpose()?;
        let mut prep_args = vec![
            Arg::Ptr(&b.query),
            Arg::Ptr(&b.key),
            Arg::Ptr(values),
            Arg::Ptr(&layer.query_norm),
            Arg::Ptr(key_norm),
            Arg::Ptr(angles),
            Arg::Ptr(&b.query_half),
            Arg::View(&keys),
            Arg::View(&values_pool),
            Arg::Ptr(table),
            Arg::Ptr(rows.positions),
            Arg::Ptr(origins),
            Arg::U32(q_heads),
            Arg::U32(kv_heads),
            Arg::U32(pitch),
            Arg::U32(head_stride),
            Arg::U32(slot_stride),
            Arg::U32(table_blocks),
            f(eps),
        ];
        // (an owning layer's sliced build writes its slice's rows alone, at their compact places)
        if let (Some((first, shift)), true) = (words, owns) {
            prep_args.extend([Arg::U32(first), Arg::U32(shift)]);
        }
        launch(
            k.head_prep
                .get(&(head, owns))
                .ok_or("a head preparation the program did not load")?,
            gemma4_kernels::head_prep_launch_config(m, q_heads, kv_heads, owns, head)
                .ok_or("the head preparation's launch")?,
            &prep_args,
            stream,
        )?;
        // a staged pass's reads of this full layer's blocks past the card (`staged_reads`): its key heads, a store row's
        // bytes and its place in a row
        let staged = if layer.sliding {
            None
        } else {
            self.kv.staged_layer(
                (layer.lane, layer.slot),
                (
                    (kv_heads * head) as usize * element_bytes,
                    gemma.pitch as usize * element_bytes,
                    layer.offset as usize * element_bytes,
                    element_bytes,
                ),
            )
        };
        let combine_blocks = if k.bf16_attention {
            ActivationBlocks::Bf16
        } else {
            k.blocks
        };
        let combine_codes = if k.bf16_attention {
            &b.attention
        } else {
            &b.codes
        };
        let attention = PassAttention {
            stream,
            fd: if layer.sliding { &k.sliding } else { &k.full },
            target: target_of(&self.card)?,
            q: &b.query_half,
            table,
            table_blocks,
            lens: rows.lens,
            work: &b.work,
            out: &b.attention,
            gate: None,
            q_heads,
            kv_heads,
            head_dim: head,
            m,
            tokens_per: rows.per_seat,
            pass_firsts: &self.pass_firsts,
            decode_grid: &self.decode_grid,
            launched_grid: &self.launched_grid,
            prompt_tiles: rows.per_seat > 1,
            // the combine writes the output product's activations where it can (every combine of the pass or none); a
            // sliced rank's combine leaves records, folded over the slices before any row exists
            quantized: words.is_none().then_some(QuantisedRows::Blocks(
                combine_blocks,
                [combine_codes, &b.records],
            )),
            scale: 1.0,
            cache_scales: None,
            // every layer is read at its place; a full layer's window is 0, every position
            place: Some(WindowedPlace {
                offset: layer.offset,
                element_bytes: element_bytes as u32,
                pitch,
                window: if layer.sliding { gemma.window } else { 0 },
                origins: origins.address(),
                // a full lane's blocks past the card are read where they lie in the host store (a ring never leaves
                // the card, so a sliding layer's table names no store id)
                store: self
                    .kv
                    .read_in_place(layer.slot)
                    .unwrap_or(crate::engine::pass_attention::NO_TIER),
            }),
            select: None,
            store: None,
            runs: rows.runs,
            slice: gemma
                .slice
                .as_ref()
                .zip(words)
                .map(|(records, words)| SliceAttention {
                    slice: (records.rank.slice, records.rank.slices),
                    words,
                    own_first: records.rank.own_first,
                    own_heads: records.rank.own_heads,
                    own: &records.own,
                    peer: &records.peer,
                }),
        };
        let quantised = match rows.groups {
            None => attention.pass(k_pool, v_pool, None, staged.as_ref())?,
            Some(groups) => {
                if staged.is_some() {
                    return Err("a packed prompt pass reads no staged layer".into());
                }
                // each group as a pass of its runs alone: its rows of the queries, tables, lengths, origins, output and
                // the combine's activations, its length and its runs' first positions; one workspace, in stream order
                let width = (q_heads * head) as usize;
                let (code_bytes, record_bytes) = combine_blocks.row_bytes(width);
                let mut fused = None;
                for group in groups {
                    let (base, count) = (group.row as usize, (group.seats * group.len) as usize);
                    let rows_at = |buffer: &DeviceBuffer, bytes: usize| {
                        buffer.alias(base * bytes, count * bytes).map_err(fail)
                    };
                    let query = rows_at(&b.query_half, width * 2)?;
                    let group_table = rows_at(table, table_blocks as usize * 4)?;
                    let lens = rows_at(rows.lens, 4)?;
                    let out = rows_at(&b.attention, width * 4)?;
                    // an `f32` program without BF16 attention writes no codes and no records; a BF16 combine writes
                    // `b.attention` with no records (the unread buffer is named whole)
                    let (codes, records) = match combine_blocks {
                        ActivationBlocks::F32 => (
                            b.codes.alias(0, b.codes.len()).map_err(fail)?,
                            b.records.alias(0, b.records.len()).map_err(fail)?,
                        ),
                        ActivationBlocks::Bf16 => (
                            rows_at(&b.attention, code_bytes)?,
                            b.records.alias(0, b.records.len()).map_err(fail)?,
                        ),
                        ActivationBlocks::Q8 | ActivationBlocks::Mxfp4 => (
                            rows_at(&b.codes, code_bytes)?,
                            rows_at(&b.records, record_bytes)?,
                        ),
                    };
                    let firsts = self
                        .pass_firsts
                        .get(group.seat as usize..(group.seat + group.seats) as usize)
                        .ok_or("a packed group past the pass's runs")?;
                    let place = attention.place.map(|place| WindowedPlace {
                        origins: place.origins + 4 * base as u64,
                        ..place
                    });
                    // a sliced rank's records of the group's rows
                    let record = 4 * paged_flash_split::slice_record_floats(head) as usize;
                    let sliced = attention
                        .slice
                        .map(|slice| -> R<_> {
                            Ok((
                                rows_at(slice.own, slice.own_heads as usize * record)?,
                                rows_at(slice.peer, (q_heads - slice.own_heads) as usize * record)?,
                            ))
                        })
                        .transpose()?;
                    let one = PassAttention {
                        q: &query,
                        table: &group_table,
                        lens: &lens,
                        out: &out,
                        m: u32::try_from(count).map_err(fail)?,
                        tokens_per: group.len,
                        pass_firsts: firsts,
                        prompt_tiles: group.len > 1,
                        quantized: attention
                            .quantized
                            .map(|_| QuantisedRows::Blocks(combine_blocks, [&codes, &records])),
                        place,
                        runs: None,
                        slice: attention
                            .slice
                            .zip(sliced.as_ref())
                            .map(|(slice, (own, peer))| SliceAttention { own, peer, ..slice }),
                        ..attention
                    }
                    .pass(k_pool, v_pool, None, None)?;
                    if fused.replace(one).is_some_and(|was| was != one) {
                        return Err("a packed pass's groups combine in different forms".into());
                    }
                }
                fused.unwrap_or(false)
            }
        };
        if k.bf16_attention && !quantised {
            return Err("a BF16 attention combine wrote f32 rows".into());
        }
        // a sliced rank's records of every slice folded into its own heads' rows (ADR-0049 amendment of 2026-12-12)
        let attended = match &gemma.slice {
            Some(records) if layer.sliced => {
                self.gemma4_fold_slices(gemma, records, head, m)?;
                records.rank.own_heads * head
            }
            _ => q_heads * head,
        };
        // an `f32` program's output product reads the attention's rows (in `BF16` where `bf16_attention` holds)
        let f32_rows = gemma.kernels.blocks == ActivationBlocks::F32;
        if !quantised && !f32_rows {
            gemma.quantize(&b.attention, attended, m, stream)?;
        }
        // a sandwich's arguments over the rows `span` handed to `run`
        let with_args = |span: Span,
                         gain: &DeviceBuffer,
                         next: &DeviceBuffer,
                         scale: f32,
                         run: &mut dyn FnMut(&[Arg<'_>]) -> R<bool>|
         -> R<bool> {
            run(&[
                Arg::View(&rows_view(rows.x, hidden * 4, span.from, span.m)?),
                Arg::View(&rows_view(
                    &b.update,
                    hidden * if k.bf16_activations { 2 } else { 4 },
                    span.from,
                    span.m,
                )?),
                Arg::Ptr(gain),
                Arg::Ptr(next),
                Arg::View(&rows_view(&b.codes, hidden, span.from, span.m)?),
                Arg::View(&rows_view(&b.records, hidden / 4, span.from, span.m)?),
                Arg::U32(hidden),
                f(eps),
                f(scale),
            ])
        };
        let sandwich = |span: Span,
                        function: &Function,
                        gain: &DeviceBuffer,
                        next: &DeviceBuffer,
                        scale: f32| {
            with_args(span, gain, next, scale, &mut |args| {
                launch(
                    function,
                    gemma4_kernels::row_launch_config(hidden, span.m)
                        .ok_or("a sandwich's launch")?,
                    args,
                    stream,
                )
                .map(|()| true)
            })
            .map(drop)
        };
        // the group's sum of the update's partials, then the sandwich, over a whole pass: a pair's fused sandwich (`kind`,
        // the rank's `DenseRank::fused` order), else the all-reduce and the sandwich one after another (the same bits)
        let summed_sandwich = |whole: Span,
                               kind: usize,
                               function: &Function,
                               (gain, next): (&DeviceBuffer, &DeviceBuffer),
                               scale: f32|
         -> R<()> {
            if with_args(whole, gain, next, scale, &mut |args| {
                self.fused_norm(kind, whole.m, args)
            })? {
                return Ok(());
            }
            self.gemma4_group_sum(&b.update, whole.m * hidden)?;
            sandwich(whole, function, gain, next, scale)
        };
        // the GeGLU of `w` columns over the rows `span` of `a` (`w` a row) and of the rows from byte `b_from` of
        // `b_rows` (`b_row` a row)
        let geglu = |span: Span,
                     a: &DeviceBuffer,
                     (b_rows, b_from): (&DeviceBuffer, usize),
                     w: u32,
                     b_row: u32| {
            let b_at = b_from + span.from as usize * b_row as usize * 4;
            launch(
                &k.geglu,
                gemma4_kernels::geglu_launch_config(w, span.m, w, b_row)
                    .ok_or("a GeGLU's launch")?,
                &[
                    Arg::View(&rows_view(a, w * 4, span.from, span.m)?),
                    Arg::View(&view_from(b_rows, b_at)?),
                    Arg::View(&rows_view(&b.codes, w, span.from, span.m)?),
                    Arg::View(&rows_view(&b.records, w / 4, span.from, span.m)?),
                    Arg::U32(w),
                    Arg::U32(w),
                    Arg::U32(b_row),
                    Arg::U32(span.m),
                ],
                stream,
            )
        };
        let ffn = layer.feed_forward;
        // the feed-forward of the rows `span` into the update's: an MXFP4 layer's fused product over a whole pass, else
        // the gate and up products, the GeGLU and the down product
        let feed_forward = |span: Span| -> R<()> {
            if matches!(layer.gate.weights, MatrixWeights::Nvfp4 { .. }) {
                if span.from != 0 || span.m != m {
                    return Err("an NVFP4 feed-forward of a span of a pass's rows".into());
                }
                return gemma.nvfp4_feed_forward(layer, m, stream);
            }
            if span.from == 0 && span.m == m && gemma.fused_feed_forward(layer, m, stream)? {
                return Ok(());
            }
            gemma.product(&layer.gate, &b.gate, span, stream)?;
            gemma.product(&layer.up, &b.up, span, stream)?;
            geglu(span, &b.gate, (&b.up, 0), ffn, ffn)?;
            gemma.product(&layer.down, &b.update, span, stream)
        };
        let next = gemma
            .layers
            .get(index + 1)
            .map_or(&gemma.output_norm, |next| &next.attention_norm);
        // a per-layer input's products over the rows `span` (`input_gate`, `projection`), from the codes of the plain
        // sandwich into the update's rows, which the scaled sandwich ends the layer with (no exchange: the per-layer
        // weights are whole on every rank)
        let per_layer =
            |span: Span, input_gate: &Gemma4Matrix, projection: &Gemma4Matrix| -> R<()> {
                gemma.product(input_gate, &b.gated, span, stream)?;
                let at = index * gemma.per_layer as usize * 4;
                geglu(span, &b.gated, (rows.inputs, at), gemma.per_layer, width)?;
                gemma.product(projection, &b.update, span, stream)
            };
        let overlap = self
            .group
            .as_ref()
            .and_then(|rank| rank.overlap.as_ref())
            .filter(|_| m >= crate::tp::OVERLAP_FROM_ROWS);
        let (Some(overlap), Some(rank)) = (overlap, self.group.as_ref()) else {
            let whole = Span::whole(m);
            gemma.product_from(
                &layer.output,
                if f32_rows { &b.attention } else { &b.codes },
                &b.update,
                whole,
                stream,
            )?;
            summed_sandwich(
                whole,
                0,
                &k.sandwich,
                (&layer.post_attention_norm, &layer.feed_forward_norm),
                1.0,
            )?;
            feed_forward(whole)?;
            let Some((input_gate, projection, post_norm)) = &layer.per_layer_input else {
                // no per-layer input: the feed-forward's sandwich ends the layer, scaled
                return summed_sandwich(
                    whole,
                    1,
                    &k.sandwich_scaled,
                    (&layer.post_feed_forward_norm, next),
                    layer.output_scale,
                );
            };
            summed_sandwich(
                whole,
                2,
                &k.sandwich_plain,
                (&layer.post_feed_forward_norm, &layer.post_feed_forward_norm),
                1.0,
            )?;
            per_layer(whole, input_gate, projection)?;
            return sandwich(
                whole,
                &k.sandwich_scaled,
                post_norm,
                next,
                layer.output_scale,
            );
        };
        // the rows in spans, each span's sums on the exchange's stream beside the next span's work: every span's output
        // product (each sum behind its own), then each span's sandwich and feed-forward (its sum behind it), then each
        // span's feed-forward sandwich. A span's codes are written at their rows of the width the next kernel reads, so
        // a later span's writes of another width may cover an earlier span's rows: every span reads its codes before
        // the next span writes, and the codes of the next layer's attention norm are written last, every span's after
        // every span's per-layer products
        if f32_rows {
            return Err("an `f32` program's layer in spans of a tensor group".into());
        }
        let spans = Span::cut(m);
        let mut exchange = rank.exchange.borrow_mut();
        // a refusal past a span's sum queued joins the exchange's stream before it answers, so no all-reduce of the step
        // runs on unjoined
        let overlapped = (|| -> R<()> {
            let partial = |span: Span| {
                b.update
                    .alias(
                        span.from as usize * hidden as usize * 4,
                        span.m as usize * hidden as usize * 4,
                    )
                    .map_err(fail)
            };
            for (at, &span) in spans.iter().enumerate() {
                gemma.product(&layer.output, &b.update, span, stream)?;
                overlap.sum_behind(
                    &mut **exchange,
                    at,
                    (&partial(span)?, span.m * hidden),
                    stream,
                )?;
            }
            for (at, &span) in spans.iter().enumerate() {
                overlap.wait_sum(at, stream)?;
                sandwich(
                    span,
                    &k.sandwich,
                    &layer.post_attention_norm,
                    &layer.feed_forward_norm,
                    1.0,
                )?;
                feed_forward(span)?;
                overlap.sum_behind(
                    &mut **exchange,
                    at,
                    (&partial(span)?, span.m * hidden),
                    stream,
                )?;
            }
            for (at, &span) in spans.iter().enumerate() {
                overlap.wait_sum(at, stream)?;
                match &layer.per_layer_input {
                    None => sandwich(
                        span,
                        &k.sandwich_scaled,
                        &layer.post_feed_forward_norm,
                        next,
                        layer.output_scale,
                    )?,
                    Some((input_gate, projection, _)) => {
                        sandwich(
                            span,
                            &k.sandwich_plain,
                            &layer.post_feed_forward_norm,
                            &layer.post_feed_forward_norm,
                            1.0,
                        )?;
                        per_layer(span, input_gate, projection)?;
                    }
                }
            }
            if let Some((_, _, post_norm)) = &layer.per_layer_input {
                for &span in &spans {
                    sandwich(
                        span,
                        &k.sandwich_scaled,
                        post_norm,
                        next,
                        layer.output_scale,
                    )?;
                }
            }
            Ok(())
        })();
        if overlapped.is_err() {
            for at in 0..spans.len() {
                let _ = overlap.wait_sum(at, stream);
            }
        }
        overlapped
    }
}

/// **The name a prompt pass cut at a layer's end answers** (ABI 80): the plugin's ordinary `BUSY` is recorded
/// `a step is in flight: a-prompt-pass-cut`, the shared sentence (`tenta_device::plugin::repr::PROMPT_PASS_CUT`), whose
/// name after the step refusal's prefix this is, so the two cannot drift.
pub(crate) const PROMPT_PASS_CUT: &str = tenta_device::plugin::repr::PROMPT_PASS_CUT
    .split_at("a step is in flight: ".len())
    .1;

/// **A lone prompt pass cut at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its
/// layers; AMD's `cut_segment` is the reference): the pass a cut left ([`KeptPass`]), the layers the pass being queued
/// runs, one layer's time on the last cut, and the pass scratch's epoch, which a zeroing or an unmapping of the scratch
/// moves (the kept rows lie in it, [`Gemma4Part::keep_rows`]).
#[derive(Default)]
pub(crate) struct PromptCut {
    pub(super) kept: Option<KeptPass>,
    /// The layers (`from`, `to`) of the prompt pass being queued, `None` for every layer.
    segment: Option<(usize, usize)>,
    layer_time: Option<std::time::Duration>,
    epoch: std::cell::Cell<u64>,
    /// **How often the last cut pass started its first segment again** ([`CutRestarts`]).
    restarts: CutRestarts,
}

/// **How often a cut pass may start its first segment again** before it runs whole ([`CutRestarts`]).
const CUT_RESTARTS: u32 = 2;

/// **The starts of one cut pass from its first layer** (ABI 80): the pass (its seat, first position and tokens) and how
/// often its first segment ran without the pass reaching its end. Past [`CUT_RESTARTS`] that pass runs whole, so a pass
/// given up between its segments over and over still ends; any other pass (another seat's, or a new request's chunk on the
/// same seat) is cut as before, and the tally goes once the pass reaches its end, cut or whole.
#[derive(Default)]
struct CutRestarts {
    pass: Option<(u32, u32, Vec<u32>)>,
    count: u32,
}

impl CutRestarts {
    /// Whether the tally is of the pass of `rows`.
    fn names(&self, rows: &[crate::engine::StepRow]) -> bool {
        self.pass.as_ref().is_some_and(|(slot, first, tokens)| {
            rows.first()
                .is_some_and(|row| row.slot == *slot && row.position == *first)
                && rows.len() == tokens.len()
                && rows
                    .iter()
                    .zip(tokens)
                    .all(|(row, token)| row.token == *token)
        })
    }

    /// Whether the pass of `rows` started its first segment again past [`CUT_RESTARTS`]: it runs whole.
    fn runs_whole(&self, rows: &[crate::engine::StepRow]) -> bool {
        self.count > CUT_RESTARTS && self.names(rows)
    }

    /// The pass of `rows` ran its first segment and stopped.
    fn started(&mut self, rows: &[crate::engine::StepRow]) {
        if self.names(rows) {
            self.count += 1;
        } else if let Some(row) = rows.first() {
            self.pass = Some((
                row.slot,
                row.position,
                rows.iter().map(|row| row.token).collect(),
            ));
            self.count = 1;
        }
    }

    /// The pass of `rows` reached its end: its tally goes.
    fn ended(&mut self, rows: &[crate::engine::StepRow]) {
        if self.names(rows) {
            *self = Self::default();
        }
    }
}

/// **Whether a pass of `rows` gives up the pass a cut kept on seat `kept`** (ABI 80, decision 2 of the amendment): every
/// pass that is not a segment of the kept pass and is a prompt pass, a pass of more than one row a seat, or names the kept
/// seat. A decode or verify row of the kept seat would write its keys and values at the positions the kept pass goes on
/// over; a pass of other seats' single rows writes neither the kept rows nor the kept seat's history.
fn pass_gives_up_cut(
    kept: Option<u32>,
    segment: Option<(usize, usize)>,
    rows: &[crate::engine::StepRow],
    per_seat: usize,
    prompt: bool,
) -> bool {
    kept.is_some_and(|slot| {
        segment.is_none() && (prompt || per_seat != 1 || rows.iter().any(|row| row.slot == slot))
    })
}

impl PromptCut {
    /// **The pass scratch was zeroed or unmapped**: a kept pass's rows are gone, so its next call runs from its first layer.
    pub(crate) fn scratch_moved(&self) {
        self.epoch.set(self.epoch.get().wrapping_add(1));
    }
}

/// **A prompt pass a cut left** (ABI 80): its seat's rows (the seat, the first position, the tokens), its reading, the
/// layer it goes on from and the scratch epoch its rows were kept under.
pub(crate) struct KeptPass {
    slot: u32,
    first: u32,
    tokens: Vec<u32>,
    read: RowsRead,
    next: usize,
    epoch: u64,
}

impl DenseEngine {
    /// **The layer a prompt pass of `rows` read as `read` goes on from** (ABI 80): the kept pass's next layer where `rows`
    /// are its rows (the same seat, positions and tokens, the same reading) and the scratch still holds what it kept;
    /// `None` otherwise.
    #[must_use]
    pub(crate) fn gemma4_kept_layer(
        &self,
        rows: &[crate::engine::StepRow],
        read: RowsRead,
    ) -> Option<usize> {
        let kept = self.prompt_cut.kept.as_ref()?;
        // a pass within the scratch's floor keeps its rows where no zeroing or unmapping of the scratch reaches
        let continues =
            (kept.epoch == self.prompt_cut.epoch.get() || rows.len() <= self.tails.floor_rows())
                && kept.read == read
                && rows.len() == kept.tokens.len()
                && rows.iter().zip(&kept.tokens).zip(kept.first..).all(
                    |((row, token), position)| {
                        row.slot == kept.slot && row.token == *token && row.position == position
                    },
                );
        continues.then_some(kept.next)
    }

    /// **The layers the next segment of a prompt pass of `rows` runs** (ABI 80), `None` to run the pass whole: where the
    /// program is Gemma 4's and the pass is one seat's prompt chunk of more than one row (no row read but its last), not
    /// chained, on an engine that streams no history (no host store, no tier, no staging windows), the layers from where
    /// a cut of the same pass left it (else the first) that fit `budget` by the last cut's time a layer (an eighth of the
    /// layers before one was seen), at least one; a segment that would reach the skip's layer runs to the pass's end, so
    /// no cut lies inside the rows the cut of decision 7 gathers. With no budget, a kept pass runs to its end.
    #[must_use]
    pub(crate) fn gemma4_cut_segment(
        &self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        read: RowsRead,
        budget: Option<std::time::Duration>,
    ) -> Option<(usize, usize)> {
        let DenseProgram::Gemma4(gemma) = &self.program else {
            return None;
        };
        if rows.len() != per_seat
            || per_seat < 2
            || read == RowsRead::Every
            || self.chain.is_some()
            || self.kv.streams()
            || self.kv.staged_windows().is_some()
            || self.store_is_the_tier()
        {
            return None;
        }
        let layers = gemma.layers.len();
        let from = self.gemma4_kept_layer(rows, read).unwrap_or(0);
        let Some(budget) = budget else {
            return (from > 0).then_some((from, layers));
        };
        if from == 0 && self.prompt_cut.restarts.runs_whole(rows) {
            return None;
        }
        let fit = self.prompt_cut.layer_time.map_or(layers / 8, |layer| {
            usize::try_from(budget.as_nanos() / layer.as_nanos().max(1)).unwrap_or(layers)
        });
        let limit = if gemma.skip_from > from && gemma.skip_from < layers {
            gemma.skip_from
        } else {
            layers
        };
        let to = from.saturating_add(fit.max(1));
        let to = if to >= limit { layers } else { to };
        (from > 0 || to < layers).then_some((from, to))
    }

    /// **Whether this engine may cut a lone prompt pass at a layer's end** (ABI 80): Gemma 4's program over a pool that
    /// streams no history (no host store, no tier, no staging windows); [`Self::gemma4_cut_segment`] decides each pass.
    #[must_use]
    pub fn cuts_prompt_passes(&self) -> bool {
        matches!(self.program, DenseProgram::Gemma4(_))
            && !self.kv.streams()
            && self.kv.staged_windows().is_none()
            && !self.store_is_the_tier()
    }

    /// **A prompt pass under a cut budget** (ABI 80): [`Self::step_prompt_layers`] over the segment
    /// [`Self::gemma4_cut_segment`] chooses; `true` where the pass ran to its end.
    ///
    /// # Errors
    /// As [`Self::step_prompt_layers`].
    pub fn step_prompt_cut(
        &mut self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        read: RowsRead,
        budget: Option<std::time::Duration>,
    ) -> R<bool> {
        let mut segment = self.gemma4_cut_segment(rows, per_seat, read, budget);
        // (a cut that opens captures past the drafter's first prompt slot, or the pass runs whole)
        if segment.is_some_and(|(from, _)| from == 0) && !self.gemma4_drafter_holds_a_kept_slot()? {
            segment = None;
        }
        self.step_prompt_layers(rows, per_seat, read, segment)
    }

    /// **Layers `from..to` of a prompt pass of `rows`** (ABI 80; `None` every layer, as [`Self::step_reading`]): `true`
    /// where the pass ran to its end (its keys and values all written, its logits read), `false` where it stopped at
    /// layer `to`'s start with its rows kept for the next segment, which the same rows go on with. A segment from a layer
    /// past the first that is not the kept pass's continuation ([`Self::gemma4_kept_layer`]) is refused before any
    /// effect. A cut moves no bit: the segments run the same layers over the same rows in the same order.
    ///
    /// # Errors
    /// A segment outside the program's layers or not one seat's chunk, a continuation of no kept pass, or as
    /// [`Self::step_reading`].
    pub fn step_prompt_layers(
        &mut self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        read: RowsRead,
        segment: Option<(usize, usize)>,
    ) -> R<bool> {
        let Some((from, to)) = segment else {
            self.step_reading(rows, per_seat, read)?;
            self.prompt_cut.restarts.ended(rows);
            return Ok(true);
        };
        let DenseProgram::Gemma4(gemma) = &self.program else {
            return Err("a prompt pass cut by its layers runs Gemma 4's program alone".into());
        };
        let layers = gemma.layers.len();
        if from >= to || to > layers || rows.len() != per_seat || read == RowsRead::Every {
            return Err(EngineError(format!(
                "a prompt segment of layers {from}..{to} of {layers} over {} rows of {per_seat} a seat",
                rows.len()
            )));
        }
        if from > 0 && self.gemma4_kept_layer(rows, read) != Some(from) {
            return Err(EngineError(format!(
                "{PROMPT_PASS_CUT}: a segment from layer {from} that goes on with no pass a cut kept"
            )));
        }
        self.prompt_cut.kept = None;
        self.prompt_cut.segment = Some((from, to));
        let started = std::time::Instant::now();
        let queued = self.queue_reading(rows, per_seat, true, read);
        self.prompt_cut.segment = None;
        if let Err(error) = queued.and_then(|()| self.settle()) {
            self.gemma4_give_up_cut();
            return Err(error);
        }
        if to >= layers {
            self.prompt_cut.restarts.ended(rows);
            return Ok(true);
        }
        if from == 0 {
            self.prompt_cut.restarts.started(rows);
        }
        let spent = started.elapsed();
        self.prompt_cut.layer_time = Some(spent / u32::try_from(to - from).unwrap_or(u32::MAX));
        self.prompt_cut.kept = Some(KeptPass {
            slot: rows[0].slot,
            first: rows[0].position,
            tokens: rows.iter().map(|row| row.token).collect(),
            read,
            next: to,
            epoch: self.prompt_cut.epoch.get(),
        });
        Ok(false)
    }

    /// **The segment of the prompt pass being queued** (ABI 80), `None` for every layer.
    pub(super) const fn prompt_segment(&self) -> Option<(usize, usize)> {
        self.prompt_cut.segment
    }

    /// **Whether the prompt pass being queued stops before its last layer** (ABI 80): its rows are kept, and the drafter
    /// follows it only once its last segment ran.
    pub(super) fn segment_stops(&self) -> bool {
        match (self.prompt_cut.segment, &self.program) {
            (Some((_, to)), DenseProgram::Gemma4(gemma)) => to < gemma.layers.len(),
            _ => false,
        }
    }

    /// **Whether a pass of `rows` gives up the kept pass** ([`pass_gives_up_cut`]) while `prompt` (a prompt pass) of
    /// `per_seat` rows a seat is queued.
    /// The groups of the packed prompt pass in flight, `None` for any other pass.
    pub(super) fn packed_groups(&self) -> Option<&[RunGroup]> {
        (!self.pass_groups.is_empty()).then_some(&self.pass_groups[..])
    }

    pub(super) fn pass_gives_up_cut(
        &self,
        rows: &[crate::engine::StepRow],
        per_seat: usize,
        prompt: bool,
    ) -> bool {
        pass_gives_up_cut(
            self.prompt_cut.kept.as_ref().map(|kept| kept.slot),
            self.prompt_cut.segment,
            rows,
            per_seat,
            prompt,
        )
    }

    /// **Whether a kept pass is `slot`'s** (ABI 80).
    pub(crate) fn cut_holds_seat(&self, slot: usize) -> bool {
        self.prompt_cut
            .kept
            .as_ref()
            .is_some_and(|kept| kept.slot as usize == slot)
    }

    /// **Gives up the kept pass, if any** (ABI 80): its next call runs from its first layer, and the drafter's slot it held
    /// is free again.
    pub(crate) fn gemma4_give_up_cut(&mut self) {
        self.prompt_cut.kept = None;
        if let Some(drafter) = self.gemma4_drafter_mut() {
            drafter.release_kept();
        }
    }

    /// **A word that moves seat `slot` gives up the pass a cut kept on it** (ABI 80); a pass kept on another seat stands.
    pub fn drop_prompt_cut(&mut self, slot: usize) {
        if self.cut_holds_seat(slot) {
            self.gemma4_give_up_cut();
        }
    }

    /// Whether this engine holds a pass a cut kept (ABI 80), for the card tests.
    #[must_use]
    pub fn holds_prompt_cut(&self) -> bool {
        self.prompt_cut.kept.is_some()
    }
}

impl Gemma4Kernels {
    /// The kernels of `layers` on `card`: every `Q4_0` product build their contractions take at up to eight tokens,
    /// the attention of the sliding layers' heads (`widths.0`, windowed) and the full layers' (`widths.1`), and the
    /// sandwiches in the register form of rows `hidden` wide where it holds them.
    #[allow(clippy::too_many_lines)]
    fn load(
        card: &Arc<Card>,
        (layers, word_table, head_copy, ask_bf16_activations, codes, kinds): (
            &[Gemma4Layer],
            &WordTable,
            bool,
            bool,
            bool,
            [bool; 2],
        ),
        (sliding_width, full_width): (u32, u32),
        hidden: u32,
        per_layer_weights: Option<&PerLayerWeights>,
        limits: &EngineLimits,
    ) -> R<Self> {
        let t = target_of(card)?;
        let mut keep = Vec::new();
        let mut gemv = BTreeMap::new();
        let mut all = Vec::new();
        for layer in layers {
            all.extend(layer.matrices());
        }
        // an MLX release's affine per-layer projection and table run the program's affine builds
        let mut table_bits = None;
        if let Some(weights) = per_layer_weights {
            if let PerLayerProjection::Affine(matrix) = &weights.projection {
                all.push(matrix);
            }
            if let PerLayerTable::Affine(matrix) = &weights.table {
                all.push(matrix);
                if let MatrixWeights::Affine { bits, .. } = matrix.weights {
                    table_bits = Some(bits);
                }
            }
        }
        let word_bits = match word_table {
            WordTable::Affine(matrix) => {
                all.push(matrix);
                match matrix.weights {
                    MatrixWeights::Affine { bits, .. } => Some(bits),
                    MatrixWeights::Q4_0 { .. }
                    | MatrixWeights::Mxfp4 { .. }
                    | MatrixWeights::Nvfp4 { .. }
                    | MatrixWeights::Bf16(_)
                    | MatrixWeights::Q8Copy { .. } => None,
                }
            }
            WordTable::Q6K(_) | WordTable::Bf16(_) => None,
        };
        // one activation form a program: every product reads the blocks the one quantiser and the row kernels write
        let blocks = all
            .first()
            .map_or(ActivationBlocks::Q8, |matrix| matrix.weights.activations());
        if all
            .iter()
            .any(|matrix| matrix.weights.activations() != blocks)
        {
            return Err(
                "Gemma 4's program runs one activation form: MXFP4 matrices beside matrices of another encoding are \
                 not run"
                    .into(),
            );
        }
        if blocks == ActivationBlocks::Mxfp4 && t != Target::Sm121a {
            return Err(EngineError(format!(
                "Gemma 4's MXFP4 products run on the block-scaled FP4 unit (sm_121a); {t:?} has none"
            )));
        }
        let nvfp4_program = all
            .iter()
            .any(|matrix| matches!(matrix.weights, MatrixWeights::Nvfp4 { .. }));
        if nvfp4_program && t != Target::Sm121a {
            return Err(EngineError(format!(
                "Gemma 4's NVFP4 products run on the block-scaled FP4 unit (sm_121a); {t:?} has none"
            )));
        }
        // an `f32` program's feed-forward is NVFP4 (its GeGLU's rows are the gate's own, quantised for the down
        // product), every other matrix `BF16`; a per-layer input reads blocks it does not write
        if blocks == ActivationBlocks::F32
            && layers.iter().any(|layer| {
                layer.per_layer_input.is_some()
                    || ![&layer.gate, &layer.up, &layer.down]
                        .iter()
                        .all(|matrix| matches!(matrix.weights, MatrixWeights::Nvfp4 { .. }))
                    || [&layer.query, &layer.output]
                        .iter()
                        .any(|matrix| matches!(matrix.weights, MatrixWeights::Nvfp4 { .. }))
                    || layer.key_value.as_ref().is_some_and(|(key, value, _)| {
                        std::iter::once(key)
                            .chain(value)
                            .any(|matrix| matches!(matrix.weights, MatrixWeights::Nvfp4 { .. }))
                    })
            })
        {
            return Err(
                "Gemma 4's `f32` program runs NVFP4 feed-forward matrices and `BF16` attention matrices, and no \
                 per-layer inputs: another layout of NVFP4 and `BF16` matrices is not run"
                    .into(),
            );
        }
        let bf16_attention = blocks == ActivationBlocks::F32
            && !layers.is_empty()
            && layers.iter().all(|layer| {
                matches!(layer.query.weights, MatrixWeights::Bf16(_))
                    && matches!(layer.output.weights, MatrixWeights::Bf16(_))
                    && layer.key_value.as_ref().is_none_or(|(key, value, _)| {
                        matches!(key.weights, MatrixWeights::Bf16(_))
                            && value
                                .as_ref()
                                .is_none_or(|value| matches!(value.weights, MatrixWeights::Bf16(_)))
                    })
            });
        let bf16_activations = ask_bf16_activations
            && bf16_attention
            && nvfp4_program
            && matches!(word_table, WordTable::Bf16(_));
        let attention_blocks = if bf16_attention {
            ActivationBlocks::Bf16
        } else {
            blocks
        };
        let ffn_blocks = if bf16_activations {
            ActivationBlocks::Bf16
        } else {
            blocks
        };
        let copied = head_copy
            || all
                .iter()
                .any(|matrix| matches!(matrix.weights, MatrixWeights::Q8Copy { .. }));
        let mut widths = std::collections::BTreeSet::new();
        for matrix in all {
            let bits = match matrix.weights {
                MatrixWeights::Q4_0 { .. } => 0,
                MatrixWeights::Affine { bits, .. } => bits,
                MatrixWeights::Mxfp4 { .. }
                | MatrixWeights::Nvfp4 { .. }
                | MatrixWeights::Bf16(_)
                | MatrixWeights::Q8Copy { .. } => {
                    continue;
                }
            };
            widths.insert(bits);
            for tokens in 1..=q4_0_gemm::GEMV_MOST_TOKENS {
                // a count the tile takes loads no matrix-vector build (the affine tile answers the same bits as hers)
                if super::q40_decode_tiling(t, matrix.k, matrix.n, tokens).is_some() {
                    continue;
                }
                let (width, rows) = q4_0_gemm::gemv_shape(t, matrix.k, tokens);
                let build = (bits, tokens, width, rows);
                if let std::collections::btree_map::Entry::Vacant(slot) = gemv.entry(build) {
                    let kernel = if bits == 0 {
                        q4_0_gemm::q4_0_gemv(t, build.1, build.2, build.3)
                    } else {
                        q4_0_gemm::affine_gemv(t, build.1, build.2, build.3, bits)
                    };
                    slot.insert(load_kernel(card, e(kernel)?, &mut keep)?);
                }
            }
        }
        // a sliced rank writes its pools in half precision from `f32` rows (no E4M3 pool, no BF16 road on a rank), each
        // kind by its own rule: a width of a sliced kind takes the slice forms
        let sliced = kinds[0] || kinds[1];
        if sliced && (kinds[0] != kinds[1]) && sliding_width == full_width {
            return Err(EngineError(
                "a rank whose two kinds, one sliced, share a head width".into(),
            ));
        }
        let sliced_width =
            |width: u32| (width == sliding_width && kinds[0]) || (width == full_width && kinds[1]);
        if sliced && bf16_activations {
            return Err(EngineError(
                "a rank cut in sequence slices writes its pool from f32 rows".into(),
            ));
        }
        let mut head_prep = BTreeMap::new();
        for head in [sliding_width, full_width] {
            for owning in [false, true] {
                let kernel = e(if sliced_width(head) && owning && codes {
                    gemma4_kernels::gemma4_head_prep_sliced_fp8(t, head)
                } else if sliced_width(head) && owning {
                    gemma4_kernels::gemma4_head_prep_sliced_f32(t, head)
                } else if codes && owning {
                    gemma4_kernels::gemma4_head_prep_fp8(t, head, bf16_activations)
                } else if bf16_activations {
                    gemma4_kernels::gemma4_head_prep_bf16(t, head, owning)
                } else {
                    gemma4_kernels::gemma4_head_prep_f32(t, head, owning)
                })?;
                head_prep.insert((head, owning), load_kernel(card, kernel, &mut keep)?);
            }
        }
        let f16_projection = per_layer_weights
            .is_some_and(|weights| matches!(weights.projection, PerLayerProjection::F16(_)));
        let per_layer = if let Some(weights) = per_layer_weights {
            let builds = if f16_projection {
                gemma4_projection::PROJECTION_MOST_TOKENS
            } else {
                0
            };
            let projection = (1..=builds)
                .map(|tokens| {
                    let (lanes, rows) = gemma4_projection::gemv_build(t, tokens)
                        .ok_or("the per-layer projection has no build for this card")?;
                    let kernel = e(gemma4_projection::gemma4_f16_gemv(t, tokens, lanes, rows))?;
                    Ok((lanes, rows, load_kernel(card, kernel, &mut keep)?))
                })
                .collect::<R<Vec<_>>>()?;
            Some(PerLayerKernels {
                inputs: load_kernel(
                    card,
                    e(gemma4_kernels::gemma4_per_layer_inputs_f32(t))?,
                    &mut keep,
                )?,
                projection,
                projection_tiled: if f16_projection {
                    Some(load_kernel(
                        card,
                        e(gemma4_projection::gemma4_f16_gemm_tiled(t))?,
                        &mut keep,
                    )?)
                } else {
                    None
                },
                table_gather: load_kernel(
                    card,
                    e(match (&weights.table, table_bits) {
                        (PerLayerTable::Affine(_), Some(bits)) => {
                            q4_0_gemm::affine_gather_f32(t, bits)
                        }
                        _ => kquant_gemm::q6k_embedding_gather(t),
                    })?,
                    &mut keep,
                )?,
            })
        } else {
            None
        };
        let bf16_table = matches!(word_table, WordTable::Bf16(_));
        let head = if bf16_table {
            vec![load_kernel(card, e(bf16_gemm::bf16_gemm(t))?, &mut keep)?]
        } else {
            (1..=gemma4_head::HEAD_MOST_TOKENS)
                .map(|tokens| {
                    load_kernel(
                        card,
                        e(gemma4_head::gemma4_q6_k_gemv(t, tokens))?,
                        &mut keep,
                    )
                })
                .collect::<R<Vec<_>>>()?
        };
        let mut flash = |width: u32, windowed: bool| -> R<FlashDecode> {
            let sliced = sliced_width(width);
            let (q_heads, kv_heads) = layers_heads(layers, width);
            let plan = flash_decode_plan(t, width, q_heads, kv_heads, limits)
                .ok_or_else(|| unserved_attention(width, q_heads, kv_heads))?;
            if codes && !windowed {
                return Err(EngineError(format!(
                    "Gemma 4's E4M3 pool is read by the windowed builds, not heads of {width}"
                )));
            }
            let (decode, combine, tiles) = if windowed && sliced && codes {
                // a sliced rank's forms over its pool of codes
                (
                    paged_flash_decode::paged_flash_decode_split_windowed_sliced_fp8(
                        t,
                        width,
                        plan.accumulate,
                    ),
                    paged_flash_split::paged_flash_combine_records_f32(t, width, plan.accumulate),
                    paged_flash_split::paged_flash_prompt_split_windowed_sliced_fp8(
                        t,
                        width,
                        plan.accumulate,
                    ),
                )
            } else if windowed && sliced {
                // a sliced rank's forms: every length counted in its own rows, each (row, head)'s splits left as a
                // record of its slice
                (
                    paged_flash_decode::paged_flash_decode_split_windowed_sliced_f16(
                        t,
                        width,
                        plan.accumulate,
                    ),
                    paged_flash_split::paged_flash_combine_records_f32(t, width, plan.accumulate),
                    paged_flash_split::paged_flash_prompt_split_windowed_sliced_f16(
                        t,
                        width,
                        plan.accumulate,
                    ),
                )
            } else if codes {
                (
                    paged_flash_decode::paged_flash_decode_split_windowed_fp8(
                        t,
                        width,
                        plan.accumulate,
                    ),
                    paged_flash_split::paged_flash_combine_windowed_f32(t, width, plan.accumulate),
                    paged_flash_split::paged_flash_prompt_split_windowed_fp8(
                        t,
                        width,
                        plan.accumulate,
                    ),
                )
            } else if windowed {
                (
                    paged_flash_decode::paged_flash_decode_split_windowed_f16(
                        t,
                        width,
                        plan.accumulate,
                    ),
                    paged_flash_split::paged_flash_combine_windowed_f32(t, width, plan.accumulate),
                    paged_flash_split::paged_flash_prompt_split_windowed_f16(
                        t,
                        width,
                        plan.accumulate,
                    ),
                )
            } else {
                (
                    paged_flash_decode::paged_flash_decode_split_f16(t, width, plan.accumulate),
                    paged_flash_split::paged_flash_combine_f32(t, width, plan.accumulate),
                    paged_flash_split::paged_flash_prompt_split_f16(t, width, plan.accumulate),
                )
            };
            Ok(FlashDecode {
                decode: load_kernel(card, e(decode)?, &mut keep)?,
                combine: load_kernel(card, e(combine)?, &mut keep)?,
                combine_gated: None,
                // the output product's activations written by the combine (`QuantisedRows::Blocks`), a windowed place's
                combine_quantized: if windowed
                    && !sliced
                    && attention_blocks != ActivationBlocks::F32
                {
                    Some(load_kernel(
                        card,
                        e(paged_flash_split::paged_flash_combine_blocks_windowed_f32(
                            t,
                            width,
                            plan.accumulate,
                            attention_blocks,
                        ))?,
                        &mut keep,
                    )?)
                } else {
                    None
                },
                prompt_tiles: Some(load_kernel(card, e(tiles)?, &mut keep)?),
                prompt_tiles_powers_in_halves: None,
                // a verify run's rows a stack a block where the accumulation is `f32` (the stacked kernel's only build)
                stacked: if windowed
                    && !sliced
                    && plan.accumulate
                        == crate::emitter::kernels::paged_flash::AttentionAccumulate::F32
                {
                    Some(load_kernel(
                        card,
                        e(if codes {
                            paged_flash_decode::paged_flash_decode_split_stacked_fp8(
                                t,
                                width,
                                plan.accumulate,
                            )
                        } else {
                            paged_flash_decode::paged_flash_decode_split_stacked_f16(
                                t,
                                width,
                                plan.accumulate,
                            )
                        })?,
                        &mut keep,
                    )?)
                } else {
                    None
                },
                multiprocessors: card.info().multiprocessors,
                plan,
            })
        };
        let sliding = flash(sliding_width, true)?;
        // the full layers are read at their places too (`KvRows`: the 12B's four a row), window 0
        let full = flash(full_width, true)?;
        let mut load = |kernel| load_kernel(card, e(kernel)?, &mut keep);
        let mut fold = BTreeMap::new();
        if sliced {
            for width in [sliding_width, full_width]
                .into_iter()
                .filter(|width| sliced_width(*width))
            {
                if let std::collections::btree_map::Entry::Vacant(slot) = fold.entry(width) {
                    slot.insert(load(paged_flash_split::paged_flash_fold_slices_f32(
                        t, width,
                    ))?);
                }
            }
        }
        let mxfp4 = if blocks == ActivationBlocks::Mxfp4 {
            Some(Mxfp4Kernels {
                decode: each_unroll(|unroll| {
                    load(mxfp4_gemm::mxfp4_w4a4_gemm_tile_major(t, unroll))
                })?,
                tiled: load(mxfp4_gemm::mxfp4_w4a4_gemm_tiled(t))?,
                deep: load(mxfp4_gemm::mxfp4_w4a4_gemm_tiled_deep(t))?,
                wide: load(mxfp4_gemm::mxfp4_w4a4_gemm_tiled_wide(t))?,
                k256: load(mxfp4_gemm::mxfp4_w4a4_gemm_tiled_k256(t))?,
                pipelined: [
                    load(crate::engine::pipelined_kernel(t, 0))?,
                    load(crate::engine::pipelined_kernel(t, 1))?,
                    load(crate::engine::pipelined_kernel(t, 2))?,
                ],
                geglu: [
                    load(crate::engine::pipelined_fused_kernel(t, 0, true))?,
                    load(crate::engine::pipelined_fused_kernel(t, 1, true))?,
                ],
            })
        } else {
            None
        };
        let nvfp4 = if nvfp4_program {
            let (tokens, stages, row_tiles) = crate::engine::NVFP4_PIPELINED;
            let bf16_out = if bf16_activations {
                Some(Nvfp4OutputKernels {
                    decode: each_unroll(|unroll| {
                        load(mxfp4_gemm::nvfp4_w4a4_gemm_tile_major_bf16(t, unroll))
                    })?,
                    tiled: load(mxfp4_gemm::nvfp4_w4a4_gemm_tiled_bf16(t))?,
                    deep: load(mxfp4_gemm::nvfp4_w4a4_gemm_tiled_deep_bf16(t))?,
                    wide: load(mxfp4_gemm::nvfp4_w4a4_gemm_tiled_wide_bf16(t))?,
                    pipelined: load(mxfp4_gemm::nvfp4_w4a4_gemm_pipelined_bf16(
                        t, tokens, stages, row_tiles,
                    ))?,
                })
            } else {
                None
            };
            Some(Nvfp4Kernels {
                f32_out: Nvfp4OutputKernels {
                    decode: each_unroll(|unroll| {
                        load(mxfp4_gemm::nvfp4_w4a4_gemm_tile_major(t, unroll))
                    })?,
                    tiled: load(mxfp4_gemm::nvfp4_w4a4_gemm_tiled(t))?,
                    deep: load(mxfp4_gemm::nvfp4_w4a4_gemm_tiled_deep(t))?,
                    wide: load(mxfp4_gemm::nvfp4_w4a4_gemm_tiled_wide(t))?,
                    pipelined: load(mxfp4_gemm::nvfp4_w4a4_gemm_pipelined(
                        t, tokens, stages, row_tiles,
                    ))?,
                },
                bf16_out,
                geglu: load(mxfp4_gemm::nvfp4_w4a4_gemm_pipelined_geglu(
                    t, tokens, stages,
                ))?,
                quantize: load(mxfp4_quantize::nvfp4_quantize_global_f32(t))?,
                quantize_bf16: if bf16_activations {
                    Some(load(mxfp4_quantize::nvfp4_quantize_global_bf16(t))?)
                } else {
                    None
                },
            })
        } else {
            None
        };
        let bf16 = if blocks == ActivationBlocks::F32 {
            Some(Bf16Kernels {
                sliced: load(if bf16_attention {
                    bf16_gemm::bf16_gemm_sliced_bf16(t)
                } else {
                    bf16_gemm::bf16_gemm_sliced(t)
                })?,
                sliced_one: if bf16_activations {
                    Some(load(bf16_gemm::bf16_gemm_sliced_bf16_out(t))?)
                } else {
                    None
                },
                sum: load(if bf16_activations {
                    k_slices::sum_slices_bf16(t)
                } else {
                    k_slices::sum_slices(t)
                })?,
                round: if bf16_attention {
                    None
                } else {
                    Some(load(bf16_gemm::round_rows_bf16(t))?)
                },
                tiled: bf16_gemm::TiledBlock::ALL
                    .iter()
                    .map(|block| {
                        load(if bf16_activations {
                            bf16_gemm::bf16_gemm_tiled_bf16(t, *block)
                        } else {
                            bf16_gemm::bf16_gemm_tiled(t, *block)
                        })
                    })
                    .collect::<R<_>>()?,
            })
        } else {
            None
        };
        let copy = if copied {
            Some(CopyKernels {
                quantize: load(q8_gemm::q8_quantize_f32(t))?,
                decode: load(q8_gemm::q8_gemm_s8_decode_f16_scales(t))?,
                sliced: load(q8_gemm::q8_gemm_s8_sliced_f16_scales(t, 1))?,
                tiled: load(q8_gemm::q8_gemm_s8_tiled_sliced_f16_scales(
                    t,
                    copy_tiled_stages(t),
                ))?,
                sum: load(k_slices::sum_slices(t))?,
            })
        } else {
            None
        };
        Ok(Self {
            blocks,
            bf16_attention,
            bf16_activations,
            codes,
            mxfp4,
            nvfp4,
            bf16,
            copy,
            // an `f32` program quantises nothing here (its NVFP4 products quantise their own rows): the `Q8` build stands
            // in, never launched
            quantize: load(if blocks == ActivationBlocks::Mxfp4 {
                mxfp4_quantize::mxfp4_quantize_f32(t)
            } else {
                q4_0_gemm::q4_0_quantize_f32(t)
            })?,
            tiles: widths
                .iter()
                .flat_map(|&bits| super::Q40_TILINGS.iter().map(move |&tiling| (bits, tiling)))
                .map(|(bits, (row_tiles, groups))| {
                    let kernel = if bits == 0 {
                        kquant_gemm::q40_gemm(t, row_tiles, groups)
                    } else {
                        kquant_gemm::affine_gemm(t, row_tiles, groups, bits)
                    };
                    Ok(((bits, row_tiles, groups), load(kernel)?))
                })
                .collect::<R<Vec<_>>>()?,
            target: t,
            entry_norm: load(gemma4_kernels::gemma4_norm_f32(t, true, attention_blocks))?,
            norm: load(gemma4_kernels::gemma4_norm_f32(t, false, attention_blocks))?,
            sandwich: load(if bf16_activations {
                gemma4_kernels::gemma4_sandwich_bf16_u(
                    t,
                    SandwichThen::Norm,
                    false,
                    gemma4_kernels::register_columns(hidden),
                    ffn_blocks,
                    None,
                )
            } else {
                gemma4_kernels::gemma4_sandwich_f32(
                    t,
                    SandwichThen::Norm,
                    false,
                    gemma4_kernels::register_columns(hidden),
                    blocks,
                    None,
                )
            })?,
            sandwich_scaled: load(if bf16_activations {
                gemma4_kernels::gemma4_sandwich_bf16_u(
                    t,
                    SandwichThen::Norm,
                    true,
                    gemma4_kernels::register_columns(hidden),
                    attention_blocks,
                    None,
                )
            } else {
                gemma4_kernels::gemma4_sandwich_f32(
                    t,
                    SandwichThen::Norm,
                    true,
                    gemma4_kernels::register_columns(hidden),
                    attention_blocks,
                    None,
                )
            })?,
            sandwich_plain: load(gemma4_kernels::gemma4_sandwich_f32(
                t,
                SandwichThen::Plain,
                false,
                gemma4_kernels::register_columns(hidden),
                blocks,
                None,
            ))?,
            geglu: load(gemma4_kernels::gemma4_geglu_f32(t, blocks))?,
            word_gather: load(match word_bits {
                Some(bits) => q4_0_gemm::affine_gather_f32(t, bits),
                None if bf16_table => embedding_gather::embedding_gather_bf16_f32(t),
                None => gemma4_head::gemma4_q6_k_gather_f32(t),
            })?,
            gather_rows: load(elementwise::gather_indexed_rows_f32(t))?,
            gather_last: load(elementwise::gather_last_rows_f32(t))?,
            head_norm: load(if bf16_table {
                gemma4_kernels::gemma4_norm_f32(t, false, ActivationBlocks::F32)
            } else {
                gemma4_head::gemma4_norm_q6_f32(t)
            })?,
            greedy_pick: load(greedy_pick::greedy_pick_f32(t))?,
            chain_ids: load(elementwise::chain_ids_u32(t))?,
            gemv,
            head_prep,
            per_layer,
            head,
            sliding,
            full,
            fold,
            _modules: keep,
        })
    }
}

/// The key/value heads of the sliding layers and of the full layers (0 for a kind of no layer).
fn layers_heads_of_kinds(layers: &[Gemma4Layer]) -> (u32, u32) {
    let of = |sliding: bool| {
        layers
            .iter()
            .find(|layer| layer.sliding == sliding)
            .map_or(0, |layer| layer.kv_heads)
    };
    (of(true), of(false))
}

/// The query and the key/value heads of the layers of head width `width`: the query product's rows over the width, and the
/// layers' key/value count.
fn layers_heads(layers: &[Gemma4Layer], width: u32) -> (u32, u32) {
    layers
        .iter()
        .find(|layer| layer.head == width)
        .map_or((0, 0), |layer| (layer.query.n / width, layer.kv_heads))
}

/// **The widths Gemma 4's program cuts its step buffers by**, read off its text block: the hidden width, the query heads,
/// the sliding and the full layers' head widths and key/value heads, the widest feed-forward, every layer's per-layer input
/// a row and the vocabulary. The build and the working set's price read them from the one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4Widths {
    hidden: u32,
    query_heads: u32,
    sliding: u32,
    full: u32,
    sliding_kv: u32,
    full_kv: u32,
    feed_forward: u32,
    inputs: u32,
    /// A layer's per-layer input width: 0 on a block without per-layer inputs.
    per_layer: u32,
    vocabulary: u32,
}

impl Gemma4Widths {
    /// The widths of `block`, `None` for a block without sliding and full layers or past 32 bits.
    pub(crate) fn of(block: &Gemma4Metadata) -> Option<Self> {
        let kind = |full: bool| {
            block
                .layers
                .iter()
                .find(|layer| (layer.attention == GEMMA4_FULL_ATTENTION) == full)
                .map(|layer| (layer.head_width, layer.kv_heads))
        };
        let ((sliding, sliding_kv), (full, full_kv)) = (kind(false)?, kind(true)?);
        Some(Self {
            hidden: block.hidden,
            query_heads: block.query_heads,
            sliding,
            full,
            sliding_kv,
            full_kv,
            feed_forward: block.layers.iter().map(|layer| layer.feed_forward).max()?,
            inputs: u32::try_from(block.layers.len())
                .ok()?
                .checked_mul(block.per_layer_input)?,
            per_layer: block.per_layer_input,
            vocabulary: block.vocabulary,
        })
    }

    /// The widest head of the two attentions.
    const fn widest(&self) -> u32 {
        if self.sliding > self.full {
            self.sliding
        } else {
            self.full
        }
    }

    /// The widest row of keys (or values) a layer of either attention writes: its key/value heads by its head width.
    const fn widest_keys(&self) -> u32 {
        let (sliding, full) = (self.sliding * self.sliding_kv, self.full * self.full_kv);
        if sliding > full { sliding } else { full }
    }
}

/// The step buffers of [`Gemma4Buffers`], one a field in its order.
const GEMMA4_BUFFERS: usize = 28;

/// **The bytes of [`Gemma4Buffers`]' buffers for `rows` rows**, in its fields' order: the one definition the build
/// allocates them by and the working set prices them by. The attention's workspace is `target`'s at `limits` (whatever
/// `rows`), or the widest target's (an upper bound) where none is named; lane 0's cut table rows are `table_blocks` entries
/// each, its stride ([`lane_table_blocks`]).
fn buffer_sizes(
    widths: &Gemma4Widths,
    limits: &EngineLimits,
    target: Option<Target>,
    table_blocks: usize,
    rows: usize,
) -> [u64; GEMMA4_BUFFERS] {
    let rows = rows as u64;
    let floats = |n: u32| u64::from(n) * 4 * rows;
    let Gemma4Widths {
        hidden,
        query_heads,
        sliding,
        full,
        sliding_kv,
        full_kv,
        feed_forward,
        inputs,
        ..
    } = *widths;
    let (widest, keys) = (widths.widest(), widths.widest_keys());
    let attention = query_heads * widest;
    let widest_k = u64::from(
        [
            hidden,
            attention,
            feed_forward,
            gemma4_kernels::PER_LAYER_WIDTH,
        ]
        .into_iter()
        .max()
        .unwrap_or(hidden),
    );
    let work = [(sliding, sliding_kv), (full, full_kv)]
        .into_iter()
        .map(|(width, kv_heads)| match target {
            Some(t) => flash_decode_allocation(t, width, query_heads, kv_heads, limits),
            None => flash_decode_bytes(width, query_heads, kv_heads, limits),
        })
        .max()
        .unwrap_or(0)
        .max(16);
    let hidden = u64::from(hidden);
    [
        floats(widths.hidden),
        floats(widths.hidden),
        floats(inputs),
        floats(1),
        floats(1),
        4 * rows * table_blocks as u64,
        floats(inputs),
        floats(inputs),
        floats(inputs),
        floats(sliding),
        floats(full),
        floats(attention),
        floats(keys),
        floats(keys),
        u64::from(attention) * 2 * rows,
        floats(attention),
        floats(widths.hidden),
        floats(feed_forward),
        floats(feed_forward),
        floats(widths.per_layer),
        // the codes hold an `f32` program's hidden-wide rows too (no Gemma 4 has a feed-forward under four times its
        // hidden width, so none is priced more for it)
        widest_k.max(4 * hidden) * rows,
        // the records hold a `BF16` decode product's slices too (an `f32` program's: `k_slices`' partial sums of up to
        // eight rows), so a start of few rows never refuses one
        (widest_k / 32 * 8 * rows).max(u64::from(
            k_slices::SLICE_PARTS_WIDTH * crate::stream::SLICED_DECODE_ROWS * 4,
        )),
        hidden * rows,
        hidden / 256 * 4 * rows,
        hidden / 16 * 4 * rows,
        work,
        floats(1),
        floats(1),
    ]
}

/// The step buffers of a [`Gemma4LaneBuffers`], one a field in its order.
const GEMMA4_LANE_BUFFERS: usize = 4;

/// **The bytes of a [`Gemma4LaneBuffers`]' buffers for `limits`' rows**, in its fields' order: a table row of
/// `table_blocks` entries a row (the lane's stride, [`lane_table_blocks`]), before and past the cut, and an origin a row,
/// before and past the cut; the one definition the build allocates a lane past the first by and the working set prices
/// it by.
const fn lane_buffer_sizes(
    limits: &EngineLimits,
    table_blocks: usize,
) -> [u64; GEMMA4_LANE_BUFFERS] {
    let rows = limits.max_rows as u64;
    let table = 4 * rows * table_blocks as u64;
    [table, table, 4 * rows, 4 * rows]
}

/// **The entries a row of lane `lane`'s step table takes on the card under `limits`** (its stride): a full lane's
/// `max_blocks`, a windowed lane's ring bound for a word of `max_rows` rows ([`ring_blocks`]), at most `max_blocks`. A
/// ring's row holds at most its bound for the seat pool's word `W`, which is never wider than the engine's widest pass
/// (`tenta_pool_runtime::ring_word_rows`), so no row it promises is wider. The one definition the build, the working set,
/// the cut's gathers, the layers' launches and the rows' upload read; `None` past the lanes. A lane read in `tiles` tiles of the group's table block ([`Gemma4Layer::tiles`]) takes `tiles` entries a
/// table entry, its ring bounded in table blocks of `16 · tiles` positions.
pub(super) fn lane_table_blocks(
    lanes: &KvLanes,
    lane: usize,
    limits: &EngineLimits,
    tiles: u32,
) -> Option<usize> {
    let window = lanes.lanes().get(lane)?.window;
    let tiles = tiles.max(1) as usize;
    Some(
        tiles
            * window.map_or(limits.max_blocks, |window| {
                ring_blocks(
                    window,
                    limits.max_rows,
                    tiles * CUDA_POOL_BLOCK_POSITIONS as usize,
                )
                .min(limits.max_blocks)
            }),
    )
}

/// **The bytes of one angle table** ([`angle_table`]): a row of `head` values (a cosine and a sine of each of its pairs)
/// for each of `positions` positions.
const fn angle_table_bytes(head: u32, positions: usize) -> u64 {
    positions as u64 * head as u64 * 4
}

/// **Copies the first `bytes` of `from` into `to`** on `stream` (a cut prompt pass's kept rows, ABI 80).
fn copy_rows(from: &DeviceBuffer, to: &DeviceBuffer, bytes: usize, stream: &Stream) -> R<()> {
    from.view(0, bytes)
        .map_err(fail)?
        .copy_to_async(&to.view(0, bytes).map_err(fail)?, stream)
        .map_err(fail)
}

/// **Every step buffer a dense engine running Gemma 4's program allocates at its build**, for the text shape `shape` and
/// its `block` under `limits` on `target` (the widest target's attention workspace where `None`), each at `rows` rows (the
/// strides and the attention workspace `limits`' whatever `rows`: [`StepTails`]' floor reads it at the floor word): the
/// program's buffers
/// ([`buffer_sizes`]), those of each lane past the first that [`KvRows::lanes`] lays the shape's pool out by
/// ([`lane_buffer_sizes`]; none for one lane), the engine's own ([`super::DenseBuffers::sizes`]) and the two angle tables
/// of every position a seat's blocks reach; what the working set prices as the pass scratch. `None` for a block without
/// sliding and full layers or a shape that states no key/value rows.
pub(crate) fn gemma4_step_buffer_sizes(
    shape: &tenta_core_types::ModelShape,
    block: &Gemma4Metadata,
    limits: &EngineLimits,
    target: Option<Target>,
    (rows, slices, tiled): (usize, u32, &[bool]),
) -> Option<Vec<u64>> {
    let widths = Gemma4Widths::of(block)?;
    let lanes = KvRows::of(shape)?.lanes();
    let stride = |lane: usize| {
        let tiles = if tiled.get(lane).copied().unwrap_or(false) {
            slices
        } else {
            1
        };
        lane_table_blocks(&lanes, lane, limits, tiles)
    };
    let at = EngineLimits {
        max_rows: rows,
        ..*limits
    };
    let mut sizes = buffer_sizes(&widths, limits, target, stride(0)?, rows).to_vec();
    for lane in 1..lanes.lanes().len() {
        sizes.extend(lane_buffer_sizes(&at, stride(lane)?));
    }
    if slices > 1 {
        sizes.extend(slice_buffer_sizes(&widths, slices, rows));
    }
    sizes.extend(DenseBuffers::sizes(&at, widths.vocabulary, stride(0)?));
    Some(sizes)
}

/// **The two angle tables Gemma 4's program holds in mapped host memory** ([`AngleTable`]), the sliding layers' and the
/// full layers', at every position `limits`' block table reaches: host bytes the working set's host part prices, each a
/// registration whose page tables the card pays; `None` for a block that names no sliding and full layers.
pub(crate) fn gemma4_angle_table_pieces(
    block: &Gemma4Metadata,
    limits: &EngineLimits,
) -> Option<[u64; 2]> {
    let widths = Gemma4Widths::of(block)?;
    let positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
    Some([
        angle_table_bytes(widths.sliding, positions),
        angle_table_bytes(widths.full, positions),
    ])
}

/// **The weights Gemma 4's program uploads, a buffer each**, from the manifest's records as the build reads their sources:
/// a `Q4_0` matrix its nibbles and its `f16` scales (`q4_0_gemm::q4_0_split`), the `Q6_K` word table interleaved for the
/// head (`gemma4_head::interleaved_bytes`), the `Q6_K` per-layer token table and the `F16` per-layer projection as
/// stored, and every `F32` vector but the two the host reads (the full layers' `rope_freqs` and each layer's output
/// scale); a release's records by their resident encodings: an MLX affine matrix its codes and group words, a Quark MXFP4
/// matrix its codes and E8M0 scales, its `BF16` word table as held, a `BF16` vector widened. `None` for a record of
/// another encoding or of no whole `Q4_0` blocks.
pub(crate) fn gemma4_weight_sizes(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
    copy: u64,
) -> Option<Vec<u64>> {
    let mut sizes = Vec::with_capacity(tensors.len() * 2);
    for source in tensors {
        match source.encoding {
            Q4_0_SOURCE => {
                let block = Q4_0_BLOCK_BYTES as u64;
                if !source.length.is_multiple_of(block) {
                    return None;
                }
                let blocks = source.length / block;
                sizes.extend([blocks * 16, blocks * 2]);
            }
            GEMMA4_Q6_K if source.name == "token_embd.weight" => {
                let [columns, rows] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let (columns, rows) = (
                    usize::try_from(columns?).ok()?,
                    usize::try_from(rows?).ok()?,
                );
                sizes.push(gemma4_head::interleaved_bytes(rows, columns) as u64);
            }
            GEMMA4_Q6_K | GEMMA4_F16 => sizes.push(source.length),
            // a Quark release's MXFP4 matrix (its resident record): its codes, half a byte a value, and a scale byte a
            // block of 32
            MXFP4_RESIDENT => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let values = n?.checked_mul(k?)?;
                sizes.extend([values / 2, values / 32]);
            }
            // a ModelOpt release's NVFP4 matrix: its codes, half a byte a value, and an E4M3 scale byte a group of 16
            NVFP4_RESIDENT => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let values = n?.checked_mul(k?)?;
                sizes.extend([values / 2, values / 16]);
            }
            // a release's word table or a layer matrix it keeps in 16 bits, its `BF16` rows as the build allocates them;
            // a layer matrix the plan copies is its `Q8_0` copy alone, and a copied word table holds the copy beside its
            // rows (the gather reads the rows): a byte a value and an `f16` scale a block of 32 (plan role 26)
            BF16_RESIDENT => {
                let [k, n] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
                let values = n?.checked_mul(k?)?;
                let copied = [values, values / 32 * 2];
                if source.name == "token_embd.weight" {
                    sizes.push(values.checked_mul(2)?);
                    if copy & WEIGHT_COPY_HEAD != 0 {
                        sizes.extend(copied);
                    }
                } else if copy & WEIGHT_COPY_LAYER_MATRICES != 0 {
                    sizes.extend(copied);
                } else {
                    sizes.push(values.checked_mul(2)?);
                }
            }
            GEMMA4_F32 | GEMMA4_BF16
                if source.name == "rope_freqs.weight"
                    || source.name.ends_with(".layer_output_scale.weight") => {}
            // an NVFP4 matrix's two scalars, read on the host
            GEMMA4_F32
                if source.name.ends_with(".scale") || source.name.ends_with(".input_scale") => {}
            GEMMA4_F32 => sizes.push(source.length),
            // a release's vector, widened to `f32` on the card
            GEMMA4_BF16 => sizes.push(source.length * 2),
            // an affine matrix's scales and biases lie in its codes' steps: their records hold nothing
            MLX_AFFINE_RESIDENT if source.length == 0 => {}
            MLX_AFFINE_RESIDENT => sizes.extend(affine_sizes(source)?),
            _ => return None,
        }
    }
    Some(sizes)
}

/// **An affine matrix's two buffers** (`q4_0_gemm::affine_gemv`'s codes and group words) from its resident record: its
/// codes' dimensions `[words, rows]` (`columns * bits / 32` packed words a row) and its steps of 128 columns, a step
/// `16 + 16 * bits` bytes in groups of 64; `None` for a record of 4 nor 8 bits in groups of 64.
fn affine_sizes(source: &tenta_execution_artifact::ManifestTensorDescriptor) -> Option<[u64; 2]> {
    let [words, rows] = [0, 1].map(|axis| source.dimensions.get(axis).copied());
    let (words, rows) = (words?, rows?);
    [4_u64, 8].into_iter().find_map(|bits| {
        let elements = words.checked_mul(32)? / bits * rows;
        let steps = elements / 128;
        (elements.is_multiple_of(128) && steps.checked_mul(16 + 16 * bits)? == source.length)
            .then(|| [elements * bits / 8, elements / 64 * 4])
    })
}

impl Gemma4Buffers {
    /// The buffers of `sizes` ([`buffer_sizes`]) at the widest word, in its order, each with its tail past `floor` (its
    /// sizes at the floor word) where it grows ([`held::StepTails::zeros`]).
    fn new(
        card: &Arc<Card>,
        floor: &[u64; GEMMA4_BUFFERS],
        sizes: &[u64; GEMMA4_BUFFERS],
        tails: &mut held::StepTails,
    ) -> R<Self> {
        let mut buffers = floor
            .iter()
            .zip(sizes)
            .map(|(low, bytes)| tails.zeros(card, *low, *bytes));
        let mut next =
            || -> R<DeviceBuffer> { buffers.next().ok_or("a step buffer past the sizes")? };
        Ok(Self {
            x: next()?,
            x_cut: next()?,
            inputs_cut: next()?,
            positions_cut: next()?,
            lens_cut: next()?,
            table_cut: next()?,
            projected: next()?,
            table_rows: next()?,
            inputs: next()?,
            sliding_angles: next()?,
            full_angles: next()?,
            query: next()?,
            key: next()?,
            value: next()?,
            query_half: next()?,
            attention: next()?,
            update: next()?,
            gate: next()?,
            up: next()?,
            gated: next()?,
            codes: next()?,
            records: next()?,
            head_codes: next()?,
            head_scales: next()?,
            head_sums: next()?,
            work: next()?,
            origins: next()?,
            origins_cut: next()?,
        })
    }
}

impl Gemma4LaneBuffers {
    /// The buffers of `sizes` ([`lane_buffer_sizes`]), in its order, each with its tail past `floor` where it grows, zeroed: a lane's origins are zero until the host
    /// writes them.
    fn new(
        card: &Arc<Card>,
        floor: &[u64; GEMMA4_LANE_BUFFERS],
        sizes: &[u64; GEMMA4_LANE_BUFFERS],
        tails: &mut held::StepTails,
    ) -> R<Self> {
        let mut each = floor
            .iter()
            .zip(sizes)
            .map(|(low, bytes)| tails.zeros(card, *low, *bytes));
        let mut next = || -> R<DeviceBuffer> { each.next().ok_or("a lane buffer past the sizes")? };
        let [table, table_cut, origins, origins_cut] = [next(), next(), next(), next()];
        Ok(Self {
            table: table?,
            table_cut: table_cut?,
            origins: origins?,
            origins_cut: origins_cut?,
        })
    }
}

/// One decode product a unroll of [`DECODE_UNROLLS`], in its order.
fn each_unroll<E>(
    mut load: impl FnMut(u32) -> Result<Function, E>,
) -> Result<[Function; DECODE_UNROLLS.len()], E> {
    let mut loaded = Vec::with_capacity(DECODE_UNROLLS.len());
    for unroll in DECODE_UNROLLS {
        loaded.push(load(unroll)?);
    }
    Ok(loaded
        .try_into()
        .unwrap_or_else(|_| unreachable!("one product a unroll")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The E4M3 pool's key bound reads every gain** (ADR-0050 amendment of 2026-12-15): 16 times a head of 256 under a
    /// gain of at most 1.75 reaches 448, one past it passes it, and a NaN gain answers no reach (refused), where `f32::max`
    /// passed over it. **Mutation.** Fold the peak with `f32::max` alone: the NaN gain reads as 1.
    #[test]
    fn the_fp8_key_bound_refuses_a_nan_gain() {
        assert_eq!(fp8_key_reach(&[1.0, -1.75, 0.5], 256), Some(448.0));
        assert!(fp8_key_reach(&[1.0, 1.76], 256).is_some_and(|reach| reach > 448.0));
        assert_eq!(fp8_key_reach(&[1.0, f32::NAN, 0.5], 256), None);
        assert_eq!(fp8_key_reach(&[f32::NAN], 512), None);
    }

    /// **Gemma 4's drafter's picks a window at a time are the whole row's** (`Gemma4Part::head_rows`, the draft pass's
    /// windows): the card's pick kernel over each window of a logits row, joined in order (`greedy_pick::join_picks`),
    /// answers the kernel's pick of the whole row and the rule's (`greedy_pick_reference`, `GreedyPickRepr::of_row`'s),
    /// on rows of noise and on a tie across two windows (the lower index), the two zeros across windows, NaN beside
    /// numbers, a row of nothing but NaN (the no-token pick) and a row of negative infinity.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn the_head_windows_picks_joined_are_the_whole_rows() {
        let card = crate::driver::Driver::load()
            .expect("driver")
            .open(0)
            .expect("card 0");
        let t = target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let pick = load_kernel(
            &card,
            e(greedy_pick::greedy_pick_f32(t)).expect("built"),
            &mut keep,
        )
        .expect("loaded");
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut noise = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const WIDTH: usize = 262_144;
        let (nan, ninf) = (f32::NAN, f32::NEG_INFINITY);
        let mut rows: Vec<Vec<f32>> = (0..12)
            .map(|_| {
                (0..WIDTH)
                    .map(|_| (noise() % 2001) as f32 * 0.01 - 10.0)
                    .collect()
            })
            .collect();
        let tie: usize = 3 * 8192 + 5;
        rows.push(
            (0..WIDTH)
                .map(|i| {
                    if i == tie || i == tie + 8192 {
                        99.0
                    } else {
                        1.0
                    }
                })
                .collect(),
        );
        rows.push(
            (0..WIDTH)
                .map(|i| {
                    if i == 8191 {
                        -0.0
                    } else if i < 8192 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        );
        rows.push(
            (0..WIDTH)
                .map(|i| if i % 5 == 0 { nan } else { (i % 977) as f32 })
                .collect(),
        );
        rows.push(vec![nan; WIDTH]);
        rows.push(vec![ninf; WIDTH]);
        let m = rows.len();
        let picks_of = |values: &[f32], width: usize| -> Vec<[u32; 4]> {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let logits = card.alloc(bytes.len()).expect("alloc");
            logits.write(&bytes).expect("write");
            let out = card.alloc(m * 16).expect("alloc");
            let config = greedy_pick::launch_config(m as u32).expect("a launch");
            pick.launch(
                config.grid,
                config.block,
                0,
                &[Arg::Ptr(&logits), Arg::Ptr(&out), Arg::U32(width as u32)],
                Some(&stream),
            )
            .expect("launched");
            stream.synchronize().expect("ran");
            let mut records = vec![0_u8; m * 16];
            out.read(&mut records).expect("read");
            records
                .as_chunks::<16>()
                .0
                .iter()
                .map(|r| {
                    std::array::from_fn(|w| {
                        u32::from_le_bytes([r[4 * w], r[4 * w + 1], r[4 * w + 2], r[4 * w + 3]])
                    })
                })
                .collect()
        };
        let whole = picks_of(&rows.concat(), WIDTH);
        for window in [8192_usize, 32_768] {
            let bases: Vec<u32> = (0..WIDTH).step_by(window).map(|from| from as u32).collect();
            let parts: Vec<Vec<[u32; 4]>> = bases
                .iter()
                .map(|&from| {
                    let from = from as usize;
                    let values: Vec<f32> = rows
                        .iter()
                        .flat_map(|row| row[from..from + window].iter().copied())
                        .collect();
                    picks_of(&values, window)
                })
                .collect();
            let joined = greedy_pick::join_picks(&parts, &bases, m);
            for (row, (joined, whole)) in rows.iter().zip(joined.iter().zip(&whole)) {
                let (token, candidates, bits) = greedy_pick::greedy_pick_reference(row);
                assert_eq!(
                    *joined, *whole,
                    "windows of {window}: the joined pick is not the whole row's"
                );
                assert_eq!(
                    *joined,
                    [token, candidates, bits, 0],
                    "windows of {window}: not the rule's pick"
                );
            }
        }
        assert_eq!(whole[12][0], tie as u32);
        assert_eq!((whole[13][0], whole[13][2]), (8191, (-0.0_f32).to_bits()));
        assert_eq!(whole[15][0], u32::MAX);
    }

    /// **A copied matrix's product is a row's own bits alone and in every row count** (plan role 26 over the layers' scope,
    /// `--decode-precision q8-copy`; CLAUDE.md's batch invariance): [`copy_launches`] takes the decode or the sliced product
    /// with its planes summed in order for 1 to [`crate::stream::SLICED_DECODE_ROWS`] rows and the tile past them, and every
    /// row of a pass of 1 to 8, 9, 64 and 129 rows answers the bits that row answers alone. The shapes are Gemma 4 31B's
    /// attention products (the queries, the keys, the values and the output over its 5,376 columns), each quantised by the
    /// copy's own quantiser from `f32` rows of a few hundredths to a few units.
    ///
    /// **Mutation caught:** a slice count or a tile chosen by the pass's rows rather than the matrix's shape, the sliced
    /// planes summed in another order, the tile's stage count read from the rows.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn a_copied_rows_product_is_its_own_alone_and_in_every_row_count() {
        let card = crate::driver::Driver::load()
            .expect("driver")
            .open(0)
            .expect("card 0");
        let t = target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let mut load =
            |kernel| load_kernel(&card, e(kernel).expect("built"), &mut keep).expect("loaded");
        let kernels = CopyKernels {
            quantize: load(q8_gemm::q8_quantize_f32(t)),
            decode: load(q8_gemm::q8_gemm_s8_decode_f16_scales(t)),
            sliced: load(q8_gemm::q8_gemm_s8_sliced_f16_scales(t, 1)),
            tiled: load(q8_gemm::q8_gemm_s8_tiled_sliced_f16_scales(
                t,
                copy_tiled_stages(t),
            )),
            sum: load(k_slices::sum_slices(t)),
        };
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let up = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len().max(16)).expect("alloc");
            buffer.write(bytes).expect("write");
            buffer
        };
        let read = |buffer: &DeviceBuffer, len: usize| {
            let mut bytes = vec![0_u8; len];
            buffer.read(&mut bytes).expect("read");
            bytes
        };
        let mut seed = 0x51ce_d0c0_9e37_79b9_u64;
        let mut noise = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const MOST: u32 = 129;
        for (k, n) in [
            (5376_u32, 8192_u32),
            (5376, 4096),
            (8192, 5376),
            (5376, 2048),
        ] {
            let codes: Vec<u8> = (0..n * k).map(|_| noise() as u8).collect();
            // finite block scales of the copy's size (a row's largest value over 127, in half)
            let scales: Vec<u8> = (0..n * k / 32)
                .flat_map(|_| {
                    // a normal half of 2^-13 to 2^-9: exponent fields 2 to 5, any mantissa
                    ((((2 + noise() % 4) << 10) | (noise() % 1024)) as u16).to_le_bytes()
                })
                .collect();
            let (codes, scales) = (up(&codes), up(&scales));
            let rows: Vec<f32> = (0..MOST * k)
                .map(|_| ((noise() % 20_001) as f32 - 10_000.0) * 3e-4)
                .collect();
            let x = up(&rows
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>());
            let slices = k_slices::k_slices(t, k, n);
            let records = card
                .alloc((slices * n * MOST * 4) as usize)
                .expect("records");
            let x_codes = card.alloc((MOST * k) as usize).expect("codes");
            let x_scales = card.alloc((MOST * k / 32 * 4) as usize).expect("scales");
            let out = card.alloc((MOST * n * 4) as usize).expect("out");
            // the rows `from..from + m` through the copy's quantiser and products of the matrix's rows `[at, at +
            // words)` (a window of the head's, or all of them); their outputs' bytes
            let run_window = |from: u32, m: u32, (at, words): (u32, u32)| {
                out.fill(0x5a).unwrap();
                let rows = rows_view(&x, k * 4, from, m).unwrap();
                let (codes_view, scales_view) = (
                    view(&x_codes, 0, (m * k) as usize).unwrap(),
                    view(&x_scales, 0, (m * k / 32 * 4) as usize).unwrap(),
                );
                launch(
                    &kernels.quantize,
                    q8_gemm::quantize_launch_config(k, m).unwrap(),
                    &[
                        Arg::View(&rows),
                        Arg::View(&codes_view),
                        Arg::View(&scales_view),
                        Arg::U32(k),
                        Arg::U32(m),
                    ],
                    &stream,
                )
                .unwrap();
                let into = view(&out, 0, (m * words * 4) as usize).unwrap();
                let (code_row, scale_row) = (k as usize, (k / 32 * 2) as usize);
                copy_launches(
                    &kernels,
                    t,
                    (
                        &view(&codes, at as usize * code_row, words as usize * code_row).unwrap(),
                        &view(&scales, at as usize * scale_row, words as usize * scale_row)
                            .unwrap(),
                    ),
                    (&codes_view, &scales_view),
                    &into,
                    &records,
                    (k, words, m),
                    slices,
                    &stream,
                )
                .unwrap();
                stream.synchronize().unwrap();
                read(&out, (m * words * 4) as usize)
            };
            let run = |from: u32, m: u32| run_window(from, m, (0, n));
            let alone: Vec<Vec<u8>> = (0..MOST).map(|row| run(row, 1)).collect();
            for m in (2..=crate::stream::SLICED_DECODE_ROWS).chain([9, 64, MOST]) {
                let batch = run(0, m);
                for (row, own) in alone.iter().enumerate().take(m as usize) {
                    let at = row * (n * 4) as usize;
                    assert!(
                        batch[at..at + (n * 4) as usize] == own[..],
                        "k {k} n {n} ({slices} slices): row {row} of a pass of {m} is not its bits alone"
                    );
                }
            }
            // a window of the matrix's rows (Gemma 4's drafter's head, `Gemma4Part::head_rows`) from a whole tile, at
            // the whole matrix's slices: its outputs are the whole product's columns, bit for bit, at every row count
            for m in [1, 3, 8, 9, 64, MOST] {
                let whole = run(0, m);
                for (at, words) in [(0, 1024), (n / 2, 512), (n - 2048, 2048), (16, 32)] {
                    let window = run_window(0, m, (at, words));
                    for row in 0..m as usize {
                        let (w, o) = (row * (words * 4) as usize, row * (n * 4) as usize);
                        assert!(
                            window[w..w + (words * 4) as usize]
                                == whole[o + (at * 4) as usize..o + ((at + words) * 4) as usize],
                            "k {k} n {n}: row {row} of {m}, the window of rows {at} + {words}, is not the whole's columns"
                        );
                    }
                }
            }
            eprintln!(
                "copy {k} x {n} ({slices} slices): rows of 1 to 8, 9, 64 and 129 their own bits, windows the whole's columns"
            );
        }
    }

    fn rows(slot: u32, first: u32, tokens: &[u32]) -> Vec<crate::engine::StepRow> {
        tokens
            .iter()
            .zip(first..)
            .map(|(&token, position)| crate::engine::StepRow {
                slot,
                token,
                position,
            })
            .collect()
    }

    /// **A cut pass's refusal is the shared sentence the host matches whole** (ABI 80): the plugin answers
    /// `StepInFlight(PROMPT_PASS_CUT)`, and the host re-offers the chunk only on `tenta_device`'s sentence.
    ///
    /// **Mutation caught:** a name that is not the shared sentence's after the step refusal's prefix.
    #[test]
    fn a_cut_answers_the_shared_sentence() {
        assert_eq!(
            crate::plugin::error::NvidiaRefusal::StepInFlight(super::PROMPT_PASS_CUT).to_string(),
            tenta_device::plugin::repr::PROMPT_PASS_CUT
        );
    }

    /// **Every pass but a segment of the kept pass gives it up where it is a prompt's, of more than one row a seat, or names
    /// the kept seat** (ABI 80, decision 2); other seats' decode rows keep it, and with nothing kept nothing is given up.
    ///
    /// **Mutation caught:** a decode or verify row of the kept seat that keeps the cut (it would write the positions the
    /// kept pass goes on over), a segment of the kept pass that gives it up, or another seat's decode step that does.
    #[test]
    fn a_pass_naming_the_kept_seat_gives_the_cut_up() {
        let others = [rows(1, 40, &[7]), rows(2, 9, &[8])].concat();
        let kept_seat_decode = [rows(1, 40, &[7]), rows(0, 100, &[9])].concat();
        assert!(!pass_gives_up_cut(Some(0), None, &others, 1, false));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &kept_seat_decode,
            1,
            false
        ));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &rows(0, 100, &[9, 10, 11]),
            1,
            false
        ));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &rows(1, 0, &[1, 2, 3]),
            3,
            true
        ));
        assert!(pass_gives_up_cut(
            Some(0),
            None,
            &rows(1, 40, &[7]),
            1,
            true
        ));
        assert!(!pass_gives_up_cut(
            Some(0),
            Some((4, 5)),
            &rows(0, 100, &[9, 10]),
            2,
            true
        ));
        assert!(!pass_gives_up_cut(None, None, &kept_seat_decode, 1, false));
    }

    /// **A pass's restarts are its own** (ABI 80): the pass given up past [`CUT_RESTARTS`] times runs whole, another seat's
    /// chunk and a new chunk at the same seat and position are cut as before, and a pass that reached its end leaves no
    /// tally behind.
    ///
    /// **Mutation caught:** a tally keyed by the seat and position alone (a new request's first chunk on the seat run
    /// whole), one shared by every seat, or one kept after its pass ended.
    #[test]
    fn a_cut_passs_restarts_are_its_own() {
        let pass = rows(0, 0, &[2, 5, 6]);
        let mut restarts = CutRestarts::default();
        for _ in 0..=CUT_RESTARTS {
            assert!(!restarts.runs_whole(&pass));
            restarts.started(&pass);
        }
        assert!(restarts.runs_whole(&pass));
        assert!(!restarts.runs_whole(&rows(1, 0, &[2, 5, 6])));
        assert!(!restarts.runs_whole(&rows(0, 0, &[2, 5, 7])));
        restarts.ended(&rows(1, 0, &[2, 5, 6]));
        assert!(
            restarts.runs_whole(&pass),
            "another pass's end keeps the tally"
        );
        restarts.ended(&pass);
        assert!(!restarts.runs_whole(&pass));
        restarts.started(&rows(1, 0, &[2, 5, 6]));
        restarts.started(&pass);
        assert!(
            !restarts.runs_whole(&pass),
            "another pass started its own tally"
        );
    }

    /// **A Quark release's records are priced at the buffers the build cuts**: an MXFP4 matrix's resident record (its
    /// source dimensions `[columns, rows]`) its codes, half a byte a value, and a scale byte a block of 32, the two buffers
    /// [`Image::matrix`] allocates; its `BF16` word table as held; a `BF16` vector widened to `f32`; a record of an encoding
    /// the program does not read, none; and a plan's load-time `Q8_0` copy at the buffers [`q8_copy`] allocates.
    ///
    /// **Mutation.** Match the matrix by its source code (180), whose records never reach the pricing: the release is
    /// priced at nothing and the arena's figure stands in.
    #[test]
    fn a_quark_releases_records_are_priced_at_the_buffers_the_build_cuts() {
        let record = |name: &str, encoding: u32, dimensions: Vec<u64>, length: u64| {
            tenta_execution_artifact::ManifestTensorDescriptor {
                role: 0,
                name: name.to_owned(),
                dimensions,
                encoding,
                span: 0,
                offset: 0,
                length,
                alignment: 256,
                chunks: Vec::new(),
                hash: tenta_core_types::ContentHash::new(
                    tenta_core_types::SchemaId::new("tentaforge-model-tensor", 2)
                        .expect("the schema"),
                    [0; 32],
                ),
                provenance: String::new(),
            }
        };
        let (columns, rows) = (5376_u64, 21_504_u64);
        let sizes = gemma4_weight_sizes(
            &[
                record(
                    "blk.0.ffn_gate.weight",
                    MXFP4_RESIDENT,
                    vec![columns, rows],
                    columns / 256 * 136 * rows,
                ),
                record(
                    "token_embd.weight",
                    BF16_RESIDENT,
                    vec![columns, 262_144],
                    columns * 262_144 * 2,
                ),
                record(
                    "blk.0.attn_norm.weight",
                    GEMMA4_BF16,
                    vec![columns],
                    columns * 2,
                ),
            ],
            0,
        )
        .expect("the release's records");
        assert_eq!(
            sizes,
            [
                columns * rows / 2,
                columns * rows / 32,
                columns * 262_144 * 2,
                columns * 4
            ]
        );
        assert!(
            gemma4_weight_sizes(
                &[record("blk.0.ffn_gate.weight", 180, vec![columns, rows], 1)],
                0
            )
            .is_none(),
            "a source code is no record the program reads"
        );
        // the load-time `Q8_0` copy (plan role 26): a copied layer matrix is its copy alone, a copied word table its
        // rows and its copy beside them, a byte a value and an `f16` scale a block of 32, as `q8_copy` allocates them
        let bf16 =
            |name: &str, n: u64| record(name, BF16_RESIDENT, vec![columns, n], columns * n * 2);
        let (head, query) = (
            bf16("token_embd.weight", 262_144),
            bf16("blk.0.attn_q.weight", 8192),
        );
        let copied = |n: u64| [columns * n, columns * n / 32 * 2];
        let at =
            |copy: u64| gemma4_weight_sizes(&[head.clone(), query.clone()], copy).expect("priced");
        assert_eq!(at(0), [columns * 262_144 * 2, columns * 8192 * 2]);
        assert_eq!(
            at(WEIGHT_COPY_HEAD),
            [
                columns * 262_144 * 2,
                copied(262_144)[0],
                copied(262_144)[1],
                columns * 8192 * 2
            ]
        );
        assert_eq!(
            at(WEIGHT_COPY_LAYER_MATRICES),
            [columns * 262_144 * 2, copied(8192)[0], copied(8192)[1]]
        );
    }

    /// **An angle table is priced at the bytes the build writes**: for E2B's sliding and full heads (256 and 512), the
    /// table `from_gemma4` builds from the head's frequencies (`half_frequencies` of the sliding head, `divided_frequencies`
    /// of the full head over its factors) and writes to mapped host memory as words is [`angle_table_bytes`] long at every
    /// reach, the figure [`gemma4_angle_table_pieces`] gives the working set's host part.
    ///
    /// **Mutation.** Price a table at a half-width row (a cosine or a sine alone) or at `f16`: every check fails; build
    /// the table one position short: the reach's bytes differ.
    #[test]
    fn an_angle_table_is_priced_at_the_bytes_the_build_writes() {
        let (_, block) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(0);
        let widths = Gemma4Widths::of(&block).expect("the widths");
        assert_eq!((widths.sliding, widths.full), (256, 512), "E2B's heads");
        let factors = vec![1.0_f32; widths.full as usize / 2];
        let sliding = half_frequencies(
            widths.sliding as usize,
            f32::from_bits(block.sliding_rope_base_bits),
        );
        let full = divided_frequencies(
            widths.full as usize,
            f32::from_bits(block.full_rope_base_bits),
            &factors,
        );
        for positions in [16, 4_096, 8_192] {
            for (frequencies, head) in [(&sliding, widths.sliding), (&full, widths.full)] {
                assert_eq!(
                    words(&angle_table(frequencies, positions)).len() as u64,
                    angle_table_bytes(head, positions),
                    "{positions} positions of a {head}-wide head"
                );
            }
        }
    }

    /// **The lanes of every closed shape cover its rows once, and the engine's arenas are a lane's width**
    /// ([`layer_lanes`] over [`KvRows::lanes`], what the engine lays the pool out by): every layer reads the
    /// lane and slot its producer's row lies at, in a lane of its own kind (window), every slot one of `width()` pool
    /// pairs, the rows' `(lane, slot)` distinct and every row some layer's; the lanes and their width are the amendment's
    /// table (E2B 3 of 3, E4B 7 of 2, the 12B 21 of 2, the 31B 11 of 5).
    ///
    /// **Mutation.** Read a layer's row as its slot, or its producer's lane as lane 0: the lanes' rows and the slots'
    /// bound fail; allocate `rows()` arenas: the arena count fails.
    #[test]
    fn every_closed_shapes_lanes_cover_its_rows_once() {
        let mut figures = Vec::new();
        for (shape, _) in tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            let rows = KvRows::of(&shape).expect("the rows");
            let lanes = rows.lanes();
            let pairs = layer_lanes(&rows, &lanes, shape.layers).expect("every layer's lane");
            assert_eq!(pairs.len(), shape.layers);
            let mut held = vec![None; rows.rows()];
            for (layer, &(lane, slot)) in pairs.iter().enumerate() {
                let place = rows.place(layer).expect("a place");
                let of_lane = &lanes.lanes()[lane];
                assert!(
                    slot < lanes.width(),
                    "layer {layer}: slot {slot} past the arenas"
                );
                assert_eq!(of_lane.rows[slot], place.row, "layer {layer}");
                assert_eq!(
                    of_lane.window,
                    rows.row_window(place.row),
                    "layer {layer}'s kind"
                );
                held[place.row] = Some((lane, slot));
            }
            let mut seen: Vec<(usize, usize)> = held
                .into_iter()
                .map(|pair| pair.expect("every row is a layer's"))
                .collect();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), rows.rows(), "a row's (lane, slot) is its own");
            assert_eq!(lanes.width() * lanes.lanes().len(), rows.rows());
            figures.push((lanes.lanes().len(), lanes.width()));
        }
        assert_eq!(figures, [(3, 3), (7, 2), (21, 2), (11, 5)]);
    }

    /// **The step buffers price four a lane past the first** of the lanes [`KvRows::lanes`] lays every closed shape's
    /// pool out by (E2B 2, E4B 6, the 12B 20, the 31B 10): a table, a cut table, origins and cut origins each, beside the
    /// program's buffers, the engine's own and the two angle tables, what the engine allocates; every lane's tables
    /// (lane 0's the program's cut table and the engine's own) at the lane's stride, a ring lane's `ceil((window - 1 +
    /// max_rows) / 16) + 1` entries a row and a full lane's `max_blocks`.
    ///
    /// **Mutation.** Price the lanes of one lane of every row, allocate a lane's buffers for lane 0, drop a lane's
    /// origins, or price a lane's tables at another lane's stride or at `max_blocks`: a check fails.
    #[test]
    fn the_step_buffers_price_four_a_lane_past_the_first() {
        let limits = EngineLimits {
            seats: 4,
            pool_blocks: 1_024,
            max_blocks: 513,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut further = Vec::new();
        for (shape, block) in
            tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes")
        {
            let lanes = KvRows::of(&shape).expect("the rows").lanes();
            further.push(lanes.lanes().len() - 1);
            let widths = Gemma4Widths::of(&block).expect("the widths");
            let sizes = gemma4_step_buffer_sizes(
                &shape,
                &block,
                &limits,
                Some(Target::Sm86),
                (limits.max_rows, 1, &[]),
            )
            .expect("the sizes");
            let stride = |lane: usize| {
                lanes.lanes()[lane]
                    .window
                    .map_or(513, |window| (window - 1 + 256).div_ceil(16) + 1)
            };
            let mut expected = buffer_sizes(
                &widths,
                &limits,
                Some(Target::Sm86),
                stride(0),
                limits.max_rows,
            )
            .to_vec();
            for lane in 1..lanes.lanes().len() {
                let table = 4 * 256 * stride(lane) as u64;
                expected.extend([table, table, 4 * 256, 4 * 256]);
            }
            expected.extend(DenseBuffers::sizes(&limits, widths.vocabulary, stride(0)));
            assert_eq!(sizes, expected);
            let positions = limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
            assert_eq!(
                gemma4_angle_table_pieces(&block, &limits),
                Some([
                    angle_table_bytes(widths.sliding, positions),
                    angle_table_bytes(widths.full, positions),
                ]),
                "the angle tables are host memory, outside the step buffers"
            );
            assert_eq!(
                sizes.len(),
                GEMMA4_BUFFERS
                    + GEMMA4_LANE_BUFFERS * (lanes.lanes().len() - 1)
                    + DenseBuffers::sizes(&limits, widths.vocabulary, 513).len()
            );
            assert_eq!(
                lane_buffer_sizes(&limits, 513),
                [4 * 256 * 513, 4 * 256 * 513, 4 * 256, 4 * 256],
                "a lane's table rows at its stride, its origins one a row"
            );
        }
        assert_eq!(further, [2, 6, 20, 10]);
    }

    /// **A ring lane's step table is its ring's bound wide, a full lane's `max_blocks`**: on the 12B's shape at 1,024 rows
    /// and 16,401 blocks a row (262,144 positions), every windowed lane's rows (window 1,024) take `ceil((1,023 + 1,024) /
    /// 16) + 1 = 129` entries and its table and cut table `4 * 1,024 * 129` bytes each, every full lane's 16,401; lane 0
    /// (the engine's own table and the program's cut table) follows its own lane's rule. No stride passes `max_blocks`: at
    /// 64 blocks a row every lane is 64 wide. The pass scratch is smaller by the windowed lanes' difference, two tables a
    /// lane.
    ///
    /// **Mutation.** Size a ring lane at `max_blocks`, bound it by the window alone (no word's rows), or drop the cap at
    /// `max_blocks`: a check fails.
    #[test]
    fn a_ring_lanes_step_table_is_its_rings_bound_wide() {
        let (shape, block) = tenta_execution_artifact::gemma4_text_shapes()
            .expect("the closed shapes")
            .remove(2);
        let lanes = KvRows::of(&shape).expect("the rows").lanes();
        assert_eq!(lanes.lanes().len(), 21, "the 12B's lanes");
        let limits = EngineLimits {
            seats: 4,
            pool_blocks: 4_096,
            max_blocks: 16_401,
            max_rows: 1_024,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let (mut rings, mut full) = (0, 0);
        for (lane, of_lane) in lanes.lanes().iter().enumerate() {
            let stride = lane_table_blocks(&lanes, lane, &limits, 1).expect("a lane's stride");
            match of_lane.window {
                Some(window) => {
                    assert_eq!(window, 1_024, "lane {lane}: the 12B's window");
                    assert_eq!(stride, 129, "lane {lane}: the ring's bound");
                    rings += 1;
                }
                None => {
                    assert_eq!(stride, 16_401, "lane {lane}: a full lane's row");
                    full += 1;
                }
            }
            if lane > 0 {
                let table = 4 * 1_024 * stride as u64;
                assert_eq!(
                    lane_buffer_sizes(&limits, stride),
                    [table, table, 4 * 1_024, 4 * 1_024],
                    "lane {lane}'s tables"
                );
            }
        }
        assert!(rings > 0 && full > 0, "the 12B has both kinds of lane");
        assert!(lane_table_blocks(&lanes, 21, &limits, 1).is_none());
        let narrow = EngineLimits {
            max_blocks: 64,
            ..limits
        };
        for lane in 0..lanes.lanes().len() {
            assert_eq!(
                lane_table_blocks(&lanes, lane, &narrow, 1),
                Some(64),
                "lane {lane} at 64 blocks a row"
            );
        }
        let scratch: u64 = gemma4_step_buffer_sizes(
            &shape,
            &block,
            &limits,
            Some(Target::Sm86),
            (limits.max_rows, 1, &[]),
        )
        .expect("the sizes")
        .iter()
        .sum();
        // the same buffers with every lane's tables at `max_blocks`, as the build allocated them before the strides
        let widths = Gemma4Widths::of(&block).expect("the widths");
        let at_max_blocks: u64 = buffer_sizes(&widths, &limits, Some(Target::Sm86), 16_401, 1_024)
            .iter()
            .chain(&lane_buffer_sizes(&limits, 16_401).repeat(20))
            .chain(&DenseBuffers::sizes(&limits, widths.vocabulary, 16_401))
            .sum::<u64>();
        // two tables a ring lane: a further lane's table and cut table, lane 0's cut table and the engine's own
        let saved = 2 * rings as u64 * 4 * 1_024 * (16_401 - 129);
        eprintln!(
            "the 12B's pass scratch at 1,024 rows and 16,401 blocks: {scratch} bytes, {at_max_blocks} with every \
             lane's tables at max_blocks ({rings} ring lanes, {full} full lanes)"
        );
        assert_eq!(at_max_blocks - scratch, saved, "the ring lanes' tables");
    }

    /// **The registers of `ptx` that hold a block-table entry, and every 32-bit product one meets** (a `mul`, `mad` or
    /// `shl` whose result is a 32-bit word): a register loaded through a pointer taken from the `table` parameter holds an
    /// entry, as does one an instruction writes from one (a move, a select, the tier's subtraction); a 64-bit product of
    /// one (`mul.wide`) is its place, the allowed form. The scan runs twice over the text in order, so a loop's back edge
    /// carries what its end holds. Answers the entries' 64-bit products and the 32-bit products' lines.
    fn table_entry_products(ptx: &str) -> (usize, Vec<String>) {
        use std::collections::HashSet;
        let (mut pointers, mut entries) = (HashSet::<String>::new(), HashSet::<String>::new());
        let (mut wide, mut narrow) = (0, Vec::new());
        for pass in 0..2 {
            for line in ptx.lines() {
                let line = line.trim().trim_end_matches(';');
                let (guarded, line) = match line.strip_prefix('@') {
                    Some(rest) => (true, rest.split_once(' ').map_or("", |(_, op)| op)),
                    None => (false, line),
                };
                let Some((op, rest)) = line.split_once(char::is_whitespace) else {
                    continue;
                };
                let operands: Vec<String> = rest
                    .split(',')
                    .map(|operand| {
                        operand
                            .trim()
                            .trim_matches(|c| c == '[' || c == ']')
                            .split('+')
                            .next()
                            .unwrap_or("")
                            .to_string()
                    })
                    .collect();
                let Some((dst, sources)) = operands.split_first() else {
                    continue;
                };
                if !dst.starts_with('%') || op.starts_with("st.") {
                    continue;
                }
                if op.starts_with("ld.param.u64") {
                    if rest.contains("[table]") {
                        pointers.insert(dst.clone());
                    } else {
                        pointers.remove(dst);
                    }
                    continue;
                }
                let from_pointer = sources.iter().any(|s| pointers.contains(s));
                let from_entry = sources.iter().any(|s| entries.contains(s));
                if op.starts_with("ld.global") {
                    if from_pointer {
                        entries.insert(dst.clone());
                    } else if !guarded {
                        entries.remove(dst);
                    }
                    continue;
                }
                if from_entry && op.contains(".wide.") {
                    wide += usize::from(pass == 1);
                } else if from_entry
                    && ["mul.", "mad.", "shl."]
                        .iter()
                        .any(|form| op.starts_with(form))
                    && pass == 1
                {
                    narrow.push(line.to_string());
                }
                if dst.starts_with("%rd") {
                    if from_pointer {
                        pointers.insert(dst.clone());
                    } else if !guarded {
                        pointers.remove(dst);
                    }
                    entries.remove(dst);
                } else if dst.starts_with("%r") {
                    if from_entry && !op.contains(".wide.") {
                        entries.insert(dst.clone());
                    } else if !guarded {
                        entries.remove(dst);
                    }
                }
            }
        }
        (wide, narrow)
    }

    /// **Every Gemma 4 program that reads or writes the pool places a block in 64 bits** ([`GEMMA4_BLOCK_OFFSET`]): the
    /// windowed decode and prompt tile builds at the sliding and full heads' widths (256 and 512), at both accumulations
    /// on every target, the owning head preparation at both widths, and the E4M3 pool's readers and writer (on every
    /// target) take each table entry's bytes as a `mul.wide` and never put an entry
    /// through a 32-bit product, so a pool of the table's every block is reached whatever its pitch.
    ///
    /// **Mutation caught:** an entry multiplied in 32 bits before its widening (the write's `shl.b32` of the block, the
    /// copies' `mul.lo` by the pitch, the ring copy's), or a program that reads no entry at all.
    #[test]
    fn the_gemma4_programs_place_a_block_in_64_bits() {
        use crate::emitter::kernels::paged_flash::AttentionAccumulate;
        let mut kernels = Vec::new();
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for width in [256, 512] {
                for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                    kernels.push(paged_flash_decode::paged_flash_decode_split_windowed_f16(
                        target, width, accumulate,
                    ));
                    kernels.push(paged_flash_split::paged_flash_prompt_split_windowed_f16(
                        target, width, accumulate,
                    ));
                }
                kernels.push(paged_flash_decode::paged_flash_decode_split_stacked_f16(
                    target,
                    width,
                    AttentionAccumulate::F32,
                ));
            }
            for head in [256, 512] {
                kernels.push(gemma4_kernels::gemma4_head_prep_f32(target, head, true));
                // the E4M3 pool's programs, on every target
                for accumulate in [AttentionAccumulate::F32, AttentionAccumulate::F16] {
                    kernels.extend([
                        paged_flash_decode::paged_flash_decode_split_windowed_fp8(
                            target, head, accumulate,
                        ),
                        paged_flash_split::paged_flash_prompt_split_windowed_fp8(
                            target, head, accumulate,
                        ),
                    ]);
                }
                kernels.extend([
                    // a stack of rows is built under `f32` accumulators alone, as over a half pool
                    paged_flash_decode::paged_flash_decode_split_stacked_fp8(
                        target,
                        head,
                        AttentionAccumulate::F32,
                    ),
                    gemma4_kernels::gemma4_head_prep_fp8(target, head, false),
                    gemma4_kernels::gemma4_head_prep_fp8(target, head, true),
                ]);
            }
        }
        for kernel in kernels {
            let kernel = kernel.expect("a Gemma 4 program builds");
            let (wide, narrow) = table_entry_products(kernel.image.text());
            let name = &kernel.descriptor.name;
            assert!(wide > 0, "{name} places no table entry");
            assert!(
                narrow.is_empty(),
                "{name} puts a table entry through a 32-bit product: {narrow:?}"
            );
        }
    }

    /// **An image source reads a range of its own span and nothing else**: a pair of slices answers the bytes of span 0
    /// and span 1 at an offset, and refuses a third span, a range past its span's end and an offset whose end overflows.
    ///
    /// **Mutation.** Read span 1 from the weights: the constants' bytes come back wrong.
    #[test]
    fn an_image_source_reads_inside_its_own_span() {
        use super::Gemma4Source;
        let (weights, constants) = ([1_u8, 2, 3, 4, 5], [9_u8, 8, 7]);
        let source: (&[u8], &[u8]) = (&weights, &constants);
        let mut two = [0_u8; 2];
        source.read(0, 3, &mut two).expect("the weights' last two");
        assert_eq!(two, [4, 5]);
        source
            .read(1, 1, &mut two)
            .expect("the constants' last two");
        assert_eq!(two, [8, 7]);
        assert!(source.read(1, 2, &mut two).is_err());
        assert!(source.read(2, 0, &mut two).is_err());
        assert!(source.read(0, u64::MAX, &mut two).is_err());
    }
}
