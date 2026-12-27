// =============================================================================
// File: stream_kernels.rs
// Description: The Metal Stream program's own kernels (`stream.metal`, TF-P02-140 phase 3, slices 3 and 4), compiled
//              after the kernel set's source and dispatched through one checked constructor each: the gated residual's
//              norm, write and mix, the routed block's route, order, grouped expert products and combine, the QSA
//              indexer's prep, ring, scores and selection, the attention over the selected blocks, and the n-gram
//              layer's gate, convolution and history.
// Example: let stream = StreamKernels::compile(&device)?; device.run(&[stream.route(shape, x, router, gate, ids, w, g)?])?
// =============================================================================

//! **What the program reuses and what is its own.** The products between these kernels are the kernel set's (the
//! `[down | inject]`, `up`, shared expert and mixer products over the plan's planes), and so are the Gated DeltaNet's
//! (`causal_conv_silu_f32`, `l2_norm_f32`, `gated_delta_*` with the plan's [`crate::shape::ValueHeadOrder`]) and its
//! sigmoid output gate (`rms_norm_f32` over each value head, then `sigmoid_gate_f32` of `z`, the same operations the
//! attention's gate runs). What no Metal kernel computed before is here: the stream's grouped norm and its write, the
//! low-rank mix, the router rule, the slot order, the expert products over a work list and the combine (slice 3); the
//! indexer, the attention over the blocks it selects and the n-gram layer (slice 4). Around those the pass reuses the
//! kernel set's: the index, key/value, query and n-gram products, the attention's head norms and rotary,
//! `kv_append_paged_f16` into the hybrid's paged half pool, and `sigmoid_gate_f32` after the attention.
//!
//! **A row's bits are its own** (`stream.metal`'s header): every constructor sizes its grid by the pass's rows and the
//! model's shape alone, and each kernel's sums run in an order no other row of the pass can move.

use crate::device::{
    KernelInput, KernelOutput, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch,
    MetalPipeline, STREAM_MOST_PLACES,
};
use crate::error::MetalError;
use crate::shape::BlockFormat;
use crate::stream_pass_shape::{
    MASKED_ATTENTION_THREADS, MASKED_COMBINE_THREADS, MaskedAttentionShape, NgramShape,
    QSA_LANE_BLOCK_BYTES, QSA_PREP_THREADS, QSA_SCORE_ROWS, QSA_SCORE_THREADS, QSA_SELECT_THREADS,
    QSA_TURNS, QsaShape, StreamRows,
};
use crate::stream_shape::{
    EXPERT_FORMATS, EXPERT_SIMD_GROUPS, ExpertStack, ROUTE_MOST_TOP_K, ROUTE_THREADS, ROUTE_TILE,
    ROUTE_TILE_THREADS, RoutedShape, STREAM_ELEMENT_THREADS, STREAM_NORM_THREADS, StreamReadShape,
    affine_expert_index, expert_format_index,
};
use tenta_schedule::qsa::{INDEX_HEADS, INDEX_WIDTH};

/// The Stream program's own kernels, compiled after [`crate::kernels::KERNEL_SOURCE`] (whose block decoders they read).
pub(crate) const STREAM_SOURCE: &str = include_str!("stream.metal");

/// The expert products over the codes on the matrix units, compiled after [`STREAM_SOURCE`] on a device whose matrix units
/// take operands laid out by hand.
const STREAM_CODES_SOURCE: &str = include_str!("stream_codes.metal");

/// **The road of the expert products of a pass that is neither a prompt chunk nor a lone decode row.** Each launch binds the same buffers on either;
/// the activated rows between the gate and up product and the down product are the road's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertRoad {
    /// The SIMD groups' `f32` products (`stream_expert_*_affine` and the joined launches that fold as they do), activated
    /// rows in `f32`.
    Lanes,
    /// The matrix units over the codes (`stream_codes.metal`), one order for every pass size, activated rows in half
    /// (ADR-0050 amendment of 2026-12-27). Only where [`StreamKernels::codes_serve`] says so.
    Codes,
}

/// `CODES_SPLIT` and `CODES_ROUTED_COLUMNS` in `stream_codes.metal`: the SIMD groups that split a tile's
/// steps, and the activated columns a threadgroup of a one-row route answers; and the activated columns and the down rows of
/// a tile.
const CODES_SPLIT: usize = 2;
const CODES_ROUTED_COLUMNS: usize = ROUTE_THREADS / (SIMD_WIDTH * CODES_SPLIT) * CODES_COLUMNS;
const CODES_COLUMNS: usize = 16;
const CODES_DOWN_ROWS: usize = 32;

/// The launches of the expert products over the codes ([`ExpertRoad::Codes`]), named as their twins of
/// [`StreamKernels`]: one an MLX affine width and group in [`affine_expert_index`]'s order.
struct StreamCodes {
    gate_up: ByHeader,
    down: ByHeader,
    route_gate_up_one_row: ByHeader,
    down_combine_one_row: ByHeader,
}

use crate::kernels::ByHeader;

const SIMD_WIDTH: usize = 32;

/// The experts a row and the hidden width of [`StreamKernels::combine_write_norm`] (`STREAM_COMBINE_EXPERTS`,
/// `STREAM_NORM_HELD * STREAM_NORM_THREADS`).
const COMBINE_WRITE_EXPERTS: usize = 8;
const NORM_HELD_HIDDEN: usize = 8 * STREAM_NORM_THREADS;

#[cfg(test)]
thread_local! {
    /// A test's word that the attention runs the kernel of any head width, to hold the one for heads of 256 to it.
    pub(crate) static ANY_WIDTH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn any_width_asked() -> bool {
    #[cfg(test)]
    {
        ANY_WIDTH.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// **The compiled kernels.**
/// [`StreamKernels`]'s bf16 road (its `bf16` field).
struct StreamBf16 {
    norm: MetalPipeline,
    write_norm: MetalPipeline,
    mix_scalars: MetalPipeline,
    combine: MetalPipeline,
    norm_gate: MetalPipeline,
    qsa_prep: MetalPipeline,
    qsa_ring: MetalPipeline,
    ngram_gate: MetalPipeline,
    ngram_conv: MetalPipeline,
}

pub(crate) struct StreamKernels {
    /// The bf16 activation road's kernels (ADR-0050 amendment of 2026-12-13): each its `f32` stem over bf16 rows.
    bf16: StreamBf16,
    norm: MetalPipeline,
    norm_half: MetalPipeline,
    write_norm: MetalPipeline,
    write_norm_half: MetalPipeline,
    norm_inverse: MetalPipeline,
    write_norm_inverse: MetalPipeline,
    mix_scalars: MetalPipeline,
    mix_scalars_half: MetalPipeline,
    mix_read: MetalPipeline,
    mix_read_bf16: MetalPipeline,
    mix_read_f16: MetalPipeline,
    route_logits: MetalPipeline,
    /// [`Self::route_logits`] over a router the release stores as `bf16`.
    route_logits_bf16r: MetalPipeline,
    /// A prompt chunk's router logits on the matrix units (the delta rule).
    route_logits_prompt: MetalPipeline,
    /// The prompt's router logits over a router the release stores as `bf16`.
    route_logits_prompt_bf16r: MetalPipeline,
    route: MetalPipeline,
    order: MetalPipeline,
    /// Each block's expert counts for a slot order of several blocks.
    order_count: MetalPipeline,
    /// A pass of one row's route and slot order in one launch.
    route_order_one_row: MetalPipeline,
    combine: MetalPipeline,
    /// The combine, the write and the next read's norm in one launch ([`StreamKernels::combine_write_norm`]).
    combine_write_norm: MetalPipeline,
    /// One a format of [`EXPERT_FORMATS`], in its order.
    gate_up: Vec<MetalPipeline>,
    down: Vec<MetalPipeline>,
    /// One an MLX affine width and group, in [`affine_expert_index`]'s order (a prompt chunk's run on the matrix units,
    /// [`crate::kernels::KernelSet::expert_gate_up_prompt`]).
    affine_gate_up: ByHeader,
    affine_down: ByHeader,
    qsa_prep: MetalPipeline,
    qsa_ring: MetalPipeline,
    qsa_scores: MetalPipeline,
    qsa_select: MetalPipeline,
    masked_attention: MetalPipeline,
    /// [`Self::masked_attention`] for heads of 256 (`stream_masked_attention_w256_f16`), the same words.
    masked_attention_w256: MetalPipeline,
    masked_combine: MetalPipeline,
    ngram_gate: MetalPipeline,
    ngram_conv: MetalPipeline,
    ngram_keep: MetalPipeline,
    /// The Gated DeltaNet's output norm and sigmoid gate in one launch.
    norm_gate: MetalPipeline,
    norm_gate_half: MetalPipeline,
    /// A lone decode row's dense products, one an MLX affine width and group in [`affine_expert_index`]'s order: up to
    /// four planes over one input in one launch, and the shared expert's gate and up with its activation; `None` where
    /// the pipeline cannot run its [`LONE_ROWS_THREADS`] or [`LONE_GATED_THREADS`] (each product runs alone).
    lone_rows: ByHeader,
    lone_gated: ByHeader,
    /// A lone decode row's recurrent mixer in two launches: its four products with the convolution of the first (one an
    /// MLX affine width and group, `None` where the pipeline cannot run its [`LONE_ROWS_THREADS`]), then the L2 norms,
    /// the delta rule, the output norm and gate (`None` where the pipeline cannot run its [`GDN_STEP_THREADS`]).
    lone_rows_conv: ByHeader,
    /// The step over a half state (`stream_gdn_step_h16`) and over a `f32` one (`stream_gdn_step_f32`).
    gdn_step_h16: Option<MetalPipeline>,
    gdn_step_f32: Option<MetalPipeline>,
    /// A lone decode row's gated residual read in two launches split by branch (the ADR-0050 amendment of 2026-12-12),
    /// one an MLX affine width and group in [`affine_expert_index`]'s order: the write, the norm and the `[down | inject]`
    /// product's branch sums, then the mix, the `up` product and the mixed read; `None` where the pipeline cannot run its
    /// [`READ_THREADS`] (the read runs in its five launches).
    read_down: ByHeader,
    read_up: ByHeader,
    /// A pass of one row's routed block in fewer launches, one an MLX affine width and group in
    /// [`affine_expert_index`]'s order: the route with the routed gate and up products, and the routed down products
    /// with the combine; `None` where the pipeline cannot run its [`ONE_ROW_GATE_UP_THREADS`] (the block runs its
    /// launches one by one).
    route_gate_up_one_row: ByHeader,
    down_combine_one_row: ByHeader,
    /// **A lone decode row's routed block in MLX's `qmv` order** (the ADR-0050 amendment of 2026-12-12, decision 3):
    /// the router's logits, then the route with the routed and the shared gate and up products, then the routed and the
    /// shared down products with the combine; the last two one a pair of [`LONE_ROUTED_PAIRS`] in its order, built for
    /// the routed planes' header (`None` where the first cannot run its [`LONE_ROUTED_THREADS`]).
    lone_route_logits: MetalPipeline,
    /// [`Self::lone_route_logits`] over a router the release stores as `bf16`.
    lone_route_logits_bf16r: MetalPipeline,
    attn_prep: MetalPipeline,
    lone_route_gate_up: ByHeader,
    lone_down_combine: ByHeader,
    /// The expert products over the codes; `None` on a device whose matrix units take no operands laid out by hand.
    codes: Option<StreamCodes>,
    /// **A decode step's seats in one launch** (the seats forms, [`crate::device::MetalBinding::Places`]): each the
    /// per-run kernel's own body over every run of the step, a run's ring, window or state its own record.
    seats: StreamSeats,
}

/// The seats forms of a decode step's per-run kernels, and whether their places can be bound.
struct StreamSeats {
    /// Whether a buffer of this device answers a device address (Metal 3), so a table of places can be bound.
    addresses: bool,
    qsa_prep: MetalPipeline,
    qsa_ring: MetalPipeline,
    kv_append: MetalPipeline,
    prework: MetalPipeline,
    delta_h16: MetalPipeline,
    delta_f32: MetalPipeline,
}

/// The threads of a threadgroup of `stream_read_down_by_branch_affine` and `stream_read_up_by_branch_affine`.
const READ_THREADS: usize = STREAM_NORM_THREADS;

/// `READ_MOST_BRANCHES` and `READ_MOST_RANK` in `stream.metal`: the threadgroup arrays' bounds, the rank the served
/// model's (Qwen4-35B-A3B's 256: the up's arrays sized past it kept fewer threadgroups on a core).
const READ_MOST_BRANCHES: usize = 4;
const READ_MOST_RANK: usize = 256;

/// `READ_BRANCH_ROWS`, `READ_BRANCH_COLUMNS` and `READ_BRANCH_MOST_HIDDEN` in `stream.metal`: the `[down | inject]` rows
/// a threadgroup of the read split by branch answers (a SIMD group each), the stream columns of every branch a
/// threadgroup of its second launch answers, and the widest branch its threadgroup holds normed.
const READ_BRANCH_ROWS: usize = 8;
const READ_BRANCH_COLUMNS: usize = 8;
const READ_BRANCH_MOST_HIDDEN: usize = 4_096;

/// `ATTN_PREP_THREADS` and `ATTN_PREP_MOST_WIDTH` in `stream.metal`: `rms_norm_f32`'s threads
/// ([`crate::kernels::RMS_NORM_THREADS`]) and the widest head a threadgroup holds.
const ATTN_PREP_THREADS: usize = crate::kernels::RMS_NORM_THREADS;
const ATTN_PREP_MOST_WIDTH: usize = 512;

/// Tests: what the process's first [`StreamKernels::compile`] took on the device ([`StreamKernels::first_compile_held`]).
#[cfg(test)]
static FIRST_COMPILE_HELD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// `LONE_QMV_ROWS` in `stream.metal`: the rows a SIMD group of `stream_lone_rows_affine` (and of its convolved form)
/// answers in the `qmv` order.
const LONE_QMV_ROWS: usize = 4;
/// The threads of a threadgroup of `stream_lone_rows_affine`: a 32-row group over SIMD groups of [`LONE_QMV_ROWS`] rows.
const LONE_ROWS_THREADS: usize = 32 / LONE_QMV_ROWS * SIMD_WIDTH;
/// `GDN_STEP_THREADS` in `stream.metal`: a value head's four 32-column blocks of eight parts.
const GDN_STEP_THREADS: usize = 1_024;
/// **The taps a lone decode row's convolution takes** ([`StreamKernels::lone_rows_conv`]): the rule of
/// [`crate::shape::ConvShape`], the five launches' `causal_conv_silu_f32`, so the one launch refuses what they refuse
/// (one tap, no history; past `CONV_MAX_KERNEL`, the kernel's window, [`crate::shape::MAX_CONV_KERNEL`]).
const CONV_TAPS: std::ops::RangeInclusive<u32> = 2..=crate::shape::MAX_CONV_KERNEL;

/// The threads of a threadgroup of `stream_lone_gated_affine`: [`LONE_SPLIT`] SIMD groups for each of the two planes.
const LONE_GATED_THREADS: usize = 2 * LONE_SPLIT * SIMD_WIDTH;

/// The threads of a threadgroup of a lone decode row's joined expert products: `EXPERT_AFFINE_SPLIT` (eight) SIMD groups
/// for each of the two planes.
const ONE_ROW_GATE_UP_THREADS: usize = 2 * 8 * SIMD_WIDTH;

/// Why [`ExpertRoad::Codes`] is refused on a device without it.
const NO_CODES: &str = "matrix units that take no operands laid out by hand";

/// `stack`'s pipeline of an affine family.
fn affine_pipeline(stack: ExpertStack, family: &ByHeader) -> Option<&MetalPipeline> {
    let BlockFormat::Affine(setting) = stack.format else {
        return None;
    };
    affine_expert_index(setting.bits(), setting.group()).and_then(|index| family.of(index, setting))
}

/// **An affine family `stream_<stem>_b<bits>_g<group>`** in [`affine_expert_index`]'s order, each built for the headers
/// its group keeps ([`ByHeader`]); with `threads`, a pipeline is kept only where it runs the threads its kernel is
/// written for: a device whose compiled pipeline takes fewer (a kernel's registers decide its most) runs the products
/// those kernels join one by one, decided once here, never refused at a pass.
fn affine_family(
    device: &MetalDevice,
    library: &crate::device::MetalLibrary,
    stem: &str,
    threads: Option<usize>,
) -> Result<ByHeader, MetalError> {
    let family = ByHeader::build(
        device,
        library,
        tenta_execution_artifact::AFFINE_BITS
            .iter()
            .flat_map(|bits| {
                tenta_execution_artifact::AFFINE_GROUPS
                    .iter()
                    .map(move |group| (format!("stream_{stem}_b{bits}_g{group}"), Some(*group)))
            }),
    )?;
    Ok(match threads {
        Some(threads) => family.written_for(threads),
        None => family,
    })
}

/// **A lone decode row's plane** for [`StreamKernels::lone_rows`] and its kin: an MLX affine plane of 32-row groups
/// (`group_shift` 5), `rows` over `columns`, the columns whole 128-wide steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LonePlane {
    pub(crate) setting: tenta_execution_artifact::AffineResident,
    pub(crate) rows: u32,
    pub(crate) columns: u32,
}

/// **The bytes of the places a lone decode row's two-launch read takes** ([`StreamKernels::read_serves`]): the branch
/// sums' (`branches` rows of the down plane's whole 32-row groups), the inverses' (`branches` words) and the smaller of
/// the two places the reads' scalars alternate between (a layer read's `branches` words read, `injects` words written).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReadRoom {
    pub(crate) partials: usize,
    pub(crate) inverses: usize,
    pub(crate) scalars: usize,
}

/// The partial sums a lone row's product meets in group order (`LONE_SPLIT` in `stream.metal`, the oracle's
/// [`crate::kernels::LONE_AFFINE_SPLIT`]).
pub(crate) const LONE_SPLIT: usize = 8;

/// `LONE_LOGIT_GROUPS`, `LONE_ROUTED_THREADS`, `LONE_ROUTED_ROWS` and `LONE_DOWN_ROWS` in `stream.metal`: the logit rows a
/// threadgroup of `stream_lone_route_logits_f32` answers (a SIMD group each), the threads of a threadgroup of
/// `stream_lone_route_gate_up_affine` (the route's [`ROUTE_THREADS`]), the activated rows each of its SIMD groups answers,
/// and the output rows a threadgroup of `stream_lone_down_combine_affine` answers.
const LONE_LOGIT_GROUPS: usize = 4;
const LONE_ROUTED_THREADS: usize = ROUTE_THREADS;
const LONE_ROUTED_ROWS: usize = 2;
const LONE_DOWN_ROWS: usize = 2;
/// The activated rows a threadgroup of `stream_lone_route_gate_up_affine` answers.
const LONE_ROUTED_TILE: usize = LONE_ROUTED_THREADS / SIMD_WIDTH * LONE_ROUTED_ROWS;

/// **The pairs of settings a lone decode row's routed block runs in MLX's `qmv` order** (`stream.metal`'s
/// `STREAM_LONE_ROUTED_INSTANCE` list, in its order): the routed experts' `(bits, group)`, then the shared expert's. The
/// release's pair (Qwen4-35B-A3B: 4-bit experts at group 64 beside an 8-bit shared expert at group 128) first, then pairs
/// that hold every other width and group to the definition; a model of another pair runs the one-row launches.
pub(crate) const LONE_ROUTED_PAIRS: [((u32, usize), (u32, usize)); 6] = [
    ((4, 64), (8, 128)),
    ((8, 32), (4, 32)),
    ((3, 128), (6, 64)),
    ((5, 32), (2, 128)),
    ((6, 64), (5, 32)),
    ((2, 128), (3, 64)),
];

impl LonePlane {
    fn refused(self, reason: &str) -> MetalError {
        MetalError::InvalidShape {
            kernel: "stream_lone_rows_affine",
            reason: format!("{self:?}: {reason}"),
        }
    }

    fn steps(self) -> Result<u32, MetalError> {
        if self.columns == 0 || !self.columns.is_multiple_of(128) || self.rows == 0 {
            return Err(self.refused("no whole 128-wide steps, or no rows"));
        }
        Ok(self.columns / 128)
    }

    /// The plane's bytes: whole 32-row groups of `steps` steps.
    pub(crate) fn weight_bytes(self) -> usize {
        (self.rows as usize).div_ceil(32)
            * 32
            * (self.columns as usize / 128)
            * self.setting.step_bytes()
    }

    fn groups(self) -> u32 {
        self.rows.div_ceil(32)
    }

    fn index(self, pipelines: &ByHeader) -> Result<&MetalPipeline, MetalError> {
        affine_expert_index(self.setting.bits(), self.setting.group())
            .and_then(|index| pipelines.of(index, self.setting))
            .ok_or_else(|| {
                self.refused("no lone-row product of this width and group runs on this device")
            })
    }

    /// `[columns, steps, planes, rows[4], first[5], header]` of `planes`, which share this plane's setting and columns.
    fn words(planes: &[Self]) -> Result<(Vec<u8>, u32), MetalError> {
        let first = planes.first().ok_or_else(|| MetalError::InvalidShape {
            kernel: "stream_lone_rows_affine",
            reason: "no plane".to_owned(),
        })?;
        let steps = first.steps()?;
        if planes.len() > 4
            || planes.iter().any(|plane| {
                plane.setting != first.setting || plane.columns != first.columns || plane.rows == 0
            })
        {
            return Err(
                first.refused("more than four planes, or planes of another setting or input")
            );
        }
        let mut fields = vec![first.columns, steps, planes.len() as u32];
        let mut rows = [0_u32; 4];
        let mut starts = [0_u32; 5];
        let mut at = 0_u32;
        for (index, plane) in planes.iter().enumerate() {
            rows[index] = plane.rows;
            starts[index] = at;
            at += plane.groups();
        }
        for start in starts.iter_mut().skip(planes.len()) {
            *start = at;
        }
        fields.extend(rows);
        fields.extend(starts);
        fields.push(crate::kernels::affine_header(first.setting));
        Ok((crate::stream_shape::words(&fields), at))
    }
}

fn at_least(argument: &'static str, actual: usize, needed: usize) -> Result<(), MetalError> {
    if actual < needed {
        return Err(MetalError::BufferTooSmall {
            argument,
            needed,
            actual,
        });
    }
    Ok(())
}

/// A kernel written for exactly `threads` threads a threadgroup, refused where its pipeline cannot run that many.
fn fixed_threads(pipeline: &MetalPipeline, threads: usize) -> Result<usize, MetalError> {
    let maximum = pipeline.max_threads_per_threadgroup();
    if threads > maximum {
        return Err(MetalError::InvalidThreadgroup {
            requested: threads,
            maximum,
        });
    }
    Ok(threads)
}

/// **The rows buffer holds `rows`' words**: the kernels read the rows the host checked, never others.
/// The little-endian bytes of `fields`, a kernel's parameter block.
fn words(fields: &[u32]) -> Vec<u8> {
    fields
        .iter()
        .flat_map(|field| field.to_le_bytes())
        .collect()
}

/// **A table of places, each at least `bytes`** ([`MetalBinding::places`]): refused where one is shorter, or the table
/// cannot be bound (more places than a table holds, or no device addresses).
fn places_of<'a>(
    kernel: &'static str,
    places: Vec<&'a mut MetalBuffer>,
    bytes: usize,
) -> Result<MetalBinding<'a>, MetalError> {
    if places.iter().any(|place| place.byte_len() < bytes) {
        return Err(MetalError::InvalidShape {
            kernel,
            reason: format!("a place shorter than {bytes} bytes"),
        });
    }
    MetalBinding::places(places, STREAM_MOST_PLACES).ok_or_else(|| MetalError::InvalidShape {
        kernel,
        reason: "a table of places this device cannot bind".to_owned(),
    })
}

/// [`places_of`] for a pass's rows: a place a run, each run's record its index in the pass.
fn seat_places<'a>(
    kernel: &'static str,
    rows: &StreamRows,
    places: Vec<&'a mut MetalBuffer>,
    bytes: usize,
) -> Result<MetalBinding<'a>, MetalError> {
    if rows.runs().len() != places.len()
        || rows
            .runs()
            .iter()
            .enumerate()
            .any(|(index, run)| run.record as usize != index)
    {
        return Err(MetalError::InvalidShape {
            kernel,
            reason: "a place a run, each run's record its index".to_owned(),
        });
    }
    places_of(kernel, places, bytes)
}

fn held_rows(kernel: &'static str, rows: &StreamRows, bytes: &[u8]) -> Result<(), MetalError> {
    let words = rows.bytes();
    if bytes.get(..words.len()) != Some(&words[..]) {
        return Err(MetalError::InvalidShape {
            kernel,
            reason: "the rows buffer does not hold the pass's rows".to_owned(),
        });
    }
    Ok(())
}

/// One element a thread, `STREAM_ELEMENT_THREADS` a threadgroup.
/// **The n-gram convolution's rows are whole fours** (`stream_ngram_conv_*`, a thread four values of a row).
fn conv_fours(kernel: &'static str, width: usize) -> Result<(), MetalError> {
    if width.is_multiple_of(4) {
        Ok(())
    } else {
        Err(MetalError::InvalidShape {
            kernel,
            reason: format!("a stream row of {width} values is not whole fours"),
        })
    }
}

fn element_groups(pipeline: &MetalPipeline, elements: usize) -> ([usize; 3], [usize; 3]) {
    let threads = STREAM_ELEMENT_THREADS.min(pipeline.max_threads_per_threadgroup());
    ([elements.div_ceil(threads).max(1), 1, 1], [threads, 1, 1])
}

/// **The pipeline of an expert product over `stack`** and its threads: a block format's four SIMD groups, an MLX affine
/// width and group's `min(8, steps)` over `columns`.
fn stack_pipeline<'a>(
    (blocks, affine): (&'a [MetalPipeline], &'a ByHeader),
    stack: ExpertStack,
    columns: usize,
) -> Result<(&'a MetalPipeline, usize), MetalError> {
    let refused = || MetalError::InvalidShape {
        kernel: "stream_expert_gate_up",
        reason: format!("no expert product reads {:?}", stack.format),
    };
    let pipeline = match stack.format {
        BlockFormat::Affine(setting) => {
            let pipeline = affine_expert_index(setting.bits(), setting.group())
                .and_then(|index| affine.of(index, setting))
                .ok_or_else(refused)?;
            let threads = ExpertStack::affine_split(columns) * SIMD_WIDTH;
            return Ok((pipeline, fixed_threads(pipeline, threads)?));
        }
        format => expert_format_index(format)
            .and_then(|index| blocks.get(index))
            .ok_or_else(refused)?,
    };
    Ok((
        pipeline,
        fixed_threads(pipeline, EXPERT_SIMD_GROUPS * SIMD_WIDTH)?,
    ))
}

impl StreamKernels {
    /// Compiles [`STREAM_SOURCE`] after the kernel set's source and builds every pipeline.
    ///
    /// # Errors
    ///
    /// The compiler's refusal, a missing function, or a pipeline of another SIMD width.
    pub(crate) fn compile(device: &MetalDevice, hand_layout: bool) -> Result<Self, MetalError> {
        #[cfg(test)]
        let before = device.device_allocated_bytes();
        let library = device.compile(&if hand_layout {
            format!(
                "{}\n{}\n{STREAM_SOURCE}\n{STREAM_CODES_SOURCE}",
                crate::kernels::KERNEL_SOURCE,
                crate::kernels::MATRIX_OPERATION_SOURCE
            )
        } else {
            format!("{}\n{STREAM_SOURCE}", crate::kernels::KERNEL_SOURCE)
        })?;
        let pipeline = |name: &str| device.pipeline(&library, name);
        let mut gate_up = Vec::with_capacity(EXPERT_FORMATS.len());
        let mut down = Vec::with_capacity(EXPERT_FORMATS.len());
        for name in EXPERT_FORMATS {
            gate_up.push(pipeline(&format!("stream_expert_gate_up_{name}"))?);
            down.push(pipeline(&format!("stream_expert_down_{name}"))?);
        }
        let affine_gate_up = affine_family(device, &library, "expert_gate_up_affine", None)?;
        let affine_down = affine_family(device, &library, "expert_down_affine", None)?;
        let lone_rows = affine_family(
            device,
            &library,
            "lone_rows_affine",
            Some(LONE_ROWS_THREADS),
        )?;
        let lone_gated = affine_family(
            device,
            &library,
            "lone_gated_affine",
            Some(LONE_GATED_THREADS),
        )?;
        let lone_rows_conv = affine_family(
            device,
            &library,
            "lone_rows_conv_affine",
            Some(LONE_ROWS_THREADS),
        )?;
        let gdn_step = |name: &str| -> Result<Option<MetalPipeline>, MetalError> {
            let step = pipeline(name)?;
            Ok((step.max_threads_per_threadgroup() >= GDN_STEP_THREADS).then_some(step))
        };
        let gdn_step_h16 = gdn_step("stream_gdn_step_h16")?;
        let gdn_step_f32 = gdn_step("stream_gdn_step_f32")?;
        let read_down = affine_family(
            device,
            &library,
            "read_down_by_branch_affine",
            Some(READ_THREADS),
        )?;
        let read_up = affine_family(
            device,
            &library,
            "read_up_by_branch_affine",
            Some(READ_THREADS),
        )?;
        let route_gate_up_one_row = affine_family(
            device,
            &library,
            "route_gate_up_one_row_affine",
            Some(ONE_ROW_GATE_UP_THREADS),
        )?;
        let down_combine_one_row = affine_family(
            device,
            &library,
            "down_combine_one_row_affine",
            Some(ONE_ROW_GATE_UP_THREADS),
        )?;
        let lone_routed = |stem: &str| {
            ByHeader::build(
                device,
                &library,
                LONE_ROUTED_PAIRS
                    .iter()
                    .map(|((bits, group), (shared_bits, shared_group))| {
                        (
                            format!(
                                "stream_lone_{stem}_affine_b{bits}_g{group}_s{shared_bits}_g{shared_group}"
                            ),
                            Some(*group),
                        )
                    }),
            )
        };
        let lone_route_gate_up = lone_routed("route_gate_up")?.written_for(LONE_ROUTED_THREADS);
        let lone_down_combine = lone_routed("down_combine")?;
        let codes = if hand_layout {
            let family = |stem: &str, threads| affine_family(device, &library, stem, Some(threads));
            Some(StreamCodes {
                gate_up: family("codes_gate_up_affine", CODES_SPLIT * SIMD_WIDTH)?,
                down: family("codes_down_affine", CODES_SPLIT * SIMD_WIDTH)?,
                route_gate_up_one_row: family("codes_route_gate_up_one_row_affine", ROUTE_THREADS)?,
                down_combine_one_row: family(
                    "codes_down_combine_one_row_affine",
                    ROUTE_MOST_TOP_K.min(8) * CODES_SPLIT * SIMD_WIDTH,
                )?,
            })
        } else {
            None
        };
        // **The seats forms' probe**: a buffer that cannot be allocated is an error of the compile; only a device
        // with no device addresses (no Metal 3) runs every seat's launches of its own
        let mut probe = device.allocate(4)?;
        let kernels = Self {
            bf16: StreamBf16 {
                norm: pipeline("stream_norm_bf16")?,
                write_norm: pipeline("stream_write_norm_bf16")?,
                mix_scalars: pipeline("stream_mix_scalars_bf16")?,
                combine: pipeline("stream_combine_bf16")?,
                norm_gate: pipeline("stream_norm_gate_bf16")?,
                qsa_prep: pipeline("stream_qsa_prep_bf16")?,
                qsa_ring: pipeline("stream_qsa_ring_bf16")?,
                ngram_gate: pipeline("stream_ngram_gate_bf16")?,
                ngram_conv: pipeline("stream_ngram_conv_bf16")?,
            },
            norm: pipeline("stream_norm_f32")?,
            norm_half: pipeline("stream_norm_f16")?,
            write_norm: pipeline("stream_write_norm_f32")?,
            write_norm_half: pipeline("stream_write_norm_f16")?,
            norm_inverse: pipeline("stream_norm_inverse_f16")?,
            write_norm_inverse: pipeline("stream_write_norm_inverse_f16")?,
            mix_scalars: pipeline("stream_mix_scalars_f32")?,
            mix_scalars_half: pipeline("stream_mix_scalars_f16")?,
            mix_read: pipeline("stream_mix_read_f32")?,
            mix_read_bf16: pipeline("stream_mix_read_bf16")?,
            mix_read_f16: pipeline("stream_mix_read_f16")?,
            route_logits: pipeline("stream_route_logits_f32")?,
            route_logits_bf16r: pipeline("stream_route_logits_bf16r")?,
            route_logits_prompt: pipeline("stream_route_logits_prompt_f32")?,
            route_logits_prompt_bf16r: pipeline("stream_route_logits_prompt_bf16r")?,
            route: pipeline("stream_route_f32")?,
            order: pipeline("stream_route_order")?,
            order_count: pipeline("stream_route_order_count")?,
            route_order_one_row: pipeline("stream_route_order_one_row")?,
            combine: pipeline("stream_combine_f32")?,
            combine_write_norm: pipeline("stream_combine_write_norm_f16")?,
            gate_up,
            down,
            affine_gate_up,
            affine_down,
            qsa_prep: pipeline("stream_qsa_prep_f32")?,
            qsa_ring: pipeline("stream_qsa_ring_f32")?,
            qsa_scores: pipeline("stream_qsa_scores_f32")?,
            qsa_select: pipeline("stream_qsa_select_u32")?,
            masked_attention: pipeline("stream_masked_attention_f16")?,
            masked_attention_w256: pipeline("stream_masked_attention_w256_f16")?,
            masked_combine: pipeline("stream_masked_combine_f32")?,
            ngram_gate: pipeline("stream_ngram_gate_f32")?,
            ngram_conv: pipeline("stream_ngram_conv_f32")?,
            ngram_keep: pipeline("stream_ngram_keep_f32")?,
            norm_gate: pipeline("stream_norm_gate_f32")?,
            norm_gate_half: pipeline("stream_norm_gate_f16")?,
            lone_rows,
            lone_gated,
            lone_rows_conv,
            gdn_step_h16,
            gdn_step_f32,
            read_down,
            read_up,
            route_gate_up_one_row,
            down_combine_one_row,
            lone_route_logits: pipeline("stream_lone_route_logits_f32")?,
            lone_route_logits_bf16r: pipeline("stream_lone_route_logits_bf16r")?,
            attn_prep: pipeline("stream_attn_prep_one_row_f32")?,
            lone_route_gate_up,
            lone_down_combine,
            codes,
            seats: StreamSeats {
                addresses: MetalBinding::places(vec![&mut probe], STREAM_MOST_PLACES).is_some(),
                qsa_prep: pipeline("stream_qsa_prep_seats_f32")?,
                qsa_ring: pipeline("stream_qsa_ring_seats_f32")?,
                kv_append: pipeline("stream_kv_append_rows_f16")?,
                prework: pipeline("gdn_prework_seats_f32")?,
                delta_h16: pipeline("gated_delta_w128_h16_parts_seats")?,
                delta_f32: pipeline("gated_delta_w128_f32_parts_seats")?,
            },
        };
        drop(probe);
        #[cfg(test)]
        FIRST_COMPILE_HELD.get_or_init(|| device.device_allocated_bytes().saturating_sub(before));
        Ok(kernels)
    }

    /// Tests: what the process's first [`Self::compile`] took on the device, `None` before it. That is the kernels'
    /// code, which Metal keeps for the process: a later compile of the same source takes nothing, so an engine test that
    /// reads the device's holding around its engine counts this figure where an earlier compile already took it.
    #[cfg(test)]
    pub(crate) fn first_compile_held() -> Option<usize> {
        FIRST_COMPILE_HELD.get().copied()
    }

    /// **Whether the seats forms run here** (a table of places can be bound: Metal 3's device addresses).
    pub(crate) const fn seats_bind(&self) -> bool {
        self.seats.addresses
    }

    /// **[`Self::qsa_prep`] over several seats' runs in one launch** (`stream_qsa_prep_seats_f32`): the rows of `rows`
    /// a pass's (each run's record its run index, its table word its seat's row of `table`), run `r`'s ring `rings[r]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_prep_seats<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        turns: impl KernelInput<'a>,
        gains: [impl KernelInput<'a>; 2],
        rings: Vec<&'a mut MetalBuffer>,
        table: impl KernelInput<'a>,
        queries: impl KernelOutput<'a>,
        index_keys: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_qsa_prep_seats_f32";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        let count = rows.rows();
        at_least(
            "projected",
            projected.byte_len(),
            count * shape.projected_stride() * 4,
        )?;
        at_least("turns", turns.byte_len(), count * QSA_TURNS * 4)?;
        let [query_gain, key_gain] = gains;
        at_least("query_gain", query_gain.byte_len(), INDEX_WIDTH * 4)?;
        at_least("key_gain", key_gain.byte_len(), INDEX_WIDTH * 4)?;
        let rings = seat_places(k, rows, rings, shape.ring_stride() * 4)?;
        at_least(
            "queries",
            queries.byte_len(),
            count * INDEX_HEADS * INDEX_WIDTH * 4,
        )?;
        rows.hold_table(
            k,
            table.host_bytes(),
            index_keys.byte_len() / QSA_LANE_BLOCK_BYTES,
        )?;
        let pipeline = &self.seats.qsa_prep;
        let threads = fixed_threads(pipeline, QSA_PREP_THREADS)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                turns.bind(),
                query_gain.bind(),
                key_gain.bind(),
                rings,
                table.bind(),
                queries.bind(),
                index_keys.bind(),
                MetalBinding::Inline(shape.prep_words(rows)),
            ],
            [count, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **[`Self::qsa_ring`] over several seats' runs in one launch** (`stream_qsa_ring_seats_f32`), run `r`'s ring
    /// `rings[r]`.
    pub(crate) fn qsa_ring_seats<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        rings: Vec<&'a mut MetalBuffer>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_qsa_ring_seats_f32";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        at_least(
            "projected",
            projected.byte_len(),
            rows.rows() * shape.projected_stride() * 4,
        )?;
        let rings = seat_places(k, rows, rings, shape.ring_stride() * 4)?;
        let (groups, threads) = element_groups(&self.seats.qsa_ring, rows.rows() * INDEX_WIDTH);
        Ok(MetalDispatch::checked(
            &self.seats.qsa_ring,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                rings,
                MetalBinding::Inline(shape.ring_words(rows)),
            ],
            groups,
            threads,
        ))
    }

    /// **Every row's key and value into the paged half cache in one launch** (`stream_kv_append_rows_f16`, the bits
    /// of `kv_append_paged_f16` of each run's keys and values): `row_elements` values a row of `keys` and `values`, at
    /// each row's position in its seat's row of `table`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn kv_append_rows<'a>(
        &'a self,
        paging: crate::shape::KvPaging,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        (keys, values): (impl KernelInput<'a>, impl KernelInput<'a>),
        table: impl KernelInput<'a>,
        (key_cache, value_cache): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_kv_append_rows_f16";
        let row_elements = paging.row_elements() as usize;
        if !matches!(paging.format(), crate::shape::KvCacheFormat::Half)
            || u64::from(paging.block_positions()) != crate::placement::METAL_BLOCK_POSITIONS
            || !row_elements.is_multiple_of(8)
        {
            return Err(MetalError::InvalidShape {
                kernel: k,
                reason: "a half cache of the pool's blocks, its rows whole eights".to_owned(),
            });
        }
        held_rows(k, rows, rows_buffer.host_bytes())?;
        let count = rows.rows();
        at_least("keys", keys.byte_len(), count * row_elements * 4)?;
        at_least("values", values.byte_len(), count * row_elements * 4)?;
        at_least("key_cache", key_cache.byte_len(), paging.key_cache_bytes())?;
        at_least(
            "value_cache",
            value_cache.byte_len(),
            paging.value_cache_bytes(),
        )?;
        rows.hold_table(k, table.host_bytes(), paging.blocks() as usize)?;
        let (groups, threads) = element_groups(
            &self.seats.kv_append,
            (2 * count * row_elements).div_ceil(8),
        );
        Ok(MetalDispatch::checked(
            &self.seats.kv_append,
            vec![
                keys.bind(),
                values.bind(),
                table.bind(),
                rows_buffer.bind(),
                key_cache.bind(),
                value_cache.bind(),
                MetalBinding::Inline(words(&[count as u32, row_elements as u32])),
            ],
            groups,
            threads,
        ))
    }

    /// **Whether [`Self::attn_prep_one_row`] takes these heads**: a half cache whose rows are the key heads', heads of at
    /// most `ATTN_PREP_MOST_WIDTH` values, at most half of them turned, and `rms_norm_f32`'s threads in a threadgroup.
    pub(crate) fn attn_prep_serves(
        &self,
        (heads, kv_heads, head_dim, pairs): (u32, u32, u32, u32),
        paging: crate::shape::KvPaging,
    ) -> bool {
        let (h, kv, d, p) = (
            heads as usize,
            kv_heads as usize,
            head_dim as usize,
            pairs as usize,
        );
        matches!(paging.format(), crate::shape::KvCacheFormat::Half)
            && paging.row_elements() as usize == kv * d
            && h > 0
            && kv > 0
            && d > 0
            && d <= ATTN_PREP_MOST_WIDTH
            && 2 * p <= d
            && self.attn_prep.max_threads_per_threadgroup() >= ATTN_PREP_THREADS
    }

    /// **A lone decode row's attention prep in one launch** (`stream_attn_prep_one_row_f32`): the query heads' norm and
    /// rotation into `query`, the key heads' into `key_normed`, and the row's keys and values appended to the half cache
    /// at `position` of `table`, the words [`crate::kernels::KernelSet::rms_norm_f32`] (the query read every
    /// `2 · head_dim` values), [`crate::kernels::KernelSet::rotary_f32`] (split pairs, `table`'s first row) and
    /// [`crate::kernels::KernelSet::kv_append_paged`] write for one row. `head_dim` is a whole eight of at most 512
    /// values, the cache half; anything else is refused by name.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_prep_one_row<'a>(
        &'a self,
        (heads, kv_heads, head_dim, pairs, epsilon): (u32, u32, u32, u32, f32),
        paging: crate::shape::KvPaging,
        position: u32,
        (projection, key, value): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        (query_weight, key_weight, rotary): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        (query, key_normed): (impl KernelOutput<'a>, impl KernelOutput<'a>),
        table: impl KernelInput<'a>,
        (key_cache, value_cache): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_attn_prep_one_row_f32";
        let (h, kv, d, p) = (
            heads as usize,
            kv_heads as usize,
            head_dim as usize,
            pairs as usize,
        );
        if !self.attn_prep_serves((heads, kv_heads, head_dim, pairs), paging) {
            return Err(MetalError::InvalidShape {
                kernel: k,
                reason: format!(
                    "{h} query and {kv} key heads of {d} values, {p} turned pairs: a half cache of the key heads' \
                     rows, heads of at most {ATTN_PREP_MOST_WIDTH} values"
                ),
            });
        }
        let end = position
            .checked_add(1)
            .ok_or_else(|| MetalError::InvalidShape {
                kernel: k,
                reason: format!("position {position} has no next"),
            })?;
        paging.admit_table_from(table.host_bytes(), position, end)?;
        at_least("projection", projection.byte_len(), 2 * h * d * 4)?;
        at_least("key", key.byte_len(), kv * d * 4)?;
        at_least("value", value.byte_len(), kv * d * 4)?;
        at_least("query_weight", query_weight.byte_len(), d * 4)?;
        at_least("key_weight", key_weight.byte_len(), d * 4)?;
        at_least("rotary", rotary.byte_len(), 2 * p * 4)?;
        at_least("query", query.byte_len(), h * d * 4)?;
        at_least("key_normed", key_normed.byte_len(), kv * d * 4)?;
        at_least("key_cache", key_cache.byte_len(), paging.key_cache_bytes())?;
        at_least(
            "value_cache",
            value_cache.byte_len(),
            paging.value_cache_bytes(),
        )?;
        Ok(MetalDispatch::checked(
            &self.attn_prep,
            vec![
                projection.bind(),
                key.bind(),
                value.bind(),
                query_weight.bind(),
                key_weight.bind(),
                rotary.bind(),
                query.bind(),
                key_normed.bind(),
                table.bind(),
                key_cache.bind(),
                value_cache.bind(),
                MetalBinding::Inline(words(&[
                    heads,
                    kv_heads,
                    head_dim,
                    pairs,
                    epsilon.to_bits(),
                    position,
                    paging.block_positions(),
                ])),
            ],
            [h + kv, 1, 1],
            [ATTN_PREP_THREADS, 1, 1],
        ))
    }

    /// **A Gated DeltaNet layer's prework over `runs` seats' runs in one launch** (`gdn_prework_seats_f32`, the bits of
    /// `gdn_prework_f32` of each run): every run of `shape`'s tokens, run `r`'s rows from row `r * tokens` of `input`
    /// and `output`, its window `windows[r]`.
    pub(crate) fn prework_seats<'a>(
        &'a self,
        shape: crate::shape::PreworkShape,
        input: impl KernelInput<'a>,
        weight: impl KernelInput<'a>,
        windows: Vec<&'a mut MetalBuffer>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "gdn_prework_seats_f32";
        let conv = shape.conv();
        let runs = windows.len();
        at_least("input", input.byte_len(), runs * conv.rows_bytes())?;
        at_least("weight", weight.byte_len(), conv.weight_bytes())?;
        at_least("output", output.byte_len(), runs * conv.rows_bytes())?;
        let windows = places_of(k, windows, conv.history_bytes())?;
        let pipeline = &self.seats.prework;
        let threads = fixed_threads(
            pipeline,
            crate::kernels::PREWORK_HEADS_PER_THREADGROUP * SIMD_WIDTH,
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                weight.bind(),
                windows,
                output.bind(),
                MetalBinding::Inline(words(&[
                    conv.tokens(),
                    conv.channels(),
                    conv.kernel(),
                    shape.width(),
                    shape.normed_heads(),
                    shape.epsilon().to_bits(),
                ])),
            ],
            [
                shape
                    .items(crate::kernels::CONV_TOKEN_BLOCK as u32)
                    .div_ceil(crate::kernels::PREWORK_HEADS_PER_THREADGROUP),
                runs,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// **The width-128 delta rule's parts kernel over `runs` seats' runs in one launch**
    /// (`gated_delta_w128_*_parts_seats`, the bits of `gated_delta_w128_*_parts` of each run, `half` the state's word):
    /// every run of `shape`'s tokens, run `r`'s rows from row `r * tokens`, its state `states[r]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_seats<'a>(
        &'a self,
        shape: crate::shape::DeltaShape,
        half: bool,
        (mixed, alpha, beta): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        (dt_bias, decay_scale): (impl KernelInput<'a>, impl KernelInput<'a>),
        states: Vec<&'a mut MetalBuffer>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "gated_delta_w128_parts_seats";
        if shape.width() != 128 || shape.tokens() > crate::kernels::DELTA_PARTS_MOST_TOKENS {
            return Err(MetalError::InvalidShape {
                kernel: k,
                reason: format!(
                    "{} tokens of width {} (the parts kernel's short pass of width 128)",
                    shape.tokens(),
                    shape.width()
                ),
            });
        }
        let runs = states.len();
        at_least("mixed", mixed.byte_len(), runs * shape.mixed_bytes())?;
        at_least("alpha", alpha.byte_len(), runs * shape.gate_bytes())?;
        at_least("beta", beta.byte_len(), runs * shape.gate_bytes())?;
        at_least("dt_bias", dt_bias.byte_len(), shape.head_bytes())?;
        at_least("decay_scale", decay_scale.byte_len(), shape.head_bytes())?;
        at_least("output", output.byte_len(), runs * shape.output_bytes())?;
        let states = places_of(k, states, shape.state_bytes() / if half { 2 } else { 1 })?;
        let pipeline = if half {
            &self.seats.delta_h16
        } else {
            &self.seats.delta_f32
        };
        let threads = fixed_threads(pipeline, crate::kernels::DELTA_LANES * SIMD_WIDTH)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                mixed.bind(),
                alpha.bind(),
                beta.bind(),
                dt_bias.bind(),
                decay_scale.bind(),
                states,
                output.bind(),
                MetalBinding::Inline(words(&[
                    shape.tokens(),
                    shape.key_heads(),
                    shape.value_heads(),
                    shape.width(),
                    shape.query_scale().to_bits(),
                    (128 / SIMD_WIDTH) as u32,
                    u32::from(shape.order() == crate::shape::ValueHeadOrder::Grouped),
                ])),
            ],
            [shape.value_heads() as usize, 128 / SIMD_WIDTH, runs],
            [threads, 1, 1],
        ))
    }

    /// **The Gated DeltaNet's output norm and gate in one launch** (`stream_norm_gate_f32`): `output` the words
    /// [`crate::kernels::KernelSet::rms_norm_f32`] of `input` then [`crate::kernels::KernelSet::sigmoid_gate_f32`] of
    /// `gate` give it, for a gate whose rows lie at the values' own places (`gate_stride` the row's width). With `half`,
    /// each value's rounding to half written there too (`stream_norm_gate_f16`, the bits `f32_to_f16` gives it: the
    /// operand of the output product on the matrix units).
    pub(crate) fn norm_gate<'a>(
        &'a self,
        norm: crate::shape::RmsNormShape,
        gated: crate::shape::GateShape,
        (input, weight, gate): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        output: impl KernelOutput<'a>,
        half: Option<impl KernelOutput<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if gated.gate_stride() != gated.width()
            || norm.input_stride() != norm.columns()
            || u64::from(norm.rows()) * u64::from(norm.columns())
                != u64::from(gated.rows()) * u64::from(gated.width())
        {
            return Err(MetalError::InvalidShape {
                kernel: "stream_norm_gate_f32",
                reason: format!("{norm:?} beside {gated:?}: the gate is not at the values' places"),
            });
        }
        at_least("input", input.byte_len(), norm.input_bytes())?;
        at_least("weight", weight.byte_len(), norm.weight_bytes())?;
        at_least("gate", gate.byte_len(), gated.gate_bytes())?;
        at_least("output", output.byte_len(), norm.matrix_bytes())?;
        let pipeline = if half.is_some() {
            &self.norm_gate_half
        } else {
            &self.norm_gate
        };
        let mut bindings = vec![input.bind(), weight.bind(), gate.bind(), output.bind()];
        if let Some(half) = half {
            at_least("half", half.byte_len(), norm.matrix_bytes() / 2)?;
            bindings.push(half.bind());
        }
        bindings.push(MetalBinding::Inline(crate::stream_shape::words(&[
            norm.columns(),
            norm.epsilon().to_bits(),
            norm.input_stride(),
        ])));
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [norm.rows() as usize, 1, 1],
            [
                fixed_threads(pipeline, crate::kernels::RMS_NORM_THREADS)?,
                1,
                1,
            ],
        ))
    }

    /// Whether [`Self::lone_rows`] and [`Self::lone_gated`] run `setting` on this device (else each product runs alone).
    pub(crate) fn lone_rows_serve(
        &self,
        setting: tenta_execution_artifact::AffineResident,
    ) -> (bool, bool) {
        let at = affine_expert_index(setting.bits(), setting.group());
        let held =
            |pipelines: &ByHeader| at.and_then(|index| pipelines.of(index, setting)).is_some();
        (held(&self.lone_rows), held(&self.lone_gated))
    }

    /// **Four planes over one lone decode row in one launch** (`lone-decode-row`): `outputs[p] = input · planes[p]ᵀ`,
    /// each row in MLX's `qmv` order (the ADR-0050 amendment of 2026-12-14, its bits
    /// [`crate::test_support::lone_qmv_oracle`]'s); the planes share their setting and their input.
    pub(crate) fn lone_rows<'a, W: KernelInput<'a>, O: KernelOutput<'a>>(
        &'a self,
        planes: [LonePlane; 4],
        weights: [W; 4],
        input: impl KernelInput<'a>,
        outputs: [O; 4],
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (words, groups) = LonePlane::words(&planes)?;
        let pipeline = planes[0].index(&self.lone_rows)?;
        at_least("input", input.byte_len(), planes[0].columns as usize * 4)?;
        let mut bindings = Vec::with_capacity(10);
        for (plane, weights) in planes.iter().zip(weights) {
            at_least("weights", weights.byte_len(), plane.weight_bytes())?;
            bindings.push(weights.bind());
        }
        bindings.push(input.bind());
        for (plane, output) in planes.iter().zip(outputs) {
            at_least("output", output.byte_len(), plane.rows as usize * 4)?;
            bindings.push(output.bind());
        }
        bindings.push(MetalBinding::Inline(words));
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [groups as usize, 1, 1],
            [LONE_ROWS_THREADS, 1, 1],
        ))
    }

    /// **One plane over one lone decode row** (`stream_lone_rows_affine` of one plane; the Stream program's
    /// out-projections): `output = input · planeᵀ`, each row in MLX's `qmv` order (its bits
    /// [`crate::test_support::lone_qmv_oracle`]'s).
    pub(crate) fn lone_row<'a>(
        &'a self,
        plane: LonePlane,
        weights: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (words, groups) = LonePlane::words(&[plane])?;
        let pipeline = plane.index(&self.lone_rows)?;
        at_least("input", input.byte_len(), plane.columns as usize * 4)?;
        at_least("weights", weights.byte_len(), plane.weight_bytes())?;
        at_least("output", output.byte_len(), plane.rows as usize * 4)?;
        // under one plane the kernel reads only plane 0 and writes only output 0: the other slots hold one element of
        // their pointee each (a byte of a plane, a word of an output), as the checked dispatch sizes them
        let unread = |bytes: usize| MetalBinding::Inline(vec![0; bytes]);
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                weights.bind(),
                unread(1),
                unread(1),
                unread(1),
                input.bind(),
                output.bind(),
                unread(4),
                unread(4),
                unread(4),
                MetalBinding::Inline(words),
            ],
            [groups as usize, 1, 1],
            [LONE_ROWS_THREADS, 1, 1],
        ))
    }

    /// **Whether a lone decode row's recurrent mixer runs in two launches** ([`Self::lone_rows_conv`],
    /// [`Self::gdn_step`]) over these planes on this device: the four planes share a setting the pipeline runs, the
    /// convolution's taps within [`CONV_TAPS`], the step's pipeline for the state `kernels` keep runs.
    pub(crate) fn recurrent_two_launches_serve(
        &self,
        kernels: &crate::kernels::KernelSet,
        planes: &[LonePlane; 4],
        taps: u32,
    ) -> bool {
        self.gdn_step_serves(kernels)
            && CONV_TAPS.contains(&taps)
            && planes
                .iter()
                .all(|plane| plane.setting == planes[0].setting)
            && planes[0].index(&self.lone_rows_conv).is_ok()
    }

    /// **Whether [`Self::gdn_step`] runs a step of the state `kernels` keep** on this device.
    pub(crate) fn gdn_step_serves(&self, kernels: &crate::kernels::KernelSet) -> bool {
        self.gdn_step_of(kernels).is_some()
    }

    /// The lone step's pipeline for the state `kernels` keep.
    fn gdn_step_of(&self, kernels: &crate::kernels::KernelSet) -> Option<&MetalPipeline> {
        if kernels.state_is_half(128) {
            self.gdn_step_h16.as_ref()
        } else {
            self.gdn_step_f32.as_ref()
        }
    }

    /// **A lone decode row's four products with the convolution of the first** (`stream_lone_rows_conv_affine`): what
    /// [`Self::lone_rows`] then `causal_conv_silu_f32` over one token of `planes[0].rows` channels write, word for word
    /// (a device test holds them so): `outputs[0]` the convolved rows, `history` the window the convolution leaves.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lone_rows_conv<'a, W: KernelInput<'a>, O: KernelOutput<'a>>(
        &'a self,
        planes: [LonePlane; 4],
        weights: [W; 4],
        input: impl KernelInput<'a>,
        outputs: [O; 4],
        (conv_weight, taps): (impl KernelInput<'a>, u32),
        history: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !CONV_TAPS.contains(&taps) {
            return Err(MetalError::InvalidShape {
                kernel: "stream_lone_rows_conv_affine",
                reason: format!("{taps} taps, outside {CONV_TAPS:?}"),
            });
        }
        let (words, groups) = LonePlane::words(&planes)?;
        let pipeline = planes[0].index(&self.lone_rows_conv)?;
        at_least("input", input.byte_len(), planes[0].columns as usize * 4)?;
        let channels = planes[0].rows as usize;
        at_least(
            "conv_weight",
            conv_weight.byte_len(),
            channels * taps as usize * 4,
        )?;
        at_least(
            "history",
            history.byte_len(),
            channels * (taps as usize - 1) * 4,
        )?;
        let mut bindings = Vec::with_capacity(13);
        for (plane, weights) in planes.iter().zip(weights) {
            at_least("weights", weights.byte_len(), plane.weight_bytes())?;
            bindings.push(weights.bind());
        }
        bindings.push(input.bind());
        for (plane, output) in planes.iter().zip(outputs) {
            at_least("output", output.byte_len(), plane.rows as usize * 4)?;
            bindings.push(output.bind());
        }
        bindings.push(MetalBinding::Inline(words));
        bindings.push(conv_weight.bind());
        bindings.push(history.bind());
        bindings.push(MetalBinding::Inline(crate::stream_shape::words(&[taps])));
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [groups as usize, 1, 1],
            [LONE_ROWS_THREADS, 1, 1],
        ))
    }

    /// **A lone decode row's Gated DeltaNet step in one launch** (`stream_gdn_step_h16` or `stream_gdn_step_f32` by the
    /// state `kernels` keep, a threadgroup a value head): what `l2_norm_f32` over the query and key heads,
    /// [`crate::kernels::KernelSet::gated_delta_parts`] over one token and [`Self::norm_gate`] write, word for word (a
    /// device test holds them so), from the convolved row: the state updated in place, `output` the gated norm. Heads of
    /// 128 alone.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_step<'a>(
        &'a self,
        kernels: &crate::kernels::KernelSet,
        delta: crate::shape::DeltaShape,
        (l2_epsilon, norm_epsilon): (f32, f32),
        (convolved, alpha, beta, dt_bias, decay_scale): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        state: impl KernelOutput<'a>,
        (norm_weight, gate): (impl KernelInput<'a>, impl KernelInput<'a>),
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let refused = |reason: String| MetalError::InvalidShape {
            kernel: "stream_gdn_step",
            reason,
        };
        let pipeline = self
            .gdn_step_of(kernels)
            .ok_or_else(|| refused("the pipeline does not run its threads here".to_owned()))?;
        let half = kernels.state_is_half(128);
        if delta.width() != 128 || delta.tokens() != 1 {
            return Err(refused(format!(
                "width {} over {} tokens: the step is one token of a width-128 state",
                delta.width(),
                delta.tokens()
            )));
        }
        at_least("convolved", convolved.byte_len(), delta.mixed_bytes())?;
        at_least("alpha", alpha.byte_len(), delta.gate_bytes())?;
        at_least("beta", beta.byte_len(), delta.gate_bytes())?;
        at_least("dt_bias", dt_bias.byte_len(), delta.head_bytes())?;
        at_least("decay_scale", decay_scale.byte_len(), delta.head_bytes())?;
        at_least(
            "state",
            state.byte_len(),
            delta.state_bytes() / if half { 2 } else { 1 },
        )?;
        at_least("norm_weight", norm_weight.byte_len(), 128 * 4)?;
        at_least("gate", gate.byte_len(), delta.output_bytes())?;
        at_least("output", output.byte_len(), delta.output_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                convolved.bind(),
                alpha.bind(),
                beta.bind(),
                dt_bias.bind(),
                decay_scale.bind(),
                state.bind(),
                norm_weight.bind(),
                gate.bind(),
                output.bind(),
                MetalBinding::Inline(crate::stream_shape::words(&[
                    delta.key_heads(),
                    delta.value_heads(),
                    delta.query_scale().to_bits(),
                    u32::from(delta.order() == crate::shape::ValueHeadOrder::Grouped),
                    l2_epsilon.to_bits(),
                    norm_epsilon.to_bits(),
                ])),
            ],
            [delta.value_heads() as usize, 1, 1],
            [GDN_STEP_THREADS, 1, 1],
        ))
    }

    /// **The shared expert's gate and up over one lone decode row, with its activation** (`lone-decode-row`):
    /// `activated[r] = (g / (1 + exp(-g))) * u`, `gated_silu_f32`'s form over the two lone rows' sums of `gate` and `up`.
    pub(crate) fn lone_gated<'a>(
        &'a self,
        plane: LonePlane,
        (gate, up): (impl KernelInput<'a>, impl KernelInput<'a>),
        input: impl KernelInput<'a>,
        activated: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (words, groups) = LonePlane::words(&[plane])?;
        let pipeline = plane.index(&self.lone_gated)?;
        at_least("gate", gate.byte_len(), plane.weight_bytes())?;
        at_least("up", up.byte_len(), plane.weight_bytes())?;
        at_least("input", input.byte_len(), plane.columns as usize * 4)?;
        at_least("activated", activated.byte_len(), plane.rows as usize * 4)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                gate.bind(),
                up.bind(),
                input.bind(),
                activated.bind(),
                MetalBinding::Inline(words),
            ],
            [groups as usize, 1, 1],
            [LONE_GATED_THREADS, 1, 1],
        ))
    }

    /// **Whether a lone decode row's read of `shape` runs in two launches split by branch** ([`Self::read_down`],
    /// [`Self::read_up`]) over `down` (its `[down | inject]` plane) and `up` on this device: one row, a shape the
    /// launches hold ([`Self::read_held`]), the planes the read's (`rank + injects` rows over the stream,
    /// `branches · hidden` rows over the rank, whole 128-wide steps), and places of `room` that hold what the two
    /// launches write and read there (the branch sums, the inverses, either place of the scalars). Else the read runs its
    /// five launches.
    pub(crate) fn read_serves(
        &self,
        shape: StreamReadShape,
        (down, up): (LonePlane, LonePlane),
        room: ReadRoom,
    ) -> bool {
        let width = shape.branches() * shape.hidden();
        let scalars = shape.write_scalar_bytes().max(shape.scalar_bytes());
        Self::read_held(shape).is_ok()
            && room.partials >= Self::read_partial_sums(shape) * Self::read_partial_stride(down) * 4
            && room.inverses >= shape.branches() * 4
            && room.scalars >= scalars
            && shape.rows() == 1
            && down.columns as usize == width
            && down.rows as usize == shape.rank() + shape.injects()
            && down.steps().is_ok()
            && up.rows as usize == width
            && up.columns as usize == shape.rank()
            && up.steps().is_ok()
            && down.index(&self.read_down).is_ok()
            && up.index(&self.read_up).is_ok()
    }

    /// **A read the two launches hold**: one to `READ_MOST_BRANCHES` branches of whole 32-column blocks of at most
    /// `READ_BRANCH_MOST_HIDDEN` columns (the first launch's normed branch), a rank of at most `READ_MOST_RANK` (the
    /// second's activations). Each launch refuses another, never clamps it.
    fn read_held(shape: StreamReadShape) -> Result<(), MetalError> {
        if (1..=READ_MOST_BRANCHES).contains(&shape.branches())
            && shape.hidden().is_multiple_of(SIMD_WIDTH)
            && shape.hidden() <= READ_BRANCH_MOST_HIDDEN
            && shape.rank() <= READ_MOST_RANK
        {
            return Ok(());
        }
        Err(MetalError::InvalidShape {
            kernel: "stream_read_down_by_branch_affine",
            reason: format!(
                "{} branches of {} columns over a rank of {}: the read split by branch holds 1 to {READ_MOST_BRANCHES} \
                 branches of whole 32-column blocks of at most {READ_BRANCH_MOST_HIDDEN} columns, a rank of at most \
                 {READ_MOST_RANK}",
                shape.branches(),
                shape.hidden(),
                shape.rank()
            ),
        })
    }

    /// The partial sums a `[down | inject]` row of a read leaves: one a branch.
    pub(crate) fn read_partial_sums(shape: StreamReadShape) -> usize {
        shape.branches()
    }

    /// The partials' row stride of a read over `down`: its whole 32-row groups.
    pub(crate) fn read_partial_stride(down: LonePlane) -> usize {
        down.groups() as usize * 32
    }

    /// **A lone decode row's read, its first launch** (`stream_read_down_by_branch_affine`): with `write`, the block's
    /// write `R_b + y · s_b` (`scalars` the previous read's) taken as values, never stored; each branch's norm of them as
    /// [`Self::stream_write_norm`] takes it ([`Self::stream_norm`]'s without `write`); and the `[down | inject]` product
    /// of the normed row, a row's branch sums (`partials[b][row]`, [`Self::read_partial_stride`] apart), and the branches'
    /// inverses.
    ///
    /// # Errors
    ///
    /// [`Self::read_held`]'s refusal of a shape the launch does not hold, a plane of no whole steps or that no pipeline
    /// reads, and a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_down<'a>(
        &'a self,
        shape: StreamReadShape,
        plane: LonePlane,
        write: bool,
        (stream, output, scalars, gain): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        weights: impl KernelInput<'a>,
        (partials, inverses): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        Self::read_held(shape)?;
        let pipeline = plane.index(&self.read_down)?;
        let steps = plane.steps()?;
        let stride = Self::read_partial_stride(plane);
        let sums = Self::read_partial_sums(shape);
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        if write {
            at_least("output", output.byte_len(), shape.hidden_bytes())?;
            at_least("scalars", scalars.byte_len(), shape.write_scalar_bytes())?;
        }
        at_least("weights", weights.byte_len(), plane.weight_bytes())?;
        at_least("partials", partials.byte_len(), sums * stride * 4)?;
        at_least("inverses", inverses.byte_len(), shape.branches() * 4)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                stream.bind(),
                output.bind(),
                scalars.bind(),
                gain.bind(),
                weights.bind(),
                partials.bind(),
                inverses.bind(),
                MetalBinding::Inline(crate::stream_shape::words(&[
                    shape.hidden() as u32,
                    shape.branches() as u32,
                    shape.epsilon().to_bits(),
                    u32::from(write),
                    plane.rows,
                    steps,
                    stride as u32,
                    crate::kernels::affine_header(plane.setting),
                ])),
            ],
            [
                (plane.rows as usize).div_ceil(READ_BRANCH_ROWS),
                shape.branches(),
                1,
            ],
            [fixed_threads(pipeline, READ_THREADS)?, 1, 1],
        ))
    }

    /// **A lone decode row's read, its second launch** (`stream_read_up_by_branch_affine`): each `[down | inject]` row's
    /// branch sums from [`Self::read_down`] met in branch order, the mix's activations and the next write's scalars
    /// (`next_scalars`) as [`Self::stream_mix_scalars`] writes them, the `up` product (its chunks' terms in increasing
    /// order), and the block input as [`Self::stream_mix_read`] writes it over the normed stream; with `write`, the
    /// stream's write stored. The down plane names the partials' stride.
    ///
    /// # Errors
    ///
    /// [`Self::read_held`]'s refusal of a shape the launch does not hold, a plane of no whole steps or that no pipeline
    /// reads, and a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_up<'a>(
        &'a self,
        shape: StreamReadShape,
        (down, plane): (LonePlane, LonePlane),
        write: bool,
        (output, scalars, gain, partials, inverses): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        weights: impl KernelInput<'a>,
        (stream, mixed, next_scalars): (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        Self::read_held(shape)?;
        let pipeline = plane.index(&self.read_up)?;
        let steps = plane.steps()?;
        let stride = Self::read_partial_stride(down);
        let sums = Self::read_partial_sums(shape);
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        if write {
            at_least("output", output.byte_len(), shape.hidden_bytes())?;
            at_least("scalars", scalars.byte_len(), shape.write_scalar_bytes())?;
        }
        at_least("partials", partials.byte_len(), sums * stride * 4)?;
        at_least("inverses", inverses.byte_len(), shape.branches() * 4)?;
        at_least("weights", weights.byte_len(), plane.weight_bytes())?;
        at_least("mixed", mixed.byte_len(), shape.hidden_bytes())?;
        at_least(
            "next_scalars",
            next_scalars.byte_len(),
            shape.scalar_bytes(),
        )?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                stream.bind(),
                output.bind(),
                scalars.bind(),
                gain.bind(),
                partials.bind(),
                inverses.bind(),
                weights.bind(),
                mixed.bind(),
                next_scalars.bind(),
                MetalBinding::Inline(crate::stream_shape::words(&[
                    shape.hidden() as u32,
                    shape.branches() as u32,
                    u32::from(write),
                    shape.rank() as u32,
                    shape.injects() as u32,
                    stride as u32,
                    steps,
                    crate::kernels::affine_header(plane.setting),
                ])),
            ],
            [shape.hidden() / READ_BRANCH_COLUMNS, 1, 1],
            [fixed_threads(pipeline, READ_THREADS)?, 1, 1],
        ))
    }

    /// **The bf16 activation road's stream kernels** (ADR-0050 amendment of 2026-12-13): each the dispatch of its `f32`
    /// stem over bf16 rows (a bf16 buffer half the `f32` bytes), every sum `f32`.
    ///
    /// [`Self::stream_norm`] of the bf16 stream into bf16 rows (`stream_norm_bf16`).
    pub(crate) fn stream_norm_bf16<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        normed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes() / 2)?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes() / 2)?;
        let pipeline = &self.bf16.norm;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                stream.bind(),
                gain.bind(),
                normed.bind(),
                MetalBinding::Inline(shape.norm_words()),
            ],
            shape.norm_groups(),
            [fixed_threads(pipeline, STREAM_NORM_THREADS)?, 1, 1],
        ))
    }

    /// [`Self::stream_write_norm`] on the bf16 road (`stream_write_norm_bf16`): the bf16 block output into the bf16
    /// stream, each sum rounded once where it is stored, then the stored stream normed into bf16 rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stream_write_norm_bf16<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelOutput<'a>,
        output: impl KernelInput<'a>,
        scalars: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        normed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes() / 2)?;
        at_least("output", output.byte_len(), shape.hidden_bytes() / 2)?;
        at_least("scalars", scalars.byte_len(), shape.write_scalar_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes() / 2)?;
        let pipeline = &self.bf16.write_norm;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                stream.bind(),
                output.bind(),
                scalars.bind(),
                gain.bind(),
                normed.bind(),
                MetalBinding::Inline(shape.norm_words()),
            ],
            shape.norm_groups(),
            [fixed_threads(pipeline, STREAM_NORM_THREADS)?, 1, 1],
        ))
    }

    /// [`Self::stream_mix_scalars`] on the bf16 road (`stream_mix_scalars_bf16`): the `[down | inject]` product's bf16
    /// rows in, the activations bf16, the write scalars `f32`.
    pub(crate) fn stream_mix_scalars_bf16<'a>(
        &'a self,
        shape: StreamReadShape,
        di: impl KernelInput<'a>,
        low: impl KernelOutput<'a>,
        scalars: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("di", di.byte_len(), shape.di_bytes() / 2)?;
        at_least("low", low.byte_len(), shape.low_bytes() / 2)?;
        at_least("scalars", scalars.byte_len(), shape.scalar_bytes())?;
        let pipeline = &self.bf16.mix_scalars;
        let threads = STREAM_ELEMENT_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                di.bind(),
                low.bind(),
                scalars.bind(),
                MetalBinding::Inline(shape.mix_scalars_words()),
            ],
            [
                (shape.rows() * (shape.rank() + shape.injects())).div_ceil(threads),
                1,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// [`Self::combine`] on the bf16 road (`stream_combine_bf16`): the experts' outputs (the down tiles' bf16 words), the
    /// shared expert's rows and the block output bf16.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine_bf16<'a>(
        &'a self,
        shape: RoutedShape,
        outputs: impl KernelInput<'a>,
        slot_of: impl KernelInput<'a>,
        weights: impl KernelInput<'a>,
        shared: impl KernelInput<'a>,
        gates: impl KernelInput<'a>,
        combined: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("outputs", outputs.byte_len(), shape.output_bytes() / 2)?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("shared", shared.byte_len(), shape.hidden_bytes() / 2)?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("combined", combined.byte_len(), shape.hidden_bytes() / 2)?;
        let pipeline = &self.bf16.combine;
        let threads = STREAM_ELEMENT_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                outputs.bind(),
                slot_of.bind(),
                weights.bind(),
                shared.bind(),
                gates.bind(),
                combined.bind(),
                MetalBinding::Inline(shape.combine_words()),
            ],
            [(shape.rows() * shape.hidden()).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// [`Self::norm_gate`] on the bf16 road (`stream_norm_gate_bf16`): the delta rule's rows, the gates and the gated
    /// rows bf16.
    pub(crate) fn norm_gate_bf16<'a>(
        &'a self,
        norm: crate::shape::RmsNormShape,
        gated: crate::shape::GateShape,
        (input, weight, gate): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        output: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if gated.gate_stride() != gated.width()
            || norm.input_stride() != norm.columns()
            || u64::from(norm.rows()) * u64::from(norm.columns())
                != u64::from(gated.rows()) * u64::from(gated.width())
        {
            return Err(MetalError::InvalidShape {
                kernel: "stream_norm_gate_bf16",
                reason: format!("{norm:?} beside {gated:?}: the gate is not at the values' places"),
            });
        }
        at_least("input", input.byte_len(), norm.input_bytes() / 2)?;
        at_least("weight", weight.byte_len(), norm.weight_bytes())?;
        at_least("gate", gate.byte_len(), gated.gate_bytes() / 2)?;
        at_least("output", output.byte_len(), norm.matrix_bytes() / 2)?;
        let pipeline = &self.bf16.norm_gate;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                weight.bind(),
                gate.bind(),
                output.bind(),
                MetalBinding::Inline(crate::stream_shape::words(&[
                    norm.columns(),
                    norm.epsilon().to_bits(),
                    norm.input_stride(),
                ])),
            ],
            [norm.rows() as usize, 1, 1],
            [
                fixed_threads(pipeline, crate::kernels::RMS_NORM_THREADS)?,
                1,
                1,
            ],
        ))
    }

    /// [`Self::qsa_prep`] over the bf16 road's projected index rows (`stream_qsa_prep_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_prep_bf16<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        turns: impl KernelInput<'a>,
        [query_gain, key_gain]: [impl KernelInput<'a>; 2],
        ring: impl KernelOutput<'a>,
        table: impl KernelInput<'a>,
        queries: impl KernelOutput<'a>,
        index_keys: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_qsa_prep_bf16";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        let count = rows.rows();
        at_least(
            "projected",
            projected.byte_len(),
            count * shape.projected_stride() * 2,
        )?;
        at_least("turns", turns.byte_len(), count * QSA_TURNS * 4)?;
        at_least("query_gain", query_gain.byte_len(), INDEX_WIDTH * 4)?;
        at_least("key_gain", key_gain.byte_len(), INDEX_WIDTH * 4)?;
        at_least(
            "ring",
            ring.byte_len(),
            rows.records() * shape.ring_stride() * 4,
        )?;
        at_least(
            "queries",
            queries.byte_len(),
            count * INDEX_HEADS * INDEX_WIDTH * 4,
        )?;
        rows.hold_table(
            k,
            table.host_bytes(),
            index_keys.byte_len() / QSA_LANE_BLOCK_BYTES,
        )?;
        let pipeline = &self.bf16.qsa_prep;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                turns.bind(),
                query_gain.bind(),
                key_gain.bind(),
                ring.bind(),
                table.bind(),
                queries.bind(),
                index_keys.bind(),
                MetalBinding::Inline(shape.prep_words(rows)),
            ],
            [count, 1, 1],
            [fixed_threads(pipeline, QSA_PREP_THREADS)?, 1, 1],
        ))
    }

    /// [`Self::qsa_ring`] over the bf16 road's projected index rows (`stream_qsa_ring_bf16`).
    pub(crate) fn qsa_ring_bf16<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        ring: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_qsa_ring_bf16", rows, rows_buffer.host_bytes())?;
        at_least(
            "projected",
            projected.byte_len(),
            rows.rows() * shape.projected_stride() * 2,
        )?;
        at_least(
            "ring",
            ring.byte_len(),
            rows.records() * shape.ring_stride() * 4,
        )?;
        let pipeline = &self.bf16.qsa_ring;
        let (groups, threads) = element_groups(pipeline, rows.rows() * INDEX_WIDTH);
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                ring.bind(),
                MetalBinding::Inline(shape.ring_words(rows)),
            ],
            groups,
            threads,
        ))
    }

    /// [`Self::ngram_gate`] on the bf16 road (`stream_ngram_gate_bf16`): the stream and the key and value products'
    /// rows bf16, the gated and normed rows (the history's) `f32`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ngram_gate_bf16<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        stream: impl KernelInput<'a>,
        keys: impl KernelInput<'a>,
        values: impl KernelInput<'a>,
        [key_gain, query_gain, conv_gain]: [impl KernelInput<'a>; 3],
        gated: impl KernelOutput<'a>,
        normed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let count = rows.rows();
        let width = shape.width();
        at_least("stream", stream.byte_len(), count * width * 2)?;
        at_least("keys", keys.byte_len(), count * shape.key_stride() * 2)?;
        at_least(
            "values",
            values.byte_len(),
            count * shape.value_stride() * 2,
        )?;
        for (argument, gain) in [
            ("key_gain", key_gain.byte_len()),
            ("query_gain", query_gain.byte_len()),
            ("conv_gain", conv_gain.byte_len()),
        ] {
            at_least(argument, gain, width * 4)?;
        }
        at_least("gated", gated.byte_len(), count * width * 4)?;
        at_least("normed", normed.byte_len(), count * width * 4)?;
        let pipeline = &self.bf16.ngram_gate;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                stream.bind(),
                keys.bind(),
                values.bind(),
                key_gain.bind(),
                query_gain.bind(),
                conv_gain.bind(),
                gated.bind(),
                normed.bind(),
                MetalBinding::Inline(shape.gate_words()),
            ],
            [shape.branches(), count, 1],
            [fixed_threads(pipeline, STREAM_NORM_THREADS)?, 1, 1],
        ))
    }

    /// [`Self::ngram_conv`] into the bf16 stream (`stream_ngram_conv_bf16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ngram_conv_bf16<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        gated: impl KernelInput<'a>,
        history: impl KernelInput<'a>,
        conv: impl KernelInput<'a>,
        stream: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_ngram_conv_bf16", rows, rows_buffer.host_bytes())?;
        let (count, width) = (rows.rows(), shape.width());
        at_least("normed", normed.byte_len(), count * width * 4)?;
        at_least("gated", gated.byte_len(), count * width * 4)?;
        at_least(
            "history",
            history.byte_len(),
            rows.records() * shape.history_stride() * 4,
        )?;
        at_least("conv", conv.byte_len(), width * shape.taps() * 4)?;
        at_least("stream", stream.byte_len(), count * width * 2)?;
        conv_fours("stream_ngram_conv_bf16", width)?;
        let pipeline = &self.bf16.ngram_conv;
        let (groups, threads) = element_groups(pipeline, count * width / 4);
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                normed.bind(),
                gated.bind(),
                history.bind(),
                conv.bind(),
                rows_buffer.bind(),
                stream.bind(),
                MetalBinding::Inline(shape.conv_words(rows)),
            ],
            groups,
            threads,
        ))
    }

    /// **The stream's grouped norm**: `normed[row][b] = (R_b · inverse_b) · gain_b` for every branch of every row; with
    /// `half`, each value's rounding to half written there too (`stream_norm_f16`, the bits `f32_to_f16` gives it: the
    /// copy the next matrix-unit product reads).
    pub(crate) fn stream_norm<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        normed: impl KernelOutput<'a>,
        half: Option<impl KernelOutput<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes())?;
        let pipeline = if half.is_some() {
            &self.norm_half
        } else {
            &self.norm
        };
        let threads = fixed_threads(pipeline, STREAM_NORM_THREADS)?;
        let mut bindings = vec![stream.bind(), gain.bind(), normed.bind()];
        if let Some(half) = half {
            at_least("half", half.byte_len(), shape.stream_bytes() / 2)?;
            bindings.push(half.bind());
        }
        bindings.push(MetalBinding::Inline(shape.norm_words()));
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            shape.norm_groups(),
            [threads, 1, 1],
        ))
    }

    /// **The block's write, then the next read's norm**: `R_b += y · s_b` in place (`s` a layer read's `branches`
    /// scalars a row), then [`Self::stream_norm`] of the written stream (with `half`, its half copy too).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stream_write_norm<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelOutput<'a>,
        output: impl KernelInput<'a>,
        scalars: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        normed: impl KernelOutput<'a>,
        half: Option<impl KernelOutput<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("output", output.byte_len(), shape.hidden_bytes())?;
        at_least("scalars", scalars.byte_len(), shape.write_scalar_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes())?;
        let pipeline = if half.is_some() {
            &self.write_norm_half
        } else {
            &self.write_norm
        };
        let threads = fixed_threads(pipeline, STREAM_NORM_THREADS)?;
        let mut bindings = vec![
            stream.bind(),
            output.bind(),
            scalars.bind(),
            gain.bind(),
            normed.bind(),
        ];
        if let Some(half) = half {
            at_least("half", half.byte_len(), shape.stream_bytes() / 2)?;
            bindings.push(half.bind());
        }
        bindings.push(MetalBinding::Inline(shape.norm_words()));
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            shape.norm_groups(),
            [threads, 1, 1],
        ))
    }

    /// Whether [`Self::combine_write_norm`] serves the shapes: its kernel's hidden width and experts a row.
    pub(crate) fn combine_write_norm_serves(routed: RoutedShape, read: StreamReadShape) -> bool {
        routed.top_k() == COMBINE_WRITE_EXPERTS
            && read.hidden() == NORM_HELD_HIDDEN
            && routed.hidden() == read.hidden()
            && routed.rows() == read.rows()
    }

    /// **[`Self::combine`] and [`Self::stream_write_norm`] with its half copy in one launch** (`stream_combine_write_norm_f16`): the two launches'
    /// words, the combined rows themselves not written. [`Self::combine_write_norm_serves`] says for which shapes.
    pub(crate) fn combine_write_norm<'a>(
        &'a self,
        (routed, read): (RoutedShape, StreamReadShape),
        (outputs, slot_of, weights): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        (shared, gates): (impl KernelInput<'a>, impl KernelInput<'a>),
        (scalars, gain): (impl KernelInput<'a>, impl KernelInput<'a>),
        stream: impl KernelOutput<'a>,
        (normed, half): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !Self::combine_write_norm_serves(routed, read) {
            return Err(MetalError::InvalidShape {
                kernel: "stream_combine_write_norm_f16",
                reason: format!(
                    "{} experts a row over {} hidden values; the launch serves {COMBINE_WRITE_EXPERTS} and {NORM_HELD_HIDDEN}",
                    routed.top_k(),
                    read.hidden()
                ),
            });
        }
        at_least("outputs", outputs.byte_len(), routed.output_bytes())?;
        at_least("slot_of", slot_of.byte_len(), routed.slot_bytes())?;
        at_least("weights", weights.byte_len(), routed.slot_bytes())?;
        at_least("shared", shared.byte_len(), routed.hidden_bytes())?;
        at_least("gates", gates.byte_len(), routed.gate_bytes())?;
        at_least("scalars", scalars.byte_len(), read.write_scalar_bytes())?;
        at_least("gain", gain.byte_len(), read.gain_bytes())?;
        at_least("stream", stream.byte_len(), read.stream_bytes())?;
        at_least("normed", normed.byte_len(), read.stream_bytes())?;
        at_least("half", half.byte_len(), read.stream_bytes() / 2)?;
        let threads = fixed_threads(&self.combine_write_norm, STREAM_NORM_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.combine_write_norm,
            vec![
                stream.bind(),
                outputs.bind(),
                slot_of.bind(),
                weights.bind(),
                shared.bind(),
                gates.bind(),
                scalars.bind(),
                gain.bind(),
                normed.bind(),
                half.bind(),
                MetalBinding::Inline(read.norm_words()),
            ],
            read.norm_groups(),
            [threads, 1, 1],
        ))
    }

    /// **[`Self::stream_norm`] for a read folded over the stream** (`stream_norm_inverse_f16`): the normed values only
    /// as their half copy `half`, and each (row, branch)'s inverse to `inverses` (`branches` a row), from which
    /// [`crate::kernels::KernelSet::gemm_affine_mix_read_stream`] makes each normed value again; no `f32` normed rows.
    pub(crate) fn stream_norm_inverse<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        (inverses, half): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least(
            "inverses",
            inverses.byte_len(),
            shape.rows() * shape.branches() * 4,
        )?;
        at_least("half", half.byte_len(), shape.stream_bytes() / 2)?;
        let threads = fixed_threads(&self.norm_inverse, STREAM_NORM_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.norm_inverse,
            vec![
                stream.bind(),
                gain.bind(),
                inverses.bind(),
                half.bind(),
                MetalBinding::Inline(shape.norm_words()),
            ],
            shape.norm_groups(),
            [threads, 1, 1],
        ))
    }

    /// **[`Self::stream_write_norm`] for a read folded over the stream** (`stream_write_norm_inverse_f16`): the write,
    /// then the norm as [`Self::stream_norm_inverse`] writes it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stream_write_norm_inverse<'a>(
        &'a self,
        shape: StreamReadShape,
        stream: impl KernelOutput<'a>,
        output: impl KernelInput<'a>,
        scalars: impl KernelInput<'a>,
        gain: impl KernelInput<'a>,
        (inverses, half): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("stream", stream.byte_len(), shape.stream_bytes())?;
        at_least("output", output.byte_len(), shape.hidden_bytes())?;
        at_least("scalars", scalars.byte_len(), shape.write_scalar_bytes())?;
        at_least("gain", gain.byte_len(), shape.gain_bytes())?;
        at_least(
            "inverses",
            inverses.byte_len(),
            shape.rows() * shape.branches() * 4,
        )?;
        at_least("half", half.byte_len(), shape.stream_bytes() / 2)?;
        let threads = fixed_threads(&self.write_norm_inverse, STREAM_NORM_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.write_norm_inverse,
            vec![
                stream.bind(),
                output.bind(),
                scalars.bind(),
                gain.bind(),
                inverses.bind(),
                half.bind(),
                MetalBinding::Inline(shape.norm_words()),
            ],
            shape.norm_groups(),
            [threads, 1, 1],
        ))
    }

    /// **The low-rank mix's activations and the write scalars** from the `[down | inject]` product's rows. Under `half`
    /// the activations are written only as their rounding to half (`stream_mix_scalars_f16`, the bits `f32_to_f16` gives
    /// the `float` ones: the copy [`crate::kernels::KernelSet::gemm_affine_mix_read`] reads), two bytes each.
    pub(crate) fn stream_mix_scalars<'a>(
        &'a self,
        shape: StreamReadShape,
        di: impl KernelInput<'a>,
        (low, half): (impl KernelOutput<'a>, bool),
        scalars: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("di", di.byte_len(), shape.di_bytes())?;
        let pipeline = if half {
            at_least("low", low.byte_len(), shape.low_bytes() / 2)?;
            &self.mix_scalars_half
        } else {
            at_least("low", low.byte_len(), shape.low_bytes())?;
            &self.mix_scalars
        };
        at_least("scalars", scalars.byte_len(), shape.scalar_bytes())?;
        let threads = STREAM_ELEMENT_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                di.bind(),
                low.bind(),
                scalars.bind(),
                MetalBinding::Inline(shape.mix_scalars_words()),
            ],
            [
                (shape.rows() * (shape.rank() + shape.injects())).div_ceil(threads),
                1,
                1,
            ],
            [threads, 1, 1],
        ))
    }

    /// **The block input** from the `up` product's rows and the normed stream; with `copy`, each value's rounding to
    /// bf16 written there too (`stream_mix_read_bf16`: the operand a prompt pass's expert tiles read,
    /// [`crate::kernels::KernelSet::expert_gate_up_prompt`]).
    pub(crate) fn stream_mix_read<'a>(
        &'a self,
        shape: StreamReadShape,
        up: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        mixed: impl KernelOutput<'a>,
        copy: Option<impl KernelOutput<'a>>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("up", up.byte_len(), shape.up_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes())?;
        at_least("mixed", mixed.byte_len(), shape.hidden_bytes())?;
        let pipeline = if copy.is_some() {
            &self.mix_read_bf16
        } else {
            &self.mix_read
        };
        let threads = STREAM_ELEMENT_THREADS.min(pipeline.max_threads_per_threadgroup());
        let mut bindings = vec![up.bind(), normed.bind(), mixed.bind()];
        if let Some(copy) = copy {
            at_least("copy", copy.byte_len(), shape.hidden_bytes() / 2)?;
            bindings.push(copy.bind());
        }
        bindings.push(MetalBinding::Inline(shape.mix_read_words()));
        Ok(MetalDispatch::checked(
            pipeline,
            bindings,
            [(shape.rows() * shape.hidden()).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The block input and its half copy** (`stream_mix_read_f16`): [`Self::stream_mix_read`]'s values, and each one's
    /// rounding to half written to `half`, the bits `f32_to_f16` gives, so the decode tile that reads the block input
    /// next makes no conversion of its own.
    ///
    /// # Errors
    ///
    /// [`MetalError::BufferTooSmall`] for a short buffer.
    pub(crate) fn stream_mix_read_half<'a>(
        &'a self,
        shape: StreamReadShape,
        up: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        mixed: impl KernelOutput<'a>,
        half: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("up", up.byte_len(), shape.up_bytes())?;
        at_least("normed", normed.byte_len(), shape.stream_bytes())?;
        at_least("mixed", mixed.byte_len(), shape.hidden_bytes())?;
        at_least("half", half.byte_len(), shape.hidden_bytes() / 2)?;
        let pipeline = &self.mix_read_f16;
        let threads = STREAM_ELEMENT_THREADS.min(pipeline.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                up.bind(),
                normed.bind(),
                mixed.bind(),
                half.bind(),
                MetalBinding::Inline(shape.mix_read_words()),
            ],
            [(shape.rows() * shape.hidden()).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Every row's router logits**: each expert's, then the shared expert's gate logit, `experts + 1` a row, the router
    /// `f32` or the release's `bf16` widened exactly as it is read ([`RoutedShape::router_bf16`], the same terms). `prompt`
    /// is a prompt chunk's pass (the delta rule): its logits run on the matrix units in the tile's order
    /// (`stream_route_logits_prompt_f32`), every other pass's in a decode row's own order.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a prompt chunk whose hidden size is not whole [`ROUTE_TILE`]-column stages;
    /// [`MetalError::BufferTooSmall`] for a short buffer.
    pub(crate) fn route_logits<'a>(
        &'a self,
        shape: RoutedShape,
        prompt: bool,
        input: impl KernelInput<'a>,
        router: impl KernelInput<'a>,
        shared_gate: impl KernelInput<'a>,
        logits: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("router", router.byte_len(), shape.router_bytes())?;
        at_least("shared_gate", shared_gate.byte_len(), shape.hidden() * 4)?;
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        if prompt {
            if !shape.hidden().is_multiple_of(ROUTE_TILE) {
                return Err(MetalError::InvalidShape {
                    kernel: "stream_route_logits_prompt_f32",
                    reason: format!(
                        "a hidden size of {} is not whole {ROUTE_TILE}-column stages",
                        shape.hidden()
                    ),
                });
            }
            let pipeline = if shape.router_bf16() {
                &self.route_logits_prompt_bf16r
            } else {
                &self.route_logits_prompt
            };
            let threads = fixed_threads(pipeline, ROUTE_TILE_THREADS)?;
            return Ok(MetalDispatch::checked(
                pipeline,
                vec![
                    input.bind(),
                    router.bind(),
                    shared_gate.bind(),
                    logits.bind(),
                    MetalBinding::Inline(shape.route_words()),
                    MetalBinding::Inline(crate::stream_shape::words(&[u32::try_from(
                        shape.rows(),
                    )
                    .map_err(|_| MetalError::InvalidShape {
                        kernel: "stream_route_logits_prompt_f32",
                        reason: "rows past 32 bits".to_owned(),
                    })?])),
                ],
                shape.route_logit_tiles(),
                [threads, 1, 1],
            ));
        }
        let pipeline = if shape.router_bf16() {
            &self.route_logits_bf16r
        } else {
            &self.route_logits
        };
        let threads = fixed_threads(pipeline, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                router.bind(),
                shared_gate.bind(),
                logits.bind(),
                MetalBinding::Inline(shape.route_words()),
            ],
            shape.route_logit_groups(),
            [threads, 1, 1],
        ))
    }

    /// **Every row's route** from its logits ([`Self::route_logits`]): its `top_k` experts ascending and their weights,
    /// and the shared expert's gate.
    pub(crate) fn route<'a>(
        &'a self,
        shape: RoutedShape,
        logits: impl KernelInput<'a>,
        ids: impl KernelOutput<'a>,
        weights: impl KernelOutput<'a>,
        gates: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        let threads = fixed_threads(&self.route, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.route,
            vec![
                logits.bind(),
                ids.bind(),
                weights.bind(),
                gates.bind(),
                MetalBinding::Inline(shape.route_words()),
            ],
            [shape.rows(), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **Each block's expert counts** (`stream_route_order_count`, a threadgroup a block of
    /// [`crate::stream_shape::ORDER_BLOCK`] slots), what [`Self::order`] reads for a pass of more than one block; a pass
    /// of one block is refused (its order counts its own slots).
    pub(crate) fn order_count<'a>(
        &'a self,
        shape: RoutedShape,
        ids: impl KernelInput<'a>,
        counts: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.order_blocks() < 2 {
            return Err(MetalError::InvalidShape {
                kernel: "stream_route_order_count",
                reason: format!("a pass of {} slots is one block", shape.slots()),
            });
        }
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("counts", counts.byte_len(), shape.order_count_bytes())?;
        let threads = fixed_threads(&self.order_count, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.order_count,
            vec![
                ids.bind(),
                counts.bind(),
                MetalBinding::Inline(shape.order_words()),
            ],
            [shape.order_blocks(), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The pass's slot order and work list** from its ids (`stream_route_order`, a threadgroup a block of
    /// [`crate::stream_shape::ORDER_BLOCK`] slots): a pass of more than one block reads [`Self::order_count`]'s
    /// `counts`, encoded after it; a pass of one block counts its own and reads none.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn order<'a>(
        &'a self,
        shape: RoutedShape,
        (ids, counts): (impl KernelInput<'a>, impl KernelInput<'a>),
        order: impl KernelOutput<'a>,
        slot_of: impl KernelOutput<'a>,
        offsets: impl KernelOutput<'a>,
        work: impl KernelOutput<'a>,
        items: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("counts", counts.byte_len(), shape.order_count_bytes())?;
        at_least("order", order.byte_len(), shape.slot_bytes())?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("offsets", offsets.byte_len(), shape.offset_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        let threads = fixed_threads(&self.order, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.order,
            vec![
                ids.bind(),
                counts.bind(),
                order.bind(),
                slot_of.bind(),
                offsets.bind(),
                work.bind(),
                items.bind(),
                MetalBinding::Inline(shape.order_words()),
            ],
            [shape.order_blocks(), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **A pass of one row's route and its slot order in one launch** (`stream_route_order_one_row`): what
    /// [`Self::route`] then [`Self::order`] write, word for word (a device test holds them so).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn route_order_one_row<'a>(
        &'a self,
        shape: RoutedShape,
        logits: impl KernelInput<'a>,
        (ids, weights, gates): (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        order: impl KernelOutput<'a>,
        slot_of: impl KernelOutput<'a>,
        offsets: impl KernelOutput<'a>,
        work: impl KernelOutput<'a>,
        items: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.rows() != 1 {
            return Err(MetalError::InvalidShape {
                kernel: "stream_route_order_one_row",
                reason: format!("a pass of {} rows", shape.rows()),
            });
        }
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("order", order.byte_len(), shape.slot_bytes())?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("offsets", offsets.byte_len(), shape.offset_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        let threads = fixed_threads(&self.route_order_one_row, ROUTE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.route_order_one_row,
            vec![
                logits.bind(),
                ids.bind(),
                weights.bind(),
                gates.bind(),
                order.bind(),
                slot_of.bind(),
                offsets.bind(),
                work.bind(),
                items.bind(),
                MetalBinding::Inline(shape.route_words()),
            ],
            [1, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The grouped gate and up products with their activation**: each sorted position's `width` activated values
    /// from its row of `input` and its expert's planes in the two stacks, in a decode row's own order (a prompt chunk's
    /// MLX affine products run on the matrix units, [`crate::kernels::KernelSet::expert_gate_up_prompt`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gate_up<'a>(
        &'a self,
        shape: RoutedShape,
        road: ExpertRoad,
        gate: ExpertStack,
        up: ExpertStack,
        gate_planes: impl KernelInput<'a>,
        up_planes: impl KernelInput<'a>,
        input: impl KernelInput<'a>,
        order: impl KernelInput<'a>,
        work: impl KernelInput<'a>,
        items: impl KernelInput<'a>,
        activated: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if !gate.pairs_with(up) {
            return Err(MetalError::InvalidShape {
                kernel: "stream_expert_gate_up",
                reason: format!(
                    "a gate stack of {:?} beside an up stack of {:?}: one product reads them together",
                    gate.format, up.format
                ),
            });
        }
        let (pipeline, threads, tiles) = match road {
            ExpertRoad::Lanes => {
                let (pipeline, threads) =
                    stack_pipeline((&self.gate_up, &self.affine_gate_up), gate, shape.hidden())?;
                (pipeline, threads, shape.expert_groups(gate, shape.width()))
            }
            ExpertRoad::Codes => (
                self.codes_pipeline("stream_codes_gate_up_affine", gate, |codes| &codes.gate_up)?,
                CODES_SPLIT * SIMD_WIDTH,
                [shape.work_items(), shape.width().div_ceil(CODES_COLUMNS), 1],
            ),
        };
        let words = gate.words(shape.width(), shape.hidden(), up, shape.top_k())?;
        at_least(
            "gate_planes",
            gate_planes.byte_len(),
            gate.stack_bytes(shape.experts()),
        )?;
        at_least(
            "up_planes",
            up_planes.byte_len(),
            up.stack_bytes(shape.experts()),
        )?;
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("order", order.byte_len(), shape.slot_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                gate_planes.bind(),
                up_planes.bind(),
                input.bind(),
                order.bind(),
                work.bind(),
                items.bind(),
                activated.bind(),
                MetalBinding::Inline(words),
            ],
            tiles,
            [threads, 1, 1],
        ))
    }

    /// **Whether a pass of one row's routed block runs in fewer launches** ([`Self::route_gate_up_one_row`],
    /// [`Self::down_combine_one_row`]) over these stacks on this device: one row, MLX affine stacks of 32-row groups, the
    /// gate and up a pair, at most [`ROUTE_MOST_TOP_K`] ranks.
    pub(crate) fn routed_one_row_serves(
        &self,
        shape: RoutedShape,
        road: ExpertRoad,
        (gate, up, down): (ExpertStack, ExpertStack, ExpertStack),
    ) -> bool {
        let runs = |stack: ExpertStack, family: &ByHeader, threads: usize| {
            affine_pipeline(stack, family)
                .is_some_and(|pipeline| pipeline.max_threads_per_threadgroup() >= threads)
        };
        shape.rows() == 1
            && shape.top_k() <= ROUTE_MOST_TOP_K
            && gate.pairs_with(up)
            && match road {
                ExpertRoad::Lanes => {
                    runs(gate, &self.route_gate_up_one_row, ONE_ROW_GATE_UP_THREADS)
                        && runs(down, &self.down_combine_one_row, ONE_ROW_GATE_UP_THREADS)
                }
                ExpertRoad::Codes => {
                    shape.width().is_multiple_of(CODES_ROUTED_COLUMNS)
                        && self.codes.as_ref().is_some_and(|codes| {
                            runs(gate, &codes.route_gate_up_one_row, ROUTE_THREADS)
                                && runs(
                                    down,
                                    &codes.down_combine_one_row,
                                    shape.top_k() * CODES_SPLIT * SIMD_WIDTH,
                                )
                        })
                }
            }
    }

    /// **Whether the expert products of these stacks run over the codes on this device** ([`ExpertRoad::Codes`]): MLX affine
    /// stacks, the gate and up a pair, on matrix units that take operands laid out by hand.
    pub(crate) fn codes_serve(
        &self,
        (gate, up, down): (ExpertStack, ExpertStack, ExpertStack),
    ) -> bool {
        gate.pairs_with(up)
            && self.codes.as_ref().is_some_and(|codes| {
                affine_pipeline(gate, &codes.gate_up).is_some()
                    && affine_pipeline(down, &codes.down).is_some()
            })
    }

    fn codes_pipeline<'a>(
        &'a self,
        kernel: &'static str,
        stack: ExpertStack,
        family: impl Fn(&'a StreamCodes) -> &'a ByHeader,
    ) -> Result<&'a MetalPipeline, MetalError> {
        let codes = self.codes.as_ref().ok_or(MetalError::InvalidShape {
            kernel,
            reason: NO_CODES.to_owned(),
        })?;
        affine_pipeline(stack, family(codes)).ok_or_else(|| MetalError::InvalidShape {
            kernel,
            reason: format!("no product over the codes reads {:?}", stack.format),
        })
    }

    /// **A pass of one row's route with its routed gate and up products** (`stream_route_gate_up_one_row_affine`): what
    /// [`Self::route_order_one_row`] writes, word for word, and the activated rows [`Self::gate_up`] writes
    /// after it (a device test holds them so): every threadgroup works out the route from the logits, one writes it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn route_gate_up_one_row<'a>(
        &'a self,
        shape: RoutedShape,
        road: ExpertRoad,
        (gate, up): (ExpertStack, ExpertStack),
        (gate_planes, up_planes): (impl KernelInput<'a>, impl KernelInput<'a>),
        (logits, input): (impl KernelInput<'a>, impl KernelInput<'a>),
        (ids, weights, gates): (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        (order, slot_of, offsets, work, items): (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        activated: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let refused = |reason: String| MetalError::InvalidShape {
            kernel: "stream_route_gate_up_one_row_affine",
            reason,
        };
        if shape.rows() != 1 || shape.top_k() > ROUTE_MOST_TOP_K || !gate.pairs_with(up) {
            return Err(refused(format!(
                "a pass of {} rows, {} ranks, or stacks that do not pair",
                shape.rows(),
                shape.top_k()
            )));
        }
        let BlockFormat::Affine(setting) = gate.format else {
            return Err(refused(format!("a stack of {:?}", gate.format)));
        };
        let (family, tiles, threads) = match (road, self.codes.as_ref()) {
            (ExpertRoad::Lanes, _) => (
                &self.route_gate_up_one_row,
                shape.width().div_ceil(32),
                ONE_ROW_GATE_UP_THREADS,
            ),
            (ExpertRoad::Codes, Some(codes)) => (
                &codes.route_gate_up_one_row,
                shape.width() / CODES_ROUTED_COLUMNS,
                ROUTE_THREADS,
            ),
            (ExpertRoad::Codes, None) => return Err(refused(NO_CODES.to_owned())),
        };
        let pipeline = affine_expert_index(setting.bits(), setting.group())
            .and_then(|index| family.of(index, setting))
            .ok_or_else(|| refused(format!("no product of {setting:?} runs on this device")))?;
        let words = gate.words(shape.width(), shape.hidden(), up, shape.top_k())?;
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        at_least(
            "gate_planes",
            gate_planes.byte_len(),
            gate.stack_bytes(shape.experts()),
        )?;
        at_least(
            "up_planes",
            up_planes.byte_len(),
            up.stack_bytes(shape.experts()),
        )?;
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("order", order.byte_len(), shape.slot_bytes())?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("offsets", offsets.byte_len(), shape.offset_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                logits.bind(),
                gate_planes.bind(),
                up_planes.bind(),
                input.bind(),
                ids.bind(),
                weights.bind(),
                gates.bind(),
                order.bind(),
                slot_of.bind(),
                offsets.bind(),
                work.bind(),
                items.bind(),
                activated.bind(),
                MetalBinding::Inline(shape.route_words()),
                MetalBinding::Inline(words),
            ],
            [shape.top_k(), tiles, 1],
            [threads, 1, 1],
        ))
    }

    /// **A pass of one row's routed down products with the combine** (`stream_down_combine_one_row_affine`): the block
    /// output [`Self::down`] then [`Self::combine`] write, word for word (a device test holds them so), from the ranks'
    /// experts `ids` and activated rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down_combine_one_row<'a>(
        &'a self,
        shape: RoutedShape,
        road: ExpertRoad,
        down: ExpertStack,
        planes: impl KernelInput<'a>,
        (activated, ids, weights, shared, gates): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        combined: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let refused = |reason: String| MetalError::InvalidShape {
            kernel: "stream_down_combine_one_row_affine",
            reason,
        };
        if shape.rows() != 1 || shape.top_k() > ROUTE_MOST_TOP_K {
            return Err(refused(format!(
                "a pass of {} rows or {} ranks",
                shape.rows(),
                shape.top_k()
            )));
        }
        let BlockFormat::Affine(setting) = down.format else {
            return Err(refused(format!("a stack of {:?}", down.format)));
        };
        let (family, threads) = match (road, self.codes.as_ref()) {
            (ExpertRoad::Lanes, _) => (&self.down_combine_one_row, ONE_ROW_GATE_UP_THREADS),
            (ExpertRoad::Codes, Some(codes)) => (
                &codes.down_combine_one_row,
                shape.top_k() * CODES_SPLIT * SIMD_WIDTH,
            ),
            (ExpertRoad::Codes, None) => return Err(refused(NO_CODES.to_owned())),
        };
        let pipeline = affine_expert_index(setting.bits(), setting.group())
            .and_then(|index| family.of(index, setting))
            .filter(|pipeline| pipeline.max_threads_per_threadgroup() >= threads)
            .ok_or_else(|| refused(format!("no product of {setting:?} runs on this device")))?;
        let words = down.words(shape.hidden(), shape.width(), down, shape.top_k())?;
        at_least(
            "planes",
            planes.byte_len(),
            down.stack_bytes(shape.experts()),
        )?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("shared", shared.byte_len(), shape.hidden_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("combined", combined.byte_len(), shape.hidden_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                planes.bind(),
                activated.bind(),
                ids.bind(),
                weights.bind(),
                shared.bind(),
                gates.bind(),
                combined.bind(),
                MetalBinding::Inline(words),
            ],
            [shape.hidden().div_ceil(32), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The pair of [`LONE_ROUTED_PAIRS`] (its index and the routed setting) a lone decode row's routed block runs in MLX's `qmv` order** over these stacks
    /// and the shared expert's planes (`[gate, up, down]`) on this device, else the refusal that names what it does not
    /// hold: one row of a hidden size of whole 128-wide steps; the routed gate, up and down of one MLX affine setting in
    /// 32-row groups, `width` rows a whole number of [`LONE_ROUTED_TILE`], of 64-row blocks and of 128-column steps; the shared gate and up one plane of
    /// `LONE_ROUTED_ROWS`-row multiples over the hidden size, its down the hidden size over its rows in the same setting;
    /// a pair listed, and pipelines that run its threads.
    fn lone_routed_pair(
        &self,
        shape: RoutedShape,
        (gate, up, down): (ExpertStack, ExpertStack, ExpertStack),
        [shared_gate, shared_up, shared_down]: [LonePlane; 3],
    ) -> Result<(usize, tenta_execution_artifact::AffineResident), MetalError> {
        let refused = |reason: String| MetalError::InvalidShape {
            kernel: "stream_lone_route_gate_up_affine",
            reason,
        };
        let BlockFormat::Affine(setting) = gate.format else {
            return Err(refused(format!("a routed stack of {:?}", gate.format)));
        };
        // the launches' words are `ExpertStack::words`': the gate and up of whole 64-row blocks (`width` rows), the down
        // over whole 128-column steps (`width` columns), so such a shape falls back here and is never refused at encode
        if shape.rows() != 1
            || !shape.hidden().is_multiple_of(128)
            || !shape.hidden().is_multiple_of(LONE_DOWN_ROWS)
            || !shape.width().is_multiple_of(LONE_ROUTED_TILE)
            || !shape
                .width()
                .is_multiple_of(crate::stream_shape::PROMPT_EXPERT_TILE)
            || !shape.width().is_multiple_of(128)
            || !gate.pairs_with(up)
            || !gate.pairs_with(down)
            || gate.shift != 5
        {
            return Err(refused(format!(
                "a pass of {} rows, hidden {}, width {}, or stacks not of one setting in 32-row groups",
                shape.rows(),
                shape.hidden(),
                shape.width()
            )));
        }
        let shared = shared_gate.setting;
        if shared_up != shared_gate
            || shared_gate.columns as usize != shape.hidden()
            || !(shared_gate.rows as usize).is_multiple_of(LONE_ROUTED_ROWS)
            || shared_gate.steps().is_err()
            || shared_down.setting != shared
            || shared_down.rows as usize != shape.hidden()
            || shared_down.columns != shared_gate.rows
            || shared_down.steps().is_err()
        {
            return Err(refused(format!(
                "a shared expert of {shared_gate:?}, {shared_up:?} and {shared_down:?} over hidden {}",
                shape.hidden()
            )));
        }
        let pair = LONE_ROUTED_PAIRS
            .iter()
            .position(|(routed, shared_pair)| {
                *routed == (setting.bits(), setting.group())
                    && *shared_pair == (shared.bits(), shared.group())
            })
            .ok_or_else(|| {
                refused(format!(
                    "no lone routed block of {setting:?} beside a shared expert of {shared:?}"
                ))
            })?;
        let threads = (shape.top_k() + 1) * SIMD_WIDTH;
        let gate_up = self.lone_route_gate_up.of(pair, setting);
        let down_combine = self.lone_down_combine.of(pair, setting);
        if gate_up.is_none()
            || down_combine.is_none_or(|pipeline| pipeline.max_threads_per_threadgroup() < threads)
        {
            return Err(refused(format!(
                "no lone routed block of {setting:?} runs on this device with {} ranks",
                shape.top_k()
            )));
        }
        Ok((pair, setting))
    }

    /// **Whether a lone decode row's routed block runs in MLX's `qmv` order** ([`Self::lone_route_logits`],
    /// [`Self::lone_route_gate_up`], [`Self::lone_down_combine`]) over these stacks and the shared expert's planes on
    /// this device ([`Self::lone_routed_pair`]'s rule); else the row runs the one-row launches.
    pub(crate) fn lone_routed_serves(
        &self,
        shape: RoutedShape,
        stacks: (ExpertStack, ExpertStack, ExpertStack),
        shared: [LonePlane; 3],
    ) -> bool {
        self.lone_routed_pair(shape, stacks, shared).is_ok()
    }

    /// `LonePlaneParams` of a shared expert's plane: its rows, columns, 128-wide steps and header.
    fn lone_plane_words(plane: LonePlane) -> Result<Vec<u8>, MetalError> {
        Ok(crate::stream_shape::words(&[
            plane.rows,
            plane.columns,
            plane.steps()?,
            crate::kernels::affine_header(plane.setting),
        ]))
    }

    /// **A lone decode row's router logits in MLX's one-row `gemv` order** (`stream_lone_route_logits_f32`): `logits`
    /// holds the experts' logits, then the shared expert's gate logit, each lane `l` an `fma` chain over the columns
    /// `128 i + 4 l + t`, the lanes met by the xor tree (its bits [`crate::test_support::lone_route_logits_oracle`]'s).
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a pass of several rows or a hidden size of no whole 128-wide steps;
    /// [`MetalError::BufferTooSmall`] for a short buffer.
    pub(crate) fn lone_route_logits<'a>(
        &'a self,
        shape: RoutedShape,
        input: impl KernelInput<'a>,
        router: impl KernelInput<'a>,
        shared_gate: impl KernelInput<'a>,
        logits: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if shape.rows() != 1 || !shape.hidden().is_multiple_of(128) {
            return Err(MetalError::InvalidShape {
                kernel: "stream_lone_route_logits_f32",
                reason: format!(
                    "a pass of {} rows, or a hidden size of {} is not whole 128-wide steps",
                    shape.rows(),
                    shape.hidden()
                ),
            });
        }
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("router", router.byte_len(), shape.router_bytes())?;
        at_least("shared_gate", shared_gate.byte_len(), shape.hidden() * 4)?;
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        let pipeline = if shape.router_bf16() {
            &self.lone_route_logits_bf16r
        } else {
            &self.lone_route_logits
        };
        let threads = fixed_threads(pipeline, LONE_LOGIT_GROUPS * SIMD_WIDTH)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                input.bind(),
                router.bind(),
                shared_gate.bind(),
                logits.bind(),
                MetalBinding::Inline(shape.route_words()),
            ],
            [(shape.experts() + 1).div_ceil(LONE_LOGIT_GROUPS), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **A lone decode row's route with the routed and the shared gate and up products in MLX's `qmv` order**
    /// (`stream_lone_route_gate_up_affine`): what [`Self::route_order_one_row`] writes, word for word, the ranks'
    /// activated rows as [`Self::route_gate_up_one_row`] activates them, and the shared expert's activated row as
    /// [`Self::lone_gated`] activates it, each product's sums in the `qmv` order (its bits
    /// [`crate::test_support::lone_qmv_oracle`]'s). The slot order and its work list (`order`, `slot_of`, `offsets`,
    /// `work`, `items`) are written for parity with [`Self::route_order_one_row`] alone: no lone launch reads them
    /// ([`Self::lone_down_combine`] reads the route's ids and weights), and the device test holds them word for word.
    ///
    /// # Errors
    ///
    /// [`Self::lone_routed_pair`]'s refusal, and a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lone_route_gate_up<'a>(
        &'a self,
        shape: RoutedShape,
        (gate, up, down): (ExpertStack, ExpertStack, ExpertStack),
        shared: [LonePlane; 3],
        (gate_planes, up_planes, shared_gate, shared_up): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        (logits, input): (impl KernelInput<'a>, impl KernelInput<'a>),
        (ids, weights, gates): (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        (order, slot_of, offsets, work, items): (
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
            impl KernelOutput<'a>,
        ),
        (activated, shared_activated): (impl KernelOutput<'a>, impl KernelOutput<'a>),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (pair, setting) = self.lone_routed_pair(shape, (gate, up, down), shared)?;
        let pipeline =
            self.lone_route_gate_up
                .at("stream_lone_route_gate_up_affine", pair, setting)?;
        let plane = shared[0];
        let words = gate.words(shape.width(), shape.hidden(), up, shape.top_k())?;
        at_least("logits", logits.byte_len(), shape.logits_bytes())?;
        at_least(
            "gate_planes",
            gate_planes.byte_len(),
            gate.stack_bytes(shape.experts()),
        )?;
        at_least(
            "up_planes",
            up_planes.byte_len(),
            up.stack_bytes(shape.experts()),
        )?;
        at_least("shared_gate", shared_gate.byte_len(), plane.weight_bytes())?;
        at_least("shared_up", shared_up.byte_len(), plane.weight_bytes())?;
        at_least("input", input.byte_len(), shape.hidden_bytes())?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("order", order.byte_len(), shape.slot_bytes())?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("offsets", offsets.byte_len(), shape.offset_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        at_least(
            "shared_activated",
            shared_activated.byte_len(),
            plane.rows as usize * 4,
        )?;
        let tiles = (plane.rows as usize).div_ceil(LONE_ROUTED_TILE)
            + shape.top_k() * (shape.width() / LONE_ROUTED_TILE);
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                logits.bind(),
                gate_planes.bind(),
                up_planes.bind(),
                input.bind(),
                ids.bind(),
                weights.bind(),
                gates.bind(),
                order.bind(),
                slot_of.bind(),
                offsets.bind(),
                work.bind(),
                items.bind(),
                activated.bind(),
                shared_gate.bind(),
                shared_up.bind(),
                shared_activated.bind(),
                MetalBinding::Inline(shape.route_words()),
                MetalBinding::Inline(words),
                MetalBinding::Inline(Self::lone_plane_words(plane)?),
            ],
            [tiles, 1, 1],
            [fixed_threads(pipeline, LONE_ROUTED_THREADS)?, 1, 1],
        ))
    }

    /// **A lone decode row's routed and shared down products with the combine in MLX's `qmv` order**
    /// (`stream_lone_down_combine_affine`): each rank's and the shared expert's down rows in the `qmv` order (their bits
    /// [`crate::test_support::lone_qmv_oracle`]'s), then the combine [`Self::combine`] writes over them, from the ranks'
    /// experts `ids`, weights and activated rows and the shared expert's gate and activated row.
    ///
    /// # Errors
    ///
    /// [`Self::lone_routed_pair`]'s refusal, and a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lone_down_combine<'a>(
        &'a self,
        shape: RoutedShape,
        (gate, up, down): (ExpertStack, ExpertStack, ExpertStack),
        shared: [LonePlane; 3],
        (planes, shared_down): (impl KernelInput<'a>, impl KernelInput<'a>),
        (activated, shared_activated, ids, weights, gates): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        combined: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (pair, setting) = self.lone_routed_pair(shape, (gate, up, down), shared)?;
        let pipeline =
            self.lone_down_combine
                .at("stream_lone_down_combine_affine", pair, setting)?;
        let plane = shared[2];
        let words = down.words(shape.hidden(), shape.width(), down, shape.top_k())?;
        at_least(
            "planes",
            planes.byte_len(),
            down.stack_bytes(shape.experts()),
        )?;
        at_least("shared_down", shared_down.byte_len(), plane.weight_bytes())?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        at_least(
            "shared_activated",
            shared_activated.byte_len(),
            plane.columns as usize * 4,
        )?;
        at_least("ids", ids.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("combined", combined.byte_len(), shape.hidden_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                planes.bind(),
                activated.bind(),
                ids.bind(),
                weights.bind(),
                gates.bind(),
                shared_down.bind(),
                shared_activated.bind(),
                combined.bind(),
                MetalBinding::Inline(words),
                MetalBinding::Inline(Self::lone_plane_words(plane)?),
            ],
            [shape.hidden() / LONE_DOWN_ROWS, 1, 1],
            [
                fixed_threads(pipeline, (shape.top_k() + 1) * SIMD_WIDTH)?,
                1,
                1,
            ],
        ))
    }

    /// **The grouped down product**: each sorted position's `hidden` outputs from its activated row and its expert's
    /// plane, in a decode row's own order as [`Self::gate_up`]'s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down<'a>(
        &'a self,
        shape: RoutedShape,
        road: ExpertRoad,
        down: ExpertStack,
        planes: impl KernelInput<'a>,
        activated: impl KernelInput<'a>,
        work: impl KernelInput<'a>,
        items: impl KernelInput<'a>,
        outputs: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (pipeline, threads, tiles) = match road {
            ExpertRoad::Lanes => {
                let (pipeline, threads) =
                    stack_pipeline((&self.down, &self.affine_down), down, shape.width())?;
                (pipeline, threads, shape.expert_groups(down, shape.hidden()))
            }
            ExpertRoad::Codes => (
                self.codes_pipeline("stream_codes_down_affine", down, |codes| &codes.down)?,
                CODES_SPLIT * SIMD_WIDTH,
                [
                    shape.work_items(),
                    shape.hidden().div_ceil(CODES_DOWN_ROWS),
                    1,
                ],
            ),
        };
        let words = down.words(shape.hidden(), shape.width(), down, shape.top_k())?;
        at_least(
            "planes",
            planes.byte_len(),
            down.stack_bytes(shape.experts()),
        )?;
        at_least("activated", activated.byte_len(), shape.activated_bytes())?;
        at_least("work", work.byte_len(), shape.work_bytes())?;
        at_least("items", items.byte_len(), 4)?;
        at_least("outputs", outputs.byte_len(), shape.output_bytes())?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                planes.bind(),
                activated.bind(),
                work.bind(),
                items.bind(),
                outputs.bind(),
                MetalBinding::Inline(words),
            ],
            tiles,
            [threads, 1, 1],
        ))
    }

    /// **The combine**: each row's experts' outputs weighted in ascending order, then its shared expert's gated output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combine<'a>(
        &'a self,
        shape: RoutedShape,
        outputs: impl KernelInput<'a>,
        slot_of: impl KernelInput<'a>,
        weights: impl KernelInput<'a>,
        shared: impl KernelInput<'a>,
        gates: impl KernelInput<'a>,
        combined: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        at_least("outputs", outputs.byte_len(), shape.output_bytes())?;
        at_least("slot_of", slot_of.byte_len(), shape.slot_bytes())?;
        at_least("weights", weights.byte_len(), shape.slot_bytes())?;
        at_least("shared", shared.byte_len(), shape.hidden_bytes())?;
        at_least("gates", gates.byte_len(), shape.gate_bytes())?;
        at_least("combined", combined.byte_len(), shape.hidden_bytes())?;
        let threads = STREAM_ELEMENT_THREADS.min(self.combine.max_threads_per_threadgroup());
        Ok(MetalDispatch::checked(
            &self.combine,
            vec![
                outputs.bind(),
                slot_of.bind(),
                weights.bind(),
                shared.bind(),
                gates.bind(),
                combined.bind(),
                MetalBinding::Inline(shape.combine_words()),
            ],
            [(shape.rows() * shape.hidden()).div_ceil(threads), 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The indexer's prep**: every row's four query heads normed and turned at its position into `queries`, and the
    /// key of every block a row closes pooled from the pass's raw keys and its seat's ring into the index lane. Where every
    /// run is one row ([`StreamRows::rings_in_prep`]) it writes the rings too, and [`Self::qsa_ring`] is not run.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_prep<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        turns: impl KernelInput<'a>,
        gains: [impl KernelInput<'a>; 2],
        ring: impl KernelOutput<'a>,
        table: impl KernelInput<'a>,
        queries: impl KernelOutput<'a>,
        index_keys: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_qsa_prep_f32";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        let count = rows.rows();
        at_least(
            "projected",
            projected.byte_len(),
            count * shape.projected_stride() * 4,
        )?;
        at_least("turns", turns.byte_len(), count * QSA_TURNS * 4)?;
        let [query_gain, key_gain] = gains;
        at_least("query_gain", query_gain.byte_len(), INDEX_WIDTH * 4)?;
        at_least("key_gain", key_gain.byte_len(), INDEX_WIDTH * 4)?;
        at_least(
            "ring",
            ring.byte_len(),
            rows.records() * shape.ring_stride() * 4,
        )?;
        at_least(
            "queries",
            queries.byte_len(),
            count * INDEX_HEADS * INDEX_WIDTH * 4,
        )?;
        rows.hold_table(
            k,
            table.host_bytes(),
            index_keys.byte_len() / QSA_LANE_BLOCK_BYTES,
        )?;
        let threads = fixed_threads(&self.qsa_prep, QSA_PREP_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.qsa_prep,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                turns.bind(),
                query_gain.bind(),
                key_gain.bind(),
                ring.bind(),
                table.bind(),
                queries.bind(),
                index_keys.bind(),
                MetalBinding::Inline(shape.prep_words(rows)),
            ],
            [count, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The rings after the pass**: the raw keys of each seat's open block at its last row, run after the prep.
    pub(crate) fn qsa_ring<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        projected: impl KernelInput<'a>,
        ring: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_qsa_ring_f32", rows, rows_buffer.host_bytes())?;
        at_least(
            "projected",
            projected.byte_len(),
            rows.rows() * shape.projected_stride() * 4,
        )?;
        at_least(
            "ring",
            ring.byte_len(),
            rows.records() * shape.ring_stride() * 4,
        )?;
        let (groups, threads) = element_groups(&self.qsa_ring, rows.rows() * INDEX_WIDTH);
        Ok(MetalDispatch::checked(
            &self.qsa_ring,
            vec![
                projected.bind(),
                rows_buffer.bind(),
                ring.bind(),
                MetalBinding::Inline(shape.ring_words(rows)),
            ],
            groups,
            threads,
        ))
    }

    /// **Every complete block's score** of every row, `tenta_schedule::qsa::score` bit for bit, in the tiling
    /// [`QsaShape::score_rows`] chooses.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_scores<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        queries: impl KernelInput<'a>,
        index_keys: impl KernelInput<'a>,
        table: impl KernelInput<'a>,
        scores: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let group_rows = shape.score_rows(rows);
        self.qsa_scores_in_groups(
            shape,
            rows,
            (rows_buffer, queries, index_keys, table),
            scores,
            group_rows,
        )
    }

    /// [`Self::qsa_scores`] with `group_rows` rows a threadgroup, one or [`QSA_SCORE_ROWS`]: the same bits either way.
    pub(crate) fn qsa_scores_in_groups<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        (rows_buffer, queries, index_keys, table): (
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
            impl KernelInput<'a>,
        ),
        scores: impl KernelOutput<'a>,
        group_rows: usize,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_qsa_scores_f32";
        if group_rows != 1 && group_rows != QSA_SCORE_ROWS {
            return Err(MetalError::InvalidShape {
                kernel: k,
                reason: format!("{group_rows} rows a threadgroup: one or {QSA_SCORE_ROWS}"),
            });
        }
        held_rows(k, rows, rows_buffer.host_bytes())?;
        shape.hold(rows)?;
        let count = rows.rows();
        at_least(
            "queries",
            queries.byte_len(),
            count * INDEX_HEADS * INDEX_WIDTH * 4,
        )?;
        at_least(
            "scores",
            scores.byte_len(),
            count * shape.score_stride() * 4,
        )?;
        rows.hold_table(
            k,
            table.host_bytes(),
            index_keys.byte_len() / QSA_LANE_BLOCK_BYTES,
        )?;
        let threads = fixed_threads(&self.qsa_scores, QSA_SCORE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.qsa_scores,
            vec![
                queries.bind(),
                index_keys.bind(),
                table.bind(),
                rows_buffer.bind(),
                scores.bind(),
                MetalBinding::Inline(shape.score_words(rows, group_rows)),
            ],
            shape.score_groups(rows, group_rows),
            [threads, 1, 1],
        ))
    }

    /// **Every row's mask of attended blocks** from its scores, `tenta_schedule::qsa::select_words` bit for bit.
    pub(crate) fn qsa_select<'a>(
        &'a self,
        shape: QsaShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        scores: impl KernelInput<'a>,
        mask: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_qsa_select_u32", rows, rows_buffer.host_bytes())?;
        shape.hold(rows)?;
        let count = rows.rows();
        at_least(
            "scores",
            scores.byte_len(),
            count * shape.score_stride() * 4,
        )?;
        at_least("mask", mask.byte_len(), count * shape.mask_stride() * 4)?;
        let threads = fixed_threads(&self.qsa_select, QSA_SELECT_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.qsa_select,
            vec![
                scores.bind(),
                rows_buffer.bind(),
                mask.bind(),
                MetalBinding::Inline(shape.select_words(rows)),
            ],
            [count, 1, 1],
            [threads, 1, 1],
        ))
    }

    /// **The attention over each row's selected blocks** from the paged half cache: a row whose walk is long writes its
    /// splits' parts to `partials`, and [`Self::masked_combine`] then writes its output. Each output is written gated
    /// where the shape is [`MaskedAttentionShape::gated`] (`gate` the gate's values), else ungated (`gate` unread, any
    /// binding).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn masked_attention<'a>(
        &'a self,
        shape: MaskedAttentionShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        query: impl KernelInput<'a>,
        cache: [impl KernelInput<'a>; 2],
        table: impl KernelInput<'a>,
        mask: impl KernelInput<'a>,
        (output, partials): (impl KernelOutput<'a>, impl KernelOutput<'a>),
        gate: impl KernelInput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_masked_attention_f16";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        shape.hold(rows)?;
        let count = rows.rows();
        let [keys, values] = cache;
        at_least("query", query.byte_len(), count * shape.row_values() * 4)?;
        at_least("mask", mask.byte_len(), count * shape.mask_stride() * 4)?;
        at_least("output", output.byte_len(), count * shape.row_values() * 4)?;
        at_least("partials", partials.byte_len(), shape.partial_bytes(count))?;
        at_least("gate", gate.byte_len(), shape.gate_bytes(count))?;
        let pool_blocks = keys.byte_len().min(values.byte_len()) / shape.pool_block_bytes();
        rows.hold_table(k, table.host_bytes(), pool_blocks)?;
        let pipeline = if shape.widest() && !any_width_asked() {
            &self.masked_attention_w256
        } else {
            &self.masked_attention
        };
        let threads = fixed_threads(pipeline, MASKED_ATTENTION_THREADS)?;
        Ok(MetalDispatch::checked(
            pipeline,
            vec![
                query.bind(),
                keys.bind(),
                values.bind(),
                output.bind(),
                table.bind(),
                rows_buffer.bind(),
                mask.bind(),
                MetalBinding::Inline(shape.words(rows)),
                partials.bind(),
                gate.bind(),
            ],
            [shape.query_heads(), count, shape.most_splits()],
            [threads, 1, 1],
        ))
    }

    /// **The output of each (head, row) that [`Self::masked_attention`] walked in several splits**, from their parts
    /// in split order; every other row's output is left as that kernel wrote it.
    pub(crate) fn masked_combine<'a>(
        &'a self,
        shape: MaskedAttentionShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        partials: impl KernelInput<'a>,
        output: impl KernelOutput<'a>,
        gate: impl KernelInput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let k = "stream_masked_combine_f32";
        held_rows(k, rows, rows_buffer.host_bytes())?;
        let count = rows.rows();
        at_least("partials", partials.byte_len(), shape.partial_bytes(count))?;
        at_least("gate", gate.byte_len(), shape.gate_bytes(count))?;
        at_least("output", output.byte_len(), count * shape.row_values() * 4)?;
        let threads = fixed_threads(&self.masked_combine, MASKED_COMBINE_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.masked_combine,
            vec![
                partials.bind(),
                output.bind(),
                rows_buffer.bind(),
                MetalBinding::Inline(shape.words(rows)),
                gate.bind(),
            ],
            [shape.query_heads(), count, 1],
            [threads, 1, 1],
        ))
    }

    /// **The n-gram layer's gate**: each row's branches' gated values `u` and their norm `n` from its stream, its key
    /// product's rows and its value product's row (`gains`: the key's, the query's and the convolution's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ngram_gate<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        stream: impl KernelInput<'a>,
        keys: impl KernelInput<'a>,
        values: impl KernelInput<'a>,
        gains: [impl KernelInput<'a>; 3],
        gated: impl KernelOutput<'a>,
        normed: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let count = rows.rows();
        let width = shape.width();
        at_least("stream", stream.byte_len(), count * width * 4)?;
        at_least("keys", keys.byte_len(), count * shape.key_stride() * 4)?;
        at_least(
            "values",
            values.byte_len(),
            count * shape.value_stride() * 4,
        )?;
        let [key_gain, query_gain, conv_gain] = gains;
        for (argument, gain) in [
            ("key_gain", key_gain.byte_len()),
            ("query_gain", query_gain.byte_len()),
            ("conv_gain", conv_gain.byte_len()),
        ] {
            at_least(argument, gain, width * 4)?;
        }
        at_least("gated", gated.byte_len(), count * width * 4)?;
        at_least("normed", normed.byte_len(), count * width * 4)?;
        let threads = fixed_threads(&self.ngram_gate, STREAM_NORM_THREADS)?;
        Ok(MetalDispatch::checked(
            &self.ngram_gate,
            vec![
                stream.bind(),
                keys.bind(),
                values.bind(),
                key_gain.bind(),
                query_gain.bind(),
                conv_gain.bind(),
                gated.bind(),
                normed.bind(),
                MetalBinding::Inline(shape.gate_words()),
            ],
            [shape.branches(), count, 1],
            [threads, 1, 1],
        ))
    }

    /// **The n-gram layer's convolution and its addition to the stream**: `R += u + silu(conv(n))`, the earlier rows'
    /// `n` from the pass or from each seat's history.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ngram_conv<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        gated: impl KernelInput<'a>,
        history: impl KernelInput<'a>,
        conv: impl KernelInput<'a>,
        stream: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_ngram_conv_f32", rows, rows_buffer.host_bytes())?;
        let (count, width) = (rows.rows(), shape.width());
        at_least("normed", normed.byte_len(), count * width * 4)?;
        at_least("gated", gated.byte_len(), count * width * 4)?;
        at_least(
            "history",
            history.byte_len(),
            rows.records() * shape.history_stride() * 4,
        )?;
        at_least("conv", conv.byte_len(), width * shape.taps() * 4)?;
        at_least("stream", stream.byte_len(), count * width * 4)?;
        conv_fours("stream_ngram_conv_f32", width)?;
        let (groups, threads) = element_groups(&self.ngram_conv, count * width / 4);
        Ok(MetalDispatch::checked(
            &self.ngram_conv,
            vec![
                normed.bind(),
                gated.bind(),
                history.bind(),
                conv.bind(),
                rows_buffer.bind(),
                stream.bind(),
                MetalBinding::Inline(shape.conv_words(rows)),
            ],
            groups,
            threads,
        ))
    }

    /// **The histories after the pass**: each seat's last rows' `n`, run after the convolution.
    pub(crate) fn ngram_keep<'a>(
        &'a self,
        shape: NgramShape,
        rows: &StreamRows,
        rows_buffer: impl KernelInput<'a>,
        normed: impl KernelInput<'a>,
        history: impl KernelOutput<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        held_rows("stream_ngram_keep_f32", rows, rows_buffer.host_bytes())?;
        let (count, width) = (rows.rows(), shape.width());
        at_least("normed", normed.byte_len(), count * width * 4)?;
        at_least(
            "history",
            history.byte_len(),
            rows.records() * shape.history_stride() * 4,
        )?;
        let (groups, threads) = element_groups(&self.ngram_keep, count * width);
        Ok(MetalDispatch::checked(
            &self.ngram_keep,
            vec![
                normed.bind(),
                rows_buffer.bind(),
                history.bind(),
                MetalBinding::Inline(shape.conv_words(rows)),
            ],
            groups,
            threads,
        ))
    }
}

#[cfg(test)]
#[path = "stream_kernels_device_tests.rs"]
mod device_tests;

#[cfg(test)]
#[path = "stream_attention_device_tests.rs"]
mod attention_device_tests;
