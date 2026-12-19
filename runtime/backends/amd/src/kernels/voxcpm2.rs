// =============================================================================
// File: voxcpm2.rs
// Description: VoxCPM2 on RDNA4 (ADR-0071, group 51): the resident model's planes on the card, its scratch, and the plans of a packed prompt pass, a round of patches, the LMs' step, the VAE decoder and the reference encoder's windows over `VoxOps`, the Q8 step and F16 tile products and the two paged attentions. The dense engine's program (`chunk::vox_program`) runs them over its pool's seats.
// Example: let patches = card.round(&pool, &rows, &steps, &mut submit)?;
// =============================================================================

//! **The shared reading, the card's kernels.** What the release's planes are, which of them a layer, a VAE block or
//! the reference encoder reads, the host's folds and where each context lies in a seat's record are
//! `tenta_voxcpm2::served`'s ([`VoxResident`]); this module places them on the card and writes the plans, the Apple
//! GPU's engine's passes in `VoxOps`' operations. Every product is a Q8 step or F16 tile product at its pass's width
//! rounded to a power of two of at least sixteen ([`token_pad`]: `a_rows_product_is_the_same_bits_at_every_pass_width`
//! holds a row's bits at every width), half operands and `f32` sums; the VAE's and the reference encoder's narrow
//! convolutions are `VoxOps`' `f32` dense product. No operation reads another row, so a seat's bits are those of the
//! call naming it alone.
//!
//! **Where a seat lives.** Its keys and values are blocks of the dense engine's pool, one table over both LMs' layers
//! (`tenta_pool_runtime::speech_seats`), read through its region's row of the table; the rest of the seat (both LMs'
//! last rows, the last patch and the VAE's left contexts) is one slot of [`VoxCard::records`], a record of `P` mapped at
//! the seat's prefill and given back at its release.

use std::io;

use crate::kernels::product::{Product, matrix_product, q4k_step_product};
use crate::kernels::program::{Dispatch, MAX_DISPATCHES, Program};
use crate::kernels::resident::{Kind, Plane};
use crate::memory::{ChargedAs, MemoryBuffer, MemoryKind, PoolLedger, SlotArena};
use crate::submit::NativeContext;
use tenta_execution_artifact::VoxPlaneForm;
use tenta_tts::voxcpm2::flow::{self, EulerStep};
use tenta_tts::voxcpm2::layout::{Position, SpeechPrompt};
use tenta_tts::voxcpm2::stream_state::KERNEL;
use tenta_tts::voxcpm2::tables;
pub(crate) use tenta_voxcpm2::served::REFERENCE_WINDOW_PATCHES;
use tenta_voxcpm2::served::{
    Conv, Floats, FloatsIn, Linear, Q4K_PRODUCTS, SmallLinear, StackPlanes, VoxProduct, VoxRequest,
    VoxResident, WeightBytes,
};

/// The most seats one round steps (`step_speech_rows`'s ceiling, group 51's own).
pub(crate) const MOST_SEATS: usize = tenta_device::plugin::repr::SPEECH_STEP_MAX_ROWS;
/// The most positions, and the most encoder rows, one prompt pass carries (`tenta_tts::voxcpm2::MOST_PROMPT`).
pub(crate) const MOST_PROMPT: usize = tenta_tts::voxcpm2::MOST_PROMPT;
/// The head width, heads and key heads every attention and rotation of the engine is written for (`VoxOps`'s rotation
/// and the two attentions' geometry): VoxCPM2's four stacks.
pub(crate) const ATTENTION_HEAD_WIDTH: usize = 128;
/// The latent width a frame every kernel of the engine is written for (the in-projections' contraction, the DiT's
/// out-projection, the prompt's latent rows): a kernel constraint, refused by name at the load. That the decoder's
/// latent width is the patch's is the block's own rule (`VoxMetadata::admit`), not the engine's.
pub(crate) const LATENT_WIDTH: usize = 64;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
/// A row of `q | k | v` as the rotation reads it, and the queries' row.
const QKV_WIDTH: usize = (HEADS + 2 * KV_HEADS) * ATTENTION_HEAD_WIDTH;
const Q_WIDTH: usize = HEADS * ATTENTION_HEAD_WIDTH;
/// A position's key (or value) row in halves, and a cache block's positions and bytes.
pub(crate) const KV_ROW: usize = KV_HEADS * ATTENTION_HEAD_WIDTH;
const BLOCK_POSITIONS: usize = 16;
const BLOCK_BYTES: usize = BLOCK_POSITIONS * KV_ROW * 2;
/// An attention record's bytes; a record takes `2^SEAT_SHIFT` workgroups.
const RECORD_BYTES: usize = 64;
const SEAT_SHIFT: u32 = 4;
/// The widest row `VoxOps`'s norm takes.
const NORM_MOST_WIDTH: usize = 2048;
/// The in-projections' contraction (`VoxOps`'s small product) and the dense product's step.
const SMALL_COLUMNS: usize = 64;
const DENSE_COLUMNS: usize = 8;
/// The bytes a call's uploads take past its time rows (records, row lists, a prompt's latents).
const UPLOADS_BESIDE_TIME_ROWS: usize = 4 << 20;
/// The rows a product's plane is padded to: the products' groups of rows.
const PRODUCT_ROW_GROUP: usize = 128;
/// The extra buffer's base until it is placed: a `Mat` of the extra planes carries it ([`CardPlanes::point_extra`]).
const EXTRA: u64 = u64::MAX;

/// **A VoxCPM2 geometry the engine's kernels are not written for**, refused by name at the load.
pub(crate) const VOX_GEOMETRY_REFUSED: &str = "AMD's VoxCPM2 kernels are written for 16 query heads over 2 key heads of 128 a stack, rows at most 2,048 wide, latents of 64 a frame, and a VAE whose widths are whole steps of 8";

const OP_ADD_NORM: u32 = 0;
const OP_ROPE_KV: u32 = 1;
const OP_TOKENS: u32 = 2;
const OP_SCATTER: u32 = 3;
const OP_BIAS_ACT: u32 = 4;
const OP_SILU_MUL: u32 = 5;
const OP_CFG_EULER: u32 = 6;
const OP_SMALL: u32 = 7;
const OP_DEPTHWISE: u32 = 8;
const OP_KEEP: u32 = 9;
const OP_UP_GATHER: u32 = 10;
const OP_LAST: u32 = 11;
const OP_IM2COL: u32 = 12;
const OP_DENSE: u32 = 13;

/// **Where a tiled `Q8_0` product reads VoxCPM2's epilogue** (kernel-forge's `vox::PRODUCT_EPILOGUE_ARGUMENT`): the
/// mode, its flags and the pass's rows, then six words the mode reads.
const PRODUCT_EPILOGUE_ARGUMENT: usize = 136;
/// `silu(gate) · up` into the down product's tile (`vox::EPILOGUE_SILU_MUL`).
const EPILOGUE_SILU_MUL: u32 = 1;
/// The rotation and the cache append of `q | k | v` (`vox::EPILOGUE_ROPE_KV`).
const EPILOGUE_ROPE_KV: u32 = 2;
/// [`EPILOGUE_ROPE_KV`]'s rotation flag (`vox::EPILOGUE_ROTATE`).
const EPILOGUE_ROTATE: u32 = 256;

/// A token pair's source that reads zeros.
const ZERO_SOURCE: u32 = 4;

fn refused(text: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, text.into())
}

fn narrow(value: usize) -> io::Result<u32> {
    u32::try_from(value).map_err(|_| refused(format!("{value} is past a 32-bit word")))
}

/// **The width a product of `rows` rows runs at**: a power of two of at least sixteen, the tile products' own shape.
#[must_use]
pub(crate) fn token_pad(rows: usize) -> usize {
    rows.max(16).next_power_of_two()
}

/// The tiles of 256 a row of `width` is cut into, as a shift.
fn shift_of(width: usize) -> u32 {
    width.div_ceil(256).next_power_of_two().trailing_zeros()
}

/// The bytes of a lane-major tile of `rows` rows `width` wide (whole groups of sixteen rows).
const fn tile_bytes(rows: usize, width: usize) -> usize {
    rows.next_multiple_of(16) * width * 2
}

/// The output frames of a causal convolution over `frames` frames.
const fn conv_frames(conv: &CardConv, frames: usize) -> usize {
    (conv.pad + frames - conv.kernel) / conv.stride + 1
}

/// **One `VoxOps` operation** over `rows` rows of `width`: the norm, the rotation and the guided step a workgroup a
/// row, every other a workgroup a 256-wide tile of a row.
fn op(code: u32, rows: usize, width: usize, a: [u64; 8], w: &[u32]) -> io::Result<Dispatch> {
    let shift = match code {
        OP_ADD_NORM | OP_ROPE_KV | OP_CFG_EULER => 0,
        _ => shift_of(width),
    };
    let workgroups = narrow(rows << shift)?;
    let mut arguments = vec![
        (0, u64::from(code) | ((rows as u64) << 32)),
        (8, width as u64 | (u64::from(shift) << 32)),
    ];
    for (index, address) in a.iter().enumerate() {
        arguments.push((0x10 + 8 * index, *address));
    }
    let mut words = [0_u32; 16];
    words
        .get_mut(..w.len())
        .ok_or_else(|| refused("more than sixteen operation words"))?
        .copy_from_slice(w);
    for pair in 0..8 {
        arguments.push((
            0x50 + 8 * pair,
            u64::from(words[2 * pair]) | (u64::from(words[2 * pair + 1]) << 32),
        ));
    }
    Ok(Dispatch {
        program: Program::VoxOps,
        workgroups,
        barrier: true,
        arguments,
    })
}

/// **A plan's dispatches submitted in runs the runner holds** ([`MAX_DISPATCHES`] a submission): every dispatch waits
/// for the one before it, so a cut between two runs changes no bit.
///
/// # Errors
///
/// The runner's refusal.
/// **Two chains that share nothing, run as pairs**: each of `lead`'s dispatches keeps its barrier and is followed by
/// `side`'s next without one, so the two start together; `side`'s dispatch still sees its own chain's last, which the
/// barrier in front of it waited for. A lead dispatch that waits for nothing leaves the next of `side` its own barrier,
/// and what `side` has past `lead`'s length runs as it was planned. Each chain's dispatches compute their own bits:
/// only when they start changes.
fn beside(plan: &mut Vec<Dispatch>, lead: Vec<Dispatch>, side: Vec<Dispatch>) {
    let mut side = side.into_iter();
    for dispatch in lead {
        let waits = dispatch.barrier;
        plan.push(dispatch);
        if let Some(mut next) = side.next() {
            next.barrier &= !waits;
            plan.push(next);
        }
    }
    plan.extend(side);
}

pub(crate) fn submit_in_runs(
    plan: &[Dispatch],
    submit: &mut dyn FnMut(&[Dispatch]) -> io::Result<()>,
) -> io::Result<()> {
    for run in plan.chunks(MAX_DISPATCHES) {
        submit(run)?;
    }
    Ok(())
}

/// **A seat of the engine**: how far it has spoken and its request.
#[derive(Clone, Debug)]
pub(crate) struct VoxSeat {
    /// The positions its prefill wrote (the promise's base, `tenta_pool_runtime::speech_seats`).
    pub(crate) prompt: usize,
    /// The positions its keys and values hold.
    pub(crate) positions: usize,
    /// The patch it steps next.
    pub(crate) patch: u32,
    pub(crate) walk: Vec<EulerStep>,
    pub(crate) cfg: f32,
    pub(crate) min_patches: u32,
    pub(crate) max_patches: u32,
    pub(crate) done: bool,
    /// The stop head's pair on the base LM's last hidden state, the one its next patch is conditioned on: the prompt
    /// pass's, then each LM step's. A round reads its stop from it before it plans, so a row that stops runs no LM step.
    pub(crate) stop_logits: [f32; 2],
}

impl VoxSeat {
    /// Whether the patch it steps next ends its request (`flow::stops` over its stop head's pair).
    #[must_use]
    pub(crate) const fn stops(&self) -> bool {
        flow::stops(
            self.patch,
            self.stop_logits[1] > self.stop_logits[0],
            self.min_patches,
            self.max_patches,
        )
    }
}

impl VoxSeat {
    /// The positions a seat must hold promised before its next step (the shared speech rule).
    #[must_use]
    pub(crate) const fn next_promise(&self) -> usize {
        tenta_pool_runtime::speech_seats::speech_promise(
            self.prompt,
            self.patch as usize,
            self.max_patches as usize,
        )
    }
}

/// **Where one seat's run of a pass reads and writes its keys and values**: its region's row of the block table (the
/// attention's) and the word of the table that row starts at (the rotation's block list).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeatRows {
    pub(crate) seat: usize,
    pub(crate) table_row: u64,
    pub(crate) table_word: u32,
}

/// **Each layer's key and value arena** of the pool (the base LM's layers first, then the residual LM's) and the
/// block table the rows index.
#[derive(Clone, Debug)]
pub(crate) struct PoolView {
    pub(crate) keys: Vec<u64>,
    pub(crate) values: Vec<u64>,
    pub(crate) table: u64,
}

/// **One row of a round**: a seat and its patch's starting noise, frame-major.
pub(crate) struct VoxRow<'a> {
    pub(crate) seat: usize,
    pub(crate) noise: &'a [f32],
}

/// **One row's answer.**
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoxPatch {
    pub(crate) samples: Vec<f32>,
    pub(crate) latents: Vec<f32>,
    pub(crate) stop: bool,
    pub(crate) stop_logits: [f32; 2],
}

impl VoxPatch {
    /// **Whether the patch held no number** (ABI 89, `tenta_tts::voxcpm2::flow::holds_no_number`): the stop logits that
    /// decided it, or any of its samples, not finite. Its seat steps no more, and its row answers
    /// `SpeechStepAnswerRepr::NO_NUMBER` with none of its samples written.
    #[must_use]
    pub(crate) fn holds_no_number(&self) -> bool {
        flow::holds_no_number(self.stop_logits, &self.samples)
    }
}

/// **A Q8 or Q4_K step or F16 plane and the address its offset counts from.**
#[derive(Clone, Copy, Debug)]
struct Mat {
    plane: Plane,
    base: u64,
}

impl Mat {
    /// `output (f32, the plane's rows a row) = tile · planeᵀ` over `rows` rows of the tile, at [`token_pad`]'s width. It
    /// writes and never adds: the Q8, Q4_K and F16 products read no accumulate word.
    fn product(&self, output: u64, tile: u64, rows: usize) -> io::Result<Dispatch> {
        if self.plane.kind == Kind::Q4 {
            // the `Q4_K` step's own tiles: the registry's weights, a row's bits the same at every width
            return q4k_step_product(
                self.plane,
                self.base + self.plane.offset,
                output,
                tile,
                token_pad(rows),
            );
        }
        matrix_product(Product {
            plane: self.plane,
            weights: self.base + self.plane.offset,
            scales: 0,
            output,
            activation: tile,
            tokens: token_pad(rows),
            residual: 0,
            accumulate: false,
            // a narrow plane with a long contraction takes the 32-token tile however wide the pass
            // (`product::prefers_narrow_q8_tile`): the DiT's out- and down-projections over a round of 8 seats' 176 rows,
            // 30.43 to 28.45 ms a round (evidence/TF-P02-082/amd-voxcpm2-narrow-long-20261218.md); every tile answers a
            // row the same bits
            narrow_long: true,
        })
    }

    /// **The product and the operation after it in one dispatch** where the plane is a `Q8_0` or `Q4_K` step (the tile
    /// products' epilogue, kernel-forge's `vox::product_epilogue`): the operation's rows written by the product, the
    /// same bits; an F16 plane's product writes its rows and the operation runs after it.
    fn product_then(
        &self,
        plan: &mut Vec<Dispatch>,
        (output, tile, rows): (u64, u64, usize),
        then: Then,
    ) -> io::Result<()> {
        let mut product = self.product(output, tile, rows)?;
        if !matches!(self.plane.kind, Kind::Q8 | Kind::Q4) {
            plan.push(product);
            plan.push(match then {
                Then::SiluMul { tile, width } => op(
                    OP_SILU_MUL,
                    rows,
                    width,
                    [output, tile, 0, 0, 0, 0, 0, 0],
                    &[],
                )?,
                Then::RopeKv {
                    q,
                    records,
                    table,
                    keys,
                    values,
                    lists,
                    rotate,
                } => op(
                    OP_ROPE_KV,
                    rows,
                    QKV_WIDTH,
                    [output, records, table, keys, values, lists, q, 0],
                    &[u32::from(rotate)],
                )?,
            });
            return Ok(());
        }
        // the epilogue reads a whole row's sums and writes no mirror: a product cut into contraction slices or
        // mirrored to a tensor group's peers keeps the operation after it
        let carries = |at: usize| {
            product
                .arguments
                .iter()
                .any(|&(offset, word)| offset == at && word != 0)
        };
        if carries(crate::kernels::product::SLICE_ARGUMENT)
            || carries(crate::kernels::qwen::GEMM_MXFP4_MIRROR_ARGUMENT)
        {
            return Err(refused(
                "a VoxCPM2 product epilogue beside a contraction cut or a mirror: the epilogue reads a whole row's sums \
                 and writes no mirror",
            ));
        }
        let (mode, words) = match then {
            Then::SiluMul { tile, width } => (EPILOGUE_SILU_MUL, [tile, width as u64, 0, 0, 0, 0]),
            Then::RopeKv {
                q,
                records,
                table,
                keys,
                values,
                lists,
                rotate,
            } => (
                EPILOGUE_ROPE_KV | if rotate { EPILOGUE_ROTATE } else { 0 },
                [q, records, table, keys, values, lists],
            ),
        };
        product.arguments.push((
            PRODUCT_EPILOGUE_ARGUMENT,
            u64::from(mode) | (u64::from(narrow(rows)?) << 32),
        ));
        for (index, word) in words.into_iter().enumerate() {
            product
                .arguments
                .push((PRODUCT_EPILOGUE_ARGUMENT + 8 * (index + 1), word));
        }
        plan.push(product);
        Ok(())
    }

    /// The plane's rows (the output's row stride).
    const fn rows(&self) -> usize {
        self.plane.rows
    }

    /// The plane's columns (the tile's width).
    const fn columns(&self) -> usize {
        self.plane.columns
    }
}

/// **What runs after a stack's product**: `OP_SILU_MUL` into the down product's tile, or `OP_ROPE_KV`'s rotation and
/// cache append ([`Mat::product_then`]).
enum Then {
    SiluMul {
        tile: u64,
        width: usize,
    },
    RopeKv {
        q: u64,
        records: u64,
        table: u64,
        keys: u64,
        values: u64,
        lists: u64,
        rotate: bool,
    },
}

struct CardLayer {
    attn_norm: u64,
    qkv: Mat,
    o: Mat,
    ffn_norm: u64,
    gate_up: Mat,
    down: Mat,
}

struct CardStack {
    width: usize,
    ffn: usize,
    eps: f32,
    rope: bool,
    layers: Vec<CardLayer>,
    output_norm: u64,
}

#[derive(Clone, Copy)]
struct CardLinear {
    mat: Mat,
    bias: u64,
}

#[derive(Clone, Copy)]
struct CardSmall {
    weight: u64,
    bias: u64,
    rows: usize,
}

/// **A VAE or reference product**: a half copy the tile products read where its contraction is whole 256-wide steps
/// and its rows whole 128-row groups (its bias added after, in place), else `VoxOps`' `f32` dense product over the
/// host's folded rows.
#[derive(Clone, Copy)]
enum VaeMat {
    Half(Mat),
    Dense { weight: u64, k: usize, n: usize },
}

impl VaeMat {
    const fn tiled(&self) -> bool {
        matches!(self, Self::Half(_))
    }
}

#[derive(Clone, Copy)]
struct CardUnit {
    alpha_in: u64,
    dw: u64,
    dw_bias: u64,
    alpha_mid: u64,
    mix: VaeMat,
    mix_bias: u64,
    dilation: usize,
    /// The unit's context's first float in a seat's record (the decoder) or in the reference's contexts (the encoder).
    context: usize,
}

struct CardBlock {
    inputs: usize,
    outputs: usize,
    stride: usize,
    scale: u64,
    shift: u64,
    alpha: u64,
    up: VaeMat,
    up_bias: u64,
    up_context: usize,
    units: Vec<CardUnit>,
}

struct CardVae {
    first: u64,
    first_bias: u64,
    first_context: usize,
    widen: CardSmall,
    blocks: Vec<CardBlock>,
    last_alpha: u64,
    last: u64,
    last_bias: f32,
    last_context: usize,
    last_channels: usize,
}

#[derive(Clone, Copy)]
struct CardConv {
    mat: VaeMat,
    bias: u64,
    inputs: usize,
    outputs: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    row: usize,
    /// The conv's left context's first float in the reference's contexts.
    context: usize,
}

struct CardDown {
    channels: usize,
    units: Vec<CardUnit>,
    alpha: u64,
    down: CardConv,
}

struct CardReference {
    first: CardConv,
    blocks: Vec<CardDown>,
    mu: CardConv,
    /// The floats of every left context a window carries to the next.
    contexts: usize,
}

struct CardPlanes {
    embed: Mat,
    base: CardStack,
    residual: CardStack,
    encoder: CardStack,
    dit: CardStack,
    rope: u64,
    enc_in: CardSmall,
    cls: u64,
    enc_to_lm: CardLinear,
    lm_to_dit: CardLinear,
    res_to_dit: CardLinear,
    fusion: CardLinear,
    fsq_in: CardLinear,
    fsq_out: CardLinear,
    stop_proj: CardLinear,
    stop_head: Mat,
    dit_in: CardSmall,
    dit_cond: CardSmall,
    dit_out: CardLinear,
    time: [CardLinear; 2],
    dt: [CardLinear; 2],
    time_delta: u64,
    vae: CardVae,
    reference: CardReference,
}

/// **What a load reads on the host**: the weights span's bytes of the planes the host folds, dequantises or pads,
/// kept as the load writes them (`tenta_voxcpm2::served::WeightBytes`); a plane the card reads in place is never
/// copied.
#[derive(Default)]
pub(crate) struct VoxCapture {
    /// `(offset, bytes)` of each plane kept, in offset order.
    ranges: Vec<(u64, Vec<u8>)>,
}

impl VoxCapture {
    /// **The planes of `metadata` the host reads**: every plane outside the Q8 and Q4_K steps, and a step plane of rows
    /// that are no whole 128-row group (padded on the host).
    ///
    /// # Errors
    ///
    /// Metadata whose planes are not VoxCPM2's.
    pub(crate) fn of(metadata: &tenta_execution_artifact::ResidentMetadata) -> io::Result<Self> {
        let planes = tenta_voxcpm2::served::planes_by_name(metadata)
            .map_err(|refusal| refused(refusal.0))?;
        let mut ranges: Vec<(u64, Vec<u8>)> = planes
            .values()
            .filter(|plane| {
                !matches!(plane.form, VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep)
                    || !plane.rows.is_multiple_of(PRODUCT_ROW_GROUP)
            })
            .map(|plane| (plane.offset as u64, vec![0; plane.bytes]))
            .collect();
        ranges.sort_unstable_by_key(|(offset, _)| *offset);
        Ok(Self { ranges })
    }

    /// Keeps whatever of `bytes`, written at `offset` of the weights span, lies in a kept plane.
    pub(crate) fn keep(&mut self, offset: u64, bytes: &[u8]) {
        let end = offset + bytes.len() as u64;
        let first = self
            .ranges
            .partition_point(|(start, kept)| *start + kept.len() as u64 <= offset);
        for (start, kept) in &mut self.ranges[first..] {
            if *start >= end {
                break;
            }
            let stop = *start + kept.len() as u64;
            let from = offset.max(*start);
            let until = end.min(stop);
            if from >= until {
                continue;
            }
            let (into, out) = ((from - *start) as usize, (from - offset) as usize);
            let length = (until - from) as usize;
            kept[into..into + length].copy_from_slice(&bytes[out..out + length]);
        }
    }
}

impl WeightBytes for VoxCapture {
    fn read(&self, offset: usize, bytes: usize) -> Result<Vec<u8>, tenta_tts::TtsRefusal> {
        let offset = offset as u64;
        self.ranges
            .iter()
            .find(|(start, kept)| {
                *start <= offset && offset + bytes as u64 <= *start + kept.len() as u64
            })
            .map(|(start, kept)| {
                let at = (offset - start) as usize;
                kept[at..at + bytes].to_vec()
            })
            .ok_or_else(|| {
                tenta_tts::TtsRefusal(format!(
                    "{bytes} bytes at {offset} lie in no plane the load kept on the host"
                ))
            })
    }
}

/// **The host's bytes of the card's extra planes**: the VAE's and the reference encoder's half copies and the narrow
/// product planes padded to whole 128-row groups, each 4 KiB aligned.
#[derive(Default)]
struct Extra {
    bytes: Vec<u8>,
}

impl Extra {
    fn push(&mut self, data: &[u8]) -> u64 {
        let at = self.bytes.len().next_multiple_of(4096);
        self.bytes.resize(at, 0);
        self.bytes.extend_from_slice(data);
        at as u64
    }

    /// `values` (`rows x columns`, row-major) as a half plane the tile products read.
    fn half(&mut self, values: &[f32], rows: usize, columns: usize) -> Plane {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| crate::kernels::gemm::half_bits(*value).to_le_bytes())
            .collect();
        let at = self.push(&bytes);
        crate::kernels::resident::row_major(at, rows, columns, Kind::F16)
    }
}

/// **A load's plane reader**: where an `f32` run lies on the card, its values on the host, and the extra planes it
/// lays out.
struct Placing<'a> {
    weights_base: u64,
    derived_va: u64,
    derived: &'a [f32],
    capture: &'a VoxCapture,
    extra: Extra,
}

impl Placing<'_> {
    fn floats(&self, f: Floats) -> u64 {
        match f.of {
            FloatsIn::Weights => self.weights_base + f.offset as u64,
            FloatsIn::Derived => self.derived_va + f.offset as u64,
        }
    }

    fn host(&self, f: Floats) -> io::Result<Vec<f32>> {
        match f.of {
            FloatsIn::Derived => self
                .derived
                .get(f.offset / 4..f.offset / 4 + f.count)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| refused("derived values past their span")),
            FloatsIn::Weights => {
                let bytes = self
                    .capture
                    .read(f.offset, f.count * 4)
                    .map_err(|refusal| refused(refusal.0))?;
                Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect())
            }
        }
    }

    /// A product plane: read in place where its rows are whole 128-row groups, else padded into the extra planes; a
    /// `Q4_K` plane the step tiles cannot run refused here, at the load, by its `name` ([`q4k_plane_runs`]).
    fn product(&mut self, name: &str, p: &VoxProduct) -> io::Result<Mat> {
        q4k_plane_runs(name, p)?;
        let (kind, block_bytes, shift) = match (p.form, p.group_shift) {
            (VoxPlaneForm::Q8Step, 5) => (Kind::Q8, 272, 5),
            (VoxPlaneForm::Q4kStep, 5) => (Kind::Q4, crate::kernels::qwen::GEMM_Q4_BLOCK_BYTES, 5),
            (VoxPlaneForm::F16, 0) => (Kind::F16, 512, 0),
            (form, shift) => {
                return Err(refused(format!(
                    "a VoxCPM2 product of form {form:?} laid out by {shift}: AMD reads the Q8 and Q4_K steps and row-major halves"
                )));
            }
        };
        let steps = p.cols / 256;
        let plane = |offset: u64, rows: usize, bytes: usize| Plane {
            offset,
            scales: 0,
            rows,
            groups: rows / 32,
            columns: p.cols,
            kind,
            bytes,
            block_bytes,
            group_shift: shift,
            tensor_scale: 1.0,
        };
        if p.rows.is_multiple_of(PRODUCT_ROW_GROUP) {
            return Ok(Mat {
                plane: plane(p.offset as u64, p.rows, p.bytes),
                base: self.weights_base,
            });
        }
        // **a narrow plane padded to whole 128-row groups** (the stop head's two rows, the DiT's out-projection's 64):
        // the Q8 step's padding is the file's own (`0x80`: codes of zero), a Q4_K step's zero blocks (`d` and `dmin`
        // zero: every value zero), a half plane's zeros; a product answers the padding's rows past the plane's, which
        // no reader takes
        let rows = p.rows.next_multiple_of(PRODUCT_ROW_GROUP);
        let mut bytes = self
            .capture
            .read(p.offset, p.bytes)
            .map_err(|refusal| refused(refusal.0))?;
        let (whole, fill) = match kind {
            Kind::Q8 => (rows / 32 * steps * 32 * 272, 0x80),
            Kind::Q4 => (
                rows / 32 * steps * 32 * crate::kernels::qwen::GEMM_Q4_BLOCK_BYTES,
                0,
            ),
            _ => (rows * p.cols * 2, 0),
        };
        if bytes.len() > whole {
            return Err(refused("a narrow plane past its padded rows"));
        }
        bytes.resize(whole, fill);
        let at = self.extra.push(&bytes);
        Ok(Mat {
            plane: plane(at, rows, whole),
            base: EXTRA,
        })
    }

    fn linear(&mut self, name: &str, l: &Linear) -> io::Result<CardLinear> {
        Ok(CardLinear {
            mat: self.product(name, &l.product)?,
            bias: self.floats(l.bias),
        })
    }

    fn small(&self, s: &SmallLinear) -> io::Result<CardSmall> {
        if s.cols != SMALL_COLUMNS {
            return Err(refused(format!(
                "{VOX_GEOMETRY_REFUSED} (an in-projection of {} columns)",
                s.cols
            )));
        }
        Ok(CardSmall {
            weight: self.floats(s.weight),
            bias: self.floats(s.bias),
            rows: s.rows,
        })
    }

    fn stack(&mut self, s: &StackPlanes) -> io::Result<CardStack> {
        let mut layers = Vec::with_capacity(s.layers.len());
        for (index, layer) in s.layers.iter().enumerate() {
            let name = |part: &str| format!("{}.layers.{index}.{part}", s.shape.stem);
            layers.push(CardLayer {
                attn_norm: self.floats(layer.attn_norm),
                qkv: self.product(&name("qkv"), &layer.qkv)?,
                o: self.product(&name("o"), &layer.o)?,
                ffn_norm: self.floats(layer.ffn_norm),
                gate_up: self.product(&name("gate_up"), &layer.gate_up)?,
                down: self.product(&name("down"), &layer.down)?,
            });
        }
        if layers.iter().any(|layer| {
            layer.qkv.rows() != QKV_WIDTH
                || layer.o.columns() != Q_WIDTH
                || layer.o.rows() != s.shape.width
                || layer.gate_up.rows() != 2 * s.shape.ffn
                || layer.down.rows() != s.shape.width
        }) {
            return Err(refused(format!(
                "{VOX_GEOMETRY_REFUSED} (`{}`'s products)",
                s.shape.stem
            )));
        }
        Ok(CardStack {
            width: s.shape.width,
            ffn: s.shape.ffn,
            eps: s.shape.eps,
            rope: s.shape.rope,
            layers,
            output_norm: self.floats(s.output_norm),
        })
    }

    /// A VAE or reference product of `n x k` weights: a half copy where the tile products take it, else dense.
    fn vae_mat(&mut self, weight: Floats, n: usize, k: usize) -> io::Result<VaeMat> {
        if weight.count != n * k
            || !k.is_multiple_of(DENSE_COLUMNS)
            || !n.is_multiple_of(DENSE_COLUMNS)
        {
            return Err(refused(format!(
                "{VOX_GEOMETRY_REFUSED} (a VAE product of {n} x {k} over {} weights)",
                weight.count
            )));
        }
        if k.is_multiple_of(256) && n.is_multiple_of(PRODUCT_ROW_GROUP) {
            let values = self.host(weight)?;
            let plane = self.extra.half(&values, n, k);
            Ok(VaeMat::Half(Mat { plane, base: EXTRA }))
        } else {
            Ok(VaeMat::Dense {
                weight: self.floats(weight),
                k,
                n,
            })
        }
    }

    fn unit(
        &mut self,
        unit: &tenta_voxcpm2::served::UnitPlanes,
        channels: usize,
        context: usize,
    ) -> io::Result<CardUnit> {
        Ok(CardUnit {
            alpha_in: self.floats(unit.alpha_in),
            dw: self.floats(unit.dw),
            dw_bias: self.floats(unit.dw_bias),
            alpha_mid: self.floats(unit.alpha_mid),
            mix: self.vae_mat(unit.mix, channels, channels)?,
            mix_bias: self.floats(unit.mix_bias),
            dilation: unit.dilation,
            context,
        })
    }

    /// A reference conv, its context laid out at `contexts` (`pad` frames of its inputs).
    fn conv(&mut self, c: &Conv, contexts: &mut usize) -> io::Result<CardConv> {
        let at = *contexts;
        *contexts += c.pad * c.inputs;
        Ok(CardConv {
            mat: self.vae_mat(c.weight, c.outputs, c.row)?,
            bias: self.floats(c.bias),
            inputs: c.inputs,
            outputs: c.outputs,
            kernel: c.kernel,
            stride: c.stride,
            pad: c.pad,
            row: c.row,
            context: at,
        })
    }
}

/// **The scratch's addresses**, cut at the load for the widest pass (a prompt of [`MOST_PROMPT`] positions, a round of
/// [`MOST_SEATS`] seats, a reference window), so no word allocates.
#[derive(Clone, Copy, Default)]
struct Va {
    hidden: u64,
    out: u64,
    aux: u64,
    delta: u64,
    emb: u64,
    qkv: u64,
    q: u64,
    att: u64,
    gu: u64,
    xt: u64,
    at: u64,
    ft: u64,
    fuse: u64,
    seg_keys: u64,
    seg_values: u64,
    identity: u64,
    pairs: u64,
    seat_rows: u64,
    lat_rows: u64,
    mu: u64,
    cond: u64,
    xtok: u64,
    time: u64,
    vel: u64,
    velc: u64,
    logits: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    g: u64,
    gt: u64,
    samples: u64,
    zeros: u64,
    ref_a: u64,
    ref_b: u64,
    ref_c: u64,
    ref_g: u64,
    ref_contexts: u64,
    uploads: u64,
}

/// **A call's uploads**, laid out on the host and written once before its plan runs: each run 16-byte aligned, its
/// address known as it is pushed.
struct Uploads {
    base: u64,
    capacity: usize,
    bytes: Vec<u8>,
}

impl Uploads {
    const fn new(base: u64, capacity: usize) -> Self {
        Self {
            base,
            capacity,
            bytes: Vec::new(),
        }
    }

    /// Pushes `data`, answering its address.
    fn push(&mut self, data: &[u8]) -> io::Result<u64> {
        let at = self.bytes.len().next_multiple_of(16);
        if at + data.len().max(16) > self.capacity {
            return Err(refused(format!(
                "a call's uploads take more than the {} bytes their buffer holds",
                self.capacity
            )));
        }
        self.bytes.resize(at, 0);
        self.bytes.extend_from_slice(data);
        if data.is_empty() {
            self.bytes.extend_from_slice(&[0; 16]);
        }
        Ok(self.base + at as u64)
    }

    fn u32s(&mut self, values: &[u32]) -> io::Result<u64> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push(&bytes)
    }

    fn f32s(&mut self, values: &[f32]) -> io::Result<u64> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push(&bytes)
    }
}

/// **One attention run**: `rows` rows of queries from row `first_row` of the pass, read through the block row `row`
/// from position `first`.
#[derive(Clone, Copy)]
struct AttentionRun {
    first_row: usize,
    rows: usize,
    row: u64,
    first: usize,
}

/// **A stack's pass**: its rows (in `hidden`), the rotation's records and the block lists they index, each layer's
/// keys and values (one pair for every layer of a segment pass), and the attention's runs, causal over a seat's blocks
/// or bidirectional over a segment's one block.
struct StackPass {
    rows: usize,
    rope_records: u64,
    block_lists: u64,
    caches: Vec<(u64, u64)>,
    runs: Vec<AttentionRun>,
    causal: bool,
}

/// **VoxCPM2 on the card.**
pub(crate) struct VoxCard {
    pub(crate) shape: tenta_voxcpm2::shape::VoxShape,
    /// The host's derived values and the extra planes, on the card (held for the planes that read them).
    _derived: MemoryBuffer,
    _extra: MemoryBuffer,
    planes: CardPlanes,
    scratch: Vec<MemoryBuffer>,
    va: Va,
    /// The floats in front of a reference activation's rows.
    margin: usize,
    /// **The seats' stream state records**, one slot a seat id, mapped from a prefill to the release.
    pub(crate) records: SlotArena,
    /// Floats of one record slot (a whole number of the LMs' width).
    stride: usize,
    pub(crate) seats: Vec<Option<VoxSeat>>,
    uploads_bytes: usize,
    /// **The sinusoid of each guided step's time seen so far** (`tables::time_sinusoid`, keyed by the time's bits): a
    /// schedule's times are few, and a round asks for them all.
    sinusoids: Vec<(u32, Vec<f32>)>,
}

impl VoxCard {
    /// **Places a resident VoxCPM2 on the card**: its planes read where the load wrote them (`weights_base`, the
    /// arena's first byte), the host's derived values and extra planes copied up, the scratch cut for the widest pass
    /// and `seats` record slots reserved (mapped against `ledger` where the one budget names one).
    ///
    /// # Errors
    ///
    /// A geometry the kernels are not written for ([`VOX_GEOMETRY_REFUSED`]), a plane of another form, memory refused.
    pub(crate) fn new(
        context: &NativeContext,
        resident: &VoxResident,
        weights_base: u64,
        capture: &VoxCapture,
        seats: usize,
        ledger: Option<PoolLedger>,
    ) -> io::Result<Self> {
        if seats == 0 {
            return Err(refused("a VoxCPM2 card of no seat"));
        }
        let derived_bytes: Vec<u8> = resident
            .derived
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut derived = MemoryBuffer::allocate(
            context,
            (derived_bytes.len().max(4) as u64).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )?
        .held_as(ChargedAs::Weights);
        derived.write(0, &derived_bytes)?;
        let (mut card_planes, extra_bytes) =
            Self::layout(resident, weights_base, derived.va(), capture)?;
        // the extra planes on the card, and every `Mat` of theirs pointed at them
        let mut extra = MemoryBuffer::allocate(
            context,
            (extra_bytes.len().max(4) as u64).next_multiple_of(4096),
            MemoryKind::DeviceData,
        )?
        .held_as(ChargedAs::Weights);
        extra.write(0, &extra_bytes)?;
        card_planes.point_extra(extra.va());
        let stride = record_stride(resident);
        let slot_bytes = (stride * 4) as u64;
        let records = match ledger {
            Some(ledger) => SlotArena::reserve_under(context, seats, slot_bytes, ledger)?,
            None => SlotArena::reserve(context, seats, slot_bytes)?,
        };
        // a seat's record is addressed at `seat * stride` floats, so the arena's slots must be exactly that wide
        if records.slot_bytes() != slot_bytes {
            return Err(refused(format!(
                "a VoxCPM2 record of {slot_bytes} bytes is not whole pages of the records' arena ({} a slot)",
                records.slot_bytes()
            )));
        }
        let mut card = Self {
            shape: resident.shape.clone(),
            _derived: derived,
            _extra: extra,
            planes: card_planes,
            scratch: Vec::new(),
            va: Va::default(),
            margin: 0,
            records,
            stride,
            seats: (0..seats).map(|_| None).collect(),
            uploads_bytes: 0,
            sinusoids: Vec::new(),
        };
        card.cut_scratch(context)?;
        Ok(card)
    }

    /// **The card's planes laid out on the host**: every plane's address over `weights_base` (the arena) and
    /// `derived_va` (the derived values), and the extra planes' bytes (their `Mat`s at [`EXTRA`] until placed); the
    /// load's and the price's one reading.
    ///
    /// # Errors
    ///
    /// A geometry the kernels are not written for ([`VOX_GEOMETRY_REFUSED`]), a plane of another form.
    #[allow(clippy::too_many_lines)]
    fn layout(
        resident: &VoxResident,
        weights_base: u64,
        derived_va: u64,
        capture: &VoxCapture,
    ) -> io::Result<(CardPlanes, Vec<u8>)> {
        let shape = &resident.shape;
        let lm = shape.base_lm.width;
        for stack in [
            &shape.base_lm,
            &shape.residual_lm,
            &shape.encoder,
            &shape.dit,
        ] {
            if stack.heads != HEADS
                || stack.kv_heads != KV_HEADS
                || stack.head_dim != ATTENTION_HEAD_WIDTH
                || stack.width > NORM_MOST_WIDTH
                || !stack.width.is_multiple_of(256)
            {
                return Err(refused(format!(
                    "{VOX_GEOMETRY_REFUSED} (`{}`: {} heads over {} of {}, {} wide)",
                    stack.stem, stack.heads, stack.kv_heads, stack.head_dim, stack.width
                )));
            }
        }
        // the scratch's product rows (`delta`) are cut at the LMs' width: no stack writes a wider row into them
        if shape.residual_lm.width != lm
            || shape.dit.width > lm
            || shape.encoder.width > lm
            || shape.latent_width != LATENT_WIDTH
            || shape.patch_values() != 256
        {
            return Err(refused(format!(
                "{VOX_GEOMETRY_REFUSED} (latents of {} a frame, {} values a patch, stacks of {}, {}, {} and {} wide)",
                shape.latent_width,
                shape.patch_values(),
                lm,
                shape.residual_lm.width,
                shape.dit.width,
                shape.encoder.width
            )));
        }
        let mut placing = Placing {
            weights_base,
            derived_va,
            derived: &resident.derived,
            capture,
            extra: Extra::default(),
        };
        let planes = &resident.planes;
        let base = placing.stack(&planes.base)?;
        let residual = placing.stack(&planes.residual)?;
        let encoder = placing.stack(&planes.encoder)?;
        let dit = placing.stack(&planes.dit)?;
        let embed = {
            let p = &planes.embed;
            // the Q8 step's gather, or the Q4_K step's in the registry's arithmetic (`EmbedGatherQ4`)
            let (kind, block_bytes) = match (p.form, p.group_shift) {
                (VoxPlaneForm::Q8Step, 5) => (Kind::Q8, 272),
                (VoxPlaneForm::Q4kStep, 5) => (Kind::Q4, crate::kernels::qwen::GEMM_Q4_BLOCK_BYTES),
                _ => {
                    return Err(refused(
                        "the text embedding is not the Q8 or Q4_K step AMD's gathers read",
                    ));
                }
            };
            Mat {
                plane: Plane {
                    offset: p.offset as u64,
                    scales: 0,
                    rows: p.rows,
                    groups: p.rows.div_ceil(32),
                    columns: p.cols,
                    kind,
                    bytes: p.bytes,
                    block_bytes,
                    group_shift: 5,
                    tensor_scale: 1.0,
                },
                base: weights_base,
            }
        };
        // the VAE decoder
        let vae_planes = &planes.vae;
        let mut blocks = Vec::new();
        for block in &vae_planes.blocks {
            let up = placing.vae_mat(block.up, block.stride * block.outputs, 2 * block.inputs)?;
            let mut units = Vec::new();
            for unit in &block.units {
                units.push(placing.unit(unit, block.outputs, unit.context)?);
            }
            blocks.push(CardBlock {
                inputs: block.inputs,
                outputs: block.outputs,
                stride: block.stride,
                scale: placing.floats(block.scale),
                shift: placing.floats(block.shift),
                alpha: placing.floats(block.alpha),
                up,
                up_bias: placing.floats(block.up_bias),
                up_context: block.up_context,
                units,
            });
        }
        let vae = CardVae {
            first: placing.floats(vae_planes.first),
            first_bias: placing.floats(vae_planes.first_bias),
            first_context: vae_planes.first_context,
            widen: CardSmall {
                weight: placing.floats(vae_planes.widen),
                bias: placing.floats(vae_planes.widen_bias),
                rows: shape.vae.decoder_dim,
            },
            blocks,
            last_alpha: placing.floats(vae_planes.last_alpha),
            last: placing.floats(vae_planes.last),
            last_bias: vae_planes.last_bias,
            last_context: vae_planes.last_context,
            last_channels: vae_planes.last_channels,
        };
        // the reference encoder: its contexts laid out one after another, a conv's `pad` frames of its inputs, a
        // unit's `6 d` frames of its channels
        let reference_planes = &planes.reference;
        let mut contexts = 0_usize;
        let first = placing.conv(&reference_planes.first, &mut contexts)?;
        let mut downs = Vec::new();
        for block in &reference_planes.blocks {
            let mut units = Vec::new();
            for unit in &block.units {
                let at = contexts;
                contexts += (KERNEL - 1) * unit.dilation * block.channels;
                units.push(placing.unit(unit, block.channels, at)?);
            }
            downs.push(CardDown {
                channels: block.channels,
                units,
                alpha: placing.floats(block.alpha),
                down: placing.conv(&block.down, &mut contexts)?,
            });
        }
        let mu = placing.conv(&reference_planes.mu, &mut contexts)?;
        let card_planes = CardPlanes {
            embed,
            base,
            residual,
            encoder,
            dit,
            rope: placing.floats(planes.rope),
            enc_in: placing.small(&planes.enc_in)?,
            cls: placing.floats(planes.cls),
            enc_to_lm: placing.linear("enc_to_lm", &planes.enc_to_lm)?,
            lm_to_dit: placing.linear("lm_to_dit", &planes.lm_to_dit)?,
            res_to_dit: placing.linear("res_to_dit", &planes.res_to_dit)?,
            fusion: placing.linear("fusion", &planes.fusion)?,
            fsq_in: placing.linear("fsq_in", &planes.fsq_in)?,
            fsq_out: placing.linear("fsq_out", &planes.fsq_out)?,
            stop_proj: placing.linear("stop_proj", &planes.stop_proj)?,
            stop_head: placing.product("stop_head", &planes.stop_head)?,
            dit_in: placing.small(&planes.dit_in)?,
            dit_cond: placing.small(&planes.dit_cond)?,
            dit_out: placing.linear("dit_out", &planes.dit_out)?,
            time: [
                placing.linear("time.0", &planes.time[0])?,
                placing.linear("time.1", &planes.time[1])?,
            ],
            dt: [
                placing.linear("dt.0", &planes.dt[0])?,
                placing.linear("dt.1", &planes.dt[1])?,
            ],
            time_delta: placing.floats(resident.time_delta),
            vae,
            reference: CardReference {
                first,
                blocks: downs,
                mu,
                contexts,
            },
        };
        // every product's output fits a pass's `f32` rows, and every narrow output the compact rows it is cut to
        let local = shape.dit.width;
        for (name, linear, rows) in [
            ("enc_to_lm", &card_planes.enc_to_lm, lm),
            ("lm_to_dit", &card_planes.lm_to_dit, local),
            ("res_to_dit", &card_planes.res_to_dit, local),
            ("fusion", &card_planes.fusion, lm),
            ("fsq_out", &card_planes.fsq_out, lm),
            ("stop_proj", &card_planes.stop_proj, lm),
            ("time_mlp.0", &card_planes.time[0], local),
            ("time_mlp.1", &card_planes.time[1], local),
            ("dt_mlp.0", &card_planes.dt[0], local),
            ("dt_mlp.1", &card_planes.dt[1], local),
        ] {
            if linear.mat.rows() != rows {
                return Err(refused(format!(
                    "{VOX_GEOMETRY_REFUSED} (`{name}` answers {} rows, not {rows})",
                    linear.mat.rows()
                )));
            }
        }
        if card_planes.fsq_in.mat.rows() > lm
            || card_planes.dit_out.mat.rows() != PRODUCT_ROW_GROUP
            || card_planes.stop_head.rows() != PRODUCT_ROW_GROUP
            || card_planes.fusion.mat.columns() != 2 * lm
            || card_planes.dit_in.rows != local
            || card_planes.dit_cond.rows != local
            || card_planes.enc_in.rows != shape.encoder.width
        {
            return Err(refused(format!(
                "{VOX_GEOMETRY_REFUSED} (the projections' shapes)"
            )));
        }
        Ok((card_planes, placing.extra.bytes))
    }

    /// **Cuts the scratch** for the widest pass of every kind ([`ScratchSizes::of`]).
    fn cut_scratch(&mut self, context: &NativeContext) -> io::Result<()> {
        let ScratchSizes {
            bytes,
            margin,
            uploads,
            segments,
            rows,
            time_rows,
        } = ScratchSizes::of(&self.shape, &self.planes, self.stride);
        let va = &mut self.va;
        let addresses: [&mut u64; SCRATCH_BUFFERS] = [
            &mut va.hidden,
            &mut va.out,
            &mut va.aux,
            &mut va.delta,
            &mut va.emb,
            &mut va.qkv,
            &mut va.q,
            &mut va.att,
            &mut va.gu,
            &mut va.xt,
            &mut va.at,
            &mut va.ft,
            &mut va.fuse,
            &mut va.seg_keys,
            &mut va.seg_values,
            &mut va.identity,
            &mut va.pairs,
            &mut va.seat_rows,
            &mut va.lat_rows,
            &mut va.mu,
            &mut va.cond,
            &mut va.xtok,
            &mut va.time,
            &mut va.vel,
            &mut va.velc,
            &mut va.logits,
            &mut va.v1,
            &mut va.v2,
            &mut va.v3,
            &mut va.g,
            &mut va.gt,
            &mut va.samples,
            &mut va.zeros,
            &mut va.ref_a,
            &mut va.ref_b,
            &mut va.ref_c,
            &mut va.ref_g,
            &mut va.ref_contexts,
            &mut va.uploads,
        ];
        let mut buffers = Vec::with_capacity(SCRATCH_BUFFERS);
        for (index, (bytes, address)) in bytes.into_iter().zip(addresses).enumerate() {
            let size = scratch_buffer_bytes(bytes);
            // **what the host reads back every round lies in host memory** (the dense engine's decode logits do too,
            // `DECODE_LOGITS_RESIDENCE`): the card writes a round's logits and samples over the bus once, and the host
            // reads them as host memory instead of through the card's uncached window
            let kind = if READ_BACK.contains(&index) {
                MemoryKind::HostData
            } else {
                MemoryKind::DeviceData
            };
            let mut buffer = MemoryBuffer::allocate(context, size, kind)?.held_as(ChargedAs::Fixed);
            buffer.zero()?;
            *address = buffer.va();
            buffers.push(buffer);
        }
        // the identity lists: block `i` of segment `i`, and the pairs `(0, r)`
        let identity: Vec<u8> = (0..narrow(segments.max(rows))?)
            .flat_map(u32::to_le_bytes)
            .collect();
        let pairs: Vec<u8> = (0..narrow(rows.max(time_rows))?)
            .flat_map(|row| [0_u32, row])
            .flat_map(u32::to_le_bytes)
            .collect();
        for (va, bytes) in [(self.va.identity, identity), (self.va.pairs, pairs)] {
            if let Some(buffer) = buffers.iter_mut().find(|buffer| buffer.va() == va) {
                buffer.write(0, &bytes)?;
            }
        }
        self.margin = margin;
        self.uploads_bytes = uploads;
        self.scratch = buffers;
        Ok(())
    }
}

/// **A seat's record floats**: both LMs' last rows, the last patch and the decoder's contexts, a whole number of the
/// LMs' width.
fn record_stride(resident: &VoxResident) -> usize {
    resident
        .record_floats
        .next_multiple_of(resident.shape.base_lm.width)
}

/// **A `Q4_K` step plane the tiles run**: its columns a whole, nonzero number of step pairs
/// ([`crate::kernels::product::Q4K_STEP_PAIR_COLUMNS`]; its rows are padded to whole groups at the load). Any other is refused by its name and
/// step count when the model is priced and placed, so a release the tiles cannot run never loads, where it would
/// load and be refused at its first prompt's dispatch. Every other plane form answers `Ok`.
///
/// # Errors
///
/// A `Q4_K` step plane of an odd, a partial or no step count.
fn q4k_plane_runs(name: &str, p: &VoxProduct) -> io::Result<()> {
    if matches!(p.form, VoxPlaneForm::Q4kStep)
        && (p.cols == 0
            || !p
                .cols
                .is_multiple_of(crate::kernels::product::Q4K_STEP_PAIR_COLUMNS))
    {
        return Err(refused(format!(
            "the Q4_K plane `{name}` of {} columns ({} steps of 256): AMD's Q4_K step tiles read a whole, nonzero number \
             of step pairs",
            p.cols,
            p.cols as f64 / 256.0
        )));
    }
    Ok(())
}

/// **What a resident VoxCPM2 holds beside its pool** (`plan_working_set_bytes`): the weights span as the load writes
/// it, the derived values and extra planes the load folds and copies up, each scratch buffer of its widest passes on
/// the card as allocated, the read-back buffers it keeps in host memory, and a seat's record (a record of `P`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VoxPrice {
    pub(crate) weights: u64,
    pub(crate) folded: u64,
    /// Each scratch buffer's bytes on the card, in [`ScratchSizes::bytes`]' order; zero for a read-back buffer.
    pub(crate) scratch: [u64; SCRATCH_BUFFERS],
    /// The read-back buffers' bytes ([`READ_BACK`]), in host memory.
    pub(crate) read_back: u64,
    pub(crate) record: u64,
}

impl VoxPrice {
    /// **The price of the model `metadata` describes**, laid out as the load lays it out over planes of zeros (every
    /// figure is the planes' shapes', never their values').
    ///
    /// # Errors
    ///
    /// Metadata that is not a VoxCPM2 image, or a geometry the kernels are not written for.
    pub(crate) fn of(metadata: &tenta_execution_artifact::ResidentMetadata) -> io::Result<Self> {
        let zeros = VoxCapture::of(metadata)?;
        let resident = VoxResident::of_resident(metadata, &zeros, Q4K_PRODUCTS)
            .map_err(|refusal| refused(refusal.0))?;
        let (planes, extra) = VoxCard::layout(&resident, 0, 0, &zeros)?;
        let stride = record_stride(&resident);
        let sizes = ScratchSizes::of(&resident.shape, &planes, stride);
        let weights = metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == 0)
            .map(|source| source.destination_offset + source.destination_length)
            .max()
            .unwrap_or(0);
        let mut scratch = [0; SCRATCH_BUFFERS];
        let mut read_back = 0;
        for (index, bytes) in sizes.bytes.into_iter().enumerate() {
            if READ_BACK.contains(&index) {
                read_back += scratch_buffer_bytes(bytes);
            } else {
                scratch[index] = scratch_buffer_bytes(bytes);
            }
        }
        Ok(Self {
            weights,
            folded: scratch_buffer_bytes(resident.derived.len() * 4)
                + scratch_buffer_bytes(extra.len()),
            scratch,
            read_back,
            record: (stride * 4) as u64,
        })
    }
}

/// **A resident VoxCPM2's working set** (`plan_working_set_bytes`, the load's parts line): the dense engine's runner
/// (its code, argument arena and queues), each scratch buffer of the widest passes on the card, and in host memory the
/// block table of `seats` seats of `window` positions and the read-back buffers; the weights the
/// arena and the folded planes ([`VoxPrice`]). The seats' keys, values and records are records of `P`. Held to what
/// the card holds after the build by `voxcpm2_engine_holds_what_its_working_set_prices`.
///
/// # Errors
///
/// As [`VoxPrice::of`], or a figure past 64 bits.
pub(crate) fn vox_working_set(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    seats: usize,
    window: usize,
    cwsr_size: u32,
) -> io::Result<tenta_device::plugin::repr::WorkingSetRepr> {
    use crate::kernels::qwen::DispatchRunner;
    let price = VoxPrice::of(metadata)?;
    let runner = DispatchRunner::device_allocations(cwsr_size, DispatchRunner::kernarg_kind());
    let table = tenta_pool_runtime::block_table_bytes(seats, 1, window, BLOCK_POSITIONS)?;
    // the read-back buffers lie in host memory: priced there, never as the card's scratch; no transfer banks, which are
    // made only when a seat's or a prefix's image moves (groups 30 and 43), and a speech seat's never does
    let host = table.next_multiple_of(4096) + price.read_back;
    let scratch: Vec<u64> = price
        .scratch
        .into_iter()
        .filter(|&bytes| bytes > 0)
        .collect();
    let mut working = crate::kernels::whisper::runner_working_set(&runner, &scratch, host)
        .map_err(|past| refused(past.to_string()))?;
    working.device_weight_bytes = price.weights + price.folded;
    Ok(working)
}

/// The scratch buffers a card cuts.
const SCRATCH_BUFFERS: usize = 39;

/// The scratch buffers the host reads back every round, by their place in [`ScratchSizes::bytes`]: the logits and
/// the samples.
const READ_BACK: [usize; 2] = [25, 31];

/// A scratch buffer's bytes as allocated: whole 4 KiB pages, never empty.
fn scratch_buffer_bytes(bytes: usize) -> u64 {
    (bytes.max(4) as u64).next_multiple_of(4096)
}

/// **The scratch of the widest pass of every kind**, from the shape and the planes' layout alone: the load cuts it, the
/// price sums it.
struct ScratchSizes {
    /// Each buffer's bytes, in [`VoxCard::cut_scratch`]'s order.
    bytes: [usize; SCRATCH_BUFFERS],
    /// The floats in front of a reference activation's rows.
    margin: usize,
    uploads: usize,
    segments: usize,
    rows: usize,
    time_rows: usize,
}

impl ScratchSizes {
    #[allow(clippy::too_many_lines)]
    fn of(shape: &tenta_voxcpm2::shape::VoxShape, planes: &CardPlanes, stride: usize) -> Self {
        let lm = shape.base_lm.width;
        let local = shape.dit.width;
        let enc = shape.encoder.width;
        let frames = shape.patch_frames;
        let values = shape.patch_values();
        let s = MOST_SEATS;
        let dit_rows = 2 * s * (3 + 2 * frames);
        let rows = MOST_PROMPT.max(dit_rows);
        let pad = token_pad(rows);
        let width = lm.max(local).max(enc);
        let ffn = [&planes.base, &planes.residual, &planes.encoder, &planes.dit]
            .iter()
            .map(|stack| stack.ffn)
            .max()
            .unwrap_or(0);
        let fsq = planes.fsq_in.mat.rows();
        let segments = (2 * s).max(MOST_PROMPT / (frames + 1) + 1);
        let time_rows = s * flow::MAX_STEPS as usize;
        let uploads = time_rows * local * 4 + UPLOADS_BESIDE_TIME_ROWS;
        // the VAE decoder's buffers at the round's widest
        let mut at = s * frames;
        let (mut v, mut g, mut gt) = (token_pad(at) * shape.vae.decoder_dim, 1_usize, 4_usize);
        for block in &planes.vae.blocks {
            let gathered = 2 * block.inputs;
            if block.up.tiled() {
                gt = gt.max(tile_bytes(token_pad(at), gathered));
                v = v.max(token_pad(at) * block.stride * block.outputs);
            } else {
                g = g.max(at * gathered);
                v = v.max(at * block.stride * block.outputs);
            }
            at *= block.stride;
            for unit in &block.units {
                if unit.mix.tiled() {
                    gt = gt.max(tile_bytes(token_pad(at), block.outputs));
                    v = v.max(token_pad(at) * block.outputs);
                } else {
                    v = v.max(at * block.outputs);
                }
            }
        }
        let samples = s * at * 4;
        // the reference encoder's window: every activation behind a margin its widest conv's context fits
        let hop: usize = shape.vae_encoder_rates.iter().product();
        let window = REFERENCE_WINDOW_PATCHES * frames * hop;
        let reference = &planes.reference;
        let margin = std::iter::once(&reference.first)
            .chain(reference.blocks.iter().map(|block| &block.down))
            .chain(std::iter::once(&reference.mu))
            .map(|conv| conv.pad * conv.inputs)
            .max()
            .unwrap_or(0)
            .next_multiple_of(64);
        let (mut act, mut rc, mut rg) = (window, 4_usize, 4_usize);
        let sized = |conv: &CardConv, inputs: usize, act: &mut usize, rg: &mut usize| -> usize {
            let out = conv_frames(conv, inputs);
            *rg = (*rg).max(if conv.mat.tiled() {
                tile_bytes(token_pad(out), conv.row)
            } else {
                out * conv.row * 4
            });
            *act = (*act).max(token_pad(out) * conv.outputs);
            out
        };
        let mut reach = sized(&reference.first, window, &mut act, &mut rg);
        for block in &reference.blocks {
            act = act.max(token_pad(reach) * block.channels);
            for unit in &block.units {
                rc = rc.max(if unit.mix.tiled() {
                    tile_bytes(token_pad(reach), block.channels)
                } else {
                    reach * block.channels * 4
                });
            }
            reach = sized(&block.down, reach, &mut act, &mut rg);
        }
        sized(&reference.mu, reach, &mut act, &mut rg);
        let act_bytes = (margin + act) * 4;
        let contexts = reference.contexts.max(1);
        let f32s = |count: usize| count * 4;
        Self {
            bytes: [
                f32s(rows * width),
                f32s(rows * width),
                f32s(rows.max(time_rows) * lm),
                f32s(pad * lm.max(fsq)),
                f32s(rows * lm),
                f32s(pad * QKV_WIDTH),
                f32s(rows * Q_WIDTH),
                f32s(rows * Q_WIDTH),
                f32s(pad * 2 * ffn),
                tile_bytes(pad, width),
                tile_bytes(pad, Q_WIDTH.max(lm)),
                tile_bytes(pad, ffn.max(fsq).max(width)),
                tile_bytes(pad, 2 * lm),
                segments * BLOCK_BYTES,
                segments * BLOCK_BYTES,
                4 * segments.max(rows),
                8 * rows.max(time_rows),
                f32s(s * lm),
                f32s(s * values),
                f32s(s * 2 * local),
                f32s(s * frames * local),
                f32s(s * frames * local),
                f32s(time_rows * local),
                f32s(token_pad(2 * s * frames) * PRODUCT_ROW_GROUP),
                f32s(2 * s * frames * SMALL_COLUMNS),
                f32s(token_pad(s) * PRODUCT_ROW_GROUP),
                f32s(v),
                f32s(v),
                f32s(v),
                f32s(g),
                gt,
                samples,
                f32s(stride.max(SMALL_COLUMNS)),
                act_bytes,
                act_bytes,
                rc,
                rg,
                f32s(contexts),
                uploads,
            ],
            margin,
            uploads,
            segments,
            rows,
            time_rows,
        }
    }
}

impl VoxCard {
    /// The buffer of the scratch at `va`.
    fn buffer(&mut self, va: u64) -> io::Result<&mut MemoryBuffer> {
        self.scratch
            .iter_mut()
            .find(|buffer| buffer.va() == va)
            .ok_or_else(|| io::Error::other("a scratch buffer this card does not hold"))
    }

    /// A call's uploads, empty.
    const fn uploads(&self) -> Uploads {
        Uploads::new(self.va.uploads, self.uploads_bytes)
    }

    /// Writes a call's uploads to their buffer.
    fn upload(&mut self, uploads: &Uploads) -> io::Result<()> {
        let va = self.va.uploads;
        self.buffer(va)?.write(0, &uploads.bytes)
    }

    /// `count` floats of the scratch buffer at `va`, from `first` bytes in.
    fn read(&mut self, va: u64, first: usize, count: usize) -> io::Result<Vec<f32>> {
        self.buffer(va)?.read_f32(first, count)
    }

    /// The bytes one record slot takes from the one budget (the info's `stream_state_bytes`).
    pub(crate) fn record_bytes(&self) -> u64 {
        self.records.slot_charge().max((self.stride * 4) as u64)
    }

    /// The element offset of seat `seat`'s record in the records' range.
    const fn base_of(&self, seat: usize) -> usize {
        seat * self.stride
    }

    /// **`delta_time_mlp(sin(0))`**, the row every time row adds, computed once at the load into the derived values.
    ///
    /// # Errors
    ///
    /// The runner's refusal.
    pub(crate) fn compute_time_delta(
        &mut self,
        submit: &mut dyn FnMut(&[Dispatch]) -> io::Result<()>,
    ) -> io::Result<()> {
        let local = self.shape.dit.width;
        let mut uploads = self.uploads();
        let row = uploads.f32s(&tables::time_sinusoid(0.0, local))?;
        self.upload(&uploads)?;
        let va = self.va;
        let dt = self.planes.dt;
        let plan = vec![
            to_tile(row, va.pairs, va.xt, 1, local)?,
            dt[0].mat.product(va.delta, va.xt, 1)?,
            bias_act(&BiasAct::tile(va.delta, dt[0].bias, va.ft, local, 1).silu())?,
            dt[1].mat.product(va.delta, va.ft, 1)?,
            bias_act(&BiasAct::rows(
                va.delta,
                dt[1].bias,
                self.planes.time_delta,
                local,
                1,
            ))?,
        ];
        submit_in_runs(&plan, submit)
    }

    // ---- the stacks -------------------------------------------------------------------------------------------

    /// **A stack's layers** over `pass.rows` rows of `hidden`, its final norm into `out` (`f32`, the stack's width a
    /// row).
    fn stack(
        &self,
        plan: &mut Vec<Dispatch>,
        stack: &CardStack,
        pass: &StackPass,
        uploads: &mut Uploads,
    ) -> io::Result<()> {
        let va = &self.va;
        let rows = pass.rows;
        let width = stack.width;
        let inverse = (1.0_f32 / width as f32).to_bits();
        let program = if pass.causal {
            Program::AttentionFlashVoxSeats
        } else {
            Program::AttentionFlashVoxBidirectionalSeats
        };
        if pass.caches.is_empty()
            || (pass.caches.len() != 1 && pass.caches.len() != stack.layers.len())
        {
            return Err(refused(
                "a stack pass of no caches, or of another count than its layers",
            ));
        }
        // the attention's records, a layer's own keys and values (a segment pass's one scratch for every layer)
        let mut records_of = Vec::with_capacity(pass.caches.len());
        for &(keys, values) in &pass.caches {
            let mut bytes = Vec::with_capacity(pass.runs.len() * RECORD_BYTES);
            for run in &pass.runs {
                let mut record = [0_u8; RECORD_BYTES];
                for (offset, value) in [
                    (0, va.att + (run.first_row * Q_WIDTH * 4) as u64),
                    (8, va.q + (run.first_row * Q_WIDTH * 4) as u64),
                    (16, keys),
                    (24, values),
                    (32, run.row),
                    // the output projection's half tile, which the attention stores beside its rows (bit for bit the
                    // tile a gather of them writes), its rows from the run's first
                    (40, va.at),
                ] {
                    record[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
                }
                record[48..52].copy_from_slice(&narrow(run.first)?.to_le_bytes());
                record[56..60].copy_from_slice(&narrow(run.rows)?.to_le_bytes());
                record[60..64].copy_from_slice(&narrow(run.first_row)?.to_le_bytes());
                bytes.extend_from_slice(&record);
            }
            records_of.push(uploads.push(&bytes)?);
        }
        let attention_workgroups = narrow(pass.runs.len() << SEAT_SHIFT)?;
        for (index, layer) in stack.layers.iter().enumerate() {
            let at = index.min(pass.caches.len() - 1);
            let (keys, values) = pass.caches[at];
            plan.push(add_norm(
                va,
                (layer.attn_norm, stack.eps, inverse),
                rows,
                width,
                index > 0,
                NormOut::Tile(va.xt),
            )?);
            layer.qkv.product_then(
                plan,
                (va.qkv, va.xt, rows),
                Then::RopeKv {
                    q: va.q,
                    records: pass.rope_records,
                    table: self.planes.rope,
                    keys,
                    values,
                    lists: pass.block_lists,
                    rotate: stack.rope,
                },
            )?;
            plan.push(Dispatch {
                program,
                workgroups: attention_workgroups,
                barrier: true,
                arguments: vec![(0, records_of[at])],
            });
            plan.push(layer.o.product(va.delta, va.at, rows)?);
            plan.push(add_norm(
                va,
                (layer.ffn_norm, stack.eps, inverse),
                rows,
                width,
                true,
                NormOut::Tile(va.xt),
            )?);
            layer.gate_up.product_then(
                plan,
                (va.gu, va.xt, rows),
                Then::SiluMul {
                    tile: va.ft,
                    width: stack.ffn,
                },
            )?;
            plan.push(layer.down.product(va.delta, va.ft, rows)?);
        }
        plan.push(add_norm(
            va,
            (stack.output_norm, stack.eps, inverse),
            rows,
            width,
            !stack.layers.is_empty(),
            NormOut::Rows(va.out),
        )?);
        Ok(())
    }

    /// The causal rotation records of a seat's rows at positions `first..first + count`, its block list from `word`.
    fn seat_rope(records: &mut Vec<u32>, first: usize, count: usize, word: u32) -> io::Result<()> {
        for position in first..first + count {
            let position = narrow(position)?;
            records.extend([position, word, 0, position]);
        }
        Ok(())
    }

    /// A seat's attention runs: its rows from `first_row` of the pass, at positions `first..`, sixteen a run.
    fn seat_runs(
        runs: &mut Vec<AttentionRun>,
        first_row: usize,
        first: usize,
        count: usize,
        row: u64,
    ) {
        let mut done = 0;
        while done < count {
            let take = (count - done).min(BLOCK_POSITIONS);
            runs.push(AttentionRun {
                first_row: first_row + done,
                rows: take,
                row,
                first: first + done,
            });
            done += take;
        }
    }

    /// The layers' caches of the base LM (`base`) or the residual LM over the pool.
    fn lm_caches(&self, pool: &PoolView, base: bool) -> io::Result<Vec<(u64, u64)>> {
        let base_layers = self.planes.base.layers.len();
        let range = if base {
            0..base_layers
        } else {
            base_layers..base_layers + self.planes.residual.layers.len()
        };
        range
            .map(
                |layer| match (pool.keys.get(layer), pool.values.get(layer)) {
                    (Some(&keys), Some(&values)) => Ok((keys, values)),
                    _ => Err(refused("a layer past the pool")),
                },
            )
            .collect()
    }

    /// **A segments' pass**: `segments` segments of `length` rows each, every one its own block of the segment
    /// scratch, bidirectional.
    fn segment_pass(
        &self,
        uploads: &mut Uploads,
        segments: usize,
        length: usize,
    ) -> io::Result<StackPass> {
        let mut rope = Vec::with_capacity(segments * length * 4);
        let mut runs = Vec::with_capacity(segments);
        for segment in 0..segments {
            let word = narrow(segment)?;
            for position in 0..length {
                let position = narrow(position)?;
                rope.extend([position, word, 0, position]);
            }
            runs.push(AttentionRun {
                first_row: segment * length,
                rows: length,
                row: self.va.identity + 4 * segment as u64,
                first: 0,
            });
        }
        Ok(StackPass {
            rows: segments * length,
            rope_records: uploads.u32s(&rope)?,
            block_lists: self.va.identity,
            caches: vec![(self.va.seg_keys, self.va.seg_values)],
            runs,
            causal: false,
        })
    }

    /// **The local encoder** over `patches` patches of latents (64-wide rows) at `latents`: their embeddings in `emb`
    /// (the LMs' width a row), in chunks of the patches one encoder pass of [`MOST_PROMPT`] rows holds (409 of five
    /// rows; the review of the series, its first High, as the Apple GPU's `8a959db61`). A patch is encoded alone (its
    /// own segment of the attention, every product row-exact), so its embedding is the same bits in any chunk.
    fn encode_patches(
        &self,
        plan: &mut Vec<Dispatch>,
        uploads: &mut Uploads,
        patches: usize,
        latents: u64,
    ) -> io::Result<()> {
        let chunk = MOST_PROMPT / (self.shape.patch_frames + 1);
        let (values, lm) = (self.shape.patch_values(), self.shape.base_lm.width);
        let mut first = 0;
        while first < patches {
            let count = chunk.min(patches - first);
            self.encode_chunk(
                plan,
                uploads,
                count,
                latents + (first * values * 4) as u64,
                self.va.emb + (first * lm * 4) as u64,
            )?;
            first += count;
        }
        Ok(())
    }

    /// One chunk of [`Self::encode_patches`]: `patches` patches at `latents`, their embeddings at `emb`.
    fn encode_chunk(
        &self,
        plan: &mut Vec<Dispatch>,
        uploads: &mut Uploads,
        patches: usize,
        latents: u64,
        emb: u64,
    ) -> io::Result<()> {
        let va = &self.va;
        let enc = self.shape.encoder.width;
        let lm = self.shape.base_lm.width;
        let frames = self.shape.patch_frames;
        let length = frames + 1;
        let p = &self.planes;
        plan.push(small(p.enc_in, latents, va.aux, patches * frames)?);
        let mut tokens = Vec::with_capacity(patches * length * 2);
        let mut cls = Vec::with_capacity(patches * 2);
        for patch in 0..patches {
            tokens.extend([0_u32, 0]);
            for frame in 0..frames {
                tokens.extend([1_u32, narrow(patch * frames + frame)?]);
            }
            cls.extend([0_u32, narrow(patch * length)?]);
        }
        let tokens_at = uploads.u32s(&tokens)?;
        let cls_at = uploads.u32s(&cls)?;
        plan.push(gather(
            [p.cls, va.aux, va.aux, va.aux],
            tokens_at,
            Gather::Rows(va.hidden, enc, 0),
            enc,
            patches * length,
        )?);
        let pass = self.segment_pass(uploads, patches, length)?;
        self.stack(plan, &p.encoder, &pass, uploads)?;
        plan.push(gather(
            [va.out; 4],
            cls_at,
            Gather::Tile(va.xt, enc, 0),
            enc,
            patches,
        )?);
        plan.push(p.enc_to_lm.mat.product(va.delta, va.xt, patches)?);
        plan.push(bias_act(&BiasAct::rows(
            va.delta,
            p.enc_to_lm.bias,
            emb,
            lm,
            patches,
        ))?);
        Ok(())
    }

    /// **The scalar quantizer's round trip** of `rows` rows of `input` (`f32`, the LMs' width) into `output`.
    fn fsq(
        &self,
        plan: &mut Vec<Dispatch>,
        rows: usize,
        input: u64,
        output: u64,
    ) -> io::Result<()> {
        let va = &self.va;
        let lm = self.shape.base_lm.width;
        let p = &self.planes;
        let latent = p.fsq_in.mat.rows();
        plan.push(to_tile(input, va.pairs, va.xt, rows, lm)?);
        plan.push(p.fsq_in.mat.product(va.delta, va.xt, rows)?);
        plan.push(bias_act(
            &BiasAct::tile(va.delta, p.fsq_in.bias, va.ft, latent, rows).fsq(self.shape.fsq_scale),
        )?);
        plan.push(p.fsq_out.mat.product(va.delta, va.ft, rows)?);
        plan.push(bias_act(&BiasAct::rows(
            va.delta,
            p.fsq_out.bias,
            output,
            lm,
            rows,
        ))?);
        Ok(())
    }

    /// `rows` rows of `input` (`f32`, `width` wide, consecutive) scattered to rows `index` of the records, `width` a row.
    fn to_records(
        &self,
        input: u64,
        index: u64,
        width: usize,
        rows: usize,
    ) -> io::Result<Dispatch> {
        op(
            OP_SCATTER,
            rows,
            width,
            [input, index, self.records.va(), 0, 0, 0, 0, 0],
            &[narrow(width)?, 0],
        )
    }

    // ---- the prompt -------------------------------------------------------------------------------------------

    /// **Whether `seat` may take `request`**, nothing moved: a seat that holds no position, a prompt that leaves the
    /// window its patches, a flow of one to the most steps, whole latent patches whose encoder rows fit a pass, ids
    /// inside the vocabulary and audio positions naming the prompt's own patches.
    ///
    /// # Errors
    ///
    /// The row's own refusal (`INVALID`).
    pub(crate) fn admit_prompt(&self, seat: usize, request: &VoxRequest) -> io::Result<()> {
        let shape = &self.shape;
        let prompt = &request.prompt;
        let count = prompt.positions.len();
        if seat >= self.seats.len() {
            return Err(refused("a seat past the engine's"));
        }
        if self.seats[seat]
            .as_ref()
            .is_some_and(|held| held.positions != 0)
        {
            return Err(refused("the seat already holds positions"));
        }
        if count == 0
            || count > MOST_PROMPT
            || count + request.max_patches as usize > shape.max_length
        {
            return Err(refused(format!(
                "a prompt of {count} positions does not fit the seat"
            )));
        }
        if request.walk.is_empty() || request.walk.len() > flow::MAX_STEPS as usize {
            return Err(refused("a flow of no steps or past the most"));
        }
        let values = shape.patch_values();
        let patches = prompt.latents.len() / values;
        if patches * values != prompt.latents.len() || patches > MOST_PROMPT {
            return Err(refused(
                "the prompt's latents are no whole patches a pass holds",
            ));
        }
        for position in &prompt.positions {
            match position {
                Position::Text(id) if *id as usize >= shape.vocab => {
                    return Err(refused(format!("token {id} is past the vocabulary")));
                }
                Position::Audio(patch) if *patch as usize >= patches => {
                    return Err(refused("an audio position names a patch past the latents"));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// **The prompts of promised seats in passes the scratch holds**, each seat's record zeroed and written from its
    /// own last rows, each seat left at its first patch; every row's keys and values into its own seat's blocks.
    ///
    /// # Errors
    ///
    /// The runner's refusal (the caller answers `PARTIAL`).
    pub(crate) fn prefill(
        &mut self,
        pool: &PoolView,
        rows: &[(SeatRows, &VoxRequest)],
        submit: &mut dyn FnMut(&[Dispatch]) -> io::Result<()>,
    ) -> io::Result<()> {
        let values = self.shape.patch_values();
        let mut pass: Vec<(SeatRows, &VoxRequest)> = Vec::new();
        let mut stop_logits = Vec::with_capacity(rows.len());
        // (a pass holds at most `MOST_PROMPT` positions and as many latent patches; its encoder runs them in chunks)
        let (mut positions, mut patches) = (0_usize, 0_usize);
        for &(seat, request) in rows {
            let count = request.prompt.positions.len();
            let latent = request.prompt.latents.len() / values;
            if !pass.is_empty()
                && (positions + count > MOST_PROMPT || patches + latent > MOST_PROMPT)
            {
                stop_logits.extend(self.prompt_pass(pool, &pass, submit)?);
                pass.clear();
                (positions, patches) = (0, 0);
            }
            pass.push((seat, request));
            positions += count;
            patches += latent;
        }
        if !pass.is_empty() {
            stop_logits.extend(self.prompt_pass(pool, &pass, submit)?);
        }
        for (&(seat, request), pair) in rows.iter().zip(stop_logits) {
            let count = request.prompt.positions.len();
            self.seats[seat.seat] = Some(VoxSeat {
                prompt: count,
                positions: count,
                patch: 0,
                walk: request.walk.clone(),
                cfg: request.cfg,
                min_patches: request.min_patches,
                max_patches: request.max_patches,
                done: false,
                stop_logits: pair,
            });
        }
        Ok(())
    }

    /// **One pass over promised prompts**: every row's positions one after the other, and each seat's stop head on
    /// its record's base row (the pairs, in row order).
    #[allow(clippy::too_many_lines)]
    fn prompt_pass(
        &mut self,
        pool: &PoolView,
        rows: &[(SeatRows, &VoxRequest)],
        submit: &mut dyn FnMut(&[Dispatch]) -> io::Result<()>,
    ) -> io::Result<Vec<[f32; 2]>> {
        let lm = self.shape.base_lm.width;
        let values = self.shape.patch_values();
        let va = self.va;
        let mut uploads = self.uploads();
        let mut text = Vec::new();
        let mut assemble = Vec::new();
        let mut first_half = Vec::new();
        let mut second_half = Vec::new();
        let mut latents = Vec::new();
        let mut rope = Vec::new();
        let mut runs = Vec::new();
        let mut lasts: Vec<(usize, usize)> = Vec::with_capacity(rows.len());
        let mut count = 0_usize;
        for &(seat, request) in rows {
            let prompt: &SpeechPrompt = &request.prompt;
            let length = prompt.positions.len();
            Self::seat_rope(&mut rope, 0, length, seat.table_word)?;
            Self::seat_runs(&mut runs, count, 0, length, seat.table_row);
            let first_patch = latents.len() / values;
            for (index, position) in prompt.positions.iter().enumerate() {
                let row = narrow(count + index)?;
                match position {
                    Position::Text(id) => {
                        assemble.extend([0_u32, narrow(text.len())?]);
                        text.push(*id);
                        first_half.extend([0_u32, row]);
                        second_half.extend([ZERO_SOURCE, row]);
                    }
                    Position::Audio(patch) => {
                        assemble.extend([1_u32, narrow(first_patch + *patch as usize)?]);
                        first_half.extend([1_u32, row]);
                        second_half.extend([0_u32, row]);
                    }
                }
            }
            latents.extend_from_slice(&prompt.latents);
            lasts.push((seat.seat, count + length - 1));
            count += length;
        }
        let patches = latents.len() / values;
        let text_at = uploads.u32s(&text)?;
        let assemble_at = uploads.u32s(&assemble)?;
        let first_at = uploads.u32s(&first_half)?;
        let second_at = uploads.u32s(&second_half)?;
        let latents_at = uploads.f32s(&latents)?;
        let rope_at = uploads.u32s(&rope)?;
        // each seat's last row's pair, its record's rows (base, residual, the last patch) and its previous patch
        let last_first: Vec<u32> = lasts
            .iter()
            .flat_map(|&(_, last)| [first_half[2 * last], first_half[2 * last + 1]])
            .collect();
        let mut last_out = Vec::with_capacity(2 * lasts.len());
        let mut base_rows = Vec::with_capacity(lasts.len());
        let mut residual_rows = Vec::with_capacity(lasts.len());
        let mut patch_rows = Vec::with_capacity(lasts.len());
        for &(seat, last) in &lasts {
            last_out.extend([0, narrow(last)?]);
            base_rows.push(narrow(self.base_of(seat) / lm)?);
            residual_rows.push(narrow(self.base_of(seat) / lm + 1)?);
            patch_rows.push(narrow((self.base_of(seat) + 2 * lm) / values)?);
        }
        let previous: Vec<f32> = rows
            .iter()
            .flat_map(|(_, request)| request.prompt.previous_patch(values))
            .collect();
        let last_first_at = uploads.u32s(&last_first)?;
        let last_out_at = uploads.u32s(&last_out)?;
        let base_rows_at = uploads.u32s(&base_rows)?;
        let residual_rows_at = uploads.u32s(&residual_rows)?;
        let patch_rows_at = uploads.u32s(&patch_rows)?;
        let previous_at = uploads.f32s(&previous)?;
        // a stream starts from zero contexts, whatever the slot's pages held (the driver's pages are not promised zero,
        // and a seat lent again without its acquire still holds the last request's tail there)
        let mut plan = Vec::new();
        let slab = self.stride / lm;
        for &(seat, _) in &lasts {
            let index: Vec<u32> = (0..slab)
                .map(|row| narrow(self.base_of(seat) / lm + row))
                .collect::<io::Result<_>>()?;
            let index_at = uploads.u32s(&index)?;
            plan.push(self.to_records(va.zeros, index_at, lm, slab)?);
        }
        let base_pass = StackPass {
            rows: count,
            rope_records: rope_at,
            block_lists: pool.table,
            caches: self.lm_caches(pool, true)?,
            runs: runs.clone(),
            causal: true,
        };
        let residual_pass = StackPass {
            rows: count,
            rope_records: rope_at,
            block_lists: pool.table,
            caches: self.lm_caches(pool, false)?,
            runs,
            causal: true,
        };
        let p = &self.planes;
        if patches > 0 {
            self.encode_patches(&mut plan, &mut uploads, patches, latents_at)?;
        }
        if !text.is_empty() {
            let steps = p.embed.columns() / 256;
            plan.push(Dispatch {
                program: if p.embed.plane.kind == Kind::Q4 {
                    Program::EmbedGatherQ4
                } else {
                    Program::EmbedGatherQ8
                },
                workgroups: narrow(text.len())?,
                barrier: true,
                arguments: crate::kernels::qwen::embed_arguments(
                    va.aux,
                    p.embed.base + p.embed.plane.offset,
                    text_at,
                    lm,
                    steps * p.embed.plane.block_bytes,
                ),
            });
        }
        // the positions' embeddings, and the fused input's second half: the patch's embedding, zeros at text
        plan.push(gather(
            [va.aux, va.emb, va.aux, va.aux],
            assemble_at,
            Gather::Rows(va.hidden, lm, 0),
            lm,
            count,
        )?);
        plan.push(gather(
            [va.hidden; 4],
            second_at,
            Gather::Tile(va.fuse, 2 * lm, lm),
            lm,
            count,
        )?);
        self.stack(&mut plan, &p.base, &base_pass, &mut uploads)?;
        // the quantizer of every row (`aux`); the fused input's first half and each seat's base row: the quantizer's
        // row at audio, the LM's at text
        self.fsq(&mut plan, count, va.out, va.aux)?;
        plan.push(gather(
            [va.out, va.aux, va.out, va.out],
            first_at,
            Gather::Tile(va.fuse, 2 * lm, 0),
            lm,
            count,
        )?);
        plan.push(gather(
            [va.out, va.aux, va.out, va.out],
            last_first_at,
            Gather::Rows(va.seat_rows, lm, 0),
            lm,
            lasts.len(),
        )?);
        plan.push(self.to_records(va.seat_rows, base_rows_at, lm, lasts.len())?);
        plan.push(p.fusion.mat.product(va.delta, va.fuse, count)?);
        plan.push(bias_act(&BiasAct::rows(
            va.delta,
            p.fusion.bias,
            va.hidden,
            lm,
            count,
        ))?);
        self.stack(&mut plan, &p.residual, &residual_pass, &mut uploads)?;
        plan.push(gather(
            [va.out; 4],
            last_out_at,
            Gather::Rows(va.seat_rows, lm, 0),
            lm,
            lasts.len(),
        )?);
        plan.push(self.to_records(va.seat_rows, residual_rows_at, lm, lasts.len())?);
        plan.push(self.to_records(previous_at, patch_rows_at, values, lasts.len())?);
        let seats: Vec<usize> = lasts.iter().map(|&(seat, _)| seat).collect();
        let base_at = self.record_rows(&mut uploads, &seats)?;
        self.stop_head(&mut plan, base_at, seats.len())?;
        self.upload(&uploads)?;
        submit_in_runs(&plan, submit)?;
        self.stop_pairs(seats.len())
    }

    /// The gather pairs of `seats`' records' base LM rows (the stop head's input), uploaded.
    fn record_rows(&self, uploads: &mut Uploads, seats: &[usize]) -> io::Result<u64> {
        let lm = self.shape.base_lm.width;
        let pairs: Vec<u32> = seats
            .iter()
            .map(|&seat| narrow(self.base_of(seat) / lm).map(|at| [0, at]))
            .collect::<io::Result<Vec<_>>>()?
            .concat();
        uploads.u32s(&pairs)
    }

    /// **The stop head** (`stop_proj`, SiLU, `stop_head`) of `rows` records' base LM rows (gather pairs at `base_at`):
    /// each row's two logits at the head of its row group of the logits.
    fn stop_head(&self, plan: &mut Vec<Dispatch>, base_at: u64, rows: usize) -> io::Result<()> {
        let lm = self.shape.base_lm.width;
        let va = self.va;
        let p = &self.planes;
        plan.push(gather(
            [self.records.va(); 4],
            base_at,
            Gather::Tile(va.xt, lm, 0),
            lm,
            rows,
        )?);
        plan.push(p.stop_proj.mat.product(va.delta, va.xt, rows)?);
        plan.push(bias_act(
            &BiasAct::tile(va.delta, p.stop_proj.bias, va.ft, lm, rows).silu(),
        )?);
        plan.push(p.stop_head.product(va.logits, va.ft, rows)?);
        Ok(())
    }

    /// The pairs the stop head left for `rows` rows.
    fn stop_pairs(&mut self, rows: usize) -> io::Result<Vec<[f32; 2]>> {
        let logits = self.read(self.va.logits, 0, rows * PRODUCT_ROW_GROUP)?;
        Ok(logits
            .as_chunks::<PRODUCT_ROW_GROUP>()
            .0
            .iter()
            .map(|group| [group[0], group[1]])
            .collect())
    }

    // ---- the round --------------------------------------------------------------------------------------------

    /// **Whether a row may run this round**: its seat prefilled and speaking, its noise a patch wide, a position left.
    ///
    /// # Errors
    ///
    /// The row's own refusal (`INVALID`).
    pub(crate) fn admit_row(&self, seat: usize, noise: usize) -> io::Result<&VoxSeat> {
        let held = self
            .seats
            .get(seat)
            .and_then(Option::as_ref)
            .ok_or_else(|| refused("a seat with no prompt"))?;
        if held.done || held.positions == 0 || noise != self.shape.patch_values() {
            return Err(refused(
                "a seat that ended or holds no prompt, or noise of another width",
            ));
        }
        if held.positions + 1 > self.shape.max_length {
            return Err(refused("a seat past its positions"));
        }
        Ok(held)
    }

    /// **One round of admitted rows**: the next patch of every row's seat, then the LMs' step of every seat that goes
    /// on, its blocks read and written through `steps` (row for row). A row's answer is bit for bit the round naming it
    /// alone.
    ///
    /// # Errors
    ///
    /// The call's own shape (no rows, too many, a seat named twice or not admitted), or the runner's refusal.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn round(
        &mut self,
        pool: &PoolView,
        rows: &[VoxRow<'_>],
        steps: &[SeatRows],
        submit: &mut dyn FnMut(&[Dispatch]) -> io::Result<()>,
    ) -> io::Result<Vec<VoxPatch>> {
        let s = rows.len();
        if s == 0 || s > MOST_SEATS || steps.len() != s {
            return Err(refused(format!("a round of {s} rows")));
        }
        let mut admitted = Vec::with_capacity(s);
        for (index, row) in rows.iter().enumerate() {
            if rows[..index].iter().any(|other| other.seat == row.seat)
                || steps[index].seat != row.seat
            {
                return Err(refused("a seat named twice, or its rows another's"));
            }
            let seat = self.admit_row(row.seat, row.noise.len())?;
            admitted.push((seat.walk.clone(), seat.cfg, seat.stops(), seat.stop_logits));
        }
        // the rows that go on first, the rows that stop behind them (a row's bits are its own in any order): only the
        // first `going` rows run the LMs' step, their patches the first of the flow's
        let order: Vec<usize> = (0..s)
            .filter(|&i| !admitted[i].2)
            .chain((0..s).filter(|&i| admitted[i].2))
            .collect();
        let going = admitted.iter().filter(|row| !row.2).count();
        let rows: Vec<VoxRow<'_>> = order
            .iter()
            .map(|&i| VoxRow {
                seat: rows[i].seat,
                noise: rows[i].noise,
            })
            .collect();
        let steps: Vec<SeatRows> = order.iter().map(|&i| steps[i]).collect();
        let walks: Vec<(Vec<EulerStep>, f32)> = order
            .iter()
            .map(|&i| (admitted[i].0.clone(), admitted[i].1))
            .collect();
        let values = self.shape.patch_values();
        let lm = self.shape.base_lm.width;
        let local = self.shape.dit.width;
        let frames = self.shape.patch_frames;
        let va = self.va;
        let mut uploads = self.uploads();
        let noise: Vec<f32> = rows
            .iter()
            .flat_map(|row| row.noise.iter().copied())
            .collect();
        let xlat = uploads.f32s(&noise)?;
        let mut state_rows = |offset: usize, width: usize| -> io::Result<u64> {
            let pairs: Vec<u32> = rows
                .iter()
                .map(|row| narrow((self.base_of(row.seat) + offset) / width).map(|at| [0, at]))
                .collect::<io::Result<Vec<_>>>()?
                .concat();
            uploads.u32s(&pairs)
        };
        let lm_at = state_rows(0, lm)?;
        let res_at = state_rows(lm, lm)?;
        let prev_at = state_rows(2 * lm, values)?;
        // one time row a distinct guided step's time, whichever seats and steps read it: a time embedding is a
        // function of the time alone (ADR-0071 §3) and a product's row is its own bits beside any others (an unguided
        // step reads no time row)
        let mut times: Vec<u32> = Vec::new();
        let mut time_row = vec![Vec::new(); s];
        for (index, (walk, _)) in walks.iter().enumerate() {
            for step in walk {
                let row = if step.guided {
                    let bits = step.t.to_bits();
                    times.iter().position(|&t| t == bits).unwrap_or_else(|| {
                        times.push(bits);
                        times.len() - 1
                    })
                } else {
                    0
                };
                time_row[index].push(row);
            }
        }
        let time_rows = times.len();
        let mut sinusoids = Vec::with_capacity(time_rows * local);
        for &bits in &times {
            let at = match self.sinusoids.iter().position(|&(t, _)| t == bits) {
                Some(at) => at,
                None => {
                    self.sinusoids
                        .push((bits, tables::time_sinusoid(f32::from_bits(bits), local)));
                    self.sinusoids.len() - 1
                }
            };
            sinusoids.extend_from_slice(&self.sinusoids[at].1);
        }
        let sinusoid_at = uploads.f32s(&sinusoids)?;
        let longest = walks.iter().map(|(walk, _)| walk.len()).max().unwrap_or(0);
        let dit_length = 3 + 2 * frames;
        let mut flow_steps: Vec<(usize, u64, u64, Option<StackPass>, u64, u64)> = Vec::new();
        for k in 0..longest {
            let guided: Vec<usize> = (0..s)
                .filter(|&i| walks[i].0.get(k).is_some_and(|step| step.guided))
                .collect();
            if guided.is_empty() {
                continue;
            }
            let mut x_rows = Vec::new();
            let mut tokens = Vec::new();
            let mut out_rows = Vec::new();
            let mut euler = Vec::new();
            for (g, &i) in guided.iter().enumerate() {
                x_rows.extend([0_u32, narrow(i)?]);
                let time = narrow(
                    time_row
                        .get(i)
                        .and_then(|row| row.get(k))
                        .copied()
                        .ok_or_else(|| refused("a guided step with no time row"))?,
                )?;
                for conditional in [true, false] {
                    let segment = 2 * g + usize::from(!conditional);
                    if conditional {
                        tokens.extend([0_u32, narrow(2 * i)?, 0, narrow(2 * i + 1)?]);
                    } else {
                        tokens.extend([ZERO_SOURCE, 0, ZERO_SOURCE, 0]);
                    }
                    tokens.extend([1_u32, time]);
                    for f in 0..frames {
                        tokens.extend([2_u32, narrow(i * frames + f)?]);
                    }
                    for f in 0..frames {
                        tokens.extend([3_u32, narrow(g * frames + f)?]);
                    }
                    for f in 0..frames {
                        out_rows.extend([
                            0_u32,
                            narrow(segment * dit_length + dit_length - frames + f)?,
                        ]);
                    }
                }
                let step = walks[i].0[k];
                euler.extend([narrow(i)?, step.dt.to_bits(), walks[i].1.to_bits(), 0]);
            }
            // (the first pass of its count uploads its segments; the others read them)
            let pass = if flow_steps.iter().any(|step| step.0 == guided.len()) {
                None
            } else {
                Some(self.segment_pass(&mut uploads, 2 * guided.len(), dit_length)?)
            };
            flow_steps.push((
                guided.len(),
                uploads.u32s(&x_rows)?,
                uploads.u32s(&tokens)?,
                pass,
                uploads.u32s(&out_rows)?,
                uploads.u32s(&euler)?,
            ));
        }
        let bases: Vec<u32> = rows
            .iter()
            .map(|row| narrow(self.base_of(row.seat)))
            .collect::<io::Result<_>>()?;
        let bases_at = uploads.u32s(&bases)?;
        let p = &self.planes;
        let records = self.records.va();
        // mu: [lm_to_dit(base row), res_to_dit(residual row)] a seat
        let mut plan = vec![gather(
            [records; 4],
            lm_at,
            Gather::Tile(va.xt, lm, 0),
            lm,
            s,
        )?];
        plan.push(gather(
            [records; 4],
            res_at,
            Gather::Tile(va.at, lm, 0),
            lm,
            s,
        )?);
        plan.push(p.lm_to_dit.mat.product(va.delta, va.xt, s)?);
        plan.push(bias_act(
            &BiasAct::rows(va.delta, p.lm_to_dit.bias, va.mu, local, s).out_stride(2 * local, 0),
        )?);
        plan.push(p.res_to_dit.mat.product(va.delta, va.at, s)?);
        plan.push(bias_act(
            &BiasAct::rows(va.delta, p.res_to_dit.bias, va.mu, local, s)
                .out_stride(2 * local, local),
        )?);
        // the condition: the last patch's tokens
        plan.push(gather(
            [records; 4],
            prev_at,
            Gather::Rows(va.lat_rows, values, 0),
            values,
            s,
        )?);
        plan.push(small(p.dit_cond, va.lat_rows, va.cond, s * frames)?);
        // the time rows of every guided step
        if time_rows > 0 {
            plan.push(to_tile(sinusoid_at, va.pairs, va.xt, time_rows, local)?);
            plan.push(p.time[0].mat.product(va.delta, va.xt, time_rows)?);
            plan.push(bias_act(
                &BiasAct::tile(va.delta, p.time[0].bias, va.ft, local, time_rows).silu(),
            )?);
            plan.push(p.time[1].mat.product(va.delta, va.ft, time_rows)?);
            plan.push(bias_act(&BiasAct::rows(
                va.delta,
                p.time[1].bias,
                va.aux,
                local,
                time_rows,
            ))?);
            plan.push(bias_act(&BiasAct::rows(
                va.aux,
                p.time_delta,
                va.time,
                local,
                time_rows,
            ))?);
        }
        // the flow; a pass of as many guided seats as one before it is the same stack over the same uploads (its
        // segments' records and rotations are a function of their count), so its dispatches are planned once
        let mut dit_plans: Vec<(usize, Vec<Dispatch>)> = Vec::new();
        for (guided, x_rows, tokens, pass, out_rows, euler) in &flow_steps {
            let guided = *guided;
            plan.push(gather(
                [xlat; 4],
                *x_rows,
                Gather::Rows(va.lat_rows, values, 0),
                values,
                guided,
            )?);
            plan.push(small(p.dit_in, va.lat_rows, va.xtok, guided * frames)?);
            let dit_rows = guided * 2 * dit_length;
            plan.push(gather(
                [va.mu, va.time, va.cond, va.xtok],
                *tokens,
                Gather::Rows(va.hidden, local, 0),
                local,
                dit_rows,
            )?);
            match dit_plans.iter().find(|(planned, _)| *planned == guided) {
                Some((_, stack)) => plan.extend_from_slice(stack),
                None => {
                    let pass = pass
                        .as_ref()
                        .ok_or_else(|| refused("a pass of a count no pass before it planned"))?;
                    let mut stack = Vec::new();
                    self.stack(&mut stack, &p.dit, pass, &mut uploads)?;
                    plan.extend_from_slice(&stack);
                    dit_plans.push((guided, stack));
                }
            }
            let out = guided * 2 * frames;
            plan.push(gather(
                [va.out; 4],
                *out_rows,
                Gather::Tile(va.xt, local, 0),
                local,
                out,
            )?);
            plan.push(p.dit_out.mat.product(va.vel, va.xt, out)?);
            plan.push(bias_act(
                &BiasAct::rows(va.vel, p.dit_out.bias, va.velc, SMALL_COLUMNS, out)
                    .in_stride(PRODUCT_ROW_GROUP),
            )?);
            plan.push(op(
                OP_CFG_EULER,
                guided,
                values,
                [va.velc, va.zeros, *euler, xlat, 0, 0, 0, 0],
                &[narrow(SMALL_COLUMNS - 1)?],
            )?);
        }
        let mut vae = Vec::new();
        self.decode(&mut vae, s, xlat, bases_at)?;
        // The LMs' step of every row that goes on rides the round's own submission, reading its patch where the flow
        // left it, and the stop head on the hidden state it leaves (the next round's stop). It runs beside the VAE,
        // which shares none of its scratch and only the latents it reads with it (a record's contexts lie past its LM
        // rows and its last patch). A row that stops runs neither.
        let mut step = Vec::new();
        if going > 0 {
            let lm_rows: Vec<(SeatRows, usize)> = rows[..going]
                .iter()
                .zip(&steps)
                .map(|(row, &step)| {
                    self.seats[row.seat]
                        .as_ref()
                        .map(|seat| (step, seat.positions))
                        .ok_or_else(|| refused("a seat with no prompt"))
                })
                .collect::<io::Result<_>>()?;
            self.lm_step(&mut step, &mut uploads, pool, &lm_rows, xlat)?;
            let seats: Vec<usize> = rows[..going].iter().map(|row| row.seat).collect();
            let base_at = self.record_rows(&mut uploads, &seats)?;
            self.stop_head(&mut step, base_at, going)?;
        }
        beside(&mut plan, vae, step);
        self.upload(&uploads)?;
        submit_in_runs(&plan, submit)?;
        let patch_samples = self.shape.patch_samples();
        let next_stops = if going > 0 {
            self.stop_pairs(going)?
        } else {
            Vec::new()
        };
        let samples = self.read(va.samples, 0, s * patch_samples)?;
        let latents = self.read(va.uploads, (xlat - va.uploads) as usize, s * values)?;
        let mut answers: Vec<Option<VoxPatch>> = vec![None; s];
        for (index, row) in rows.iter().enumerate() {
            let seat = self.seats[row.seat]
                .as_mut()
                .ok_or_else(|| refused("a seat with no prompt"))?;
            let (_, _, stop, stop_logits) = admitted[order[index]];
            let patch = VoxPatch {
                samples: samples[index * patch_samples..(index + 1) * patch_samples].to_vec(),
                latents: latents[index * values..(index + 1) * values].to_vec(),
                stop,
                stop_logits,
            };
            // (a patch with no number ends its seat: ABI 89, its row answers no samples)
            match next_stops.get(index) {
                Some(&next) if !patch.holds_no_number() => {
                    seat.positions += 1;
                    seat.patch += 1;
                    seat.stop_logits = next;
                }
                _ => seat.done = true,
            }
            answers[order[index]] = Some(patch);
        }
        answers
            .into_iter()
            .map(|answer| answer.ok_or_else(|| refused("a row with no answer")))
            .collect()
    }

    /// **The LMs' step** of a round's rows, planned behind its flow: each row's patch (frame-major at `patches_at`, in
    /// row order) through the base LM (the quantizer after), fused with it into the residual LM; both rows and the
    /// patch kept in the seat's record.
    fn lm_step(
        &self,
        plan: &mut Vec<Dispatch>,
        uploads: &mut Uploads,
        pool: &PoolView,
        lm_rows: &[(SeatRows, usize)],
        patches_at: u64,
    ) -> io::Result<()> {
        let c = lm_rows.len();
        let lm = self.shape.base_lm.width;
        let values = self.shape.patch_values();
        let va = self.va;
        let mut rope = Vec::with_capacity(4 * c);
        let mut runs = Vec::with_capacity(c);
        for (row, &(seat, position)) in lm_rows.iter().enumerate() {
            Self::seat_rope(&mut rope, position, 1, seat.table_word)?;
            Self::seat_runs(&mut runs, row, position, 1, seat.table_row);
        }
        let rope_at = uploads.u32s(&rope)?;
        let mut index = |offset: usize, width: usize| -> io::Result<u64> {
            let rows: Vec<u32> = lm_rows
                .iter()
                .map(|&(seat, _)| narrow((self.base_of(seat.seat) + offset) / width))
                .collect::<io::Result<_>>()?;
            uploads.u32s(&rows)
        };
        let lm_at = index(0, lm)?;
        let res_at = index(lm, lm)?;
        let prev_at = index(2 * lm, values)?;
        let base_pass = StackPass {
            rows: c,
            rope_records: rope_at,
            block_lists: pool.table,
            caches: self.lm_caches(pool, true)?,
            runs: runs.clone(),
            causal: true,
        };
        let residual_pass = StackPass {
            rows: c,
            rope_records: rope_at,
            block_lists: pool.table,
            caches: self.lm_caches(pool, false)?,
            runs,
            causal: true,
        };
        let p = &self.planes;
        self.encode_patches(plan, uploads, c, patches_at)?;
        plan.push(gather(
            [va.emb; 4],
            va.pairs,
            Gather::Rows(va.hidden, lm, 0),
            lm,
            c,
        )?);
        plan.push(gather(
            [va.emb; 4],
            va.pairs,
            Gather::Tile(va.fuse, 2 * lm, lm),
            lm,
            c,
        )?);
        self.stack(plan, &p.base, &base_pass, uploads)?;
        self.fsq(plan, c, va.out, va.aux)?;
        plan.push(gather(
            [va.aux; 4],
            va.pairs,
            Gather::Tile(va.fuse, 2 * lm, 0),
            lm,
            c,
        )?);
        plan.push(self.to_records(va.aux, lm_at, lm, c)?);
        plan.push(p.fusion.mat.product(va.delta, va.fuse, c)?);
        plan.push(bias_act(&BiasAct::rows(
            va.delta,
            p.fusion.bias,
            va.hidden,
            lm,
            c,
        ))?);
        self.stack(plan, &p.residual, &residual_pass, uploads)?;
        plan.push(self.to_records(va.out, res_at, lm, c)?);
        plan.push(self.to_records(patches_at, prev_at, values, c)?);
        Ok(())
    }

    // ---- the VAE ----------------------------------------------------------------------------------------------

    /// **The VAE decoder** over every seat's patch at `latents` (frame-major): its samples in the scratch's samples,
    /// each seat's contexts in its record advanced.
    fn decode(
        &self,
        plan: &mut Vec<Dispatch>,
        seats: usize,
        latents: u64,
        bases: u64,
    ) -> io::Result<()> {
        let va = &self.va;
        let vae = &self.planes.vae;
        let state = self.records.va();
        let latent = self.shape.vae.latent_dim;
        let width = self.shape.vae.decoder_dim;
        let mut frames = self.shape.patch_frames;
        plan.push(depthwise(
            [
                latents,
                bases,
                state,
                vae.first,
                vae.first_bias,
                0,
                0,
                va.v1,
            ],
            seats * frames,
            latent,
            (frames, 1, vae.first_context),
            (false, false, false),
        )?);
        plan.push(keep(
            [latents, bases, state, 0, 0, 0],
            seats,
            latent,
            (frames, KERNEL - 1, vae.first_context),
            (false, false),
        )?);
        plan.push(op(
            OP_SMALL,
            seats * frames,
            width,
            [va.v1, vae.widen.weight, vae.widen.bias, va.v2, 0, 0, 0, 0],
            &[narrow(vae.widen.rows)?, 0],
        )?);
        let (mut current, mut next) = (va.v2, va.v1);
        for block in &vae.blocks {
            let (inputs, outputs, stride) = (block.inputs, block.outputs, block.stride);
            let rows = seats * frames;
            let tiled = block.up.tiled();
            plan.push(op(
                OP_UP_GATHER,
                rows,
                2 * inputs,
                [
                    current,
                    bases,
                    state,
                    block.scale,
                    block.shift,
                    block.alpha,
                    if tiled { va.gt } else { va.g },
                    0,
                ],
                &[
                    narrow(frames)?,
                    narrow(block.up_context)?,
                    narrow(inputs)?,
                    u32::from(tiled),
                ],
            )?);
            plan.push(keep(
                [current, bases, state, block.scale, block.shift, block.alpha],
                seats,
                inputs,
                (frames, 1, block.up_context),
                (true, true),
            )?);
            vae_product(
                plan,
                block.up,
                (va.gt, va.g),
                next,
                block.up_bias,
                (rows, stride * outputs, outputs),
                None,
            )?;
            frames *= stride;
            let rows = seats * frames;
            for unit in &block.units {
                let tiled = unit.mix.tiled();
                plan.push(depthwise(
                    [
                        next,
                        bases,
                        state,
                        unit.dw,
                        unit.dw_bias,
                        unit.alpha_in,
                        unit.alpha_mid,
                        if tiled { va.gt } else { va.v3 },
                    ],
                    rows,
                    outputs,
                    (frames, unit.dilation, unit.context),
                    (true, true, tiled),
                )?);
                plan.push(keep(
                    [next, bases, state, 0, 0, unit.alpha_in],
                    seats,
                    outputs,
                    (frames, (KERNEL - 1) * unit.dilation, unit.context),
                    (false, true),
                )?);
                vae_product(
                    plan,
                    unit.mix,
                    (va.gt, va.v3),
                    next,
                    unit.mix_bias,
                    (rows, outputs, outputs),
                    // v3 holds no rows where the mix is a tile product
                    Some(va.v3),
                )?;
            }
            std::mem::swap(&mut current, &mut next);
        }
        let channels = vae.last_channels;
        plan.push(op(
            OP_LAST,
            1,
            seats * frames,
            [
                current,
                bases,
                state,
                vae.last,
                vae.last_alpha,
                va.samples,
                0,
                0,
            ],
            &[
                narrow(channels)?,
                narrow(frames)?,
                narrow(vae.last_context)?,
                vae.last_bias.to_bits(),
            ],
        )?);
        plan.push(keep(
            [current, bases, state, 0, 0, vae.last_alpha],
            seats,
            channels,
            (frames, KERNEL - 1, vae.last_context),
            (false, true),
        )?);
        Ok(())
    }

    // ---- the reference ----------------------------------------------------------------------------------------

    /// **A reference's samples to latent patches**, frame-major: in windows of [`REFERENCE_WINDOW_PATCHES`] patches,
    /// each convolution's and unit's left context carried from the window before in the reference's contexts (zero
    /// before the first), so a window's rows are those of the whole reference's pass.
    ///
    /// # Errors
    ///
    /// A reference that is no whole patches, or the runner's refusal.
    pub(crate) fn encode_reference(
        &mut self,
        samples: &[f32],
        submit: &mut dyn FnMut(&[Dispatch]) -> io::Result<()>,
    ) -> io::Result<Vec<f32>> {
        let hop: usize = self.shape.vae_encoder_rates.iter().product();
        let unit = self.shape.patch_frames * hop;
        if samples.is_empty() || !samples.len().is_multiple_of(unit) {
            return Err(refused(format!(
                "a reference of {} samples is not whole patches of {unit}",
                samples.len()
            )));
        }
        let (contexts, ref_a, margin) = (self.va.ref_contexts, self.va.ref_a, self.margin);
        self.buffer(contexts)?.zero()?;
        let latent = self.shape.vae.latent_dim;
        let mut latents = Vec::with_capacity(samples.len() / hop * latent);
        for window in samples.chunks(REFERENCE_WINDOW_PATCHES * unit) {
            self.buffer(ref_a)?.write_f32(margin * 4, window)?;
            let (plan, out, frames) = self.reference_window(window.len())?;
            submit_in_runs(&plan, submit)?;
            latents.extend(self.read(out, margin * 4, frames * latent)?);
        }
        Ok(latents)
    }

    /// One window's plan over `samples` samples written at `ref_a` past its margin: the plan, the buffer its latents
    /// land in (past its margin) and their frames.
    fn reference_window(&mut self, samples: usize) -> io::Result<(Vec<Dispatch>, u64, usize)> {
        let va = self.va;
        let margin = self.margin;
        let mut uploads = self.uploads();
        let base = uploads.u32s(&[0])?;
        let reference = &self.planes.reference;
        let mut plan = Vec::new();
        let (mut x, mut y) = (va.ref_a, va.ref_b);
        let mut frames = conv_window(
            &mut plan,
            &va,
            &reference.first,
            (x, y),
            samples,
            None,
            (margin, base),
        )?;
        std::mem::swap(&mut x, &mut y);
        for block in &reference.blocks {
            let channels = block.channels;
            let rows_at = x + (margin * 4) as u64;
            for unit in &block.units {
                let tiled = unit.mix.tiled();
                plan.push(depthwise(
                    [
                        rows_at,
                        base,
                        va.ref_contexts,
                        unit.dw,
                        unit.dw_bias,
                        unit.alpha_in,
                        unit.alpha_mid,
                        va.ref_c,
                    ],
                    frames,
                    channels,
                    (frames, unit.dilation, unit.context),
                    (true, true, tiled),
                )?);
                plan.push(keep(
                    [rows_at, base, va.ref_contexts, 0, 0, unit.alpha_in],
                    1,
                    channels,
                    (frames, (KERNEL - 1) * unit.dilation, unit.context),
                    (false, true),
                )?);
                vae_product(
                    &mut plan,
                    unit.mix,
                    (va.ref_c, va.ref_c),
                    rows_at,
                    unit.mix_bias,
                    (frames, channels, channels),
                    // `y` is idle until the block's strided convolution writes it
                    Some(y + (margin * 4) as u64),
                )?;
            }
            frames = conv_window(
                &mut plan,
                &va,
                &block.down,
                (x, y),
                frames,
                Some(block.alpha),
                (margin, base),
            )?;
            std::mem::swap(&mut x, &mut y);
        }
        frames = conv_window(
            &mut plan,
            &va,
            &reference.mu,
            (x, y),
            frames,
            None,
            (margin, base),
        )?;
        self.upload(&uploads)?;
        Ok((plan, y, frames))
    }
}

impl CardPlanes {
    /// Points every `Mat` of the extra planes (base [`EXTRA`]) at `extra`.
    fn point_extra(&mut self, extra: u64) {
        let fix = |mat: &mut Mat| {
            if mat.base == EXTRA {
                mat.base = extra;
            }
        };
        let fix_vae = |mat: &mut VaeMat| {
            if let VaeMat::Half(inner) = mat
                && inner.base == EXTRA
            {
                inner.base = extra;
            }
        };
        for stack in [
            &mut self.base,
            &mut self.residual,
            &mut self.encoder,
            &mut self.dit,
        ] {
            for layer in &mut stack.layers {
                for mat in [
                    &mut layer.qkv,
                    &mut layer.o,
                    &mut layer.gate_up,
                    &mut layer.down,
                ] {
                    fix(mat);
                }
            }
        }
        for linear in [
            &mut self.enc_to_lm,
            &mut self.lm_to_dit,
            &mut self.res_to_dit,
            &mut self.fusion,
            &mut self.fsq_in,
            &mut self.fsq_out,
            &mut self.stop_proj,
            &mut self.dit_out,
        ]
        .into_iter()
        .chain(self.time.iter_mut())
        .chain(self.dt.iter_mut())
        {
            fix(&mut linear.mat);
        }
        fix(&mut self.stop_head);
        fix(&mut self.embed);
        for block in &mut self.vae.blocks {
            fix_vae(&mut block.up);
            for unit in &mut block.units {
                fix_vae(&mut unit.mix);
            }
        }
        let reference = &mut self.reference;
        fix_vae(&mut reference.first.mat);
        fix_vae(&mut reference.mu.mat);
        for block in &mut reference.blocks {
            fix_vae(&mut block.down.mat);
            for unit in &mut block.units {
                fix_vae(&mut unit.mix);
            }
        }
    }
}

/// Where a norm writes.
#[derive(Clone, Copy)]
enum NormOut {
    Tile(u64),
    Rows(u64),
}

/// `hidden (+= delta)`, then the row's norm by `(weight, eps, 1 / width's bits)` into `out`.
fn add_norm(
    va: &Va,
    (weight, eps, inverse): (u64, f32, u32),
    rows: usize,
    width: usize,
    add: bool,
    out: NormOut,
) -> io::Result<Dispatch> {
    let (f32_out, tile, flags) = match out {
        NormOut::Tile(tile) => (0, tile, 4),
        NormOut::Rows(rows) => (rows, 0, 2),
    };
    op(
        OP_ADD_NORM,
        rows,
        width,
        [va.hidden, va.delta, weight, f32_out, tile, 0, 0, 0],
        &[
            eps.to_bits(),
            flags | u32::from(add),
            narrow(width)?,
            inverse,
        ],
    )
}

/// Where a gather writes: `f32` rows `(address, stride, column)` or the tile `(address, width, column)`.
#[derive(Clone, Copy)]
enum Gather {
    Rows(u64, usize, usize),
    Tile(u64, usize, usize),
}

/// `rows` rows assembled from four sources of `width`-wide rows by the pairs at `pairs`.
fn gather(
    sources: [u64; 4],
    pairs: u64,
    out: Gather,
    width: usize,
    rows: usize,
) -> io::Result<Dispatch> {
    let (address, stride, column, tile) = match out {
        Gather::Rows(address, stride, column) => (address, stride, column, 0),
        Gather::Tile(address, stride, column) => (address, stride, column, 1),
    };
    op(
        OP_TOKENS,
        rows,
        width,
        [
            sources[0], sources[1], sources[2], sources[3], pairs, address, 0, 0,
        ],
        &[narrow(stride)?, narrow(column)?, tile],
    )
}

/// `rows` rows of `input` (`f32`, `width` wide) into the tile `tile`, through the identity pairs.
fn to_tile(input: u64, pairs: u64, tile: u64, rows: usize, width: usize) -> io::Result<Dispatch> {
    gather([input; 4], pairs, Gather::Tile(tile, width, 0), width, rows)
}

/// The 64-wide in-projection over `rows` rows: `out = in · Wᵀ + b`, the projection's rows a row.
fn small(p: CardSmall, input: u64, output: u64, rows: usize) -> io::Result<Dispatch> {
    op(
        OP_SMALL,
        rows,
        p.rows,
        [input, p.weight, p.bias, output, 0, 0, 0, 0],
        &[narrow(p.rows)?, 0],
    )
}

/// **One `act(input + bias)`**: its input and output strides, its activation and where it writes.
#[derive(Clone, Copy)]
struct BiasAct {
    input: u64,
    bias: u64,
    rows: usize,
    width: usize,
    in_stride: usize,
    f32_out: Option<(u64, usize, usize)>,
    tile: Option<(u64, usize, usize)>,
    act: u32,
    scale: f32,
    period: usize,
    /// Adds into what the `f32` output holds.
    adds: bool,
}

impl BiasAct {
    /// `input + bias` into `f32` rows of `width` at `out`.
    const fn rows(input: u64, bias: u64, out: u64, width: usize, rows: usize) -> Self {
        Self {
            input,
            bias,
            rows,
            width,
            in_stride: width,
            f32_out: Some((out, width, 0)),
            tile: None,
            act: 0,
            scale: 0.0,
            period: 0,
            adds: false,
        }
    }

    /// `input + bias` into the tile at `tile`, `width` wide.
    const fn tile(input: u64, bias: u64, tile: u64, width: usize, rows: usize) -> Self {
        Self {
            input,
            bias,
            rows,
            width,
            in_stride: width,
            f32_out: None,
            tile: Some((tile, width, 0)),
            act: 0,
            scale: 0.0,
            period: 0,
            adds: false,
        }
    }

    const fn silu(mut self) -> Self {
        self.act = 1;
        self
    }

    const fn fsq(mut self, scale: f32) -> Self {
        self.act = 2;
        self.scale = scale;
        self
    }

    const fn in_stride(mut self, stride: usize) -> Self {
        self.in_stride = stride;
        self
    }

    const fn out_stride(mut self, stride: usize, column: usize) -> Self {
        if let Some((out, _, _)) = self.f32_out {
            self.f32_out = Some((out, stride, column));
        }
        self
    }

    const fn period(mut self, period: usize) -> Self {
        self.period = period;
        self
    }

    /// `out += input + bias`.
    const fn adding(mut self) -> Self {
        self.adds = true;
        self
    }
}

fn bias_act(b: &BiasAct) -> io::Result<Dispatch> {
    let (out, out_stride, out_column) = b.f32_out.unwrap_or((0, 0, 0));
    let (tile, tile_width, tile_column) = b.tile.unwrap_or((0, 0, 0));
    let flags = u32::from(b.f32_out.is_some())
        | (u32::from(b.tile.is_some()) << 1)
        | (u32::from(b.adds) << 2);
    op(
        OP_BIAS_ACT,
        b.rows,
        b.width,
        [b.input, b.bias, out, tile, 0, 0, 0, 0],
        &[
            narrow(b.in_stride)?,
            narrow(out_stride)?,
            narrow(out_column)?,
            b.act,
            b.scale.to_bits(),
            flags,
            narrow(tile_width)?,
            narrow(tile_column)?,
            narrow(b.period)?,
        ],
    )
}

/// The depthwise convolution of kernel 7: `a` its eight addresses, `rows` the seats' frames, `channels` wide; `(frames
/// a seat, dilation, context offset)`; `(Snake before, after, tile out)`.
fn depthwise(
    a: [u64; 8],
    rows: usize,
    channels: usize,
    (frames, dilation, context): (usize, usize, usize),
    (before, after, tile): (bool, bool, bool),
) -> io::Result<Dispatch> {
    // the kernel loads both alphas whatever its flags say: an absent one reads the bias, a row as wide, never used
    let mut a = a;
    for alpha in [5, 6] {
        if a[alpha] == 0 {
            a[alpha] = a[4];
        }
    }
    op(
        OP_DEPTHWISE,
        rows,
        channels,
        a,
        &[
            narrow(frames)?,
            narrow(dilation)?,
            narrow(context)?,
            u32::from(before) | (u32::from(after) << 1) | (u32::from(tile) << 2),
        ],
    )
}

/// A seat's context of `kept` frames advanced past its chunk: `a` the chunk, bases, state, scale, shift, alpha;
/// `(frames a seat, kept frames, context offset)`; `(affine, Snake)`.
fn keep(
    a: [u64; 6],
    seats: usize,
    channels: usize,
    (frames, kept, context): (usize, usize, usize),
    (affine, snake): (bool, bool),
) -> io::Result<Dispatch> {
    // the kernel loads the scale, the shift and the alpha whatever its flags say: an absent one reads the chunk's
    // first row, as wide, never used
    let mut a = a;
    for entry in [3, 4, 5] {
        if a[entry] == 0 {
            a[entry] = a[0];
        }
    }
    op(
        OP_KEEP,
        seats,
        channels,
        [a[0], a[1], a[2], a[3], a[4], a[5], 0, 0],
        &[
            narrow(frames)?,
            narrow(kept)?,
            narrow(context)?,
            u32::from(affine) | (u32::from(snake) << 1),
        ],
    )
}

/// **A VAE product** over `rows` rows (`n` outputs a row, the bias at `period`): the tile product then the bias in place,
/// or the dense product over `f32` rows; written, or added into `out` where `accumulate` names a scratch of `rows` rows
/// (padded to the tile's width) the half product lands in first.
fn vae_product(
    plan: &mut Vec<Dispatch>,
    mat: VaeMat,
    (tile, rows_in): (u64, u64),
    out: u64,
    bias: u64,
    (rows, n, period): (usize, usize, usize),
    accumulate: Option<u64>,
) -> io::Result<()> {
    match mat {
        // the half tile products write and never add (their programs read no accumulate word): an added product lands
        // in `scratch` and is added into `out` with its bias
        VaeMat::Half(mat) => match accumulate {
            Some(scratch) => {
                plan.push(mat.product(scratch, tile, rows)?);
                plan.push(bias_act(
                    &BiasAct::rows(scratch, bias, out, n, rows)
                        .period(period)
                        .adding(),
                )?);
            }
            None => {
                plan.push(mat.product(out, tile, rows)?);
                plan.push(bias_act(
                    &BiasAct::rows(out, bias, out, n, rows).period(period),
                )?);
            }
        },
        VaeMat::Dense {
            weight,
            k,
            n: outputs,
        } => {
            if outputs != n {
                return Err(refused("a dense product of another width"));
            }
            plan.push(op(
                OP_DENSE,
                rows,
                n,
                [rows_in, weight, bias, out, 0, 0, 0, 0],
                &[
                    narrow(k)?,
                    narrow(k)?,
                    narrow(n)?,
                    narrow(period)?,
                    u32::from(accumulate.is_some()),
                ],
            )?);
        }
    }
    Ok(())
}

/// **A strided causal convolution of a reference window**: its left context copied into the margin in front of the
/// window's rows (`x` past `margin` floats), the context advanced past the window, the gathered rows (Snake by `alpha`
/// first where given) and the product into `y` past its margin. Answers its output frames.
fn conv_window(
    plan: &mut Vec<Dispatch>,
    va: &Va,
    conv: &CardConv,
    (x, y): (u64, u64),
    frames: usize,
    alpha: Option<u64>,
    (margin, base): (usize, u64),
) -> io::Result<usize> {
    let rows_at = x + (margin * 4) as u64;
    let front = rows_at - (conv.pad * conv.inputs * 4) as u64;
    if conv.pad > 0 {
        // the context into the margin, then the context advanced to the window's last `pad` frames
        plan.push(gather(
            [va.ref_contexts + (conv.context * 4) as u64; 4],
            va.pairs,
            Gather::Rows(front, conv.inputs, 0),
            conv.inputs,
            conv.pad,
        )?);
        plan.push(keep(
            [rows_at, base, va.ref_contexts, 0, 0, 0],
            1,
            conv.inputs,
            (frames, conv.pad, conv.context),
            (false, false),
        )?);
    }
    let out_frames = conv_frames(conv, frames);
    plan.push(op(
        OP_IM2COL,
        out_frames,
        conv.row,
        // the kernel loads an alpha whatever its flags say: an absent one reads the input's first row, never used
        [front, alpha.unwrap_or(front), va.ref_g, 0, 0, 0, 0, 0],
        &[
            narrow(conv.inputs)?,
            narrow(conv.kernel)?,
            narrow(conv.stride)?,
            0,
            u32::from(alpha.is_some()) | (u32::from(conv.mat.tiled()) << 1),
        ],
    )?);
    vae_product(
        plan,
        conv.mat,
        (va.ref_g, va.ref_g),
        y + (margin * 4) as u64,
        conv.bias,
        (out_frames, conv.outputs, conv.outputs),
        None,
    )?;
    Ok(out_frames)
}

#[cfg(test)]
mod tests {
    use super::{VoxPlaneForm, VoxProduct, q4k_plane_runs};

    fn plane(form: VoxPlaneForm, cols: usize) -> VoxProduct {
        VoxProduct {
            offset: 0,
            bytes: 0,
            form,
            group_shift: 5,
            rows: 2048,
            cols,
        }
    }

    /// **A `Q4_K` plane the tiles cannot run is refused by its name and step count**: `fsq.out_proj`'s 2,048 x 768
    /// (three steps), and a partial step, where 2,048 x 1,024 runs and a `Q8_0` plane of 768 columns is not this
    /// check's.
    #[test]
    fn a_q4k_plane_of_an_odd_step_count_is_refused_by_name() {
        let refusal = q4k_plane_runs("fsq_out", &plane(VoxPlaneForm::Q4kStep, 768))
            .expect_err("three steps are refused")
            .to_string();
        assert!(
            refusal.contains("`fsq_out`") && refusal.contains("768 columns (3 steps of 256)"),
            "{refusal}"
        );
        assert!(q4k_plane_runs("partial", &plane(VoxPlaneForm::Q4kStep, 640)).is_err());
        assert!(q4k_plane_runs("none", &plane(VoxPlaneForm::Q4kStep, 0)).is_err());
        q4k_plane_runs("fsq_out", &plane(VoxPlaneForm::Q4kStep, 1024)).expect("four steps run");
        q4k_plane_runs("fsq_out", &plane(VoxPlaneForm::Q8Step, 768)).expect("not a Q4_K plane");
    }
}
