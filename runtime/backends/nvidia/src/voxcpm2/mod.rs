// =============================================================================
// File: mod.rs
// Description: VoxCPM2 on NVIDIA (ADR-0071): the release's resident arena on the card (`tenta-voxcpm2`'s layout, one for
//              every backend), both LMs' passes over a seat's cached positions, the patch of a round of seats fused on the
//              device (mu, the condition, every guided LocDiT pass pair with CFG-Zero* and the Euler step, the stop head,
//              LocEnc, both LMs' step), and the VAE chunk.
// Example: let model = VoxModel::load(&card, target, &dims, &arena_bytes, &planes)?;
// =============================================================================

//! **Products.** Every 256-wide `Q8_0` plane is the arena's ADR-0016 Q8 step and runs the shared step product on the
//! matrix unit (`q8_step_gemm_f16`, its tiny, small-token and wide tiles: one order, the same bits at any row count), the
//! `F16` projections NVIDIA's half product (`f16_gemm_tiled` / `f16_matvec_tiled`, the same bits), both on half
//! operands with `f32` sums (ADR-0071 §6 as amended: VoxCPM2's GPU road). What no shared product takes (the 64-column
//! `Q8_0` in-projections, the VAE's `f32` pointwise planes) runs this module's `f32` row product
//! ([`crate::emitter::kernels::voxcpm2::vox_rows`]). Every product answers a row's bits whatever rows share its launch,
//! so a seat's patch is its own alone and in any batch.
//!
//! **The cache.** Each stack's layer holds its keys and values in blocks of 16 positions, `f16`
//! (`[block][key head][16][128]`); a seat's positions are its block list's, the same list for both LMs (their positions
//! are equal, ADR-0071 §4).

use std::collections::HashMap;
use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::voxcpm2::{self as vk, Activation, WeightForm};
use crate::emitter::kernels::{f16_gemm, q8_gemm_f16};
use crate::engine::held::{self, Held, HeldKind};
use crate::engine::{EngineError, f, fail, load_kernel};
use crate::kernel::{LaunchConfig, Target};
use tenta_execution_artifact::{
    ResidentMetadata, ResidentMetadataSource, VoxMetadata, VoxPlane, VoxPlaneForm,
    VoxStackMetadata, WEIGHTS_SPAN_KIND,
};
use tenta_tts::voxcpm2::layout::Position;
use tenta_tts::voxcpm2::stream_state::{ContextOf, DILATIONS, KERNEL, VaeShape, decoder_contexts};
use tenta_tts::voxcpm2::tables::{fold_weight_norm, rope_table, up_phase_matrix};

mod engine;
mod price;
mod step;
#[cfg(test)]
use engine::VoxPatch;
pub(crate) use engine::{VoxEngine, VoxPrompt, VoxRow};
pub(crate) use price::{GRAPH_NODES, PROMPT_CHUNK, VoxPrice, graph_budget_bytes};

#[cfg(test)]
mod tests;

type R<T> = Result<T, EngineError>;

fn invalid(reason: impl Into<String>) -> EngineError {
    EngineError(format!("voxcpm2: {}", reason.into()))
}

/// **Where a target runs the tiny step tile** ([`tiny_step`]): from `from` tokens to `to` on every plane, and to
/// `large_to` on a plane of at least [`TINY_PAST_16_VALUES`] weights. All four tiles answer the same bits
/// (`the_step_tiles_answer_the_same_bits`), so a row is speed alone; the bounds are a function of a product's own token
/// count, never of who asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TinyRows {
    from: u32,
    to: u32,
    large_to: u32,
}

/// **The tiny tile's rows by target** (`the_step_tiles_timed_on_the_release`, the release's layers, L2 cold).
///
/// The GB10 (sm_121a): to 16 tokens always, and to [`q8_gemm_f16::F16_TINY_LIMIT`] on a large plane. At 22 tokens (the
/// DiT's rows of one seat) the DiT's gate|up 53.3 against 57.6 us and its down 27.1 against 28.9, an LM's gate|up 151.2
/// against 198.2 and its down 77.7 against 93.9; the DiT's qkv (2.6M weights) 29.4 against 20.9 and its o (2.1M) 16.5
/// against 12.8. sm_89 is not measured and keeps the GB10's row.
///
/// The 3090 (sm_86, 2026-12-18): 3 to 8 tokens on every plane. Its one-warp blocks win where a product's tokens fill
/// one block of eight (an LM's four planes at 8 tokens 88.5 against 151.9 us, at 4 174.1 against 193.0); the small tile
/// wins at one token (233.9 against 260.1), at 12 to 32 on every plane but the DiT's o and down (an LM's four at 16 100.6
/// against 131.1, at 32 126.8 against 226.2) and at 22 on the DiT's gate|up and down (65.7 against 69.7).
const fn tiny_rows(target: Target) -> TinyRows {
    match target {
        Target::Sm86 => TinyRows {
            from: 3,
            to: 8,
            large_to: 8,
        },
        Target::Sm89 | Target::Sm121a => TinyRows {
            from: 1,
            to: 16,
            large_to: q8_gemm_f16::F16_TINY_LIMIT,
        },
    }
}

/// **Whether a step product of `n` rows of `k` over `m` tokens runs the tiny tile** on a target whose row is `rows`
/// ([`tiny_rows`]): its many one-warp blocks read a few tokens' plane faster than the small tile where the row says so.
const fn tiny_step(rows: TinyRows, n: u32, k: u32, m: u32) -> bool {
    m >= rows.from
        && m <= q8_gemm_f16::F16_TINY_LIMIT
        && (m <= rows.to || (m <= rows.large_to && n as u64 * k as u64 >= TINY_PAST_16_VALUES))
}

/// The weights from which a plane runs the tiny tile past 16 tokens ([`tiny_step`]): 1,024 x 4,096.
const TINY_PAST_16_VALUES: u64 = 4 << 20;

/// **Whether a step product of `n` rows over `m` tokens runs the small-token tile** (past [`tiny_step`]): to 64 tokens,
/// and to 96 on a plane of at most 1,024 rows, whose pairs blocks are too few to fill the card. Measured on the GB10 over
/// the release's layers, L2 cold: at 44 tokens the small tile is the fastest on every plane, at 88 on the DiT's o (24.6
/// against the half pairs tile's 27.9 us) and down (47.4 against 52.0) alone.
const fn small_step(n: u32, m: u32) -> bool {
    m <= 64 || (m <= 96 && n <= 1024)
}

/// **The pairs tile a step product of `n` rows over `m` tokens runs**, past [`small_step`]: to [`PAIRS_MOST_TOKENS`], the
/// half tile on a plane of at most 2,560 rows (twice its blocks) and the pairs tile to 8,192; `None` past them, where the
/// wide tile's 128 tokens a block win (or the narrow tile, where the wide's blocks do not fill the card). Measured on the
/// GB10 over the release's layers, L2 cold, against the tiles chosen before: at 176 tokens (eight seats' DiT) its o 42.1
/// -> 28.9 us, down 81.7 -> 57.3, gate|up 123.5 -> 95.8, qkv 39.4 -> 38.7; at 88 its qkv 31.2 -> 24.1, gate|up 79.1 ->
/// 67.7; an LM's o at 176 61.3 -> 52.5 (the prompt pass); at 352 the wide tile wins the DiT's qkv and gate|up again (59.5
/// and 149.4 against the pairs tile's 65.3 and 192.4). Every tile answers the same bits.
const fn pairs_step(n: u32, m: u32) -> Option<bool> {
    if m <= PAIRS_MOST_TOKENS && n <= 8192 {
        Some(n <= 2560)
    } else if m <= PAIRS_HALF_MOST_TOKENS && n <= 1024 {
        Some(true)
    } else {
        None
    }
}

/// The most tokens a step product of at most 1,024 rows runs the half pairs tile at ([`pairs_step`]): 16 seats' DiT
/// (352 tokens), where its o and down planes ran the narrow tile (51.3 and 97.9 us a layer against 48.6 and 94.6), short
/// of the 512 where the wide tile wins them (55.4 and 106.3 against 94.6 and 150.3).
const PAIRS_HALF_MOST_TOKENS: u32 = 384;

/// The most tokens a step product runs a pairs tile at ([`pairs_step`]): between the 176 they win at and the 352 they
/// lose at.
const PAIRS_MOST_TOKENS: u32 = 256;

/// **How a plane lies in the arena** (`tenta_voxcpm2::resident::ResidentForm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArenaForm {
    /// ADR-0016's Q8 step, rows interleaved by 32 and padded to whole groups.
    Q8Step,
    /// The release's own `Q8_0` blocks.
    Q8_0,
    F16,
    F32,
}

/// **One plane of the arena** (`tenta_voxcpm2::resident::ResidentPlane`): `rows × cols` (`cols` the contraction).
#[derive(Clone, Debug)]
pub(crate) struct ArenaPlane {
    pub name: String,
    /// Its offset in the image's weights span.
    pub offset: usize,
    /// **Its offset in the card's span** ([`ArenaPlane::card_span`]): a Q8 step plane's, which the products read in
    /// place; `None` for every other plane, laid out again from its host copy and never held on the card as the span lays it.
    pub card: Option<usize>,
    pub bytes: usize,
    pub form: ArenaForm,
    pub rows: usize,
    pub cols: usize,
}

impl ArenaPlane {
    /// **The planes of a voxcpm2 image's weights span**: each weights source of its resident metadata at the destination
    /// the one placement rule gave it (ADR-0016 amendment of 2026-12-18), its rows without the step's padding.
    ///
    /// # Errors
    /// A figure past this host.
    pub fn of_sources(sources: &[ResidentMetadataSource]) -> R<Vec<Self>> {
        let host =
            |value: u64| usize::try_from(value).map_err(|_| invalid("a plane past this host"));
        let mut planes = sources
            .iter()
            .filter(|source| source.destination_span == WEIGHTS_SPAN_KIND)
            .map(|source| {
                let plane = VoxPlane::of(source);
                Ok(Self {
                    name: plane.name.to_owned(),
                    offset: host(plane.offset)?,
                    card: None,
                    bytes: host(plane.bytes)?,
                    form: match plane.form {
                        VoxPlaneForm::Q8Step => ArenaForm::Q8Step,
                        VoxPlaneForm::Q8_0 => ArenaForm::Q8_0,
                        VoxPlaneForm::F16 => ArenaForm::F16,
                        VoxPlaneForm::F32 => ArenaForm::F32,
                    },
                    rows: host(plane.rows)?,
                    cols: host(plane.cols)?,
                })
            })
            .collect::<R<Vec<Self>>>()?;
        // the step planes in the span's order, each on a plane boundary: two that lay side by side there (a plane ends on
        // a boundary) lie side by side here, so a product over both still reads one run
        let mut steps: Vec<&mut Self> = planes
            .iter_mut()
            .filter(|plane| plane.form == ArenaForm::Q8Step)
            .collect();
        steps.sort_by_key(|plane| plane.offset);
        let mut end = 0_usize;
        for plane in steps {
            let start = end.next_multiple_of(PLANE_BOUNDARY);
            plane.card = Some(start);
            end = start + plane.bytes;
        }
        Ok(planes)
    }

    /// **The card's span of `planes`**: their Q8 step planes alone, the only ones the products read where the span lays
    /// them. The image's span also holds the planes laid out again (half, `Q8_0` and `f32` planes, 414 MB of the
    /// release), which the card would hold unread beside their own layouts.
    pub fn card_span(planes: &[Self]) -> usize {
        planes
            .iter()
            .filter_map(|plane| plane.card.map(|at| at + plane.bytes))
            .max()
            .unwrap_or(0)
            .next_multiple_of(PLANE_BOUNDARY)
            .max(PLANE_BOUNDARY)
    }
}

/// The boundary a plane starts on, in the image's span and the card's.
const PLANE_BOUNDARY: usize = tenta_execution_artifact::VOX_PLANE_ALIGNMENT as usize;

/// **A stack's dimensions** (the host's recognition of the release, `tenta-voxcpm2`'s shape).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StackDims {
    /// The tensor names' stem (`tslm`, `ralm`, `locenc`, `locdit`).
    pub stem: String,
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub ffn: usize,
    pub eps: f32,
    pub rope: bool,
}

/// **The model's dimensions.**
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoxDims {
    pub base: StackDims,
    pub residual: StackDims,
    pub encoder: StackDims,
    pub dit: StackDims,
    pub vocab: usize,
    pub latent: usize,
    pub patch_frames: usize,
    pub fsq_width: usize,
    pub fsq_scale: f32,
    /// The rotation's table, `[position][cos of the 64 pairs | their sin]` (`tenta_tts::voxcpm2::tables::rope_table`).
    pub rope_table: Vec<f32>,
    /// The positions the table holds.
    pub rope_positions: usize,
    /// The AudioVAE decoder's shape.
    pub vae: VaeShape,
    /// The AudioVAE encoder's first width and its blocks' strides (each block doubling the width).
    pub vae_encoder_dim: usize,
    pub vae_encoder_rates: Vec<usize>,
    /// The decoder's sample-rate condition: the bucket the output rate falls in, of `sr_buckets`.
    pub sr_bucket: usize,
    pub sr_buckets: usize,
    /// The block itself: the rates, markers and guidance group 51 answers.
    pub block: VoxMetadata,
}

impl StackDims {
    fn of_block(stem: &str, block: &VoxStackMetadata) -> R<Self> {
        if block.head_dim != vk::HEAD_WIDTH {
            return Err(invalid(format!(
                "`{stem}` has heads of {}, not {}",
                block.head_dim,
                vk::HEAD_WIDTH
            )));
        }
        Ok(Self {
            stem: stem.to_owned(),
            layers: block.layers as usize,
            width: block.width as usize,
            heads: block.heads as usize,
            kv_heads: block.kv_heads as usize,
            ffn: block.ffn as usize,
            eps: f32::from_bits(block.eps_bits),
            rope: block.rope,
        })
    }
}

impl VoxDims {
    /// **The dimensions a voxcpm2 block states** (metadata version 11), the rotation's table over its most positions
    /// from the base LM's short factors (`factors`) and its theta.
    ///
    /// # Errors
    /// A block this engine does not run: heads of another width, a patch whose DiT segment passes [`vk::SEGMENT_MAX`] or
    /// whose values are not [`vk::PATCH_ELEMENTS`], a decoder that is not per-channel, or a scale that is not a whole
    /// level count.
    pub fn of_block(block: &VoxMetadata, factors: &[f32]) -> R<Self> {
        if !block.vae_depthwise {
            return Err(invalid("a VAE whose convolutions are not per-channel"));
        }
        // the DiT's segment (the time and dt rows, the conditioning patch and the patch's frames) is one block's rows of
        // the segment attention
        let segment = 3 + 2 * block.patch_frames as usize;
        if segment > vk::SEGMENT_MAX as usize {
            return Err(invalid(format!(
                "a patch of {} frames makes a DiT segment of {segment} rows, past the {} the segment attention takes",
                block.patch_frames,
                vk::SEGMENT_MAX
            )));
        }
        // the guided Euler step takes one seat's patch a block of PATCH_ELEMENTS threads
        let patch = block.patch_frames as usize * block.latent_width as usize;
        if patch != vk::PATCH_ELEMENTS as usize {
            return Err(invalid(format!(
                "a patch of {} frames of {} latents ({patch} values): the guided step takes {} a seat",
                block.patch_frames,
                block.latent_width,
                vk::PATCH_ELEMENTS
            )));
        }
        let positions = block.max_length as usize;
        let usizes = |list: &[u32]| list.iter().map(|&v| v as usize).collect::<Vec<_>>();
        Ok(Self {
            base: StackDims::of_block("tslm", &block.base_lm)?,
            residual: StackDims::of_block("ralm", &block.residual_lm)?,
            encoder: StackDims::of_block("locenc", &block.encoder)?,
            dit: StackDims::of_block("locdit", &block.dit)?,
            vocab: block.vocab as usize,
            latent: block.latent_width as usize,
            patch_frames: block.patch_frames as usize,
            fsq_width: block.fsq_latent as usize,
            fsq_scale: f32::from_bits(block.fsq_scale_bits),
            rope_table: rope_table(positions, f32::from_bits(block.rope_theta_bits), factors),
            rope_positions: positions,
            vae: VaeShape {
                latent_dim: block.vae_latent_dim as usize,
                decoder_dim: block.vae_decoder_dim as usize,
                decoder_rates: usizes(&block.vae_decoder_rates),
                depthwise: block.vae_depthwise,
            },
            vae_encoder_dim: block.vae_encoder_dim as usize,
            vae_encoder_rates: usizes(&block.vae_encoder_rates),
            sr_bucket: block.sr_bucket(),
            sr_buckets: block.sr_boundaries.len() + 1,
            block: block.clone(),
        })
    }

    /// A DiT segment's rows: `mu` (2), the time, the condition's frames and the flow's.
    #[must_use]
    pub fn dit_segment(&self) -> usize {
        3 + 2 * self.patch_frames
    }

    /// A LocEnc segment's rows: `cls` and the patch's frames.
    #[must_use]
    pub fn encoder_segment(&self) -> usize {
        1 + self.patch_frames
    }

    /// A patch's values.
    #[must_use]
    pub fn patch_values(&self) -> usize {
        self.patch_frames * self.latent
    }

    /// The reference samples of one latent patch.
    #[must_use]
    pub fn reference_patch_samples(&self) -> usize {
        self.patch_frames * self.vae_encoder_rates.iter().product::<usize>()
    }

    /// The bytes of a schedule slot's time rows: the most steps' rows and the delta's, of the DiT's width.
    pub(crate) fn time_slot_bytes(&self) -> usize {
        (tenta_tts::voxcpm2::flow::MAX_STEPS as usize + 1) * self.dit.width * 4
    }

    /// The bytes of every schedule slot's time rows.
    pub(crate) fn time_rows_bytes(&self) -> usize {
        SCHEDULE_SLOTS * self.time_slot_bytes()
    }

    /// **The reference encoder's one window** ([`REFERENCE_WINDOW_PATCHES`] patches): the buffers a window runs in and
    /// where each convolution's left context lies in the contexts buffer, the one layout the load allocates, the encoder
    /// walks and the price counts.
    pub(crate) fn reference_layout(&self) -> ReferenceLayout {
        let samples = REFERENCE_WINDOW_PATCHES * self.reference_patch_samples();
        let padded = |k: usize| k.next_multiple_of(32);
        let mut contexts = 0;
        let mut take = |floats: usize| {
            let at = contexts;
            contexts += floats;
            at
        };
        let first = take(KERNEL - 1);
        let (mut channels, mut frames) = (self.vae_encoder_dim, samples);
        let (mut most, mut rows) = (frames * channels, frames * padded(KERNEL));
        let (mut margin, mut widest) = (KERNEL - 1, KERNEL - 1);
        let mut blocks = Vec::new();
        for &stride in &self.vae_encoder_rates {
            most = most.max(frames * channels);
            let units = DILATIONS
                .iter()
                .map(|&dilation| {
                    widest = widest.max((KERNEL - 1) * dilation * channels);
                    take((KERNEL - 1) * dilation * channels)
                })
                .collect();
            let down = take(stride * channels);
            margin = margin.max(stride * channels);
            widest = widest.max(stride * channels);
            frames /= stride;
            rows = rows.max(frames * padded(channels * 2 * stride));
            channels *= 2;
            blocks.push((units, down));
        }
        let mu = take(2 * channels);
        margin = margin.max(2 * channels);
        widest = widest.max(2 * channels);
        rows = rows.max(frames * padded(channels * 3));
        most = most.max(frames * channels).max(frames * self.latent);
        ReferenceLayout {
            samples,
            most,
            rows,
            margin,
            contexts,
            widest,
            first,
            blocks,
            mu,
        }
    }
}

/// The patches of a reference the encoder runs at once: a longer reference runs in windows of these, each convolution's
/// left context carried from the window before, so its buffers are the load's whatever its length.
pub(crate) const REFERENCE_WINDOW_PATCHES: usize = 16;

/// **Where a reference window runs** ([`VoxDims::reference_layout`]), in floats.
pub(crate) struct ReferenceLayout {
    /// A window's samples.
    pub(crate) samples: usize,
    /// The widest stage's activations, and a convolution's widest input rows.
    pub(crate) most: usize,
    pub(crate) rows: usize,
    /// The context a convolution reads in front of its input.
    pub(crate) margin: usize,
    /// The contexts buffer, and its widest context.
    pub(crate) contexts: usize,
    pub(crate) widest: usize,
    /// The contexts' offsets: the first convolution's, each block's units' and strided convolution's, `fc_mu`'s.
    first: usize,
    blocks: Vec<(Vec<usize>, usize)>,
    mu: usize,
}

impl ReferenceLayout {
    /// Every buffer's floats: the samples and the activations each behind a margin, two more activations, the rows, the
    /// contexts and the scratch a context is moved through.
    pub(crate) fn floats(&self) -> [usize; 7] {
        [
            self.margin + self.samples,
            self.most,
            self.most,
            self.margin + self.most,
            self.rows,
            self.contexts,
            self.widest,
        ]
    }
}

/// **The reference encoder's buffers**, allocated at the load ([`VoxDims::reference_layout`]); one call at a time.
struct ReferenceScratch {
    layout: ReferenceLayout,
    input: DeviceBuffer,
    out: DeviceBuffer,
    b: DeviceBuffer,
    x: DeviceBuffer,
    cols: DeviceBuffer,
    contexts: DeviceBuffer,
    tmp: DeviceBuffer,
    busy: std::sync::Mutex<()>,
}

impl ReferenceScratch {
    fn new(card: &Arc<Card>, dims: &VoxDims) -> R<Self> {
        let layout = dims.reference_layout();
        let [input, out, b, x, cols, contexts, tmp] = layout.floats();
        let alloc = |floats: usize| held::step_zeros(card, floats.max(1) * 4);
        Ok(Self {
            input: alloc(input)?,
            out: alloc(out)?,
            b: alloc(b)?,
            x: alloc(x)?,
            cols: alloc(cols)?,
            contexts: alloc(contexts)?,
            tmp: alloc(tmp)?,
            layout,
            busy: std::sync::Mutex::new(()),
        })
    }
}

/// The kernels the model launches.
struct Kernels {
    rows_q8: Function,
    rows_f32: Function,
    step: Function,
    step_tiny: Function,
    step_small: Function,
    step_wide: Function,
    step_pairs: Function,
    step_pairs_half: Function,
    half: Function,
    half_matvec: [Function; 3],
    multiprocessors: u32,
    /// The target's row of [`tiny_rows`].
    tiny: TinyRows,
    rope_store: Function,
    cache_attend: Function,
    segment_attend: Function,
    silu_gate: Function,
    add_rms: Function,
    bias_act: Function,
    embed: Function,
    dit_tokens: Function,
    regroup: Function,
    move_rows: Function,
    cfg_euler: Function,
    act: Function,
    depthwise: Function,
    im2col: Function,
    keep: Function,
    put: Function,
    up_rows: Function,
    last: Function,
    _modules: Vec<Arc<LoadedModule>>,
}

impl Kernels {
    fn load(card: &Arc<Card>, target: Target) -> R<Self> {
        let mut keep = Vec::new();
        let e = |r: Result<crate::emitter::PtxKernel, crate::emitter::EmitError>| r.map_err(fail);
        Ok(Self {
            rows_q8: load_kernel(card, e(vk::vox_rows(target, WeightForm::Q8))?, &mut keep)?,
            rows_f32: load_kernel(card, e(vk::vox_rows(target, WeightForm::F32))?, &mut keep)?,
            step: load_kernel(card, e(q8_gemm_f16::q8_step_gemm_f16(target))?, &mut keep)?,
            step_tiny: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_tiny(target))?,
                &mut keep,
            )?,
            step_small: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_small(target))?,
                &mut keep,
            )?,
            step_pairs: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_pairs(target))?,
                &mut keep,
            )?,
            step_pairs_half: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_pairs_half(target))?,
                &mut keep,
            )?,
            step_wide: load_kernel(
                card,
                e(q8_gemm_f16::q8_step_gemm_f16_wide(target))?,
                &mut keep,
            )?,
            half: load_kernel(card, e(f16_gemm::f16_gemm_tiled(target))?, &mut keep)?,
            half_matvec: [
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(target, 1))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(target, 2))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(target, 4))?, &mut keep)?,
            ],
            multiprocessors: card.info().multiprocessors,
            tiny: tiny_rows(target),
            rope_store: load_kernel(card, e(vk::vox_rope_store(target))?, &mut keep)?,
            cache_attend: load_kernel(card, e(vk::vox_cache_attend(target))?, &mut keep)?,
            segment_attend: load_kernel(card, e(vk::vox_segment_attend(target))?, &mut keep)?,
            silu_gate: load_kernel(card, e(vk::vox_silu_gate(target))?, &mut keep)?,
            add_rms: load_kernel(card, e(vk::vox_add_rms(target))?, &mut keep)?,
            bias_act: load_kernel(card, e(vk::vox_bias_act(target))?, &mut keep)?,
            embed: load_kernel(card, e(vk::vox_embed_step(target))?, &mut keep)?,
            dit_tokens: load_kernel(card, e(vk::vox_dit_tokens(target))?, &mut keep)?,
            regroup: load_kernel(card, e(vk::vox_regroup(target))?, &mut keep)?,
            move_rows: load_kernel(card, e(vk::vox_move_rows(target))?, &mut keep)?,
            cfg_euler: load_kernel(card, e(vk::vox_cfg_euler(target))?, &mut keep)?,
            act: load_kernel(card, e(vk::vox_act(target))?, &mut keep)?,
            depthwise: load_kernel(card, e(vk::vox_depthwise(target))?, &mut keep)?,
            im2col: load_kernel(card, e(vk::vox_im2col(target))?, &mut keep)?,
            keep: load_kernel(card, e(vk::vox_keep(target))?, &mut keep)?,
            put: load_kernel(card, e(vk::vox_put(target))?, &mut keep)?,
            up_rows: load_kernel(card, e(vk::vox_up_rows(target))?, &mut keep)?,
            last: load_kernel(card, e(vk::vox_last(target))?, &mut keep)?,
            _modules: keep,
        })
    }
}

fn launch(
    function: &Function,
    config: Option<LaunchConfig>,
    args: &[Arg<'_>],
    stream: &Stream,
) -> R<()> {
    let config = config.ok_or_else(|| invalid("an empty launch"))?;
    function
        .launch(
            config.grid,
            config.block,
            config.dynamic_shared_bytes,
            args,
            Some(stream),
        )
        .map_err(fail)
}

/// `bytes` on `card`: a weight, counted on the card's ledger, where a build on this thread counts its weights
/// ([`held::upload_weight`]); a call's own rows elsewhere.
fn upload(card: &Arc<Card>, bytes: &[u8]) -> R<DeviceBuffer> {
    held::upload_weight(card, bytes)
}

fn floats_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn words_bytes(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn word(value: usize) -> R<u32> {
    u32::try_from(value).map_err(|_| invalid(format!("{value} does not fit a kernel word")))
}

/// **A product on the card.**
enum Product {
    /// A resident Q8 step plane (or several side by side): half operands, `f32` out `[m][n]`, `n` the padded rows; the
    /// bias is the caller's ([`VoxModel::bias_act`]).
    Step {
        at: u64,
        n: usize,
        k: usize,
        bias: Option<DeviceBuffer>,
    },
    /// An `F16` plane in the half product's tile-major copy: half operands, `f32` out `[m][n]`, the bias in the product.
    Half {
        tiles: DeviceBuffer,
        n: usize,
        k: usize,
        bias: Option<DeviceBuffer>,
    },
    /// This module's `f32` row product: `f32` operands, the bias in the product.
    Rows {
        form: WeightForm,
        values: DeviceBuffer,
        scales: Option<DeviceBuffer>,
        bias: Option<DeviceBuffer>,
        n: usize,
        k: usize,
    },
}

impl Product {
    fn n(&self) -> usize {
        match self {
            Self::Step { n, .. } | Self::Half { n, .. } | Self::Rows { n, .. } => *n,
        }
    }

    fn k(&self) -> usize {
        match self {
            Self::Step { k, .. } | Self::Half { k, .. } | Self::Rows { k, .. } => *k,
        }
    }

    fn bias(&self) -> u64 {
        match self {
            Self::Step { bias, .. } | Self::Half { bias, .. } | Self::Rows { bias, .. } => {
                bias.as_ref().map_or(0, DeviceBuffer::address)
            }
        }
    }

    /// **The bias a caller of [`VoxModel::product_leaving_bias`] adds**: a step product's (its kernel adds none), zero
    /// for a half or row product, whose kernel adds its own. So a projection's bias is added once in every encoding.
    fn bias_left(&self) -> u64 {
        match self {
            Self::Step { .. } => self.bias(),
            Self::Half { .. } | Self::Rows { .. } => 0,
        }
    }
}

/// The arena on the card and its planes by name.
struct Arena {
    buffer: DeviceBuffer,
    /// The bytes the span takes on the card, counted as a weight ([`held::weight_of`]).
    held: u64,
    planes: HashMap<String, ArenaPlane>,
    /// The planes the load lays out again on the host (every one but a Q8 step's, which the products read in place).
    host: HashMap<String, Vec<u8>>,
}

impl Arena {
    fn plane(&self, name: &str) -> R<&ArenaPlane> {
        self.planes
            .get(name)
            .ok_or_else(|| invalid(format!("the arena holds no plane `{name}`")))
    }

    fn address(&self, plane: &ArenaPlane) -> R<u64> {
        plane
            .card
            .map(|at| self.buffer.address() + at as u64)
            .ok_or_else(|| invalid(format!("`{}` is not held on the card", plane.name)))
    }

    fn host_bytes(&self, plane: &ArenaPlane) -> R<&[u8]> {
        self.host
            .get(&plane.name)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid(format!("`{}` is not kept on the host", plane.name)))
    }

    fn floats(&self, name: &str, count: usize) -> R<Vec<f32>> {
        let plane = self.plane(name)?;
        if plane.form != ArenaForm::F32 || plane.rows * plane.cols != count {
            return Err(invalid(format!("`{name}` is not {count} f32 values")));
        }
        Ok(self
            .host_bytes(plane)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// Every value of the `f32` plane `name`.
    fn floats_any(&self, name: &str) -> R<Vec<f32>> {
        let plane = self.plane(name)?;
        self.floats(name, plane.rows * plane.cols)
    }

    /// The plane `name` (or the planes side by side, which must lie together) as one product, with `bias`.
    fn product(&self, card: &Arc<Card>, names: &[String], bias: Option<&str>) -> R<Product> {
        let planes: Vec<&ArenaPlane> = names.iter().map(|n| self.plane(n)).collect::<R<_>>()?;
        let first = planes[0];
        let k = first.cols;
        if planes.iter().any(|p| p.cols != k || p.form != first.form) {
            return Err(invalid(format!("{names:?} are not one product")));
        }
        let rows: usize = planes.iter().map(|p| p.rows).sum();
        let bias = match bias {
            Some(name) => Some(upload(card, &floats_bytes(&self.floats(name, rows)?))?),
            None => None,
        };
        match first.form {
            ArenaForm::Q8Step => {
                let mut end = first.card;
                let mut n = 0;
                for plane in &planes {
                    if plane.card != end || plane.rows % 32 != 0 && planes.len() > 1 {
                        return Err(invalid(format!("{names:?} do not lie together")));
                    }
                    end = plane.card.map(|at| at + plane.bytes);
                    n += plane.rows.next_multiple_of(32);
                }
                Ok(Product::Step {
                    at: self.address(first)?,
                    n,
                    k,
                    bias,
                })
            }
            ArenaForm::F16 => {
                let mut bytes = Vec::with_capacity(rows * k * 2);
                for plane in &planes {
                    bytes.extend_from_slice(self.host_bytes(plane)?);
                }
                let tiles = upload(card, &f16_gemm::f16_tile_major_repack(&bytes, rows, k))?;
                Ok(Product::Half {
                    tiles,
                    n: rows,
                    k,
                    bias,
                })
            }
            ArenaForm::Q8_0 => {
                let mut blocks = Vec::new();
                for plane in &planes {
                    blocks.extend_from_slice(self.host_bytes(plane)?);
                }
                let (codes, scales) = crate::loader::split_q8_0(&blocks);
                Ok(Product::Rows {
                    form: WeightForm::Q8,
                    values: upload(card, &codes)?,
                    scales: Some(upload(card, &floats_bytes(&scales))?),
                    bias,
                    n: rows,
                    k,
                })
            }
            ArenaForm::F32 => {
                let mut bytes = Vec::new();
                for plane in &planes {
                    bytes.extend_from_slice(self.host_bytes(plane)?);
                }
                Ok(Product::Rows {
                    form: WeightForm::F32,
                    values: upload(card, &bytes)?,
                    scales: None,
                    bias,
                    n: rows,
                    k,
                })
            }
        }
    }

    fn linear(&self, card: &Arc<Card>, stem: &str, bias: bool) -> R<Product> {
        let bias_name = format!("{stem}.bias");
        self.product(
            card,
            &[format!("{stem}.weight")],
            bias.then_some(bias_name.as_str()),
        )
    }
}

/// A `f32` row product of `n × k` weights (row-major) and `n` biases.
fn rows_f32(card: &Arc<Card>, weights: &[f32], bias: &[f32], n: usize, k: usize) -> R<Product> {
    if weights.len() != n * k || bias.len() != n {
        return Err(invalid("a product of another shape"));
    }
    Ok(Product::Rows {
        form: WeightForm::F32,
        values: upload(card, &floats_bytes(weights))?,
        scales: None,
        bias: Some(upload(card, &floats_bytes(bias))?),
        n,
        k,
    })
}

/// A residual unit of a decoder block: Snake, the per-channel convolution (its Snake after it), the pointwise mix.
struct VaeUnit {
    alpha_in: DeviceBuffer,
    conv: DeviceBuffer,
    conv_bias: DeviceBuffer,
    alpha_mid: DeviceBuffer,
    mix: Product,
    dilation: usize,
    /// Its context's offset in a seat's record, in floats.
    context: usize,
}

/// A decoder block: the sample-rate condition and Snake, the transposed convolution as one phase product, three units.
struct VaeBlock {
    inputs: usize,
    outputs: usize,
    stride: usize,
    scale: DeviceBuffer,
    shift: DeviceBuffer,
    alpha: DeviceBuffer,
    up: Product,
    context: usize,
    units: Vec<VaeUnit>,
}

/// **The AudioVAE decoder on the card**, weight norm folded, every plane `f32`.
struct Vae {
    first: DeviceBuffer,
    first_bias: DeviceBuffer,
    first_context: usize,
    widen: Product,
    blocks: Vec<VaeBlock>,
    last_alpha: DeviceBuffer,
    last: DeviceBuffer,
    last_bias: DeviceBuffer,
    last_context: usize,
    /// A seat's record of every context, in floats.
    record: usize,
}

impl Vae {
    fn load(card: &Arc<Card>, arena: &Arena, dims: &VoxDims) -> R<Self> {
        let shape = &dims.vae;
        let floats = |name: &str, count: usize| arena.floats(name, count);
        let put = |values: &[f32]| upload(card, &floats_bytes(values));
        let normed = |stem: &str, first: usize, rest: usize| -> R<Vec<f32>> {
            let gain = floats(&format!("{stem}.weight_g"), first)?;
            let mut direction = floats(&format!("{stem}.weight_v"), first * rest)?;
            fold_weight_norm(&gain, &mut direction, rest);
            Ok(direction)
        };
        let mut offsets = Vec::new();
        let mut record = 0;
        for context in decoder_contexts(shape) {
            offsets.push((context.of, record));
            record += context.floats();
        }
        let offset = |of: ContextOf| -> R<usize> {
            offsets
                .iter()
                .find(|(o, _)| *o == of)
                .map(|(_, at)| *at)
                .ok_or_else(|| invalid("a context the decoder lacks"))
        };
        let latent = shape.latent_dim;
        let width = shape.decoder_dim;
        let mut blocks = Vec::new();
        let mut inputs = width;
        for (block, &stride) in shape.decoder_rates.iter().enumerate() {
            let layer = block + 2;
            let outputs = inputs / 2;
            let stem = format!("vae.dec.layer.{layer}.block");
            let condition = |part: &str| -> R<Vec<f32>> {
                let table = floats(
                    &format!("vae.dec.sr_cond.{layer}.{part}"),
                    dims.sr_buckets * inputs,
                )?;
                Ok(table[dims.sr_bucket * inputs..(dims.sr_bucket + 1) * inputs].to_vec())
            };
            let weight = normed(&format!("{stem}.1"), inputs, outputs * 2 * stride)?;
            let bias = floats(&format!("{stem}.1.bias"), outputs)?;
            let tiled: Vec<f32> = (0..stride).flat_map(|_| bias.iter().copied()).collect();
            let up = rows_f32(
                card,
                &up_phase_matrix(&weight, inputs, outputs, stride),
                &tiled,
                stride * outputs,
                2 * inputs,
            )?;
            let mut units = Vec::new();
            for (unit, &dilation) in DILATIONS.iter().enumerate() {
                let unit_stem = format!("{stem}.{}", unit + 2);
                units.push(VaeUnit {
                    alpha_in: put(&floats(&format!("{unit_stem}.0.alpha"), outputs)?)?,
                    conv: put(&normed(&format!("{unit_stem}.1"), outputs, KERNEL)?)?,
                    conv_bias: put(&floats(&format!("{unit_stem}.1.bias"), outputs)?)?,
                    alpha_mid: put(&floats(&format!("{unit_stem}.2.alpha"), outputs)?)?,
                    mix: rows_f32(
                        card,
                        &normed(&format!("{unit_stem}.3"), outputs, outputs)?,
                        &floats(&format!("{unit_stem}.3.bias"), outputs)?,
                        outputs,
                        outputs,
                    )?,
                    dilation,
                    context: offset(ContextOf::Residual { block, unit })?,
                });
            }
            blocks.push(VaeBlock {
                inputs,
                outputs,
                stride,
                scale: put(&condition("scale_embed")?)?,
                shift: put(&condition("bias_embed")?)?,
                alpha: put(&floats(&format!("{stem}.0.alpha"), inputs)?)?,
                up,
                context: offset(ContextOf::Upsample { block })?,
                units,
            });
            inputs = outputs;
        }
        let last_layer = shape.decoder_rates.len() + 2;
        Ok(Self {
            first: put(&normed("vae.dec.layer.0", latent, KERNEL)?)?,
            first_bias: put(&floats("vae.dec.layer.0.bias", latent)?)?,
            first_context: offset(ContextOf::First)?,
            widen: rows_f32(
                card,
                &normed("vae.dec.layer.1", width, latent)?,
                &floats("vae.dec.layer.1.bias", width)?,
                width,
                latent,
            )?,
            blocks,
            last_alpha: put(&floats(
                &format!("vae.dec.layer.{last_layer}.alpha"),
                inputs,
            )?)?,
            last: put(&normed(
                &format!("vae.dec.layer.{}", last_layer + 1),
                1,
                inputs * KERNEL,
            )?)?,
            last_bias: put(&floats(
                &format!("vae.dec.layer.{}.bias", last_layer + 1),
                1,
            )?)?,
            last_context: offset(ContextOf::Last)?,
            record,
        })
    }

    /// The most floats a seat's activations take at any stage (`[frames][channels]`, and the transposed rows).
    fn stage_floats(shape: &VaeShape, frames: usize) -> (usize, usize) {
        let (mut most, mut rows) = (frames * shape.decoder_dim, 0);
        let (mut frames, mut channels) = (frames, shape.decoder_dim);
        for &stride in &shape.decoder_rates {
            rows = rows.max(frames * 2 * channels);
            frames *= stride;
            channels /= 2;
            most = most.max(frames * channels);
        }
        (most, rows)
    }
}

/// An encoder block: three residual units over zero contexts, Snake (read by the strided convolution's rows) and the
/// strided convolution as one row product.
struct VaeDown {
    units: Vec<VaeUnit>,
    alpha: DeviceBuffer,
    down: Product,
    channels: usize,
    stride: usize,
}

/// **The AudioVAE encoder on the card** (a reference's 16 kHz samples to latent frames), weight norm folded, every
/// plane `f32`, each dense convolution a row product over [`vk::vox_im2col`]'s rows (`k` padded to the product's 32).
struct VaeEncoder {
    first: Product,
    blocks: Vec<VaeDown>,
    mu: Product,
    width: usize,
}

/// A dense convolution's `out × (in · kernel)` weights as a row product, each row padded with zeros to a multiple of 32.
fn dense_rows(card: &Arc<Card>, weights: &[f32], bias: &[f32], n: usize, k: usize) -> R<Product> {
    let padded = k.next_multiple_of(32);
    let rows: Vec<f32> = weights
        .chunks_exact(k)
        .flat_map(|row| {
            row.iter()
                .copied()
                .chain(std::iter::repeat_n(0.0, padded - k))
        })
        .collect();
    rows_f32(card, &rows, bias, n, padded)
}

impl VaeEncoder {
    fn load(card: &Arc<Card>, arena: &Arena, dims: &VoxDims) -> R<Self> {
        let floats = |name: &str, count: usize| arena.floats(name, count);
        let put = |values: &[f32]| upload(card, &floats_bytes(values));
        let normed = |stem: &str, first: usize, rest: usize| -> R<Vec<f32>> {
            let gain = floats(&format!("{stem}.weight_g"), first)?;
            let mut direction = floats(&format!("{stem}.weight_v"), first * rest)?;
            fold_weight_norm(&gain, &mut direction, rest);
            Ok(direction)
        };
        let dense = |stem: &str, outputs: usize, inputs: usize, kernel: usize| -> R<Product> {
            dense_rows(
                card,
                &normed(stem, outputs, inputs * kernel)?,
                &floats(&format!("{stem}.bias"), outputs)?,
                outputs,
                inputs * kernel,
            )
        };
        let mut channels = dims.vae_encoder_dim;
        let first = dense("vae.enc.conv0", channels, 1, KERNEL)?;
        let mut blocks = Vec::new();
        for (index, &stride) in dims.vae_encoder_rates.iter().enumerate() {
            let stem = format!("vae.enc.blk.{index}");
            let mut units = Vec::new();
            for (unit, &dilation) in DILATIONS.iter().enumerate() {
                let unit_stem = format!("{stem}.res.{unit}");
                units.push(VaeUnit {
                    alpha_in: put(&floats(&format!("{unit_stem}.0.alpha"), channels)?)?,
                    conv: put(&normed(&format!("{unit_stem}.1"), channels, KERNEL)?)?,
                    conv_bias: put(&floats(&format!("{unit_stem}.1.bias"), channels)?)?,
                    alpha_mid: put(&floats(&format!("{unit_stem}.2.alpha"), channels)?)?,
                    mix: rows_f32(
                        card,
                        &normed(&format!("{unit_stem}.3"), channels, channels)?,
                        &floats(&format!("{unit_stem}.3.bias"), channels)?,
                        channels,
                        channels,
                    )?,
                    dilation,
                    context: 0,
                });
            }
            blocks.push(VaeDown {
                units,
                alpha: put(&floats(&format!("{stem}.sub.3.alpha"), channels)?)?,
                down: dense(&format!("{stem}.sub.4"), 2 * channels, channels, 2 * stride)?,
                channels,
                stride,
            });
            channels *= 2;
        }
        Ok(Self {
            first,
            blocks,
            mu: dense("vae.enc.fc_mu", dims.latent, channels, 3)?,
            width: channels,
        })
    }
}

/// **The decoder's records and scratch for a round of at most `seats` seats.**
pub(crate) struct VaeScratch {
    seats: usize,
    /// `[seat][record]`: every context of a seat's decoder stream.
    pub(crate) records: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    x: DeviceBuffer,
    rows: DeviceBuffer,
    tmp: DeviceBuffer,
    /// `[seat][samples]`.
    pub(crate) samples: DeviceBuffer,
}

/// One layer of a stack.
struct Layer {
    attn_norm: DeviceBuffer,
    qkv: Product,
    o: Product,
    ffn_norm: DeviceBuffer,
    gate_up: Product,
    down: Product,
}

/// **A stack on the card.**
struct Stack {
    dims: StackDims,
    layers: Vec<Layer>,
    output_norm: DeviceBuffer,
}

impl Stack {
    fn load(card: &Arc<Card>, arena: &Arena, dims: &StackDims) -> R<Self> {
        let vector = |name: &str| -> R<DeviceBuffer> {
            upload(card, &floats_bytes(&arena.floats(name, dims.width)?))
        };
        let mut layers = Vec::with_capacity(dims.layers);
        for layer in 0..dims.layers {
            let name = |part: &str| format!("{}.blk.{layer}.{part}.weight", dims.stem);
            let one = |part: &str| arena.product(card, &[name(part)], None);
            let built = Layer {
                attn_norm: vector(&name("attn_norm"))?,
                qkv: arena.product(
                    card,
                    &[name("attn_q"), name("attn_k"), name("attn_v")],
                    None,
                )?,
                o: one("attn_output")?,
                ffn_norm: vector(&name("ffn_norm"))?,
                gate_up: arena.product(card, &[name("ffn_gate"), name("ffn_up")], None)?,
                down: one("ffn_down")?,
            };
            let q_width = dims.heads * vk::HEAD_WIDTH as usize;
            let kv_width = dims.kv_heads * vk::HEAD_WIDTH as usize;
            if built.qkv.n() != q_width + 2 * kv_width
                || built.qkv.k() != dims.width
                || built.o.n() != dims.width
                || built.gate_up.n() != 2 * dims.ffn
                || built.down.k() != dims.ffn
                || [&built.qkv, &built.o, &built.gate_up, &built.down]
                    .iter()
                    .any(|p| !matches!(p, Product::Step { .. }))
            {
                return Err(invalid(format!(
                    "{}: layer {layer} is not of the stack's shape",
                    dims.stem
                )));
            }
            layers.push(built);
        }
        let output_norm = vector(&format!("{}.output_norm.weight", dims.stem))?;
        Ok(Self {
            dims: dims.clone(),
            layers,
            output_norm,
        })
    }

    fn qkv_width(&self) -> usize {
        (self.dims.heads + 2 * self.dims.kv_heads) * vk::HEAD_WIDTH as usize
    }
}

/// **The model on the card**: its weights span, products and kernels.
pub(crate) struct VoxModel {
    card: Arc<Card>,
    kernels: Kernels,
    pub(crate) dims: VoxDims,
    /// The weights span the Q8 step products and the class row read in place (the host's copies are dropped once built).
    _weights: DeviceBuffer,
    base: Stack,
    residual: Stack,
    encoder: Stack,
    dit: Stack,
    embed: u64,
    fsq_in: Product,
    fsq_out: Product,
    fusion: Product,
    enc_in: Product,
    enc_to_lm: Product,
    cls: DeviceBuffer,
    lm_to_dit: Product,
    res_to_dit: Product,
    dit_in: Product,
    dit_cond: Product,
    dit_out: Product,
    time_mlp: [Product; 2],
    dt_mlp: [Product; 2],
    stop_proj: Product,
    stop_head: Product,
    rope: DeviceBuffer,
    vae: Vae,
    reference: VaeEncoder,
    reference_scratch: ReferenceScratch,
    /// The bytes the weights (the span and every plane laid again) and the step buffers of the build take on the card,
    /// each an account of the card's ledger; declared last, so every buffer that lies in a reservation drops first.
    pub(crate) weights_held: u64,
    pub(crate) steps_held: u64,
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// **Rows of one pass of an LM**: each row's position, its cache place, its table's first entry and its length (the
/// positions it attends), on the card.
pub(crate) struct PassRows {
    positions: DeviceBuffer,
    places: DeviceBuffer,
    firsts: DeviceBuffer,
    lens: DeviceBuffer,
    pub(crate) m: usize,
}

impl PassRows {
    /// Writes the rows' new contents in place (the same count), the buffers a recorded round reads.
    ///
    /// # Errors
    /// Another count, or the card's refusal.
    pub(crate) fn rewrite(&self, rows: &[(u32, u32, u32, u32)]) -> R<()> {
        if rows.len() != self.m {
            return Err(invalid("rows of another count"));
        }
        for (buffer, pick) in [
            (
                &self.positions,
                (|r: &(u32, u32, u32, u32)| r.0) as fn(&(u32, u32, u32, u32)) -> u32,
            ),
            (&self.places, |r| r.1),
            (&self.firsts, |r| r.2),
            (&self.lens, |r| r.3),
        ] {
            buffer
                .write(&words_bytes(&rows.iter().map(pick).collect::<Vec<_>>()))
                .map_err(fail)?;
        }
        Ok(())
    }
}

/// **A prompt on the card** ([`VoxModel::prompt_rows`]).
pub(crate) struct PromptRows {
    ids: DeviceBuffer,
    latents: Option<DeviceBuffer>,
    patches: usize,
    audio_rows: Option<DeviceBuffer>,
    audio_patches: Option<DeviceBuffer>,
    audio: usize,
    m: usize,
}

/// **A seat whose prompt ends in a pass** ([`VoxModel::prefill`]): the pass's row of its last position, its record, and
/// the pass's patch its last position names (`None` after text).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PromptEnd {
    pub row: usize,
    pub record: usize,
    pub patch: Option<u32>,
}

/// **Work recorded as one graph** ([`VoxModel::record`]): a round's patch or its walk, replayed over the contents the
/// host rewrites before each replay ([`PassRows::rewrite`], [`Slots::rewrite`]).
pub(crate) struct RecordedGraph {
    graph: crate::driver::ffi::CapturedGraph,
}

/// **The most rows a stop head writes a seat** (a step product's two rows padded to its 32): a seat's logits lie
/// [`VoxModel::stop_stride`] apart within a slot of this many.
pub(crate) const STOP_LOGITS: usize = 32;

impl RecordedGraph {
    /// The nodes the capture recorded: what the graph's card memory grows with.
    pub(crate) const fn nodes(&self) -> usize {
        self.graph.nodes()
    }

    /// Replays the work on `stream`.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn launch(&self, stream: &Stream) -> R<()> {
        self.graph.launch(stream).map_err(fail)
    }
}

/// **The seats' records**: each slot's stream state, `[decoder contexts | previous patch | lm row | residual row]`
/// (`f32`, the order of `stream_state::seat_state_bytes`).
pub(crate) struct SeatStates {
    pub(crate) buffer: DeviceBuffer,
    pub(crate) slots: usize,
}

/// A record's parts, in floats from its start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StateParts {
    pub(crate) previous: usize,
    pub(crate) lm: usize,
    pub(crate) residual: usize,
    pub(crate) floats: usize,
}

/// **The slots of a round's rows**: row `r` reads and writes the record `slots[r]`, every slot distinct.
pub(crate) struct Slots {
    slots: DeviceBuffer,
    limit: usize,
    pub(crate) m: usize,
}

impl Slots {
    fn admit(slots: &[u32], limit: usize) -> R<()> {
        let mut seen = std::collections::HashSet::new();
        if slots
            .iter()
            .any(|&slot| slot as usize >= limit || !seen.insert(slot))
        {
            return Err(invalid("a slot past the records or named twice"));
        }
        Ok(())
    }

    /// Writes the rows' new slots in place (the same count), the buffer a recorded round reads.
    ///
    /// # Errors
    /// Another count, a slot past the records or named twice, or the card's refusal.
    pub(crate) fn rewrite(&self, slots: &[u32]) -> R<()> {
        if slots.len() != self.m {
            return Err(invalid("slots of another count"));
        }
        Self::admit(slots, self.limit)?;
        self.slots.write(&words_bytes(slots)).map_err(fail)
    }
}

/// **The cache of both LMs**: per stack and layer, the keys and the values of the pool's blocks, each its own buffer of
/// `blocks × block_bytes`; under the one budget each a reservation mapped as the table rows name blocks
/// ([`crate::engine::map_pools_through`], the dense engine's road).
pub(crate) struct CachePool {
    /// Per stack (base, residual), per layer: its keys and its values.
    layers: [Vec<[DeviceBuffer; 2]>; 2],
    /// The reservations of the one budget (none in a plain pool) and the blocks mapped in each.
    maps: Vec<crate::driver::GrowableBuffer>,
    mapped: usize,
    blocks: usize,
    block_bytes: usize,
    /// The plain pool's one allocation, every layer's keys and values an alias of it.
    _arena: Option<DeviceBuffer>,
    pub(crate) table: DeviceBuffer,
}

impl CachePool {
    /// **Maps the blocks below `top`** (the one budget; nothing in a plain pool).
    ///
    /// # Errors
    /// A block past the pool, [`crate::engine::POOL_FULL`], or a driver refusal.
    pub(crate) fn map_through(&mut self, card: &Arc<Card>, top: usize) -> R<()> {
        if top > self.blocks {
            return Err(invalid(format!(
                "pool block {} is outside the {} blocks of the pool",
                top - 1,
                self.blocks
            )));
        }
        if self.maps.is_empty() {
            return Ok(());
        }
        crate::engine::map_pools_through(
            card,
            &mut self.maps,
            &mut self.mapped,
            top,
            self.block_bytes,
        )
    }

    /// The blocks mapped now (all of them outside the one budget).
    pub(crate) fn mapped(&self) -> usize {
        if self.maps.is_empty() {
            self.blocks
        } else {
            self.mapped
        }
    }
}

/// How a pass's rows see each other.
enum Mixing<'a> {
    /// Over the seat's cached positions (an LM): the rows, the pool and the stack's index in it.
    Cache {
        rows: &'a PassRows,
        pool: &'a CachePool,
        which: usize,
    },
    /// Within segments of `length` rows, positions counted from zero in a segment.
    Segments {
        length: usize,
        positions: &'a DeviceBuffer,
    },
}

/// **The scratch of a round**: passes of at most `rows` rows, rounds of at most `seats` seats.
pub(crate) struct VoxScratch {
    rows: usize,
    seats: usize,
    pub(crate) hidden: DeviceBuffer,
    half: DeviceBuffer,
    qkv: DeviceBuffer,
    gate_up: DeviceBuffer,
    pub(crate) branch: DeviceBuffer,
    pub(crate) out: DeviceBuffer,
    pub(crate) out_half: DeviceBuffer,
    pub(crate) fused_in: DeviceBuffer,
    small: DeviceBuffer,
    /// The DiT's segment positions (`row % 11`) and LocEnc's (`row % 5`).
    dit_positions: DeviceBuffer,
    enc_positions: DeviceBuffer,
    // a round's seats
    pub(crate) lm_hidden: DeviceBuffer,
    pub(crate) res_hidden: DeviceBuffer,
    lm_half: DeviceBuffer,
    res_half: DeviceBuffer,
    mu_a: DeviceBuffer,
    mu_b: DeviceBuffer,
    pub(crate) previous: DeviceBuffer,
    cond: DeviceBuffer,
    /// `[seat][frame][latent]`: the round's noise, the host's.
    pub(crate) noise: DeviceBuffer,
    pub(crate) flow: DeviceBuffer,
    flow_rows: DeviceBuffer,
    pub(crate) velocity: DeviceBuffer,
    pub(crate) cfg: DeviceBuffer,
    pub(crate) logits: DeviceBuffer,
    pub(crate) embed: DeviceBuffer,
}

/// The distinct flow schedules an engine holds time rows for at once (a slot each, [`VoxDims::time_rows_bytes`]).
pub(crate) const SCHEDULE_SLOTS: usize = 32;

/// **A schedule's time rows on the card**: `time_mlp(sinusoid(t_j)) + delta_time_mlp(sinusoid(0))` for each step, and
/// the steps' `(dt, guided)`.
pub(crate) struct ScheduleRows {
    rows: DeviceBuffer,
    steps: Vec<(f32, bool)>,
}

impl VoxModel {
    /// **The model cut before its weights arrive** (a plugin load, profile `voxcpm2`, metadata version 11): the weights
    /// span allocated on the card and every plane named at the place the one placement rule gave it (each arriving run
    /// lands where it lies), the planes the load lays out again also kept on the host; once every plane is whole the
    /// products are built from them, the dimensions its metadata's block.
    ///
    /// # Errors
    /// Metadata without the block or with a plane past this host, or the card's refusal.
    pub(crate) fn cut(
        card: &Arc<Card>,
        target: Target,
        metadata: &ResidentMetadata,
    ) -> R<crate::weight_fill::EngineCut<Self>> {
        use crate::weight_fill::{EngineCut, Pull, WeightFill};
        let block = metadata
            .vox
            .clone()
            .ok_or_else(|| invalid("metadata without the VoxCPM2 block"))?;
        // a block this engine does not run (heads of another width, a decoder that is not per-channel) is refused by
        // name before anything is allocated
        VoxDims::of_block(&block, &[])?;
        let planes = ArenaPlane::of_sources(&metadata.sources)?;
        let count = Held::open(card, HeldKind::Weights);
        let buffer = held::weight_of(card, ArenaPlane::card_span(&planes))?;
        let (span_held, _) = count.close();
        let mut fill = WeightFill::default();
        let copy = (crate::weight_fill::WeightForm::Copy, Pull::Record);
        // a step plane lands on the card where the products read it, every other plane on the host alone (its product
        // lays it out again)
        for plane in &planes {
            match plane.card {
                Some(at) => fill.name(&plane.name, &buffer, (at, plane.bytes), copy)?,
                None => fill.name_host(&plane.name, plane.bytes, copy)?,
            }
        }
        let card = card.clone();
        Ok(EngineCut::new(fill, move |fill| {
            let host: HashMap<String, Vec<u8>> = planes
                .iter()
                .filter(|plane| plane.form != ArenaForm::Q8Step)
                .map(|plane| {
                    fill.take_host(&plane.name)
                        .map(|bytes| (plane.name.clone(), bytes))
                        .ok_or_else(|| invalid(format!("`{}` was not kept", plane.name)))
                })
                .collect::<R<_>>()?;
            let arena = Arena {
                buffer,
                held: span_held,
                planes: planes.iter().map(|p| (p.name.clone(), p.clone())).collect(),
                host,
            };
            let factors = arena.floats_any("tslm.rope_short_factors")?;
            Self::build(&card, target, &VoxDims::of_block(&block, &factors)?, arena)
        }))
    }

    #[cfg(test)]
    /// Loads the arena (`bytes`, laid out as `planes` say) and builds every product.
    ///
    /// # Errors
    /// A plane absent, of another shape or encoding, or the card's refusal.
    pub fn load(
        card: &Arc<Card>,
        target: Target,
        dims: &VoxDims,
        bytes: &[u8],
        planes: &[ArenaPlane],
    ) -> R<Self> {
        let host = planes
            .iter()
            .filter(|plane| plane.form != ArenaForm::Q8Step)
            .map(|plane| {
                bytes
                    .get(plane.offset..plane.offset + plane.bytes)
                    .map(|own| (plane.name.clone(), own.to_vec()))
                    .ok_or_else(|| invalid(format!("`{}` lies past the arena", plane.name)))
            })
            .collect::<R<_>>()?;
        let mut span = vec![0; ArenaPlane::card_span(planes)];
        for plane in planes {
            if let Some(at) = plane.card {
                let own = bytes
                    .get(plane.offset..plane.offset + plane.bytes)
                    .ok_or_else(|| invalid(format!("`{}` lies past the arena", plane.name)))?;
                span[at..at + plane.bytes].copy_from_slice(own);
            }
        }
        let count = Held::open(card, HeldKind::Weights);
        let buffer = upload(card, &span)?;
        let (span_held, _) = count.close();
        let arena = Arena {
            buffer,
            held: span_held,
            planes: planes.iter().map(|p| (p.name.clone(), p.clone())).collect(),
            host,
        };
        Self::build(card, target, dims, arena)
    }

    /// Every product built over `arena`.
    fn build(card: &Arc<Card>, target: Target, dims: &VoxDims, arena: Arena) -> R<Self> {
        // every product laid again, the rotation table and the reference encoder's scratch are counted on the card's
        // ledger (the span already was, at the cut)
        let weights_held = Held::open(card, HeldKind::Weights);
        let steps_held = Held::open(card, HeldKind::Steps);
        let kernels = Kernels::load(card, target)?;
        let base = Stack::load(card, &arena, &dims.base)?;
        let residual = Stack::load(card, &arena, &dims.residual)?;
        let encoder = Stack::load(card, &arena, &dims.encoder)?;
        let dit = Stack::load(card, &arena, &dims.dit)?;
        let table = arena.plane(&format!("{}.token_embd.weight", dims.base.stem))?;
        if table.form != ArenaForm::Q8Step
            || table.cols != dims.base.width
            || table.rows != dims.vocab
        {
            return Err(invalid(
                "the token table is not a Q8 step table of the vocabulary",
            ));
        }
        if dims.rope_table.len() != dims.rope_positions * vk::HEAD_WIDTH as usize {
            return Err(invalid("a rotation table of another size"));
        }
        let cls = arena.plane("locenc.cls_token")?;
        if cls.form != ArenaForm::F32 || cls.rows * cls.cols != dims.encoder.width {
            return Err(invalid(
                "`locenc.cls_token` is not the encoder's width of f32",
            ));
        }
        let span_held = arena.held;
        let mut model = Self {
            card: card.clone(),
            kernels,
            embed: arena.address(table)?,
            fsq_in: arena.linear(card, "fsq.in_proj", true)?,
            fsq_out: arena.linear(card, "fsq.out_proj", true)?,
            fusion: arena.linear(card, "proj.fusion", true)?,
            enc_in: arena.linear(card, "locenc.in_proj", true)?,
            enc_to_lm: arena.linear(card, "proj.enc_to_lm", true)?,
            cls: upload(card, arena.host_bytes(cls)?)?,
            lm_to_dit: arena.linear(card, "proj.lm_to_dit", true)?,
            res_to_dit: arena.linear(card, "proj.res_to_dit", true)?,
            dit_in: arena.linear(card, "locdit.in_proj", true)?,
            dit_cond: arena.linear(card, "locdit.cond_proj", true)?,
            dit_out: arena.linear(card, "locdit.out_proj", true)?,
            time_mlp: [
                arena.linear(card, "locdit.time_mlp.0", true)?,
                arena.linear(card, "locdit.time_mlp.1", true)?,
            ],
            dt_mlp: [
                arena.linear(card, "locdit.dt_mlp.0", true)?,
                arena.linear(card, "locdit.dt_mlp.1", true)?,
            ],
            stop_proj: arena.linear(card, "stop.proj", true)?,
            stop_head: arena.linear(card, "stop.head", false)?,
            rope: upload(card, &floats_bytes(&dims.rope_table))?,
            vae: Vae::load(card, &arena, dims)?,
            reference: VaeEncoder::load(card, &arena, dims)?,
            reference_scratch: ReferenceScratch::new(card, dims)?,
            dims: dims.clone(),
            _weights: arena.buffer,
            base,
            residual,
            encoder,
            dit,
            weights_held: 0,
            steps_held: 0,
            _small_weights: None,
            _small_steps: None,
            _class_accounts: Vec::new(),
        };
        let (weights, small_weights) = weights_held.close();
        let (steps, small_steps) = steps_held.close();
        model.weights_held = span_held + weights;
        model.steps_held = steps;
        model._class_accounts = held::class_accounts(card, model.weights_held, steps);
        model._small_weights = small_weights;
        model._small_steps = small_steps;
        // the stop head's logits lie `stop_head.n()` apart a seat in a slot of [`STOP_LOGITS`]: go and stop first
        if !(2..=STOP_LOGITS).contains(&model.stop_head.n()) {
            return Err(invalid(format!(
                "a stop head of {} rows: its logits are go and stop within {STOP_LOGITS}",
                model.stop_head.n()
            )));
        }
        for (product, takes_half) in [
            (&model.fsq_in, true),
            (&model.fsq_out, true),
            (&model.fusion, true),
            (&model.enc_to_lm, true),
            (&model.lm_to_dit, true),
            (&model.res_to_dit, true),
            (&model.dit_out, true),
            (&model.stop_proj, true),
            (&model.stop_head, true),
            (&model.enc_in, false),
            (&model.dit_in, false),
            (&model.dit_cond, false),
        ] {
            if matches!(product, Product::Rows { .. }) == takes_half {
                return Err(invalid(
                    "a projection of an encoding its road does not take",
                ));
            }
        }
        Ok(model)
    }

    /// **A cache pool of `blocks` blocks of 16 positions for both LMs** and a table of `table_len` entries: allocated
    /// whole, or under the one budget (`one_budget`) every layer's keys and values reserved with nothing mapped.
    ///
    /// # Errors
    /// The card's refusal.
    pub fn cache_pool(&self, blocks: usize, table_len: usize, one_budget: bool) -> R<CachePool> {
        let block_bytes =
            self.dims.base.kv_heads * vk::CACHE_BLOCK as usize * vk::HEAD_WIDTH as usize * 2;
        let bytes = blocks.max(1) * block_bytes;
        let counts = [self.dims.base.layers, self.dims.residual.layers];
        let (mut maps, mut arena) = (Vec::new(), None);
        let layers = if one_budget {
            let mut stack = |layers: usize| -> R<Vec<[DeviceBuffer; 2]>> {
                (0..layers)
                    .map(|_| {
                        let mut half = || -> R<DeviceBuffer> {
                            let pool = crate::engine::reserve_pool(&self.card, bytes, block_bytes)?;
                            let view = pool.buffer();
                            maps.push(pool);
                            Ok(view)
                        };
                        Ok([half()?, half()?])
                    })
                    .collect()
            };
            [stack(counts[0])?, stack(counts[1])?]
        } else {
            let whole = self
                .card
                .alloc(2 * (counts[0] + counts[1]) * bytes)
                .map_err(fail)?;
            whole.fill(0).map_err(fail)?;
            let mut at = 0;
            let mut stack = |layers: usize| -> R<Vec<[DeviceBuffer; 2]>> {
                (0..layers)
                    .map(|_| {
                        let keys = whole.alias(at, bytes).map_err(fail)?;
                        let values = whole.alias(at + bytes, bytes).map_err(fail)?;
                        at += 2 * bytes;
                        Ok([keys, values])
                    })
                    .collect()
            };
            let layers = [stack(counts[0])?, stack(counts[1])?];
            arena = Some(whole);
            layers
        };
        Ok(CachePool {
            layers,
            maps,
            mapped: 0,
            blocks,
            block_bytes,
            _arena: arena,
            table: self.card.alloc(table_len.max(1) * 4).map_err(fail)?,
        })
    }

    /// **The schedules' time rows**: [`SCHEDULE_SLOTS`] slots of the most steps' rows.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn time_rows(&self) -> R<DeviceBuffer> {
        held::step_zeros(&self.card, self.dims.time_rows_bytes())
    }

    /// Scratch for passes of at most `rows` rows (an LM's prompt) and rounds of at most `seats` seats.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn scratch(&self, rows: usize, seats: usize) -> R<VoxScratch> {
        let d = &self.dims;
        let rows = rows.max(2 * seats * d.dit_segment()).max(1);
        let seats = seats.max(1);
        let width = d.base.width.max(d.residual.width).max(d.dit.width);
        let qkv = self
            .base
            .qkv_width()
            .max(self.residual.qkv_width())
            .max(self.dit.qkv_width())
            .max(self.encoder.qkv_width());
        let ffn = d
            .base
            .ffn
            .max(d.residual.ffn)
            .max(d.dit.ffn)
            .max(d.encoder.ffn);
        let a = |count: usize, bytes: usize| held::step_zeros(&self.card, count.max(1) * bytes);
        let positions = |length: usize| -> R<DeviceBuffer> {
            held::step_upload(
                &self.card,
                &words_bytes(
                    &(0..rows as u32)
                        .map(|r| r % length as u32)
                        .collect::<Vec<_>>(),
                ),
            )
        };
        let lm = d.base.width;
        let local = d.dit.width;
        let patch = d.patch_values();
        let a = |count: usize, bytes: usize| -> R<DeviceBuffer> {
            let buffer = a(count, bytes)?;
            buffer.fill(0).map_err(fail)?;
            Ok(buffer)
        };
        Ok(VoxScratch {
            rows,
            seats,
            hidden: a(rows * width, 4)?,
            half: a(rows * ffn.max(width).max(2 * lm), 2)?,
            qkv: a(rows * qkv, 4)?,
            gate_up: a(rows * 2 * ffn, 4)?,
            branch: a(rows * width, 4)?,
            out: a(rows * width, 4)?,
            out_half: a(rows * width, 2)?,
            fused_in: a(rows * 2 * lm, 2)?,
            small: a(rows * width, 4)?,
            dit_positions: positions(d.dit_segment())?,
            enc_positions: positions(d.encoder_segment())?,
            lm_hidden: a(seats * lm, 4)?,
            res_hidden: a(seats * lm, 4)?,
            lm_half: a(seats * lm, 2)?,
            res_half: a(seats * lm, 2)?,
            mu_a: a(seats * local, 4)?,
            mu_b: a(seats * local, 4)?,
            previous: a(seats * patch, 4)?,
            cond: a(seats * d.patch_frames * local, 4)?,
            noise: a(seats * patch, 4)?,
            flow: a(seats * patch, 4)?,
            flow_rows: a(seats * d.patch_frames * local, 4)?,
            velocity: a(2 * seats * patch, 4)?,
            cfg: a(seats, 4)?,
            logits: a(seats * STOP_LOGITS, 4)?,
            embed: a(seats * lm, 4)?,
        })
    }

    /// The rows of a pass: `(position, place, first table entry, length)` each.
    pub(crate) fn pass_rows(&self, rows: &[(u32, u32, u32, u32)]) -> R<PassRows> {
        let column = |pick: fn(&(u32, u32, u32, u32)) -> u32| -> R<DeviceBuffer> {
            upload(
                &self.card,
                &words_bytes(&rows.iter().map(pick).collect::<Vec<_>>()),
            )
        };
        Ok(PassRows {
            positions: column(|r| r.0)?,
            places: column(|r| r.1)?,
            firsts: column(|r| r.2)?,
            lens: column(|r| r.3)?,
            m: rows.len(),
        })
    }

    /// **A product over `m` rows with its bias added once, whatever its encoding**: [`Self::product_leaving_bias`], then
    /// a step product's bias (which its kernel does not add) in place.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        stream: &Stream,
        product: &Product,
        x: u64,
        x_stride: usize,
        m: usize,
        residual: Option<u64>,
        out: u64,
        out_stride: usize,
    ) -> R<()> {
        self.product_leaving_bias(stream, product, x, x_stride, m, residual, out, out_stride)?;
        let left = product.bias_left();
        if left == 0 {
            return Ok(());
        }
        self.bias_act(
            stream,
            (out, out_stride),
            left,
            Activation::None,
            (out, 0, out_stride),
            product.n(),
            m,
        )
    }

    /// **A product over `m` rows**: `x` half rows of `k` (a step or half product) or `f32` rows `x_stride` apart (the row
    /// product), into `out` (`f32`; `out_stride` floats a row for the row product, `n` for the others). The row product
    /// adds its bias and `residual`; the half product its bias; a step product's bias is left to the caller
    /// ([`Product::bias_left`]), who adds it in its own activation.
    #[allow(clippy::too_many_arguments)]
    fn product_leaving_bias(
        &self,
        stream: &Stream,
        product: &Product,
        x: u64,
        x_stride: usize,
        m: usize,
        residual: Option<u64>,
        out: u64,
        out_stride: usize,
    ) -> R<()> {
        let (k, n, m32) = (word(product.k())?, word(product.n())?, word(m)?);
        match product {
            Product::Step { at, .. } => {
                if residual.is_some() || out_stride != product.n() {
                    return Err(invalid("a step product writes dense rows of its own"));
                }
                let (function, config) = if tiny_step(self.kernels.tiny, n, k, m32)
                    && let Some(config) = q8_gemm_f16::f16_tiny_launch_config(k, n, m32)
                {
                    (&self.kernels.step_tiny, Some(config))
                } else if small_step(n, m32)
                    && let Some(config) = q8_gemm_f16::f16_small_launch_config(k, n, m32)
                {
                    (&self.kernels.step_small, Some(config))
                } else if let Some(half) = pairs_step(n, m32) {
                    if half {
                        (
                            &self.kernels.step_pairs_half,
                            q8_gemm_f16::f16_step_pairs_half_launch_config(k, n, m32),
                        )
                    } else {
                        (
                            &self.kernels.step_pairs,
                            q8_gemm_f16::f16_step_pairs_launch_config(k, n, m32),
                        )
                    }
                } else if q8_gemm_f16::step_wide(n, m32, self.kernels.multiprocessors) {
                    (
                        &self.kernels.step_wide,
                        q8_gemm_f16::f16_step_wide_launch_config(k, n, m32),
                    )
                } else {
                    (
                        &self.kernels.step,
                        q8_gemm_f16::f16_launch_config(k, n, m32),
                    )
                };
                launch(
                    function,
                    config,
                    &[
                        Arg::U64(*at),
                        Arg::U64(x),
                        Arg::U64(out),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m32),
                    ],
                    stream,
                )
            }
            Product::Half { tiles, bias, .. } => {
                if residual.is_some() || out_stride != product.n() {
                    return Err(invalid("a half product writes dense rows of its own"));
                }
                let flags = if bias.is_some() {
                    f16_gemm::FLAG_BIAS
                } else {
                    0
                };
                let args = [
                    Arg::Ptr(tiles),
                    Arg::U64(x),
                    Arg::U64(product.bias()),
                    Arg::U64(out),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m32),
                    Arg::U32(flags),
                    Arg::U32(n),
                    Arg::U32(0),
                ];
                if let Some((groups, config)) = f16_gemm::f16_matvec_launch_config(k, n, m32) {
                    let function = match groups {
                        1 => &self.kernels.half_matvec[0],
                        2 => &self.kernels.half_matvec[1],
                        _ => &self.kernels.half_matvec[2],
                    };
                    launch(function, Some(config), &args, stream)
                } else {
                    launch(
                        &self.kernels.half,
                        f16_gemm::f16_gemm_launch_config(k, n, m32),
                        &args,
                        stream,
                    )
                }
            }
            Product::Rows {
                form,
                values,
                scales,
                ..
            } => {
                let function = match form {
                    WeightForm::Q8 => &self.kernels.rows_q8,
                    WeightForm::F32 => &self.kernels.rows_f32,
                };
                launch(
                    function,
                    vk::rows_launch(n, m32),
                    &[
                        Arg::U64(x),
                        Arg::Ptr(values),
                        Arg::U64(scales.as_ref().map_or(0, DeviceBuffer::address)),
                        Arg::U64(product.bias()),
                        Arg::U64(residual.unwrap_or(0)),
                        Arg::U64(out),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m32),
                        Arg::U32(word(x_stride)?),
                        Arg::U32(word(out_stride)?),
                    ],
                    stream,
                )
            }
        }
    }

    /// `y = act(x + bias)` over `m` rows of `cols` into `out_f32` and/or `out_half` (0: not written).
    #[allow(clippy::too_many_arguments)]
    fn bias_act(
        &self,
        stream: &Stream,
        (x, x_stride): (u64, usize),
        bias: u64,
        act: Activation,
        (out_f32, out_half, out_stride): (u64, u64, usize),
        cols: usize,
        m: usize,
    ) -> R<()> {
        launch(
            &self.kernels.bias_act,
            vk::flat_launch(word(m * cols)?),
            &[
                Arg::U64(x),
                Arg::U64(bias),
                Arg::U64(out_f32),
                Arg::U64(out_half),
                Arg::U32(word(cols)?),
                Arg::U32(word(m)?),
                Arg::U32(word(x_stride)?),
                Arg::U32(word(out_stride)?),
                Arg::U32(act as u32),
                f(self.dims.fsq_scale),
            ],
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_rms(
        &self,
        stream: &Stream,
        x: u64,
        add: u64,
        gain: &DeviceBuffer,
        (out_f32, out_half): (u64, u64),
        m: usize,
        width: usize,
        eps: f32,
    ) -> R<()> {
        launch(
            &self.kernels.add_rms,
            Some(LaunchConfig {
                grid: [word(m)?, 1, 1],
                block: [256, 1, 1],
                dynamic_shared_bytes: 0,
            }),
            &[
                Arg::U64(x),
                Arg::U64(add),
                Arg::Ptr(gain),
                Arg::U64(out_f32),
                Arg::U64(out_half),
                Arg::U32(word(width)?),
                f(eps),
            ],
            stream,
        )
    }

    /// `rows` rows of `width` regrouped ([`vk::vox_regroup`]).
    #[allow(clippy::too_many_arguments)]
    fn regroup(
        &self,
        stream: &Stream,
        src: u64,
        dst: u64,
        width: usize,
        rows: usize,
        (src_seg, src_from): (usize, usize),
        (dst_seg, dst_from): (usize, usize),
        per: usize,
    ) -> R<()> {
        launch(
            &self.kernels.regroup,
            vk::flat_launch(word(rows * width)?),
            &[
                Arg::U64(src),
                Arg::U64(dst),
                Arg::U32(word(width)?),
                Arg::U32(word(rows)?),
                Arg::U32(word(src_seg)?),
                Arg::U32(word(src_from)?),
                Arg::U32(word(dst_seg)?),
                Arg::U32(word(dst_from)?),
                Arg::U32(word(per)?),
            ],
            stream,
        )
    }

    /// **One stack's pass** over `m` rows of `scratch.hidden` (its residual stream, updated in place), the final norm
    /// into `out_f32` and as half into `out_half` (either 0: not written).
    fn run_stack(
        &self,
        stream: &Stream,
        stack: &Stack,
        scratch: &VoxScratch,
        m: usize,
        mixing: &Mixing<'_>,
        (out_f32, out_half): (u64, u64),
    ) -> R<()> {
        let d = &stack.dims;
        if m > scratch.rows {
            return Err(invalid("a pass past its scratch"));
        }
        let (width, qkv_width) = (d.width, stack.qkv_width());
        let scale = 1.0 / (vk::HEAD_WIDTH as f32).sqrt();
        let (h, half, branch) = (
            scratch.hidden.address(),
            scratch.half.address(),
            scratch.branch.address(),
        );
        for (index, layer) in stack.layers.iter().enumerate() {
            let add = if index == 0 { 0 } else { branch };
            self.add_rms(stream, h, add, &layer.attn_norm, (0, half), m, width, d.eps)?;
            self.product(
                stream,
                &layer.qkv,
                half,
                width,
                m,
                None,
                scratch.qkv.address(),
                qkv_width,
            )?;
            let (rope, positions, places, keys, values) = match mixing {
                Mixing::Cache { rows, pool, which } => {
                    let [keys, values] = &pool.layers[*which][index];
                    (
                        d.rope,
                        &rows.positions,
                        rows.places.address(),
                        keys.address(),
                        values.address(),
                    )
                }
                Mixing::Segments { positions, .. } => (d.rope, *positions, 0, 0, 0),
            };
            launch(
                &self.kernels.rope_store,
                vk::rope_store_launch(word(m)?, word(d.heads)?, word(d.kv_heads)?),
                &[
                    Arg::Ptr(&scratch.qkv),
                    Arg::U64(if rope { self.rope.address() } else { 0 }),
                    Arg::Ptr(positions),
                    Arg::U64(places),
                    Arg::U64(keys),
                    Arg::U64(values),
                    Arg::U32(word(d.heads)?),
                    Arg::U32(word(d.kv_heads)?),
                    Arg::U32(word(qkv_width)?),
                    Arg::U32(word(m)?),
                ],
                stream,
            )?;
            match mixing {
                Mixing::Cache { rows, pool, .. } => launch(
                    &self.kernels.cache_attend,
                    vk::cache_attend_launch(word(m)?, word(d.heads)?),
                    &[
                        Arg::Ptr(&scratch.qkv),
                        Arg::U64(keys),
                        Arg::U64(values),
                        Arg::Ptr(&pool.table),
                        Arg::Ptr(&rows.firsts),
                        Arg::Ptr(&rows.lens),
                        Arg::U64(half),
                        Arg::U32(word(d.heads)?),
                        Arg::U32(word(d.kv_heads)?),
                        Arg::U32(word(qkv_width)?),
                        f(scale),
                    ],
                    stream,
                )?,
                Mixing::Segments { length, .. } => launch(
                    &self.kernels.segment_attend,
                    Some(LaunchConfig {
                        grid: [word(m)?, word(d.heads)?, 1],
                        block: [32, 1, 1],
                        dynamic_shared_bytes: 0,
                    }),
                    &[
                        Arg::Ptr(&scratch.qkv),
                        Arg::U64(half),
                        Arg::U32(word(d.heads)?),
                        Arg::U32(word(d.kv_heads)?),
                        Arg::U32(word(qkv_width)?),
                        Arg::U32(word(*length)?),
                        f(scale),
                    ],
                    stream,
                )?,
            }
            let q_width = d.heads * vk::HEAD_WIDTH as usize;
            self.product(stream, &layer.o, half, q_width, m, None, branch, width)?;
            self.add_rms(
                stream,
                h,
                branch,
                &layer.ffn_norm,
                (0, half),
                m,
                width,
                d.eps,
            )?;
            self.product(
                stream,
                &layer.gate_up,
                half,
                width,
                m,
                None,
                scratch.gate_up.address(),
                2 * d.ffn,
            )?;
            launch(
                &self.kernels.silu_gate,
                vk::flat_launch(word(m * d.ffn)?),
                &[
                    Arg::Ptr(&scratch.gate_up),
                    Arg::U64(half),
                    Arg::U32(word(d.ffn)?),
                    Arg::U32(word(m)?),
                ],
                stream,
            )?;
            self.product(stream, &layer.down, half, d.ffn, m, None, branch, width)?;
        }
        self.add_rms(
            stream,
            h,
            branch,
            &stack.output_norm,
            (out_f32, out_half),
            m,
            width,
            d.eps,
        )
    }

    /// The token table's rows of `ids` into `out` (`[m][width]`, `f32`).
    fn embed_ids(&self, stream: &Stream, ids: &DeviceBuffer, m: usize, out: u64) -> R<()> {
        let width = self.dims.base.width;
        launch(
            &self.kernels.embed,
            vk::flat_launch(word(m * width)?),
            &[
                Arg::Ptr(ids),
                Arg::U64(self.embed),
                Arg::U64(out),
                Arg::U32(word(width)?),
                Arg::U32(word(m)?),
            ],
            stream,
        )
    }

    /// FSQ of `m` half rows (`x_half`) into `lm_out` (`f32`, the next patch's conditioning row) and as half into the
    /// fusion's input rows (`fused`, `2 width` a row).
    fn fsq(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        x_half: u64,
        m: usize,
        lm_out: u64,
        fused: u64,
    ) -> R<()> {
        let (latent, width) = (self.fsq_in.n(), self.dims.base.width);
        self.product_leaving_bias(
            stream,
            &self.fsq_in,
            x_half,
            width,
            m,
            None,
            scratch.small.address(),
            latent,
        )?;
        let codes = scratch.half.address();
        self.bias_act(
            stream,
            (scratch.small.address(), latent),
            self.fsq_in.bias_left(),
            Activation::Fsq,
            (0, codes, latent),
            latent,
            m,
        )?;
        self.product_leaving_bias(
            stream,
            &self.fsq_out,
            codes,
            latent,
            m,
            None,
            scratch.out.address(),
            width,
        )?;
        self.bias_act(
            stream,
            (scratch.out.address(), width),
            self.fsq_out.bias_left(),
            Activation::None,
            (lm_out, 0, width),
            width,
            m,
        )?;
        self.bias_act(
            stream,
            (lm_out, width),
            0,
            Activation::None,
            (0, fused, 2 * width),
            width,
            m,
        )
    }

    /// **A prompt on the card**: its positions' token ids (an audio position's 0), its latent patches (frame-major) and
    /// its audio positions with the patch each names.
    ///
    /// # Errors
    /// A patch past the latents, latents not whole patches, or the card's refusal.
    pub(crate) fn prompt_rows(&self, positions: &[Position], latents: &[f32]) -> R<PromptRows> {
        let width = self.dims.patch_values();
        if positions.is_empty() || !latents.len().is_multiple_of(width) {
            return Err(invalid("an empty prompt or latents not whole patches"));
        }
        let patches = latents.len() / width;
        let mut ids = Vec::with_capacity(positions.len());
        let (mut audio_rows, mut audio_patches) = (Vec::new(), Vec::new());
        for (row, position) in positions.iter().enumerate() {
            match *position {
                Position::Text(id) => {
                    if id as usize >= self.dims.vocab {
                        return Err(invalid(format!("token {id} is past the vocabulary")));
                    }
                    ids.push(id);
                }
                Position::Audio(patch) => {
                    if patch as usize >= patches {
                        return Err(invalid(format!(
                            "audio patch {patch} is past the prompt's {patches}"
                        )));
                    }
                    ids.push(0);
                    audio_rows.push(word(row)?);
                    audio_patches.push(patch);
                }
            }
        }
        let some = |bytes: Vec<u8>| -> R<Option<DeviceBuffer>> {
            if bytes.is_empty() {
                Ok(None)
            } else {
                upload(&self.card, &bytes).map(Some)
            }
        };
        Ok(PromptRows {
            ids: upload(&self.card, &words_bytes(&ids))?,
            latents: some(floats_bytes(latents))?,
            patches,
            audio: audio_rows.len(),
            audio_rows: some(words_bytes(&audio_rows))?,
            audio_patches: some(words_bytes(&audio_patches))?,
            m: positions.len(),
        })
    }

    /// `rows` rows of `width` floats moved by [`vk::vox_move_rows`] (`from`, `to` 0: row `r`).
    #[allow(clippy::too_many_arguments)]
    fn move_rows(
        &self,
        stream: &Stream,
        (src, from, src_stride): (u64, u64, usize),
        (dst, to, dst_stride): (u64, u64, usize),
        width: usize,
        rows: usize,
        half: bool,
    ) -> R<()> {
        launch(
            &self.kernels.move_rows,
            vk::flat_launch(word(rows * width)?),
            &[
                Arg::U64(src),
                Arg::U64(dst),
                Arg::U64(from),
                Arg::U64(to),
                Arg::U32(word(width)?),
                Arg::U32(word(rows)?),
                Arg::U32(word(src_stride)?),
                Arg::U32(word(dst_stride)?),
                Arg::U32(u32::from(half)),
            ],
            stream,
        )
    }

    /// **LocEnc of `count` patches** (`latents`, `[patch][frame][latent]`) into `out` (`[patch][base width]`, `f32`): each
    /// patch's segment `[cls, in_proj(frames)]`, the encoder, its first row through `enc_to_lm`.
    fn encode_patches(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        latents: u64,
        count: usize,
        out: u64,
    ) -> R<()> {
        let d = &self.dims;
        let (enc, latent, frames) = (d.encoder.width, d.latent, d.patch_frames);
        let segment = d.encoder_segment();
        if segment * count > scratch.rows {
            return Err(invalid("patches past the scratch's rows"));
        }
        let small = scratch.small.address();
        self.product(
            stream,
            &self.enc_in,
            latents,
            latent,
            frames * count,
            None,
            small,
            enc,
        )?;
        let h = scratch.hidden.address();
        self.regroup(
            stream,
            self.cls.address(),
            h,
            enc,
            count,
            (0, 0),
            (segment, 0),
            1,
        )?;
        self.regroup(
            stream,
            small,
            h,
            enc,
            frames * count,
            (frames, 0),
            (segment, 1),
            frames,
        )?;
        let mixing = Mixing::Segments {
            length: segment,
            positions: &scratch.enc_positions,
        };
        self.run_stack(
            stream,
            &self.encoder,
            scratch,
            segment * count,
            &mixing,
            (scratch.out.address(), 0),
        )?;
        self.regroup(
            stream,
            scratch.out.address(),
            small,
            enc,
            count,
            (segment, 0),
            (1, 0),
            1,
        )?;
        self.bias_act(
            stream,
            (small, enc),
            0,
            Activation::None,
            (0, scratch.out_half.address(), enc),
            enc,
            count,
        )?;
        self.product(
            stream,
            &self.enc_to_lm,
            scratch.out_half.address(),
            enc,
            count,
            None,
            out,
            d.base.width,
        )
    }

    /// **A prompt pass of one or more seats** (`prompt`, `rows` its pass; each row names its own seat's position, cache
    /// place, table and causal bound, so a row's bits are its own whatever stands beside it): a text position its token's
    /// row, an audio position its patch through LocEnc; the base LM, FSQ of its audio positions' rows; the fusion
    /// `[lm | embed]` (a text position's embed half zero) and the residual LM. Each seat whose prompt ends in the pass
    /// (`ends`) has its record of `states` take both LMs' rows of its last position, its previous patch (the last
    /// position's, zeros after text) and a fresh decoder (every context zero).
    ///
    /// # Errors
    /// A prompt past the scratch, an end past the pass or the records, or the card's refusal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        (states, ends): (&SeatStates, &[PromptEnd]),
        prompt: &PromptRows,
        rows: &PassRows,
        pool: &CachePool,
    ) -> R<()> {
        let (m, width, patch) = (rows.m, self.dims.base.width, self.dims.patch_values());
        if m != prompt.m
            || m > scratch.rows
            || ends.iter().any(|end| {
                end.row >= m
                    || end.record >= states.slots
                    || end.patch.is_some_and(|at| at as usize >= prompt.patches)
            })
        {
            return Err(invalid(
                "a prompt of another length, past its scratch, or an end past the pass or the records",
            ));
        }
        let parts = self.state_parts();
        let record = |slot: usize, part: usize| {
            states.buffer.address() + ((slot * parts.floats + part) * 4) as u64
        };
        let address =
            |buffer: &Option<DeviceBuffer>| buffer.as_ref().map_or(0, DeviceBuffer::address);
        let (h, fused) = (scratch.hidden.address(), scratch.fused_in.address());
        let (audio_rows, audio_patches) =
            (address(&prompt.audio_rows), address(&prompt.audio_patches));
        // the patches' embeddings first (LocEnc runs over the scratch), held in the fusion's embed half
        scratch
            .fused_in
            .view(0, m * 2 * width * 2)
            .map_err(fail)?
            .fill_async(0, stream)
            .map_err(fail)?;
        if prompt.audio > 0 {
            let embeds = scratch.gate_up.address();
            self.encode_patches(
                stream,
                scratch,
                address(&prompt.latents),
                prompt.patches,
                embeds,
            )?;
            let half_offset = (width * 2) as u64;
            self.move_rows(
                stream,
                (embeds, audio_patches, width),
                (fused + half_offset, audio_rows, 2 * width),
                width,
                prompt.audio,
                true,
            )?;
            self.embed_ids(stream, &prompt.ids, m, h)?;
            self.move_rows(
                stream,
                (embeds, audio_patches, width),
                (h, audio_rows, width),
                width,
                prompt.audio,
                false,
            )?;
        } else {
            self.embed_ids(stream, &prompt.ids, m, h)?;
        }
        let lm = scratch.gate_up.address();
        self.run_stack(
            stream,
            &self.base,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 0,
            },
            (lm, scratch.out_half.address()),
        )?;
        if prompt.audio > 0 {
            let quantized = scratch.qkv.address();
            self.fsq(
                stream,
                scratch,
                scratch.out_half.address(),
                m,
                quantized,
                fused,
            )?;
            self.move_rows(
                stream,
                (quantized, audio_rows, width),
                (lm, audio_rows, width),
                width,
                prompt.audio,
                false,
            )?;
        }
        let last = |end: &PromptEnd| (end.row * width * 4) as u64;
        for end in ends {
            self.move_rows(
                stream,
                (lm + last(end), 0, width),
                (record(end.record, parts.lm), 0, width),
                width,
                1,
                false,
            )?;
        }
        self.bias_act(
            stream,
            (lm, width),
            0,
            Activation::None,
            (0, fused, 2 * width),
            width,
            m,
        )?;
        self.product(stream, &self.fusion, fused, 2 * width, m, None, h, width)?;
        let out = scratch.out.address();
        self.run_stack(
            stream,
            &self.residual,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 1,
            },
            (out, 0),
        )?;
        for end in ends {
            self.move_rows(
                stream,
                (out + last(end), 0, width),
                (record(end.record, parts.residual), 0, width),
                width,
                1,
                false,
            )?;
            let at = end.record * parts.floats * 4;
            states
                .buffer
                .view(at, self.vae.record * 4)
                .map_err(fail)?
                .fill_async(0, stream)
                .map_err(fail)?;
            match end.patch {
                Some(from) => {
                    let source = address(&prompt.latents) + (from as usize * patch * 4) as u64;
                    self.move_rows(
                        stream,
                        (source, 0, patch),
                        (record(end.record, parts.previous), 0, patch),
                        patch,
                        1,
                        false,
                    )?;
                }
                None => states
                    .buffer
                    .view(at + parts.previous * 4, patch * 4)
                    .map_err(fail)?
                    .fill_async(0, stream)
                    .map_err(fail)?,
            }
        }
        Ok(())
    }

    /// **The LMs' step of `m` seats** (seat `s` row `s` of `rows`), each fed its patch's embedding (`scratch.embed`,
    /// `[seat][width]`): the base LM, FSQ into `scratch.lm_hidden`, the fusion `[lm | embed]`, the residual LM into
    /// `scratch.res_hidden`.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn step_lms(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        rows: &PassRows,
        pool: &CachePool,
    ) -> R<()> {
        let (m, width) = (rows.m, self.dims.base.width);
        let h = scratch.hidden.address();
        self.regroup(
            stream,
            scratch.embed.address(),
            h,
            width,
            m,
            (0, 0),
            (0, 0),
            m,
        )?;
        self.run_stack(
            stream,
            &self.base,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 0,
            },
            (0, scratch.out_half.address()),
        )?;
        let fused = scratch.fused_in.address();
        self.fsq(
            stream,
            scratch,
            scratch.out_half.address(),
            m,
            scratch.lm_hidden.address(),
            fused,
        )?;
        self.bias_act(
            stream,
            (scratch.embed.address(), width),
            0,
            Activation::None,
            (0, fused + (width * 2) as u64, 2 * width),
            width,
            m,
        )?;
        self.product(stream, &self.fusion, fused, 2 * width, m, None, h, width)?;
        self.run_stack(
            stream,
            &self.residual,
            scratch,
            m,
            &Mixing::Cache {
                rows,
                pool,
                which: 1,
            },
            (scratch.res_hidden.address(), 0),
        )
    }

    /// **A schedule's time rows**: `time_mlp(sinusoid(t))` of each step plus `delta_time_mlp(sinusoid(0))`, computed on
    /// the card once a schedule.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn schedule_rows(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        steps: &[tenta_tts::voxcpm2::flow::EulerStep],
        rows: DeviceBuffer,
    ) -> R<ScheduleRows> {
        use tenta_tts::voxcpm2::tables::time_sinusoid;
        let local = self.dims.dit.width;
        let count = steps.len() + 1;
        if count > scratch.rows || count * local * 4 > rows.len() {
            return Err(invalid("a schedule past the scratch or its slot"));
        }
        let mut sinusoids: Vec<f32> = steps
            .iter()
            .flat_map(|step| time_sinusoid(step.t, local))
            .collect();
        sinusoids.extend(time_sinusoid(0.0, local));
        // the sinusoids are written into the scratch's residual stream once the stream holds no pass
        stream.synchronize().map_err(fail)?;
        scratch
            .hidden
            .view(0, sinusoids.len() * 4)
            .map_err(fail)?
            .write(&floats_bytes(&sinusoids))
            .map_err(fail)?;
        let input = scratch.hidden.address();
        let (half, hidden_half, small) = (
            scratch.half.address(),
            scratch.out_half.address(),
            scratch.small.address(),
        );
        self.bias_act(
            stream,
            (input, local),
            0,
            Activation::None,
            (0, half, local),
            local,
            count,
        )?;
        let mlp = |pair: &[Product; 2], at: usize, m: usize| -> R<()> {
            let x = half + (at * local * 2) as u64;
            let out = rows.address() + (at * local * 4) as u64;
            self.product_leaving_bias(stream, &pair[0], x, local, m, None, small, pair[0].n())?;
            self.bias_act(
                stream,
                (small, pair[0].n()),
                pair[0].bias_left(),
                Activation::Silu,
                (0, hidden_half, pair[0].n()),
                pair[0].n(),
                m,
            )?;
            self.product_leaving_bias(
                stream,
                &pair[1],
                hidden_half,
                pair[0].n(),
                m,
                None,
                out,
                local,
            )?;
            self.bias_act(
                stream,
                (out, local),
                pair[1].bias_left(),
                Activation::None,
                (out, 0, local),
                local,
                m,
            )
        };
        mlp(&self.time_mlp, 0, steps.len())?;
        mlp(&self.dt_mlp, steps.len(), 1)?;
        let delta = rows.address() + (steps.len() * local * 4) as u64;
        self.bias_act(
            stream,
            (rows.address(), local),
            delta,
            Activation::None,
            (rows.address(), 0, local),
            local,
            steps.len(),
        )?;
        stream.synchronize().map_err(fail)?;
        Ok(ScheduleRows {
            rows,
            steps: steps.iter().map(|s| (s.dt, s.guided)).collect(),
        })
    }

    /// **The patch of `seats` seats**, every seat's flow from its noise (`scratch.noise`, `[seat][frame][latent]`) to its
    /// latents (`scratch.flow`), its CFG weight `scratch.cfg[seat]`, conditioned on `scratch.lm_hidden`, `scratch.res_hidden`
    /// and `scratch.previous`; the stop head's logits into `scratch.logits` (`[seat][32]`, go and stop first).
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn patch_round(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        seats: usize,
        schedule: &ScheduleRows,
    ) -> R<()> {
        let d = &self.dims;
        let (lm, local, latent, frames) = (d.base.width, d.dit.width, d.latent, d.patch_frames);
        let segment = d.dit_segment();
        if seats > scratch.seats || 2 * seats * segment > scratch.rows {
            return Err(invalid("a round past its scratch"));
        }
        let (lm_half, res_half) = (scratch.lm_half.address(), scratch.res_half.address());
        self.bias_act(
            stream,
            (scratch.lm_hidden.address(), lm),
            0,
            Activation::None,
            (0, lm_half, lm),
            lm,
            seats,
        )?;
        self.bias_act(
            stream,
            (scratch.res_hidden.address(), lm),
            0,
            Activation::None,
            (0, res_half, lm),
            lm,
            seats,
        )?;
        self.product(
            stream,
            &self.lm_to_dit,
            lm_half,
            lm,
            seats,
            None,
            scratch.mu_a.address(),
            local,
        )?;
        self.product(
            stream,
            &self.res_to_dit,
            res_half,
            lm,
            seats,
            None,
            scratch.mu_b.address(),
            local,
        )?;
        self.product(
            stream,
            &self.dit_cond,
            scratch.previous.address(),
            latent,
            frames * seats,
            None,
            scratch.cond.address(),
            local,
        )?;
        // the stop head on the row that conditions this patch
        let small = scratch.small.address();
        self.product_leaving_bias(stream, &self.stop_proj, lm_half, lm, seats, None, small, lm)?;
        self.bias_act(
            stream,
            (small, lm),
            self.stop_proj.bias_left(),
            Activation::Silu,
            (0, scratch.half.address(), lm),
            lm,
            seats,
        )?;
        self.product(
            stream,
            &self.stop_head,
            scratch.half.address(),
            lm,
            seats,
            None,
            scratch.logits.address(),
            self.stop_head.n(),
        )?;
        let rows = 2 * seats * segment;
        let x_rows = 2 * seats * frames;
        self.regroup(
            stream,
            scratch.noise.address(),
            scratch.flow.address(),
            latent,
            frames * seats,
            (0, 0),
            (0, 0),
            frames * seats,
        )?;
        for (index, &(dt, guided)) in schedule.steps.iter().enumerate() {
            if !guided {
                continue;
            }
            self.product(
                stream,
                &self.dit_in,
                scratch.flow.address(),
                latent,
                frames * seats,
                None,
                scratch.flow_rows.address(),
                local,
            )?;
            launch(
                &self.kernels.dit_tokens,
                vk::flat_launch(word(rows * local)?),
                &[
                    Arg::Ptr(&scratch.mu_a),
                    Arg::Ptr(&scratch.mu_b),
                    Arg::U64(schedule.rows.address() + (index * local * 4) as u64),
                    Arg::Ptr(&scratch.cond),
                    Arg::Ptr(&scratch.flow_rows),
                    Arg::Ptr(&scratch.hidden),
                    Arg::U32(word(local)?),
                    Arg::U32(word(frames)?),
                    Arg::U32(word(seats)?),
                ],
                stream,
            )?;
            let mixing = Mixing::Segments {
                length: segment,
                positions: &scratch.dit_positions,
            };
            self.run_stack(
                stream,
                &self.dit,
                scratch,
                rows,
                &mixing,
                (scratch.out.address(), 0),
            )?;
            self.regroup(
                stream,
                scratch.out.address(),
                small,
                local,
                x_rows,
                (segment, segment - frames),
                (frames, 0),
                frames,
            )?;
            self.bias_act(
                stream,
                (small, local),
                0,
                Activation::None,
                (0, scratch.out_half.address(), local),
                local,
                x_rows,
            )?;
            let velocity = scratch.velocity.address();
            self.product_leaving_bias(
                stream,
                &self.dit_out,
                scratch.out_half.address(),
                local,
                x_rows,
                None,
                velocity,
                latent,
            )?;
            self.bias_act(
                stream,
                (velocity, latent),
                self.dit_out.bias_left(),
                Activation::None,
                (velocity, 0, latent),
                latent,
                x_rows,
            )?;
            launch(
                &self.kernels.cfg_euler,
                Some(LaunchConfig {
                    grid: [word(seats)?, 1, 1],
                    block: [vk::PATCH_ELEMENTS, 1, 1],
                    dynamic_shared_bytes: 0,
                }),
                &[
                    Arg::Ptr(&scratch.velocity),
                    Arg::Ptr(&scratch.flow),
                    Arg::Ptr(&scratch.cfg),
                    f(dt),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// A record's parts.
    pub(crate) fn state_parts(&self) -> StateParts {
        let previous = self.vae.record;
        let lm = previous + self.dims.patch_values();
        let residual = lm + self.dims.base.width;
        StateParts {
            previous,
            lm,
            residual,
            floats: residual + self.dims.base.width,
        }
    }

    /// `slots` records, every one zero.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn seat_states(&self, slots: usize) -> R<SeatStates> {
        let buffer = self
            .card
            .alloc(slots.max(1) * self.state_parts().floats * 4)
            .map_err(fail)?;
        buffer.fill(0).map_err(fail)?;
        Ok(SeatStates { buffer, slots })
    }

    /// The slots of a round's rows on the card.
    ///
    /// # Errors
    /// A slot past `states` or named twice, or the card's refusal.
    pub(crate) fn slots(&self, states: &SeatStates, slots: &[u32]) -> R<Slots> {
        Slots::admit(slots, states.slots)?;
        Ok(Slots {
            slots: upload(&self.card, &words_bytes(slots))?,
            limit: states.slots,
            m: slots.len(),
        })
    }

    /// The part `(at, width)` of each round row's record into `dst` (`[row][width]`).
    fn gather(
        &self,
        stream: &Stream,
        states: &SeatStates,
        slots: &Slots,
        (at, width): (usize, usize),
        dst: u64,
    ) -> R<()> {
        let floats = self.state_parts().floats;
        let src = states.buffer.address() + (at * 4) as u64;
        self.move_rows(
            stream,
            (src, slots.slots.address(), floats),
            (dst, 0, width),
            width,
            slots.m,
            false,
        )
    }

    /// `src` (`[row][width]`) into the part `(at, width)` of each round row's record.
    fn scatter(
        &self,
        stream: &Stream,
        src: u64,
        states: &SeatStates,
        slots: &Slots,
        (at, width): (usize, usize),
    ) -> R<()> {
        let floats = self.state_parts().floats;
        let dst = states.buffer.address() + (at * 4) as u64;
        self.move_rows(
            stream,
            (src, 0, width),
            (dst, slots.slots.address(), floats),
            width,
            slots.m,
            false,
        )
    }

    /// **The patch of a round's seats** (`slots`, the records they read and write): each seat's flow from its noise
    /// (`scratch.noise`, row `r` the seat of `slots[r]`) with its CFG weight (`scratch.cfg`), conditioned on its
    /// record's LM rows and previous patch; the stop head's logits into `scratch.logits`, the latents into
    /// `scratch.flow` and the samples into `vae.samples`; the record keeps the patch and its decoder's contexts.
    ///
    /// # Errors
    /// A round past its scratch, or the card's refusal.
    pub(crate) fn patch(
        &self,
        stream: &Stream,
        (scratch, vae): (&VoxScratch, &VaeScratch),
        states: &SeatStates,
        slots: &Slots,
        schedule: &ScheduleRows,
    ) -> R<()> {
        let (m, parts) = (slots.m, self.state_parts());
        let (patch, width, record) = (
            self.dims.patch_values(),
            self.dims.base.width,
            self.vae.record,
        );
        if m > vae.seats {
            return Err(invalid("a round past its decoder's scratch"));
        }
        self.gather(
            stream,
            states,
            slots,
            (parts.previous, patch),
            scratch.previous.address(),
        )?;
        self.gather(
            stream,
            states,
            slots,
            (parts.lm, width),
            scratch.lm_hidden.address(),
        )?;
        self.gather(
            stream,
            states,
            slots,
            (parts.residual, width),
            scratch.res_hidden.address(),
        )?;
        self.gather(stream, states, slots, (0, record), vae.records.address())?;
        self.patch_round(stream, scratch, m, schedule)?;
        self.decode(stream, vae, scratch.flow.address(), m)?;
        self.scatter(stream, vae.records.address(), states, slots, (0, record))?;
        self.scatter(
            stream,
            scratch.flow.address(),
            states,
            slots,
            (parts.previous, patch),
        )
    }

    /// **The walk of the seats that go on** (`slots`, `rows` their LM rows) back into the LMs: LocEnc of each record's
    /// last patch, both LMs' step, the records' LM rows written over.
    ///
    /// # Errors
    /// Rows and slots of other counts, or the card's refusal.
    pub(crate) fn walk(
        &self,
        stream: &Stream,
        scratch: &VoxScratch,
        states: &SeatStates,
        slots: &Slots,
        rows: &PassRows,
        pool: &CachePool,
    ) -> R<()> {
        let (m, parts) = (slots.m, self.state_parts());
        let (patch, width) = (self.dims.patch_values(), self.dims.base.width);
        if rows.m != m || m > scratch.seats {
            return Err(invalid(
                "a walk's rows and slots of other counts, or past its scratch",
            ));
        }
        self.gather(
            stream,
            states,
            slots,
            (parts.previous, patch),
            scratch.flow.address(),
        )?;
        self.encode_patches(
            stream,
            scratch,
            scratch.flow.address(),
            m,
            scratch.embed.address(),
        )?;
        self.step_lms(stream, scratch, rows, pool)?;
        self.scatter(
            stream,
            scratch.lm_hidden.address(),
            states,
            slots,
            (parts.lm, width),
        )?;
        self.scatter(
            stream,
            scratch.res_hidden.address(),
            states,
            slots,
            (parts.residual, width),
        )
    }

    /// **`work` recorded as one graph** ([`Self::patch`] or [`Self::walk`]); `None` where the card's capture gate was not
    /// free, nothing recorded and nothing queued.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn record(
        stream: &Stream,
        work: impl FnOnce() -> R<()>,
    ) -> R<Option<RecordedGraph>> {
        let Some(capture) = stream.begin_capture().map_err(fail)? else {
            return Ok(None);
        };
        let launched = work();
        let template = capture.end();
        launched?;
        let graph = template.map_err(fail)?.instantiate().map_err(fail)?;
        Ok(Some(RecordedGraph { graph }))
    }

    /// Decoder records and scratch for rounds of at most `seats` seats, every context zero.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn vae_scratch(&self, seats: usize) -> R<VaeScratch> {
        let seats = seats.max(1);
        let (most, rows) = Vae::stage_floats(&self.dims.vae, self.dims.patch_frames);
        let a = |floats: usize| held::step_zeros(&self.card, floats.max(1) * 4);
        let tmp = decoder_contexts(&self.dims.vae)
            .iter()
            .map(|c| c.floats())
            .max()
            .unwrap_or(1);
        let records = a(seats * self.vae.record)?;
        records.fill(0).map_err(fail)?;
        Ok(VaeScratch {
            seats,
            records,
            a: a(seats * most)?,
            b: a(seats * most)?,
            x: a(seats * most)?,
            rows: a(seats * rows)?,
            tmp: a(seats * tmp)?,
            samples: a(seats * self.dims.patch_frames * self.dims.vae.samples_per_frame())?,
        })
    }

    /// The next context of every seat (the last `ctx_frames` frames of `[context | x]`) written over the old one.
    #[allow(clippy::too_many_arguments)]
    fn keep_context(
        &self,
        stream: &Stream,
        vae: &VaeScratch,
        x: u64,
        context: usize,
        channels: usize,
        frames: usize,
        ctx_frames: usize,
        seats: usize,
    ) -> R<()> {
        let ctx = vae.records.address() + (context * 4) as u64;
        let record = word(self.vae.record)?;
        let n = ctx_frames * channels;
        launch(
            &self.kernels.keep,
            vk::flat_launch(word(seats * n)?),
            &[
                Arg::U64(x),
                Arg::U64(ctx),
                Arg::Ptr(&vae.tmp),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word(ctx_frames)?),
                Arg::U32(word(seats)?),
                Arg::U32(record),
            ],
            stream,
        )?;
        launch(
            &self.kernels.put,
            vk::flat_launch(word(seats * n)?),
            &[
                Arg::Ptr(&vae.tmp),
                Arg::U64(ctx),
                Arg::U32(word(n)?),
                Arg::U32(word(seats)?),
                Arg::U32(record),
            ],
            stream,
        )
    }

    /// A per-channel causal convolution of every seat over its context, then its context moved on.
    #[allow(clippy::too_many_arguments)]
    fn depthwise(
        &self,
        stream: &Stream,
        vae: &VaeScratch,
        (x, out): (u64, u64),
        (weight, bias, alpha_out): (&DeviceBuffer, &DeviceBuffer, u64),
        context: usize,
        (channels, frames, dilation, seats): (usize, usize, usize, usize),
    ) -> R<()> {
        let ctx = vae.records.address() + (context * 4) as u64;
        self.depthwise_over(
            stream,
            (x, out),
            (weight, bias, alpha_out),
            (ctx, self.vae.record),
            (channels, frames, dilation, seats),
        )?;
        self.keep_context(
            stream,
            vae,
            x,
            context,
            channels,
            frames,
            (KERNEL - 1) * dilation,
            seats,
        )
    }

    /// A per-channel causal convolution of every seat over its context at `ctx + seat · record`, the context left as
    /// it was.
    #[allow(clippy::too_many_arguments)]
    fn depthwise_over(
        &self,
        stream: &Stream,
        (x, out): (u64, u64),
        (weight, bias, alpha_out): (&DeviceBuffer, &DeviceBuffer, u64),
        (ctx, record): (u64, usize),
        (channels, frames, dilation, seats): (usize, usize, usize, usize),
    ) -> R<()> {
        launch(
            &self.kernels.depthwise,
            vk::flat_launch(word(seats * frames * channels)?),
            &[
                Arg::U64(x),
                Arg::U64(ctx),
                Arg::U64(out),
                Arg::Ptr(weight),
                Arg::Ptr(bias),
                Arg::U64(alpha_out),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word((KERNEL - 1) * dilation)?),
                Arg::U32(word(dilation)?),
                Arg::U32(word(seats)?),
                Arg::U32(word(record)?),
            ],
            stream,
        )
    }

    /// A dense convolution's input rows ([`vk::vox_im2col`]) of `x` (`[frames_in][inputs]`) into `out`, `frames_out`
    /// rows of `width`.
    #[allow(clippy::too_many_arguments)]
    fn im2col(
        &self,
        stream: &Stream,
        (x, out): (u64, u64),
        alpha: u64,
        (inputs, kernel, stride, pad): (usize, usize, usize, usize),
        (frames_in, frames_out): (usize, usize),
        width: usize,
    ) -> R<()> {
        launch(
            &self.kernels.im2col,
            vk::flat_launch(word(frames_out * width)?),
            &[
                Arg::U64(x),
                Arg::U64(out),
                Arg::U64(alpha),
                Arg::U32(word(inputs)?),
                Arg::U32(word(kernel)?),
                Arg::U32(word(stride)?),
                Arg::U32(word(pad)?),
                Arg::U32(word(frames_in)?),
                Arg::U32(word(frames_out)?),
                Arg::U32(word(width)?),
            ],
            stream,
        )
    }

    /// **A reference recording** (16 kHz mono, whole patches of [`VoxDims::reference_patch_samples`]) to its latent
    /// frames (`frames × latent`, frame-major), as the oracle's `encode_reference` over samples already padded: the
    /// first convolution, each block's residual units over zero contexts, Snake and the strided convolution (its left
    /// padding its stride), `fc_mu` (kernel 3).
    ///
    /// # Errors
    /// Samples not whole patches, or the card's refusal.
    pub(crate) fn encode_reference(&self, stream: &Stream, samples: &[f32]) -> R<Vec<f32>> {
        self.encode_reference_in(stream, samples, REFERENCE_WINDOW_PATCHES)
    }

    /// [`Self::encode_reference`] in windows of `window` patches (at most the load's), the bits the same at every window.
    pub(crate) fn encode_reference_in(
        &self,
        stream: &Stream,
        samples: &[f32],
        window: usize,
    ) -> R<Vec<f32>> {
        let d = &self.dims;
        let e = &self.reference;
        let unit = d.reference_patch_samples();
        if samples.is_empty() || unit == 0 || !samples.len().is_multiple_of(unit) {
            return Err(invalid("a reference that is not whole patches"));
        }
        let scratch = &self.reference_scratch;
        let _one = scratch
            .busy
            .lock()
            .map_err(|_| invalid("the reference encoder was poisoned"))?;
        let l = &scratch.layout;
        if window == 0 || window * unit > l.samples {
            return Err(invalid("a reference window past the load's"));
        }
        let floats = |count: usize| (count * 4) as u64;
        let (a, b, cols) = (
            scratch.out.address(),
            scratch.b.address(),
            scratch.cols.address(),
        );
        let x = scratch.x.address() + floats(l.margin);
        let input = scratch.input.address() + floats(l.margin);
        let context = |at: usize| scratch.contexts.address() + floats(at);
        // every context starts as zeros, the left padding of the first window
        scratch.contexts.fill(0).map_err(fail)?;
        let mut latents = Vec::with_capacity(samples.len() / unit * d.patch_frames * d.latent);
        for piece in samples.chunks(window * unit) {
            let mut frames = piece.len();
            scratch
                .input
                .view(floats(l.margin) as usize, piece.len() * 4)
                .map_err(fail)?
                .write(&floats_bytes(piece))
                .map_err(fail)?;
            self.conv_over(
                stream,
                (input, cols),
                (context(l.first), 0),
                (1, KERNEL, 1, KERNEL - 1),
                frames,
                e.first.k(),
            )?;
            self.product(
                stream,
                &e.first,
                cols,
                e.first.k(),
                frames,
                None,
                x,
                d.vae_encoder_dim,
            )?;
            for (block, (units, down)) in e.blocks.iter().zip(&l.blocks) {
                let channels = block.channels;
                for (unit, &at) in block.units.iter().zip(units) {
                    launch(
                        &self.kernels.act,
                        vk::flat_launch(word(frames * channels)?),
                        &[
                            Arg::U64(x),
                            Arg::U64(a),
                            Arg::U64(0),
                            Arg::U64(0),
                            Arg::Ptr(&unit.alpha_in),
                            Arg::U32(word(channels)?),
                            Arg::U32(word(frames * channels)?),
                        ],
                        stream,
                    )?;
                    let span = (KERNEL - 1) * unit.dilation;
                    self.depthwise_over(
                        stream,
                        (a, b),
                        (&unit.conv, &unit.conv_bias, unit.alpha_mid.address()),
                        (context(at), span * channels),
                        (channels, frames, unit.dilation, 1),
                    )?;
                    self.carry(stream, a, context(at), (channels, frames, span))?;
                    self.product(stream, &unit.mix, b, channels, frames, Some(x), x, channels)?;
                }
                let next = frames / block.stride;
                self.conv_over(
                    stream,
                    (x, cols),
                    (context(*down), block.alpha.address()),
                    (channels, 2 * block.stride, block.stride, block.stride),
                    frames,
                    block.down.k(),
                )?;
                frames = next;
                self.product(
                    stream,
                    &block.down,
                    cols,
                    block.down.k(),
                    frames,
                    None,
                    x,
                    2 * channels,
                )?;
            }
            self.conv_over(
                stream,
                (x, cols),
                (context(l.mu), 0),
                (e.width, 3, 1, 2),
                frames,
                e.mu.k(),
            )?;
            self.product(stream, &e.mu, cols, e.mu.k(), frames, None, a, d.latent)?;
            stream.synchronize().map_err(fail)?;
            let mut bytes = vec![0u8; frames * d.latent * 4];
            scratch
                .out
                .view(0, bytes.len())
                .map_err(fail)?
                .read(&mut bytes)
                .map_err(fail)?;
            latents.extend(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b)),
            );
        }
        Ok(latents)
    }

    /// **A causal convolution's rows over its context** (`(inputs, kernel, stride, pad)`, `frames` input frames): the
    /// context's `pad` frames written in front of `x` (the margin the buffer keeps there), the rows over `[context | x]`
    /// (Snake with `alpha` as they are read, none at zero), then the context moved on to the last `pad` frames.
    #[allow(clippy::too_many_arguments)]
    fn conv_over(
        &self,
        stream: &Stream,
        (x, cols): (u64, u64),
        (ctx, alpha): (u64, u64),
        (inputs, kernel, stride, pad): (usize, usize, usize, usize),
        frames: usize,
        width: usize,
    ) -> R<()> {
        let front = x - (pad * inputs * 4) as u64;
        self.copy_floats(stream, ctx, front, pad * inputs)?;
        self.im2col(
            stream,
            (front, cols),
            alpha,
            (inputs, kernel, stride, 0),
            (frames + pad, frames / stride),
            width,
        )?;
        self.carry(stream, x, ctx, (inputs, frames, pad))
    }

    /// `ctx` moved on to the last `span` frames of `[ctx | x]` (`x` `frames` frames of `channels`).
    fn carry(
        &self,
        stream: &Stream,
        x: u64,
        ctx: u64,
        (channels, frames, span): (usize, usize, usize),
    ) -> R<()> {
        let n = span * channels;
        let tmp = self.reference_scratch.tmp.address();
        launch(
            &self.kernels.keep,
            vk::flat_launch(word(n)?),
            &[
                Arg::U64(x),
                Arg::U64(ctx),
                Arg::U64(tmp),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word(span)?),
                Arg::U32(1),
                Arg::U32(word(n)?),
            ],
            stream,
        )?;
        self.copy_floats(stream, tmp, ctx, n)
    }

    /// `n` floats from `from` to `to`.
    fn copy_floats(&self, stream: &Stream, from: u64, to: u64, n: usize) -> R<()> {
        if n == 0 {
            return Ok(());
        }
        launch(
            &self.kernels.put,
            vk::flat_launch(word(n)?),
            &[
                Arg::U64(from),
                Arg::U64(to),
                Arg::U32(word(n)?),
                Arg::U32(1),
                Arg::U32(word(n)?),
            ],
            stream,
        )
    }

    /// `out = snake(x · scale + shift, alpha)` over `n` values (`scale` 0: no condition).
    #[allow(clippy::too_many_arguments)]
    fn snake(
        &self,
        stream: &Stream,
        x: u64,
        out: u64,
        (scale, shift): (u64, u64),
        alpha: &DeviceBuffer,
        channels: usize,
        n: usize,
    ) -> R<()> {
        launch(
            &self.kernels.act,
            vk::flat_launch(word(n)?),
            &[
                Arg::U64(x),
                Arg::U64(out),
                Arg::U64(scale),
                Arg::U64(shift),
                Arg::Ptr(alpha),
                Arg::U32(word(channels)?),
                Arg::U32(word(n)?),
            ],
            stream,
        )
    }

    /// **The decoder over a round's patches**: each seat's latents (`latents`, `[seat][frame][latent]`) to its samples
    /// (`vae.samples`, `[seat][samples]`), each seat's stream moved on in its record.
    ///
    /// # Errors
    /// The card's refusal.
    pub(crate) fn decode(
        &self,
        stream: &Stream,
        vae: &VaeScratch,
        latents: u64,
        seats: usize,
    ) -> R<()> {
        if seats > vae.seats {
            return Err(invalid("a decode past its scratch"));
        }
        let shape = &self.dims.vae;
        let d = &self.vae;
        let (a, b, x) = (vae.a.address(), vae.b.address(), vae.x.address());
        let mut frames = self.dims.patch_frames;
        self.depthwise(
            stream,
            vae,
            (latents, b),
            (&d.first, &d.first_bias, 0),
            d.first_context,
            (shape.latent_dim, frames, 1, seats),
        )?;
        self.product(
            stream,
            &d.widen,
            b,
            shape.latent_dim,
            seats * frames,
            None,
            x,
            shape.decoder_dim,
        )?;
        for block in &d.blocks {
            let (inputs, outputs) = (block.inputs, block.outputs);
            self.snake(
                stream,
                x,
                a,
                (block.scale.address(), block.shift.address()),
                &block.alpha,
                inputs,
                seats * frames * inputs,
            )?;
            launch(
                &self.kernels.up_rows,
                vk::flat_launch(word(seats * frames * 2 * inputs)?),
                &[
                    Arg::U64(a),
                    Arg::U64(vae.records.address() + (block.context * 4) as u64),
                    Arg::Ptr(&vae.rows),
                    Arg::U32(word(inputs)?),
                    Arg::U32(word(frames)?),
                    Arg::U32(word(seats)?),
                    Arg::U32(word(d.record)?),
                ],
                stream,
            )?;
            self.keep_context(stream, vae, a, block.context, inputs, frames, 1, seats)?;
            self.product(
                stream,
                &block.up,
                vae.rows.address(),
                2 * inputs,
                seats * frames,
                None,
                x,
                block.stride * outputs,
            )?;
            frames *= block.stride;
            let n = seats * frames * outputs;
            for unit in &block.units {
                self.snake(stream, x, a, (0, 0), &unit.alpha_in, outputs, n)?;
                self.depthwise(
                    stream,
                    vae,
                    (a, b),
                    (&unit.conv, &unit.conv_bias, unit.alpha_mid.address()),
                    unit.context,
                    (outputs, frames, unit.dilation, seats),
                )?;
                self.product(
                    stream,
                    &unit.mix,
                    b,
                    outputs,
                    seats * frames,
                    Some(x),
                    x,
                    outputs,
                )?;
            }
        }
        let channels = d
            .blocks
            .last()
            .map_or(shape.decoder_dim, |block| block.outputs);
        self.snake(
            stream,
            x,
            a,
            (0, 0),
            &d.last_alpha,
            channels,
            seats * frames * channels,
        )?;
        launch(
            &self.kernels.last,
            vk::flat_launch(word(seats * frames)?),
            &[
                Arg::U64(a),
                Arg::U64(vae.records.address() + (d.last_context * 4) as u64),
                Arg::Ptr(&vae.samples),
                Arg::Ptr(&d.last),
                Arg::Ptr(&d.last_bias),
                Arg::U32(word(channels)?),
                Arg::U32(word(frames)?),
                Arg::U32(word(seats)?),
                Arg::U32(word(d.record)?),
            ],
            stream,
        )?;
        self.keep_context(
            stream,
            vae,
            a,
            d.last_context,
            channels,
            frames,
            KERNEL - 1,
            seats,
        )
    }

    /// The card.
    #[must_use]
    /// **How far apart the stop head writes a seat's logits**: its product's rows (two, or 32 as a step product pads them).
    pub(crate) fn stop_stride(&self) -> usize {
        self.stop_head.n()
    }

    pub fn card(&self) -> &Arc<Card> {
        &self.card
    }
}
