// =============================================================================
// File: voxcpm2_price.rs
// Description: What the Metal VoxCPM2 engine holds beside its weights and P (ADR-0071, the one budget's working-set
//              words): its set of step buffers by slot, the reference encoder's one window and the derived values the
//              load lays out, sized from the shape and the shared load alone, so the load allocates and the price counts
//              one list.
// Example: let priced = voxcpm2_working_set(&metadata, arena, seats, page)?;
// =============================================================================

use tenta_device::plugin::repr::WorkingSetRepr;
use tenta_execution_artifact::ResidentMetadata;
use tenta_tts::voxcpm2::MOST_PROMPT;
use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::stream_state::KERNEL;
use tenta_voxcpm2::served::{REFERENCE_WINDOW_PATCHES, ReferencePlanes, VoxResident, ZeroWeights};
use tenta_voxcpm2::shape::VoxShape;

use crate::refusal::{AppleRefusal, AppleResult};

/// The most seats one round steps (`step_speech_rows`'s row ceiling, group 51's own).
pub(crate) const MOST_SEATS: usize = tenta_device::plugin::repr::SPEECH_STEP_MAX_ROWS;
/// The bytes a round's and a prompt's records take past the time rows (seat rows, block lists, step records).
pub(crate) const RECORDS_BESIDE_TIME_ROWS: usize = 4 << 20;

// The engine's buffers, by slot in its set.
pub(crate) const ARENA: usize = 0;
pub(crate) const DERIVED: usize = 1;
pub(crate) const STATE: usize = 2;
pub(crate) const SEG: usize = 3;
pub(crate) const RECORDS: usize = 4;
pub(crate) const HIDDEN: usize = 5;
pub(crate) const XH: usize = 6;
pub(crate) const QKV: usize = 7;
pub(crate) const ATTH: usize = 8;
pub(crate) const DELTA: usize = 9;
pub(crate) const GU: usize = 10;
pub(crate) const FFH: usize = 11;
pub(crate) const OUT: usize = 12;
pub(crate) const AUX: usize = 13;
pub(crate) const AUXH: usize = 14;
pub(crate) const MU: usize = 15;
pub(crate) const COND: usize = 16;
pub(crate) const XTOK: usize = 17;
pub(crate) const XLAT: usize = 18;
pub(crate) const VEL: usize = 19;
pub(crate) const V1: usize = 20;
pub(crate) const V2: usize = 21;
pub(crate) const V3: usize = 22;
pub(crate) const GATHER: usize = 23;
pub(crate) const SAMPLES: usize = 24;
pub(crate) const LOGITS: usize = 25;
pub(crate) const EMB: usize = 26;
pub(crate) const FUSE: usize = 27;
pub(crate) const TIME: usize = 28;
/// Two buffers a kernel binds for an output it is told not to write.
pub(crate) const NOWHERE_F: usize = 29;
pub(crate) const NOWHERE_H: usize = 30;
/// The reference encoder's activations and gathered rows, one window's ([`EncoderWindow`]), and every convolution's
/// left context carried from the window before.
pub(crate) const ENC_A: usize = 31;
pub(crate) const ENC_B: usize = 32;
pub(crate) const ENC_C: usize = 33;
pub(crate) const ENC_G: usize = 34;
pub(crate) const ENC_KEPT: usize = 35;
/// **The LMs' step's own patch rows and its two new rows a seat** (the base LM's, then the residual LM's region), so the
/// step shares no written buffer with the VAE it runs beside; a last command buffer copies them into [`STATE`].
pub(crate) const WALK_PATCH: usize = 36;
pub(crate) const WALK_ROWS: usize = 37;
pub(crate) const SLOTS: usize = 38;

/// **The reference encoder's one window** ([`REFERENCE_WINDOW_PATCHES`] patches): its samples, the floats its widest
/// stage's activations and its widest gathered rows take, and where each convolution's left context lies in
/// [`ENC_KEPT`] (frame-major, as the convolution reads it: Snake already taken where it takes one). A longer reference
/// runs window after window over these buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EncoderWindow {
    pub(crate) samples: usize,
    pub(crate) activations: usize,
    pub(crate) gathered: usize,
    /// The first convolution's context.
    pub(crate) first: usize,
    /// Each block's residual units' contexts and its strided convolution's.
    pub(crate) blocks: Vec<(Vec<usize>, usize)>,
    /// The latent projection's context.
    pub(crate) mu: usize,
    /// The floats every context takes.
    pub(crate) contexts: usize,
}

impl EncoderWindow {
    /// The window of `shape`'s encoder, `reference` its planes.
    pub(crate) fn of(shape: &VoxShape, reference: &ReferencePlanes) -> Self {
        fn take(contexts: &mut usize, floats: usize) -> usize {
            let at = *contexts;
            *contexts += floats;
            at
        }
        let hop: usize = shape.vae_encoder_rates.iter().product();
        let samples = REFERENCE_WINDOW_PATCHES * shape.patch_frames * hop;
        let mut contexts = 0;
        let first = take(&mut contexts, reference.first.pad * reference.first.inputs);
        let mut activations = samples.max(samples * reference.first.outputs);
        let mut gathered = samples * reference.first.row;
        let mut frames = samples;
        let mut blocks = Vec::with_capacity(reference.blocks.len());
        for block in &reference.blocks {
            activations = activations.max(frames * block.channels);
            let units = block
                .units
                .iter()
                .map(|unit| take(&mut contexts, (KERNEL - 1) * unit.dilation * block.channels))
                .collect();
            let down = take(&mut contexts, block.down.pad * block.down.inputs);
            frames /= block.down.stride;
            gathered = gathered.max(frames * block.down.row);
            activations = activations.max(frames * block.down.outputs);
            blocks.push((units, down));
        }
        gathered = gathered.max(frames * reference.mu.row);
        let mu = take(&mut contexts, reference.mu.pad * reference.mu.inputs);
        Self {
            samples,
            activations,
            gathered,
            first,
            blocks,
            mu,
            contexts,
        }
    }
}

/// **The floats of one seat's stream state in [`STATE`]**: the record, on a whole row of the widest of the LM's and the
/// DiT's widths.
pub(crate) fn state_stride(shape: &VoxShape, record_floats: usize) -> usize {
    record_floats.next_multiple_of(shape.base_lm.width.max(shape.dit.width))
}

/// **The bytes of each slot of the engine's set** for `seats` seats (at most [`MOST_SEATS`]) of the model `resident`
/// lays out: the derived values, the seats' stream states, a prompt pass of [`MOST_PROMPT`] rows or a round's segments,
/// a round's DiT and VAE rows, the records, and the reference encoder's one window ([`EncoderWindow`]). The load
/// allocates these, the price counts these.
pub(crate) fn set_bytes(resident: &VoxResident, seats: usize) -> [usize; SLOTS] {
    let dims = &resident.shape;
    let seats = seats.min(MOST_SEATS);
    let lm = dims.base_lm.width;
    let local = dims.dit.width;
    let rows = (seats * 2 * (3 + 2 * dims.patch_frames)).max(MOST_PROMPT);
    let stacks = [&dims.base_lm, &dims.residual_lm, &dims.encoder, &dims.dit];
    let widest = stacks.iter().map(|s| s.width).max().unwrap_or(lm);
    let qkv = stacks
        .iter()
        .map(|s| s.q_width() + 2 * s.kv_width())
        .max()
        .unwrap_or(0);
    let ffn = stacks.iter().map(|s| s.ffn).max().unwrap_or(0);
    let q_width = stacks.iter().map(|s| s.q_width()).max().unwrap_or(0);
    let seg_kv = rows * dims.dit.kv_width().max(dims.encoder.kv_width()) * 2;
    // the VAE's widest stage: frames of a patch times the rates so far, by its channels
    let mut vae_floats = seats * dims.patch_frames * dims.vae.decoder_dim;
    let mut frames = dims.patch_frames;
    let mut channels = dims.vae.decoder_dim;
    for rate in &dims.vae.decoder_rates {
        vae_floats = vae_floats.max(seats * frames * 2 * channels);
        frames *= rate;
        channels /= 2;
        vae_floats = vae_floats.max(seats * frames * channels);
    }
    let encoder = EncoderWindow::of(dims, &resident.planes.reference);
    let activations = encoder.activations * 4;
    [
        0,
        resident.derived.len() * 4,
        state_stride(dims, resident.record_floats) * 4,
        seg_kv * 2,
        // a round's time rows (every seat's every flow step, `local` floats each) and the rest beside them
        seats * flow::MAX_STEPS as usize * local * 4 + RECORDS_BESIDE_TIME_ROWS,
        rows * widest * 4,
        rows * 2 * lm * 2,
        rows * qkv * 4,
        rows * q_width * 2,
        rows * widest * 4,
        rows * 2 * ffn * 4,
        rows * ffn * 2,
        rows * widest * 4,
        rows * widest * 4,
        rows * widest * 2,
        seats * 2 * local * 4,
        seats * dims.patch_frames * local * 4,
        seats * dims.patch_frames * local * 4,
        seats * dims.patch_values() * 4,
        seats * 2 * dims.patch_values() * 4,
        vae_floats * 4,
        vae_floats * 4,
        vae_floats * 4,
        vae_floats * 4,
        seats * dims.patch_samples() * 4,
        seats * 2 * 4,
        rows * lm * 4,
        rows * 2 * lm * 2,
        seats * flow::MAX_STEPS as usize * local * 4,
        16,
        16,
        activations,
        activations,
        activations,
        encoder.gathered * 4,
        encoder.contexts * 4,
        seats * dims.patch_values() * 4,
        seats * 2 * lm * 4,
    ]
}

/// **VoxCPM2's working set on the Apple GPU** beside the model `metadata` describes, for `seats` seats, its weights the
/// manifest's `arena` bytes: the set's step buffers ([`set_bytes`], the derived values apart) as pass scratch, the
/// slots that hold no row as tables, and the derived values the load lays out beside the
/// arena as weights the backend uploads (`device_weight_bytes`), each allocation at `page`'s grain. The seats' keys,
/// values and stream records are records of `P`, priced by the pool.
///
/// # Errors
///
/// Metadata without the VoxCPM2 block or of a shape the engines do not run, or a figure past sixty-four bits.
pub(crate) fn voxcpm2_working_set(
    metadata: &ResidentMetadata,
    arena: u64,
    seats: u64,
    page: u64,
) -> AppleResult<WorkingSetRepr> {
    let past = || AppleRefusal::PlacementUnanswered("a working set past sixty-four bits");
    // the load's own layout over a span of zeros: its derived values' length and its encoder's planes, no weight read
    let resident = VoxResident::of_resident(
        metadata,
        &ZeroWeights,
        &tenta_voxcpm2::served::affine_products()
            .map_err(|refusal| AppleRefusal::ModelManifest(refusal.0))?,
    )
    .map_err(|refusal| AppleRefusal::ModelManifest(refusal.0))?;
    let bytes = set_bytes(
        &resident,
        usize::try_from(seats).map_err(|_| AppleRefusal::OutOfRange)?,
    )
    .map(|bytes| bytes.max(16) as u64);
    // the slots that hold no rows (the arena's placeholder and the two a kernel writes nothing to) are tables
    let holds_no_rows = |slot: usize| matches!(slot, ARENA | NOWHERE_F | NOWHERE_H);
    let of = |rows: bool| -> Vec<u64> {
        bytes
            .iter()
            .enumerate()
            .filter(|(slot, _)| *slot != DERIVED && holds_no_rows(*slot) != rows)
            .map(|(_, bytes)| *bytes)
            .collect()
    };
    let parts = tenta_pool_runtime::WorkingParts {
        tables: of(false),
        pass_scratch: of(true),
        ..tenta_pool_runtime::WorkingParts::default()
    };
    let mut priced = tenta_pool_runtime::price(
        &parts,
        tenta_pool_runtime::Pricing::charge(&crate::placement::ApplePricing::at_page(page)),
    )?;
    // the derived values are a layout of the weights the load builds beside the arena, held for the model's life
    priced.device_weight_bytes = arena
        .checked_add(bytes[DERIVED].next_multiple_of(page.max(1)))
        .ok_or_else(past)?;
    Ok(priced)
}
