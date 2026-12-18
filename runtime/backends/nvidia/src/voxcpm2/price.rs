// =============================================================================
// File: price.rs
// Description: What VoxCPM2's engine holds on the card beside P, priced from its resident metadata alone (ADR-0069's
//              one budget, the working-set words): the card's span of step planes and the products laid out again from the other planes, the
//              step buffers of a prompt pass and a round, and the recorded graphs' budget, each buffer at what the card's
//              allocation granule makes of it. The seal's count is held to it on the card.
// Example: let price = VoxPrice::of(&metadata, integrated)?;
// =============================================================================

use super::{R, VoxSizes, admitted};
use crate::emitter::kernels::f16_gemm;
use crate::engine::held::held_bytes;
use tenta_execution_artifact::{ResidentMetadata, VoxPlaneForm};
use tenta_tts::voxcpm2::stream_state::decoder_contexts;
use tenta_voxcpm2::shape::VoxShape;

/// **The most rows of a prompt pass**: a round's DiT rows (32 seats, the CFG pair of an 11-row segment each), so the pass
/// takes no buffer the round does not. A prompt runs whole in a pass where it fits: the step products' wide tile costs a
/// 384-row pass of the base LM what it costs a 128-row one (the GB10, L2 cold: o 59.3 against 59.2 us, down 166.7 against
/// 167.3), and every tile, the norms and the attention answer a row's bits whatever the pass holds.
pub(crate) const PROMPT_CHUNK: usize = 704;

/// **The nodes the engine's recorded graphs hold at once** (patch and walk graphs together, the least recently replayed
/// dropped before a new one is instantiated): the default schedule's graphs the build records, a patch graph at the
/// default 10 flow steps for every round of 1 to 32 seats and a walk graph for each, as the GB10 counts them
/// (`the_graphs_hold_their_budget_across_a_replacement` holds the build's count to this figure): a patch graph is 1,163
/// nodes where the round's DiT rows take no short tail beside the wide tile, 1,271 at 18 to 20 and 30 to 32 seats and
/// 1,379 at 12 to 14 and 24 to 26 seats (the tail's own launches, `wide_before_a_tail`), and a walk graph 452 at any
/// seat count: 20 x 1,163 + 6 x 1,271 + 6 x 1,379 + 32 x 452 = 53,624 (the decoder's twelve narrow units fused,
/// `vox_unit`: three launches a unit where five were). The largest graph any schedule records (a patch graph of 32
/// steps, 3,715 nodes and its tail's) fits it many times over, so a schedule past the default replaces the
/// default graphs it needs room from, one by one.
pub(crate) const GRAPH_NODES: usize = 53_624;
/// **The card bytes a recorded graph's node is priced at**: a served start on the GB10 held 139,124,736 B for the 52,018
/// nodes its build kept (2,674.5 B a node; the `vram_parts` line's holding past every other part), rounded up to 16 B.
/// (A lone first graph takes more a node, 3,865 B: the graphs' first pieces of the card.)
pub(crate) const GRAPH_NODE_BYTES: u64 = 2_688;
/// What the graphs' price is rounded up to: graphs recorded on fresh memory took whole 2 MiB pieces of it.
const GRAPH_CHUNK_BYTES: u64 = 2 << 20;

/// **The card bytes of a VoxCPM2 engine beside P**: its weights (the step planes' span and the products laid out again
/// from the other planes) and
/// its step buffers (a prompt pass of [`PROMPT_CHUNK`] rows, a round of `SPEECH_STEP_MAX_ROWS` seats, the decoder's
/// scratch, the schedules' time rows and the reference encoder's window). Seats' keys, values and stream records are records of P and priced by the pool.
///
/// Each count the build opens is priced as the card takes it ([`held_bytes`]): a buffer of 2 MiB or more its own
/// allocation rounded to the card's granule (2 MiB on a discrete card, 64 KiB on the GB10), the smaller ones end to end
/// in one reservation a count. The counts are the span's, the weights laid again (with the rotation table), the
/// reference encoder's scratch and the round's step buffers. Summed exactly, as before 2026-12-18, the price held the
/// GB10's granules and fell 16.5 MB short of a 3090's (`the_price_holds_the_engines_card_bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VoxPrice {
    pub weights: u64,
    pub steps: u64,
    /// The recorded graphs' budget ([`GRAPH_NODES`] at [`GRAPH_NODE_BYTES`]), charged at the build whatever is recorded.
    pub graphs: u64,
}

impl VoxPrice {
    /// The price of the model `metadata` names on a card that shares the host's memory (`integrated`) or not.
    ///
    /// # Errors
    /// Metadata without the VoxCPM2 block or of a shape the engine does not run, or a figure past this host.
    pub(crate) fn of(metadata: &ResidentMetadata, integrated: bool) -> R<Self> {
        let (shape, planes, span) = admitted(metadata)?;
        let buckets = shape.sr_boundaries.len() as u64 + 1;
        let rope = (shape.max_length * shape.base_lm.head_dim * 4) as u64;
        let laid_again = planes
            .iter()
            .flat_map(|(name, plane)| {
                laid_again_buffers(
                    name,
                    plane.form,
                    plane.rows as u64,
                    plane.cols as u64,
                    buckets,
                )
            })
            .chain([rope]);
        let round = tenta_device::plugin::repr::SPEECH_STEP_MAX_ROWS;
        let reference = shape
            .reference_layout()
            .floats()
            .iter()
            .map(|floats| (floats.max(&1) * 4) as u64)
            .collect::<Vec<_>>();
        let step = scratch_buffers(&shape, PROMPT_CHUNK, round)
            .into_iter()
            .chain(vae_scratch_buffers(&shape, round))
            .chain([shape.time_rows_bytes()])
            .map(|bytes| bytes as u64);
        Ok(Self {
            weights: held_bytes([span.bytes() as u64], integrated)
                + held_bytes(laid_again, integrated),
            steps: held_bytes(reference, integrated) + held_bytes(step, integrated),
            graphs: graph_budget_bytes(),
        })
    }
}

/// The card bytes the engine's graph budget is priced and charged at.
pub(crate) const fn graph_budget_bytes() -> u64 {
    graph_bytes(GRAPH_NODES)
}

/// The card bytes graphs of `nodes` nodes are priced at ([`GRAPH_NODE_BYTES`] a node, whole 2 MiB pieces).
pub(crate) const fn graph_bytes(nodes: usize) -> u64 {
    (nodes as u64 * GRAPH_NODE_BYTES).div_ceil(GRAPH_CHUNK_BYTES) * GRAPH_CHUNK_BYTES
}

/// **The card buffers a plane is laid out in again** beside the span: a half plane in the tile-major product, a `Q8_0`
/// plane (a 64-wide in-projection) as the `f32` rows the shared load dequantises it to, an `f32` plane once more (its
/// weight-norm gain folded away, a sample-rate condition's table cut to its bucket, the class row as it is); a Q8 step
/// plane, read in the card's span, and the planes the host alone reads (a weight norm's gains, the rotation's factors)
/// none.
fn laid_again_buffers(
    name: &str,
    form: VoxPlaneForm,
    rows: u64,
    cols: u64,
    sr_buckets: u64,
) -> Vec<u64> {
    match form {
        VoxPlaneForm::Q8Step => Vec::new(),
        VoxPlaneForm::F16 => {
            vec![f16_gemm::f16_tile_major_bytes(rows as usize, cols as usize) as u64]
        }
        VoxPlaneForm::Q8_0 => vec![rows * cols * 4],
        VoxPlaneForm::F32 => {
            let bytes = rows * cols * 4;
            if name.ends_with(".weight_g") || name.contains("rope_") {
                Vec::new()
            } else if name.contains(".sr_cond.") {
                vec![bytes / sr_buckets.max(1)]
            } else {
                vec![bytes]
            }
        }
    }
}

/// The widest q, k and v rows of any stack.
fn qkv_width(shape: &VoxShape) -> usize {
    [
        &shape.base_lm,
        &shape.residual_lm,
        &shape.dit,
        &shape.encoder,
    ]
    .iter()
    .map(|stack| stack.q_width() + 2 * stack.kv_width())
    .max()
    .unwrap_or(0)
}

/// **The buffers of [`super::VoxModel::scratch`]** for passes of `rows` rows and rounds of `seats` seats, in bytes,
/// buffer by buffer as it allocates them.
pub(crate) fn scratch_buffers(shape: &VoxShape, rows: usize, seats: usize) -> Vec<usize> {
    let rows = rows.max(2 * seats * shape.dit_segment()).max(1);
    let seats = seats.max(1);
    let width = shape
        .base_lm
        .width
        .max(shape.residual_lm.width)
        .max(shape.dit.width);
    let ffn = shape
        .base_lm
        .ffn
        .max(shape.residual_lm.ffn)
        .max(shape.dit.ffn)
        .max(shape.encoder.ffn);
    let (lm, local, patch, frames) = (
        shape.base_lm.width,
        shape.dit.width,
        shape.patch_values(),
        shape.patch_frames,
    );
    [
        (rows * width, 4),
        (rows * ffn.max(width).max(2 * lm), 2),
        (rows * qkv_width(shape), 4),
        (rows * 2 * ffn, 4),
        (rows * width, 4),
        (rows * width, 4),
        (rows * width, 2),
        (rows * 2 * lm, 2),
        (rows * width, 4),
        (rows, 4),
        (rows, 4),
        (seats * lm, 4),
        (seats * lm, 4),
        (seats * lm, 2),
        (seats * lm, 2),
        (seats * local, 4),
        (seats * local, 4),
        (seats * patch, 4),
        (seats * frames * local, 4),
        (seats * patch, 4),
        (seats * patch, 4),
        (seats * frames * local, 4),
        (2 * seats * patch, 4),
        (seats, 4),
        (seats * 32, 4),
        (seats * lm, 4),
    ]
    .iter()
    .map(|(count, bytes)| (*count).max(1) * bytes)
    .collect()
}

/// **The buffers of [`super::VoxModel::vae_scratch`]** for rounds of `seats` seats, in bytes.
pub(crate) fn vae_scratch_buffers(shape: &VoxShape, seats: usize) -> Vec<usize> {
    let seats = seats.max(1);
    let (most, rows) = super::Vae::stage_floats(&shape.vae, shape.patch_frames);
    let contexts = decoder_contexts(&shape.vae);
    let record: usize = contexts.iter().map(|context| context.floats()).sum();
    let tmp = contexts
        .iter()
        .map(|context| context.floats())
        .max()
        .unwrap_or(1);
    [
        seats * record,
        seats * most,
        seats * most,
        seats * most,
        seats * rows,
        seats * tmp,
        seats * shape.patch_frames * shape.vae.samples_per_frame(),
    ]
    .iter()
    .map(|floats| floats.max(&1) * 4)
    .collect()
}
