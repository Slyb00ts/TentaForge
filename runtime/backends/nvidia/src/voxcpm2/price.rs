// =============================================================================
// File: price.rs
// Description: What VoxCPM2's engine holds on the card beside P, priced from its resident metadata alone (ADR-0069's
//              one budget, the working-set words): the card's span of step planes and the products laid out again from the other planes, the
//              step buffers of a prompt pass and a round, and the recorded graphs' budget. The seal's count is held to it
//              on the card.
// Example: let price = VoxPrice::of(&metadata)?;
// =============================================================================

use super::{ArenaPlane, R, VoxDims, invalid};
use crate::emitter::kernels::f16_gemm;
use crate::emitter::kernels::voxcpm2 as vk;
use tenta_execution_artifact::{ResidentMetadata, VoxPlaneForm, vox_planes};
use tenta_tts::voxcpm2::stream_state::decoder_contexts;

/// The rows of a prompt pass.
pub(crate) const PROMPT_CHUNK: usize = 128;

/// **The nodes the engine's recorded graphs hold at once** (patch and walk graphs together, the least recently replayed
/// dropped past it): a patch graph at the default 10 flow steps for every round of 1 to 32 seats and a walk graph for
/// each, as the GB10 counted them (`the_graphs_card_memory`: 1,187 nodes a patch graph at 10 steps and 3,739 at 32,
/// 27 + 116 a step, at any seat count; 452 a walk graph), 32 x (1,187 + 452) = 52,448, rounded up.
pub(crate) const GRAPH_NODES: usize = 53_248;
/// **The card bytes a recorded graph's node is priced at**: the GB10's first patch graph took 4,587,520 B for 1,187 nodes
/// (3,865 B a node; NVML's count of the process, `the_graphs_card_memory`), rounded up to 4 KiB.
pub(crate) const GRAPH_NODE_BYTES: u64 = 4_096;
/// What the graphs' price is rounded up to: graphs recorded on fresh memory took whole 2 MiB pieces of it.
const GRAPH_CHUNK_BYTES: u64 = 2 << 20;

/// **The card bytes of a VoxCPM2 engine beside P**: its weights (the step planes' span and the products laid out again
/// from the other planes) and
/// its step buffers (a prompt pass of [`PROMPT_CHUNK`] rows, a round of `SPEECH_STEP_MAX_ROWS` seats, the decoder's
/// scratch, the schedules' time rows and the reference encoder's window). Seats' keys, values and stream records are records of P and priced by the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VoxPrice {
    pub weights: u64,
    pub steps: u64,
    /// The recorded graphs' budget ([`GRAPH_NODES`] at [`GRAPH_NODE_BYTES`]), charged at the build whatever is recorded.
    pub graphs: u64,
}

impl VoxPrice {
    /// The price of the model `metadata` names.
    ///
    /// # Errors
    /// Metadata without the VoxCPM2 block, or a figure past this host.
    pub(crate) fn of(metadata: &ResidentMetadata) -> R<Self> {
        let block = metadata
            .vox
            .as_ref()
            .ok_or_else(|| invalid("metadata without the VoxCPM2 block"))?;
        let dims = VoxDims::of_block(block, &[])?;
        let span = ArenaPlane::card_span(&ArenaPlane::of_sources(&metadata.sources)?) as u64;
        let laid_again: u64 = vox_planes(metadata)
            .map(|plane| {
                laid_again_bytes(
                    plane.name,
                    plane.form,
                    plane.rows,
                    plane.cols,
                    dims.sr_buckets as u64,
                )
            })
            .sum();
        let rope = (dims.rope_positions * vk::HEAD_WIDTH as usize * 4) as u64;
        let round = tenta_device::plugin::repr::SPEECH_STEP_MAX_ROWS;
        Ok(Self {
            weights: span + laid_again + rope,
            steps: (dims.scratch_bytes(PROMPT_CHUNK, round)
                + dims.vae_scratch_bytes(round)
                + dims.time_rows_bytes()
                + dims
                    .reference_layout()
                    .floats()
                    .iter()
                    .map(|floats| floats.max(&1) * 4)
                    .sum::<usize>()) as u64,
            graphs: graph_budget_bytes(),
        })
    }
}

/// The card bytes the engine's graph budget is priced and charged at.
pub(crate) const fn graph_budget_bytes() -> u64 {
    (GRAPH_NODES as u64 * GRAPH_NODE_BYTES).div_ceil(GRAPH_CHUNK_BYTES) * GRAPH_CHUNK_BYTES
}

/// **The card bytes a plane is laid out in again** beside the span: a half plane in the tile-major product, a `Q8_0`
/// plane as its codes and `f32` scales, an `f32` plane once more (its weight-norm gain folded away, a sample-rate
/// condition's table cut to its bucket, the class row as it is); a Q8 step plane, read in the card's span, and the
/// planes the host alone reads (a weight norm's gains, the rotation's factors) none.
fn laid_again_bytes(name: &str, form: VoxPlaneForm, rows: u64, cols: u64, sr_buckets: u64) -> u64 {
    match form {
        VoxPlaneForm::Q8Step => 0,
        VoxPlaneForm::F16 => f16_gemm::f16_tile_major_bytes(rows as usize, cols as usize) as u64,
        VoxPlaneForm::Q8_0 => rows * cols + rows * cols.div_ceil(32) * 4,
        VoxPlaneForm::F32 => {
            let bytes = rows * cols * 4;
            if name.ends_with(".weight_g") || name.contains("rope_") {
                0
            } else if name.contains(".sr_cond.") {
                bytes / sr_buckets.max(1)
            } else {
                bytes
            }
        }
    }
}

impl VoxDims {
    fn qkv_width(&self) -> usize {
        [&self.base, &self.residual, &self.dit, &self.encoder]
            .iter()
            .map(|stack| (stack.heads + 2 * stack.kv_heads) * vk::HEAD_WIDTH as usize)
            .max()
            .unwrap_or(0)
    }

    /// **The bytes of [`super::VoxModel::scratch`]** for passes of `rows` rows and rounds of `seats` seats, buffer by
    /// buffer as it allocates them.
    pub(crate) fn scratch_bytes(&self, rows: usize, seats: usize) -> usize {
        let rows = rows.max(2 * seats * self.dit_segment()).max(1);
        let seats = seats.max(1);
        let width = self.base.width.max(self.residual.width).max(self.dit.width);
        let ffn = self
            .base
            .ffn
            .max(self.residual.ffn)
            .max(self.dit.ffn)
            .max(self.encoder.ffn);
        let (lm, local, patch, frames) = (
            self.base.width,
            self.dit.width,
            self.patch_values(),
            self.patch_frames,
        );
        [
            (rows * width, 4),
            (rows * ffn.max(width).max(2 * lm), 2),
            (rows * self.qkv_width(), 4),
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
        .sum()
    }

    /// **The bytes of [`super::VoxModel::vae_scratch`]** for rounds of `seats` seats.
    pub(crate) fn vae_scratch_bytes(&self, seats: usize) -> usize {
        let seats = seats.max(1);
        let (most, rows) = super::Vae::stage_floats(&self.vae, self.patch_frames);
        let contexts = decoder_contexts(&self.vae);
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
            seats * self.patch_frames * self.vae.samples_per_frame(),
        ]
        .iter()
        .map(|floats| floats.max(&1) * 4)
        .sum()
    }
}
