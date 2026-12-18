// =============================================================================
// File: price.rs
// Description: What VoxCPM2's engine holds on the card beside P, priced from its resident metadata alone (ADR-0069's
//              one budget, the working-set words): the card's span of step planes and the products laid out again from the other planes, the
//              step buffers of a prompt pass and a round, and the recorded graphs' budget, each buffer at what the card's
//              allocation granule makes of it. The seal's count is held to it on the card.
// Example: let price = VoxPrice::of(&metadata, Some(target), integrated)?;
// =============================================================================

use super::{R, Target, VoxSizes, admitted};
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

/// **The most graphs the engine's recorded graphs number at once**: the default build's, a patch graph at the default
/// flow steps and a walk graph for every round of 1 to `SPEECH_STEP_MAX_ROWS` seats. A card that takes a graph's memory
/// whole whatever its nodes (sm_86, [`graph_budget`]) is held to the count as well as to the nodes, so a schedule whose
/// graphs are smaller than the default's records no more graphs than the build did.
pub(crate) const GRAPHS: usize = 2 * tenta_device::plugin::repr::SPEECH_STEP_MAX_ROWS;
/// What the graphs' price is rounded up to: graphs recorded on fresh memory took whole 2 MiB pieces of it.
const GRAPH_CHUNK_BYTES: u64 = 2 << 20;

/// **A target's graph budget**: the nodes the engine's recorded graphs hold at once (patch and walk graphs together, the
/// least recently replayed dropped before a new one is instantiated, at most [`GRAPHS`] of them) and the card bytes it
/// takes for them, a node's and a graph's. The nodes are the default build's on the target (a patch graph at the default
/// 10 flow steps for every round of 1 to 32 seats and a walk graph for each,
/// `the_graphs_hold_their_budget_across_a_replacement` holds the build's count to it); the largest graph any schedule
/// records (a patch graph of 32 steps, 3,715 nodes and its tail's on the GB10) fits it many times over, so a schedule past
/// the default replaces the default graphs it needs room from, one by one. The default build holds both the nodes and
/// the graphs the budget allows, so what it takes of the card bounds every mix of graphs within both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GraphBudget {
    /// The nodes the recorded graphs hold at once.
    pub nodes: usize,
    /// The card bytes a node is priced at.
    pub node_bytes: u64,
    /// The card bytes a graph is priced at, past its nodes'.
    pub graph_bytes: u64,
}

impl GraphBudget {
    /// The card bytes `graphs` graphs of `nodes` nodes in all are priced at, in whole 2 MiB pieces.
    pub(crate) const fn bytes_of(self, nodes: usize, graphs: usize) -> u64 {
        (nodes as u64 * self.node_bytes + graphs as u64 * self.graph_bytes)
            .div_ceil(GRAPH_CHUNK_BYTES)
            * GRAPH_CHUNK_BYTES
    }

    /// The card bytes the whole budget is priced and charged at: its nodes in [`GRAPHS`] graphs.
    pub(crate) const fn bytes(self) -> u64 {
        self.bytes_of(self.nodes, GRAPHS)
    }
}

/// **The GB10's graph budget** (sm_121a; sm_89 has not been measured and keeps it): 42,020 nodes, as the GB10 counts the
/// default build of either release since the step products' fused epilogues (e4731b3b1; a `Q4_K` plane fuses as a Q8
/// one), a patch graph 947 nodes where the round's DiT rows take no short tail beside the wide tile and 1,055 at 12 to 14
/// seats, and a walk graph 356 at any seat count (29 x 947 + 3 x 1,055 + 32 x 356), each node at 912 B and each graph at
/// 1,362,176 B. Measured on the GB10 on 2026-12-18 (`the_graphs_card_bytes_at_*`, diagnostic, each build alone in its
/// process, twice to the byte): the card's reading over the model's load and the engine's build, less the ledger's count of
/// the build's buffers, was 125,501,440 B for the Q8 release's 64 graphs of 42,020 nodes, and 129,105,920 B for a measuring
/// build of the `Q4_K` release whose passes under 128 rows ran apart, 64 graphs of 46,004 nodes: 3,604,480 B for 3,984
/// nodes, 904.7 B a node, and the rest 1,366,952 B a graph; the Q8 release's 2 graphs of 1,303 nodes at one seat took
/// 3,670,016 B, within a 2 MiB piece of the row. A node is priced at 912 B (rounded up to 16) and a graph at what holds the
/// Q8 build. A build's graphs freed and recorded again in one process reuse the driver's memory, so only a lone build reads
/// its graphs' price.
const GB10_GRAPHS: GraphBudget = GraphBudget {
    nodes: 42_020,
    node_bytes: 912,
    graph_bytes: 1_362_176,
};

/// **The 3090's graph budget** (sm_86): the default build's 41,696 nodes on the 3090 since the step products' fused
/// epilogues (e4731b3b1), each graph at 6,619,136 B whatever its nodes. Measured on the 3090 on 2026-12-18 by the card's
/// free memory over the model's load and the engine's build at 1, 2, 4, 8, 16 and 32 seats, less the ledger's count of
/// the build's buffers: the card took 16.8, 29.4, 54.5, 107.0, 211.8 and 423.6 MB past the count for 2, 4, 8, 16, 32 and
/// 64 graphs, 6.56 to 6.62 MB a graph and 3.7 MB more for the first graphs' pieces of the card; the build before the
/// fusion, 51,680 nodes in the same 64 graphs, took 2 MiB more than its 41,696 nodes do, so a node is priced nothing past
/// its graph's (about 200 B a node, inside the build's figure). A graph is priced at the whole build's fall past the
/// count, 423,624,704 B over its 64 graphs. The modules the build loads took nothing of the card, loaded lazily or eagerly
/// (`code`, `runtime_overhead`'s zero for sm_86).
const SM86_GRAPHS: GraphBudget = GraphBudget {
    nodes: 41_696,
    node_bytes: 0,
    graph_bytes: 6_619_136,
};

/// **The graph budget of a target's build** ([`GraphBudget`]): the 3090's for sm_86 and a card of no known target (the
/// dearer row), the GB10's for sm_121a and sm_89. Both releases record the same graphs (a `Q4_K` plane fuses as a Q8 one).
pub(crate) const fn graph_budget(target: Option<Target>) -> GraphBudget {
    match target {
        Some(Target::Sm86) | None => SM86_GRAPHS,
        Some(Target::Sm89 | Target::Sm121a) => GB10_GRAPHS,
    }
}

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
    /// The recorded graphs' budget ([`graph_budget`]'s row of the target), charged at the build whatever is recorded.
    pub graphs: u64,
}

impl VoxPrice {
    /// The price of the model `metadata` names on a card of `target` (none: the dearest graph row) that shares the host's
    /// memory (`integrated`) or not.
    ///
    /// # Errors
    /// Metadata without the VoxCPM2 block or of a shape the engine does not run, or a figure past this host.
    pub(crate) fn of(
        metadata: &ResidentMetadata,
        target: Option<Target>,
        integrated: bool,
    ) -> R<Self> {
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
            graphs: graph_budget(target).bytes(),
        })
    }
}

/// **The card buffers a plane is laid out in again** beside the span: a half plane in the tile-major product, a `Q8_0`
/// or `Q4_0` plane (a 64-wide in-projection) as the `f32` rows the shared load dequantises it to, an `f32` plane once
/// more (its weight-norm gain folded away, a sample-rate condition's table cut to its bucket, the class row as it is); a
/// Q8 or `Q4_K` step plane, read in the card's span, and the planes the host alone reads (a weight norm's gains, the
/// rotation's factors) none.
fn laid_again_buffers(
    name: &str,
    form: VoxPlaneForm,
    rows: u64,
    cols: u64,
    sr_buckets: u64,
) -> Vec<u64> {
    match form {
        VoxPlaneForm::Q8Step | VoxPlaneForm::Q4kStep | VoxPlaneForm::Affine(_) => Vec::new(),
        VoxPlaneForm::F16 => {
            vec![f16_gemm::f16_tile_major_bytes(rows as usize, cols as usize) as u64]
        }
        VoxPlaneForm::Q8_0 | VoxPlaneForm::Q4_0 => vec![rows * cols * 4],
        // an MLX release's code words, `cols` words a row of the profile's 4-bit codes
        VoxPlaneForm::AffineCodes => {
            vec![rows * cols * u64::from(32 / tenta_execution_artifact::VOX_AFFINE_BITS) * 4]
        }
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
