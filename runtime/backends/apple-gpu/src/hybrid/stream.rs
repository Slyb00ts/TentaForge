// =============================================================================
// File: hybrid/stream.rs
// Description: The Metal Stream program's pass (schedule class 5, TF-P02-140 phase 3, slice 5): a routed-stream model's
//              layers over the hybrid engine's seats, pool and records, its gated residual, routed block, Gated DeltaNet,
//              sparse attention and n-gram layer dispatched through the kernel set and the program's own kernels.
// Example: engine.step_batch(device, arena, runs, picks) runs `stream_pass` for a routed-stream image.
// =============================================================================

//! **One pass, one command buffer** (flushed as the hybrid's is): the embedding gathered into every branch of the
//! stream, then each layer's n-gram injection (its own layer), the mixer's read, its Gated DeltaNet or its sparse
//! attention, the write and the next read's norm, the feed-forward's read, the routed block and its write, and at the
//! end the final mixer's read and the head. The products are the hybrid's (`encode_product`: the matrix-unit decode
//! kernel for a decode row or a pass of several seats, the prefill product for a prompt chunk), every other dispatch is
//! sized by the pass's rows and the model's shape alone, so a row's bits are the same alone and in a batch of seats.
//!
//! **A seat's state is the hybrid's** (`Seat::Recurrence` a recurrent layer, `Seat::Attention` the paged half pool)
//! with three more places: each attention layer's index lane (a kilobyte a pool block, cut with the caches), its ring
//! (the raw index keys of the seat's open block, a recurrent place) and the n-gram layer's history (the last
//! `(taps - 1) · dilation` rows of the convolution's input, a recurrent place). Rings and history are places of
//! `recurrent`, so a seat's record, its clear and its swap carry them as they carry the delta rule's state.

use super::dflash::DflashDrive;
use super::{
    CAPTURE, FLUSH_LAYERS, FLUSH_MAX_ROWS, HybridEngine, Seat, VerifyBuffers, kept_bound,
    malformed, vector_view,
};
use crate::device::{MetalBatch, MetalBuffer, MetalDevice, MetalView, MetalViewMut};
use crate::engine::{
    ArenaView, LayerSource, PassAnswers, PassOutcome, PickBuffers, encode_picks, format_of, narrow,
    read_answers, stage_picks,
};
use crate::platform::Pick;
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::{
    AttentionShape, BlockFormat, ConvShape, DeltaShape, ElementwiseShape, GateShape, GatherShape,
    GemvShape, KvPaging, KvPlane, L2NormShape, PagedAppendShape, PreworkShape, RmsNormShape,
    RotaryPairing, RotaryShape,
};
use crate::stream_kernels::{LonePlane, StreamKernels};
use crate::stream_pass_shape::{
    MaskedAttentionShape, NgramShape, QSA_LANE_BLOCK_BYTES, QSA_PROJECTED, QSA_RING_VALUES,
    QSA_TURNS, QsaShape, STREAM_ROW_WORDS, StreamRows, StreamSeatRun, qsa_turns,
};
use crate::stream_shape::{ExpertStack, RoutedShape, StreamReadShape};
use crate::stream_side_rows::StreamSideRows;
use tenta_device::plugin::repr::{SideRowKey, StepSideRows};
use tenta_execution_artifact::{ResidentMetadata, StreamFigures, StreamForm};
use tenta_schedule::mixed::MixedPlan;
use tenta_schedule::plane::Plane;
use tenta_schedule::qsa::{INDEX_HEADS, INDEX_WIDTH};
use tenta_schedule::stream::{StreamParts, StreamRead};

/// Bytes of one pool block of an index lane.
pub(crate) const LANE_BLOCK_BYTES: usize = QSA_LANE_BLOCK_BYTES;

/// Bytes of one seat's ring of one attention layer.
pub(crate) const RING_BYTES: usize = QSA_RING_VALUES * 4;

/// **Bytes of an index lane over `paging`'s blocks** (a word at the least, the allocator's floor).
pub(crate) fn lane_bytes(paging: KvPaging) -> usize {
    (paging.blocks() as usize * LANE_BLOCK_BYTES).max(4)
}

/// **Why the program's seats and prefixes give no image** (groups 16's park, 30, 43 and 44): an image carries a seat's
/// key/value blocks and recurrent page, not the pool's QSA index lanes, so an imported seat would read stale lanes. Each
/// road answers its miss (no image, nothing moved); the prefix cache keeps its handles on the device.
pub(crate) const STREAM_IMAGES_NOT_CARRIED: &str = "the Metal Stream program's seat and prefix images do not carry its \
     QSA index lanes yet";

/// **The refusal of a road the Stream program does not run yet**, by name.
fn not_run(what: &str) -> AppleRefusal {
    AppleRefusal::NotComputed(format!("the Metal Stream program does not run {what} yet"))
}

/// **Where the program's places stand among the seat's buffers.**
#[derive(Debug, Default)]
pub(crate) struct StreamPlaces {
    /// Each attention layer's index lane, in layer order (pool-wide buffers).
    pub(crate) lanes: Vec<usize>,
    /// Each attention layer's ring, in layer order (recurrent places).
    pub(crate) rings: Vec<usize>,
    /// The n-gram layer's history (a recurrent place).
    pub(crate) history: Option<usize>,
}

/// **One run of a prompt pass a cut left** (ABI 80; a packed pass's, ABI 82): its seat, its first position, its tokens
/// and its pick, and what the seat held when the pass stopped (its block table row: a word that moved a block gives the
/// cut up).
pub(crate) struct CutRun {
    seat: usize,
    first: usize,
    tokens: Vec<u32>,
    pick: Pick,
    blocks: Vec<u8>,
}

/// **A prompt pass a cut left at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its
/// layers; a packed pass of several seats' chunks, ABI 82, the amendment of 2026-12-11): the call it goes on with (its
/// runs, in call order), the layer it goes on from, and the stream's rows and their next norm the layers before it left
/// (`STREAM` and `NORMED`, which the passes between its segments write over). The records it walks are
/// [`MetalStream::walked`], one a run: no seat's own record is written before the pass's last segment.
pub(crate) struct PassCut {
    runs: Vec<CutRun>,
    next: usize,
    kept: Vec<MetalBuffer>,
    /// The drafter's taps its segments captured ([`MetalStream::cut_capture`]), where a drafter follows the pass.
    capture: Option<MetalBuffer>,
}

/// **The layers the next pass runs** (ABI 80): set by `step_from` for a pass it cuts, taken by the pass whatever it
/// answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutSegment {
    pub(crate) from: usize,
    pub(crate) to: usize,
}

/// **The rows a Stream pass answers** ([`HybridEngine::stream_pass`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassAnswered {
    /// The last row of the single run.
    Last,
    /// Every row, in run then token order.
    All,
    /// **A packed prompt pass's** ([`HybridEngine::step_prompts`]): the last row of each run whose pick is not
    /// [`Pick::Nothing`], in run order; a run that decides nothing answers nothing.
    EachRun,
}

/// **The most runs a packed prompt pass carries** ([`HybridEngine::step_prompts`]): the device picks it can stage at
/// any seat count (`placement::pick_rows_capacity`'s floor), each run answering at most one row.
pub(crate) const PACKED_PROMPT_RUNS_MOST: usize =
    tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS as usize;

/// **The passes a prompt of `tokens` rows is cut in**: passes of `chunk` rows, or (`wide`, a word wider than `chunk`)
/// passes of the wide word over all but a short tail, the tail of the `chunk` grid under the prompt product's floor
/// (`kernels::MPP_MIN_TOKENS` rows: such a pass takes the decode tile for its dense products) kept a pass of its own,
/// so every row takes the products its passes of `chunk` give it. Empty for a `chunk` of zero.
pub(crate) fn prompt_pass_lengths(tokens: usize, chunk: usize, wide: Option<usize>) -> Vec<usize> {
    if chunk == 0 {
        return Vec::new();
    }
    let step = wide.filter(|wide| *wide > chunk).unwrap_or(chunk);
    let tail = tokens % chunk;
    let short = if step > chunk && tail > 0 && tail < crate::kernels::MPP_MIN_TOKENS as usize {
        tail
    } else {
        0
    };
    let body = tokens - short;
    let mut passes: Vec<usize> = (0..body)
        .step_by(step)
        .map(|at| step.min(body - at))
        .collect();
    if short > 0 {
        passes.push(short);
    }
    passes
}

/// **The Metal Stream program**: its kernels, the plan's stream part, its places, the host's staged side rows, each
/// attention layer's index plane (its query heads' and its raw key's planes read as one product) and its own scratch.
pub(crate) struct MetalStream {
    kernels: StreamKernels,
    parts: StreamParts,
    figures: StreamFigures,
    form: StreamForm,
    pub(super) places: StreamPlaces,
    /// **Whether the plan's metadata runs the bf16 activation road** ([`bf16_road_serves`], read once at the cut).
    pub(super) bf16_serves: bool,
    side: StreamSideRows,
    index_planes: Vec<Option<Plane>>,
    scratch: crate::pass_scratch::PassScratch,
    /// **The cut budget of the prompt word being run** (ABI 80): set by the plugin around a lone prompt chunk's
    /// `prefill_rows`, `None` otherwise.
    budget: Option<std::time::Duration>,
    /// **The layers the next pass runs** ([`CutSegment`]), `None` every layer.
    segment_next: Option<CutSegment>,
    /// **The prompt pass a cut left** ([`PassCut`]), given up by any other pass naming its seat, by another cut's first
    /// segment and by every word that moves the seat ([`HybridEngine::drop_cut_of`]).
    pass_cut: Option<PassCut>,
    /// **The two buffers a cut's kept rows trade places with**: `STREAM`'s and `NORMED`'s width at the widest pass, held
    /// here while no cut is held (a held cut keeps the scratch's own two and the scratch these), so no pass between two
    /// segments writes over the kept rows and none allocates.
    cut_spares: Vec<MetalBuffer>,
    /// **The records a cut prompt pass walks** in place of its seats' own (ABI 80; one a run of a packed pass, ABI 82):
    /// each one buffer a recurrent place, as wide as a seat's, [`crate::stream_program::cut_walked_records`] of them. Its
    /// first segment copies each run's seat's places in, every segment reads and writes them in the run's slots, and its
    /// last copies them back over the seats' own, so a cut given up has nothing to give back.
    walked: Vec<Vec<MetalBuffer>>,
    /// **One layer's time on the last cut segment, and the rows of its pass**: how many layers the next segment runs
    /// within its budget, a pass of other rows priced in proportion.
    cut_layer_time: Option<(std::time::Duration, usize)>,
    /// **The drafter's capture a cut prompt pass writes its taps into** (ABI 80, a DFlash drafter attached): the passes
    /// run between its segments capture into the engine's own capture or the drafter's stash and leave this one alone,
    /// and the pass's last segment copies it into the engine's capture, so the drafter follows the cut pass with the
    /// taps an uncut pass captures. Cut at the first cut pass that follows a drafter (a chunk's rows of every tap,
    /// priced with the drafter), held by [`PassCut::capture`] between segments.
    cut_capture: Option<MetalBuffer>,
    /// Tests: the segments the cut passes ran.
    #[cfg(test)]
    pub(crate) segments_run: usize,
    /// Tests: the layer a pass stops before, its stream left in the scratch's `STREAM` role (a layer-by-layer check).
    #[cfg(test)]
    pub(crate) cut_before: Option<usize>,
    /// Tests: whether the pass stopped at `cut_before` ran the bf16 road, its `STREAM` role then bf16 words.
    #[cfg(test)]
    pub(crate) cut_bf16: std::cell::Cell<bool>,
    /// Tests: the layers every cut segment runs, in place of what its budget fits.
    #[cfg(test)]
    pub(crate) segment_layers: Option<usize>,
}

/// **The index product of one layer**: the query plane and the key plane read as one plane of
/// `(heads + 1) · width` rows, which they are where the key's rows follow the query's in the arena in one layout.
fn index_plane(query: Plane, key: Plane, columns: usize) -> AppleResult<Plane> {
    let query_rows = INDEX_HEADS * INDEX_WIDTH;
    let follows = key.offset == query.offset + query.bytes as u64
        && key.kind == query.kind
        && key.columns == columns
        && query.columns == columns
        && key.block_bytes == query.block_bytes
        && key.group_shift == query.group_shift
        && query.rows == query_rows
        && key.rows == INDEX_WIDTH
        && query_rows.is_multiple_of(1 << query.group_shift)
        && query.tensor_scale.to_bits() == 1.0_f32.to_bits()
        && key.tensor_scale.to_bits() == 1.0_f32.to_bits();
    if !follows {
        return Err(not_run(
            "an indexer whose key plane does not follow its query plane in one layout",
        ));
    }
    Ok(Plane {
        rows: QSA_PROJECTED,
        groups: QSA_PROJECTED.div_ceil(32),
        bytes: query.bytes + key.bytes,
        ..query
    })
}

/// **A read's `up` product shape on the bf16 road**: an MLX affine plane with no tensor scale, as a product of `tokens`
/// rows.
fn bf16_up_shape_of(
    plane: Plane,
    rows: usize,
    tokens: u32,
) -> AppleResult<crate::shape::GemmShape> {
    let format = format_of(plane.kind)?;
    let columns = narrow(plane.columns, "plane columns")?;
    if plane.kind == tenta_schedule::plane::Kind::Mxfp4
        || plane.tensor_scale.to_bits() != 1.0_f32.to_bits()
    {
        return Err(malformed(
            "a bf16 read's `up` plane is no affine plane".to_owned(),
        ));
    }
    Ok(
        crate::shape::GemmShape::new(format, tokens, narrow(rows, "plane rows")?, columns)?
            .with_group_shift(plane.group_shift)?,
    )
}

/// **Whether a routed-stream plan's metadata runs the bf16 activation road** (ADR-0050 amendment of 2026-12-13), on any
/// device with matrix units: an MLX affine embedding table, Gated DeltaNet heads of 128, a router of whole 64-wide tiles of
/// experts and columns, every dense product of a pass an affine matrix-unit product (no tensor scale) whose every read
/// folds its block input into its `up` product, every routed layer's experts MLX affine stacks its prompt tiles read (the
/// gate paired with the up), and an indexer whose key plane follows its query plane. **The one rule** the load decides
/// the road and the seats' `f32` recurrent state by (`LoadPrecision::decide_stream_road`, before anything is priced or
/// cut) and the engine's passes read (`HybridEngine::bf16_road`): a model it refuses keeps the half state, and its
/// preferred road is answered not computed, a required one refused by name. A pure function of the plan.
pub(crate) fn bf16_road_serves(plan: &MixedPlan) -> bool {
    bf16_road_serves_of(plan).unwrap_or(false)
}

fn bf16_road_serves_of(plan: &MixedPlan) -> AppleResult<bool> {
    let Some(parts) = plan.stream.as_deref() else {
        return Ok(false);
    };
    let f = parts.figures;
    if !matches!(format_of(plan.embedding_kind), Ok(BlockFormat::Affine(_))) || f.state != 128 {
        return Ok(false);
    }
    let size = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
    let (hidden, branches, rank) = (size(f.hidden)?, size(f.branches)?, size(f.rank)?);
    // the router's logits on the matrix units (`nax_route_logits_bf16`): whole tiles of experts and columns
    if !crate::stream_shape::router_tiles_serve(size(f.experts)?, hidden) {
        return Ok(false);
    }
    let rows = crate::kernels::MPP_MIN_TOKENS as usize;
    let epsilon = plan.shape.epsilon;
    let read_shape = StreamReadShape::new(rows, hidden, branches, rank, branches, epsilon)?;
    let final_shape = StreamReadShape::new(rows, hidden, branches, rank, 0, epsilon)?;
    let serves = |plane: Plane| {
        plane.tensor_scale.to_bits() == 1.0_f32.to_bits()
            && plane.kind != tenta_schedule::plane::Kind::Mxfp4
            && format_of(plane.kind).is_ok_and(|format| {
                matches!(format, BlockFormat::Affine(_))
                    && u32::try_from(plane.columns)
                        .is_ok_and(|columns| crate::kernels::mpp_format_serves(format, columns))
            })
    };
    let mut reads = Vec::new();
    for layer in &parts.layers {
        reads.push((layer.attn, read_shape));
        reads.push((layer.ffn, read_shape));
    }
    reads.push((parts.final_mix, final_shape));
    for (read, shape) in reads {
        let folds = bf16_up_shape_of(read.up, hidden * branches, rows as u32)
            .is_ok_and(|up| crate::kernels::bf16_mix_read_serves(up, shape));
        if !serves(read.down_inject) || !folds {
            return Ok(false);
        }
    }
    let mut planes = vec![parts.ngram.key, parts.ngram.value];
    for (layer, stream_layer) in plan.layers.iter().zip(&parts.layers) {
        // the routed block's prompt tiles read the bf16 block input (`prompt_tiles`): MLX affine stacks, the gate paired
        // with the up
        let stack = |plane: Plane| {
            format_of(plane.kind)
                .ok()
                .and_then(|format| ExpertStack::of(&plane, format).ok())
        };
        let affine_experts = layer.routed.is_some()
            && match (
                stack(layer.ffn_gate),
                stack(layer.ffn_up),
                stack(layer.ffn_down),
            ) {
                (Some(gate), Some(up), Some(down)) => {
                    gate.is_affine() && gate.pairs_with(up) && down.is_affine()
                }
                _ => false,
            };
        if !affine_experts {
            return Ok(false);
        }
        planes.extend(
            [
                layer.qkv,
                layer.gate,
                layer.alpha,
                layer.beta,
                layer.ssm_out,
                layer.query,
                layer.key,
                layer.value,
                layer.output,
            ]
            .into_iter()
            .flatten(),
        );
        planes.extend(stream_layer.shared);
        if let Some(index) = stream_layer.index {
            planes.push(index_plane(index.query, index.key, hidden)?);
        }
    }
    Ok(planes.into_iter().all(serves))
}

impl MetalStream {
    pub(super) fn new(
        device: &MetalDevice,
        metadata: &ResidentMetadata,
        plan: &MixedPlan,
        figures: StreamFigures,
        form: StreamForm,
        places: StreamPlaces,
    ) -> AppleResult<Self> {
        let parts =
            plan.stream.as_deref().cloned().ok_or_else(|| {
                malformed("the routed-stream plan carries no stream part".to_owned())
            })?;
        let table = metadata
            .routed_stream
            .as_ref()
            .and_then(tenta_execution_artifact::StreamMetadata::table_tensor)
            .ok_or_else(|| not_run("an n-gram table that is not one stored tensor"))?;
        let side = StreamSideRows::new(
            table.encoding,
            narrow(figures.table_heads as usize, "n-gram heads")?,
            usize::try_from(figures.table_width).map_err(|_| AppleRefusal::OutOfRange)?,
        )?;
        let hidden = usize::try_from(figures.hidden).map_err(|_| AppleRefusal::OutOfRange)?;
        let index_planes = parts
            .layers
            .iter()
            .map(|layer| {
                layer
                    .index
                    .map(|index| index_plane(index.query, index.key, hidden))
                    .transpose()
            })
            .collect::<AppleResult<Vec<_>>>()?;
        for layer in &plan.layers {
            let routed = layer.routed.ok_or_else(|| {
                malformed("a routed-stream layer with no routed block".to_owned())
            })?;
            if !routed.normalise || routed.scale.to_bits() != 1.0_f32.to_bits() {
                return Err(not_run(
                    "a router whose weights are not renormalised or are scaled",
                ));
            }
        }
        if figures.index_heads as usize != INDEX_HEADS
            || figures.index_width as usize != INDEX_WIDTH
        {
            return Err(not_run(
                "an indexer of another shape than four heads of 128",
            ));
        }
        if places.lanes.len() != parts.layers.iter().filter(|l| l.index.is_some()).count()
            || places.history.is_none()
        {
            return Err(malformed(
                "the Stream program's places disagree with its plan".to_owned(),
            ));
        }
        Ok(Self {
            kernels: StreamKernels::compile(device)?,
            parts,
            figures,
            form,
            places,
            bf16_serves: bf16_road_serves(plan),
            side,
            index_planes,
            scratch: crate::pass_scratch::PassScratch::new(ROLES),
            budget: None,
            segment_next: None,
            pass_cut: None,
            cut_spares: Vec::new(),
            walked: Vec::new(),
            cut_layer_time: None,
            cut_capture: None,
            #[cfg(test)]
            segments_run: 0,
            #[cfg(test)]
            cut_before: None,
            #[cfg(test)]
            cut_bf16: std::cell::Cell::new(false),
            #[cfg(test)]
            segment_layers: None,
        })
    }

    /// **Cuts the pass's kept scratch** at the widest pass an engine of prompt passes of at most `chunk` rows over a
    /// window of `window` positions runs (`stream_program::stream_pass_scratch_buffers`, what the working set prices),
    /// so a pass within it allocates nothing.
    pub(crate) fn cut_scratch(
        &mut self,
        device: &MetalDevice,
        rotary_dim: usize,
        chunk: u64,
        window: u64,
    ) -> AppleResult<()> {
        let sizes = crate::stream_program::stream_pass_scratch(
            &self.figures,
            rotary_dim,
            crate::stream_program::StreamPassNeed::widest(chunk, window)?,
        )?;
        self.scratch.cut(
            device,
            sizes
                .iter()
                .enumerate()
                .map(|(role, bytes)| (role, *bytes as u64)),
        )?;
        // (ABI 80) the two spares a cut's kept rows trade places with, at the kept `STREAM` and `NORMED` widths
        self.drop_cut();
        self.cut_spares.clear();
        for role in [STREAM, NORMED] {
            self.cut_spares.push(device.allocate(sizes[role].max(4))?);
        }
        Ok(())
    }

    /// **Cuts the records a prompt pass cut at a layer's end walks** (ABI 80, ABI 82, [`Self::walked`]): `records` of
    /// them, each at the widths of `places` (the seat's recurrent places), what the working set prices beside the pass
    /// scratch and the cut's spare rows ([`Self::cut_scratch`], `stream_program::stream_held`).
    pub(crate) fn cut_walked_record(
        &mut self,
        device: &MetalDevice,
        places: &[usize],
        records: usize,
    ) -> AppleResult<()> {
        self.drop_cut();
        self.walked.clear();
        for _ in 0..records {
            let record = places
                .iter()
                .map(|bytes| device.allocate((*bytes).max(4)))
                .collect::<Result<Vec<_>, _>>()?;
            self.walked.push(record);
        }
        Ok(())
    }

    /// **Gives up the cut held**: its kept rows go back among the spares, its drafter's taps to their buffer.
    fn drop_cut(&mut self) {
        if let Some(cut) = self.pass_cut.take() {
            self.cut_spares.extend(cut.kept);
            if cut.capture.is_some() {
                self.cut_capture = cut.capture;
            }
        }
    }

    /// **The bytes a replay row takes in each of the program's own buffers of a Replay record**, past the recurrent
    /// layers' (`HybridEngine::replay_row_bytes`): each attention layer's projected index row (`QSA_PROJECTED` floats,
    /// whose raw key its ring keeps), then the n-gram layer's normed row (its history's row, `hidden · branches` floats).
    pub(super) fn replay_row_bytes(&self) -> Vec<usize> {
        let width = (self.figures.hidden * self.figures.branches) as usize * 4;
        std::iter::repeat_n(QSA_PROJECTED * 4, self.places.rings.len())
            .chain(std::iter::once(width))
            .collect()
    }

    /// Tests: the bytes the pass's kept scratch holds, in whole pages as Metal allocates them, and what a cut keeps.
    #[cfg(test)]
    pub(crate) fn scratch_bytes(&self) -> usize {
        self.scratch.kept_bytes()
            + self
                .cut_spares
                .iter()
                .chain(self.walked.iter().flatten())
                .chain(self.pass_cut.iter().flat_map(|cut| &cut.kept))
                .map(MetalBuffer::allocated_bytes)
                .sum::<usize>()
    }

    /// **Keeps `rows` for the next step word** (group 50 `StepSideRows`).
    pub(crate) fn stage_side_rows(&mut self, rows: StepSideRows) -> AppleResult<()> {
        self.side.stage(rows)
    }

    /// The stream's branches (a row's tokens are its token once a branch).
    pub(crate) fn branches(&self) -> AppleResult<usize> {
        usize::try_from(self.figures.branches).map_err(|_| AppleRefusal::OutOfRange)
    }

    /// Values a step row's decoded side rows take.
    pub(crate) const fn side_values(&self) -> usize {
        self.side.values()
    }

    /// **The rows staged behind a chained round decoded** (ABI 79, [`StreamSideRows::decode_behind`]).
    pub(crate) fn decode_side_rows(
        &self,
        rows: &StepSideRows,
        keys: &[Option<SideRowKey>],
        into: &mut [f32],
    ) -> AppleResult<()> {
        self.side.decode_behind(rows, keys, into)
    }

    /// The pass's scratch holds what it lets go of while a chained round is on the device (`hold`), or lets it go.
    pub(crate) fn hold_dropped(&mut self, hold: bool) {
        self.scratch.hold_dropped(hold);
    }
}

use crate::stream_program::pass_role::*;

/// **A chained round's wait let go where its pass stops before it is left on the device** (ABI 79): dropped armed, it
/// signals the wait, so a batch dropped on a refusal never waits for rows no host will stage.
struct LetGo<'a>(Option<&'a crate::engine::BehindWait>);

impl Drop for LetGo<'_> {
    fn drop(&mut self) {
        if let Some(wait) = self.0 {
            wait.cancel();
        }
    }
}

/// What each run of the pass is.
struct RunInfo {
    seat: usize,
    first: usize,
    count: usize,
    offset: usize,
    extra_at: Option<usize>,
    /// Where a checkpointing run's checkpoint sits in the set, and its first row among the call's replay rows.
    verify_at: Option<usize>,
    save_at: Option<usize>,
    /// The run alone, as the program's per-seat kernels read it (its record and table word zero: the seat's own ring,
    /// history and table row are bound to it).
    rows: StreamRows,
    /// Where its score and mask rows start (bytes) and its indexer's strides.
    scores_at: usize,
    mask_at: usize,
    qsa: QsaShape,
}

/// **Whether a run's index scores are read**: `stream_qsa_select_u32` reads a row's scores only where the row selects
/// among its blocks (`tenta_schedule::qsa::selects`: more complete blocks than the budget); a row at or before
/// `DENSE_LAST_POSITION` attends every block without them. A run's last row is its furthest, so a run none of whose rows
/// selects is given no scores launch (every other launch and word kept), and a pass of several runs launches them where
/// any run is scored. `a_pass_left_unscored_where_no_row_selects_keeps_every_mask` holds the rule across the boundary.
pub(crate) fn index_scored_rows(first: usize, count: usize) -> bool {
    count > 0 && tenta_schedule::qsa::selects(first + count - 1)
}

/// **Whether a pass's index scores are launched**: where any of its runs (`(first, count)` each) is scored
/// ([`index_scored_rows`]). The one predicate of a pass, the several-seat road's and its test's.
pub(crate) fn index_scored_pass(runs: impl IntoIterator<Item = (usize, usize)>) -> bool {
    runs.into_iter()
        .any(|(first, count)| index_scored_rows(first, count))
}

fn index_scored(info: &RunInfo) -> bool {
    index_scored_rows(info.first, info.count)
}

fn words_of(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn floats_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[cfg(test)]
impl HybridEngine {
    /// Tests: the layer the next passes stop before ([`MetalStream::cut_before`]).
    pub(crate) fn cut_stream_before(&mut self, layer: Option<usize>) {
        if let Some(program) = self.program.as_deref_mut() {
            program.cut_before = layer;
        }
    }

    /// Tests: the last pass's stream (`[rows][branches · hidden]`), as the scratch kept it.
    pub(crate) fn last_stream(&self, rows: usize, width: usize) -> Vec<f32> {
        let values = rows * width;
        let program = self.program.as_deref();
        if program.is_some_and(|program| program.cut_bf16.get()) {
            // the bf16 road's stream: each word widened, as every kernel reads it
            return program
                .and_then(|program| program.scratch.kept(STREAM))
                .map(|buffer| {
                    buffer.as_bytes()[..values * 2]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|word| f32::from_bits(u32::from(u16::from_le_bytes(*word)) << 16))
                        .collect()
                })
                .unwrap_or_default();
        }
        self.kept_floats(STREAM, values)
    }

    /// Tests: the last pass's last routed layer's expert choices (`[rows][top_k]`).
    pub(crate) fn last_routes(&self, values: usize) -> Vec<u32> {
        self.kept_floats(IDS, values)
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    fn kept_floats(&self, role: usize, values: usize) -> Vec<f32> {
        self.program
            .as_deref()
            .and_then(|program| program.scratch.kept(role))
            .map(|buffer| {
                buffer.as_bytes()[..values * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect()
            })
            .unwrap_or_default()
    }
}

impl HybridEngine {
    /// **Keeps the host's side rows for the next step word** (group 50), refused for an engine with no Stream program.
    pub(crate) fn stage_side_rows(&mut self, rows: StepSideRows) -> AppleResult<()> {
        self.program
            .as_deref_mut()
            .ok_or_else(|| {
                AppleRefusal::NotComputed(
                    "side rows staged for a model whose steps read none".to_owned(),
                )
            })?
            .stage_side_rows(rows)
    }

    /// **Sets the cut budget of the prompt word about to run** (ABI 80), `None` after it; an engine with no Stream
    /// program runs every pass whole.
    pub(crate) fn set_prompt_cut(&mut self, budget: Option<std::time::Duration>) {
        if let Some(program) = self.program.as_deref_mut() {
            program.budget = budget;
        }
    }

    /// **Gives up the prompt pass a cut left on `seat`** (ABI 80; on any run's seat of a packed pass, ABI 82): a word
    /// moved the seat, so the call's next prompt pass runs from the first layer. Nothing is given back: the cut pass
    /// walked a copy of each run's seat's record.
    pub(crate) fn drop_cut_of(&mut self, seat: usize) {
        if let Some(program) = self.program.as_deref_mut()
            && program
                .pass_cut
                .as_ref()
                .is_some_and(|cut| cut.runs.iter().any(|run| run.seat == seat))
        {
            program.drop_cut();
        }
    }

    /// Tests: the layers every cut segment runs from now on (`None`: what its budget fits).
    #[cfg(test)]
    pub(crate) fn set_cut_segment_layers(&mut self, layers: Option<usize>) {
        if let Some(program) = self.program.as_deref_mut() {
            program.segment_layers = layers;
        }
    }

    /// Tests: the segments the cut passes ran so far.
    #[cfg(test)]
    pub(crate) fn cut_segments_run(&self) -> usize {
        self.program
            .as_deref()
            .map_or(0, |program| program.segments_run)
    }

    /// Tests: whether a cut is held.
    #[cfg(test)]
    pub(crate) fn holds_a_cut(&self) -> bool {
        self.program
            .as_deref()
            .is_some_and(|program| program.pass_cut.is_some())
    }

    /// **Whether the Stream program cuts a prompt pass of `seat`** (ABI 80; a run of a packed pass, ABI 82): whole on the
    /// device (no streamed weights, no disk tier), no MTP head, DSpine drafter or feature dump following its passes (a
    /// DFlash drafter's taps go to the cut's own capture, landed at its last segment, TF-P02-140), the cut's spare rows
    /// and walked records cut ([`MetalStream::cut_walked_record`]), each recurrent place of the seat as wide as its walked
    /// buffer and a whole number of the copy's four words, and no test's layer instrument.
    fn cuts_prompt_passes(&self, seat: usize) -> bool {
        // (the seat is brought in before its pass: its places are as wide as the active set's)
        let Some(program) = self.program.as_deref() else {
            return false;
        };
        #[cfg(test)]
        if program.cut_before.is_some() {
            return false;
        }
        self.pool.admit(seat).is_ok()
            && self.stream.is_none()
            && self.stream_window.is_none()
            && self.mtp.is_none()
            && self.dspine.is_none()
            && self.dump.is_none()
            && program.cut_spares.len() + program.pass_cut.as_ref().map_or(0, |cut| cut.kept.len())
                == 2
            && !program.walked.is_empty()
            && program.walked.iter().all(|record| {
                record.len() == self.recurrent.len()
                    && self
                        .recurrent
                        .iter()
                        .zip(record)
                        .all(|(place, walked)| {
                            self.seat.get(*place).is_some_and(|own| {
                                own.byte_len() == walked.byte_len()
                                    && own.byte_len().is_multiple_of(16)
                            })
                        })
            })
            // a DFlash drafter's cut capture is held, as wide as the live one (else the pass runs whole, never refused)
            && (self.dflash.is_none()
                || program
                    .cut_capture
                    .as_ref()
                    .or_else(|| program.pass_cut.as_ref().and_then(|cut| cut.capture.as_ref()))
                    .is_some_and(|own| own.byte_len() as u64 >= self.capture_kept))
    }

    /// **The layers a prompt pass of `runs` (`(seat, first, tokens, pick)` a run) runs before its cut** (ABI 80: a lone
    /// prompt pass of one run; ABI 82: a packed pass of several seats' chunks): where the word carries a budget and the
    /// program cuts every run's seat's pass ([`Self::cuts_prompt_passes`]), each run one pass of at most `chunk` rows, no
    /// image rows, no more runs than the records it walks: the layers from where a cut of the same call (the same runs in
    /// the same order, over the same blocks) left it (else the first) that fit the budget by the last cut's layer time,
    /// priced at this pass's rows (an eighth of them before one was seen), at least one. `None` runs every layer, as
    /// before. Read before any seat moves (its blocks are compared before any is mapped).
    pub(super) fn cut_segment_of(
        &self,
        runs: &[(usize, usize, &[u32], Pick)],
        chunk: usize,
    ) -> Option<CutSegment> {
        let program = self.program.as_deref()?;
        let budget = program.budget?;
        if runs.is_empty()
            || runs.len() > program.walked.len()
            || runs.iter().any(|&(seat, _, tokens, _)| {
                tokens.is_empty() || tokens.len() > chunk || !self.cuts_prompt_passes(seat)
            })
        {
            return None;
        }
        let layers = self.plan.layers.len();
        let rows: usize = runs.iter().map(|run| run.2.len()).sum();
        let from =
            match &program.pass_cut {
                Some(cut)
                    if cut.runs.len() == runs.len()
                        && cut.runs.iter().zip(runs).all(
                            |(held, &(seat, first, tokens, pick))| {
                                held.seat == seat
                                    && held.first == first
                                    && self.pool.held(seat) == first
                                    && held.tokens == tokens
                                    && held.pick == pick
                                    && self
                                        .pool
                                        .row(seat)
                                        .is_ok_and(|row| row.as_bytes() == held.blocks.as_slice())
                            },
                        ) =>
                {
                    cut.next
                }
                _ => 0,
            };
        let fit = program
            .cut_layer_time
            .map_or(layers / 8, |(layer, at_rows)| {
                // a layer of this pass, priced from the last cut's layer at its rows
                let layer = layer.as_nanos() * rows as u128 / at_rows.max(1) as u128;
                usize::try_from(budget.as_nanos() / layer.max(1)).unwrap_or(layers)
            });
        #[cfg(test)]
        let fit = program.segment_layers.unwrap_or(fit);
        let to = from.saturating_add(fit.max(1)).min(layers);
        (from > 0 || to < layers).then_some(CutSegment { from, to })
    }

    /// **Sets the layers the next pass runs** (ABI 80), taken by that pass.
    pub(super) fn set_segment_next(&mut self, segment: Option<CutSegment>) {
        if let Some(program) = self.program.as_deref_mut() {
            program.segment_next = segment;
        }
    }

    /// **Sets the Stream program's wide word** (`prompt-pass` `parameters[2]`) before the scratch is cut
    /// ([`HybridEngine::cut_pass_scratch`] cuts it there): a word of [`crate::stream_program::STREAM_WIDE_PASS_WORDS`] on
    /// an engine of the program, or `None`; anything else refused by name.
    pub(crate) fn set_wide_pass(&mut self, rows: Option<u64>) -> AppleResult<()> {
        if let Some(rows) = rows
            && (self.program.is_none()
                || !crate::stream_program::STREAM_WIDE_PASS_WORDS.contains(&rows))
        {
            return Err(AppleRefusal::PrecisionRefused(format!(
                "a seat's widest prompt word of {rows} rows: only the Metal Stream program runs one, of {:?}",
                crate::stream_program::STREAM_WIDE_PASS_WORDS
            )));
        }
        self.wide_pass = rows;
        Ok(())
    }

    /// **Whether the Stream program runs prompt passes past one seat's chunk**: whole on the device (no streamed
    /// weights, no disk-tier window) and no MTP head, DSpine drafter or feature dump following its passes (each follows a
    /// pass of one seat's chunk). A DFlash drafter follows a wide or packed pass (TF-P02-140): its taps are captured in
    /// the pass, at the wide word's rows (`drafter_capture_rows`), and its follow walks them in windows of the prompt
    /// pass's rows.
    ///
    /// Of the others only the feature dump (a diagnostic) can stand on a Stream program engine: its load refuses
    /// streamed weights (`STREAMED_STREAM_PROGRAM`), and its engine refuses the key/value disk tier and every drafter but
    /// a DFlash one by name ([`Self::refuse_for_stream`]); the checks stay so a road that lifts a refusal cannot run wide
    /// unseen.
    fn runs_wide_prompts(&self) -> bool {
        self.program.is_some()
            && self.stream.is_none()
            && self.stream_window.is_none()
            && self.mtp.is_none()
            && self.dspine.is_none()
            && self.dump.is_none()
    }

    /// **The wide word a lone prompt's joined chunk run runs in passes of** ([`HybridEngine::step_wide`]): the offered
    /// word where it is wider than the prompt pass and the program runs wide prompts; `None` otherwise.
    pub(crate) fn wide_pass_rows(&self) -> Option<usize> {
        let wide = usize::try_from(self.wide_pass?).ok()?;
        (self.runs_wide_prompts() && wide as u64 > self.pass_chunk).then_some(wide)
    }

    /// **What a packed prompt pass carries** ([`HybridEngine::step_prompts`]): the wide word's rows, else the prompt
    /// pass's, in at most [`PACKED_PROMPT_RUNS_MOST`] runs, each a chunk from the prompt product's floor
    /// (`kernels::MPP_MIN_TOKENS`: a shorter pass takes the decode tile for its dense products) to the prompt pass;
    /// `None` where the program runs no packed pass.
    pub(crate) fn prompt_packing(&self) -> Option<crate::stream_program::PromptPacking> {
        let most = usize::try_from(self.pass_chunk).ok()?;
        let rows = usize::try_from(self.wide_pass.unwrap_or(self.pass_chunk)).ok()?;
        self.runs_wide_prompts()
            .then_some(crate::stream_program::PromptPacking {
                rows: rows.max(most),
                runs: PACKED_PROMPT_RUNS_MOST,
                least: crate::kernels::MPP_MIN_TOKENS as usize,
                most,
            })
    }

    /// **Several seats' prompt chunks in one Stream pass** (group 31's `prefill_rows` of several prompt chunks, the
    /// passes marked a prompt's): `(seat, first, tokens, pick)` a run, every run a prompt chunk of at least the prompt
    /// product's floor and at most the prompt pass, together at most [`Self::packed_prompt_rows`], at most
    /// [`PACKED_PROMPT_RUNS_MOST`] runs of distinct seats. Router, expert products and dense products run over every row
    /// on the prompt kernels, attention, the delta rule and the cache writes per run, so each row is the bits of its
    /// seat's own pass of its chunk. Answers the last row of each run whose pick is not [`Pick::Nothing`], in run order.
    ///
    /// Everything a refusal can name is admitted before any seat moves, and every seat's blocks before any maps; a seat
    /// from zero is cleared. A pass refused before it encoded anything leaves every seat where it stood, past it unmapped
    /// again; one that failed on the device leaves every seat holding nothing.
    pub(crate) fn step_prompts(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, usize, &[u32], Pick)],
    ) -> AppleResult<PassAnswers> {
        let packing = self.prompt_packing().ok_or_else(|| {
            not_run("a packed prompt pass beside streamed weights, a disk-tier window, a drafter, an MTP head or a dump")
        })?;
        let total: usize = runs.iter().map(|run| run.2.len()).sum();
        if runs.is_empty() || runs.len() > packing.runs || total > packing.rows || !self.prompt_rows
        {
            return Err(AppleRefusal::NotComputed(format!(
                "a packed prompt pass of {} runs and {total} rows, not marked a prompt's or past its {} rows or {} runs",
                runs.len(),
                packing.rows,
                packing.runs
            )));
        }
        let capacity = self.pool.window();
        for (index, &(seat, first, tokens, _)) in runs.iter().enumerate() {
            self.pool.admit(seat)?;
            if self.pending.get(seat).is_some_and(Option::is_some) {
                return Err(AppleRefusal::StillHeld(
                    crate::refusal::AppleHandleKind::Model,
                ));
            }
            let held = self.pool.held(seat);
            if first != 0 && first != held {
                return Err(AppleRefusal::NotComputed(format!(
                    "a step from position {first} of a recurrent seat that holds {held}: a recurrent seat continues \
                     where it stands or starts again at zero"
                )));
            }
            self.admit_unfrozen(seat, first)?;
            if !packing.takes(tokens.len()) || first + tokens.len() > capacity {
                return Err(AppleRefusal::NotComputed(format!(
                    "a packed prompt chunk of {} tokens from position {first}: {} to {} tokens within a seat of \
                     {capacity} positions",
                    tokens.len(),
                    packing.least,
                    packing.most
                )));
            }
            if let Some(token) = tokens
                .iter()
                .find(|token| **token as usize >= self.widths.vocabulary)
            {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {}-token vocabulary",
                    self.widths.vocabulary
                )));
            }
            if runs[..index].iter().any(|other| other.0 == seat) {
                return Err(AppleRefusal::NotComputed(
                    "a packed prompt pass that names one seat twice".to_owned(),
                ));
            }
        }
        self.admit_stream(arena)?;
        // **A packed prompt pass cut at a layer's end** (ABI 82, ADR-0013 amendment of 2026-12-11 on a packed call's cut):
        // the layers it runs within the word's budget, from where a cut of the same call left it, read before any seat
        // moves; a pass that goes on clears nothing (its first segment did)
        let segment = self.cut_segment_of(runs, packing.most);
        let goes_on = segment.is_some_and(|segment| segment.from > 0);
        for &(seat, ..) in runs {
            self.own_state(device, seat)?;
        }
        // one growth for the whole pass, the whole claim admitted before any seat maps
        let writes: Vec<(usize, usize, usize)> = runs
            .iter()
            .map(|&(seat, first, tokens, _)| (seat, first, first + tokens.len()))
            .collect();
        self.back_seats(device, &writes)?;
        // (no Stream program engine holds a disk tier, [`Self::runs_wide_prompts`]: both answer at once, nothing let go)
        self.room_for_a_restart_on_disk(device, &writes)?;
        self.restart_lets_the_tier_go(&writes)?;
        let reaches: Vec<(usize, usize)> = writes
            .iter()
            .map(|&(seat, _, reach)| (seat, reach))
            .collect();
        self.admit_import(&reaches)?;
        for &(seat, first, reach) in &writes {
            if let Err(refusal) = self.map_seat(device, seat, first, reach) {
                self.pool.unmap_past_held(runs.iter().map(|run| run.0));
                return Err(refusal);
            }
        }
        for &(seat, first, ..) in runs {
            if first == 0 && !goes_on {
                self.bring(seat)?;
                self.clear(device, seat)?;
            }
        }
        // the note of where a lone call's prompt ends is no packed pass's (a drafter follows each of its runs whole)
        self.prompt_end = None;
        self.set_segment_next(segment);
        let pass_runs: Vec<super::PassRun<'_>> = runs
            .iter()
            .map(|&(seat, _, tokens, _)| super::PassRun {
                seat,
                tokens,
                images: None,
            })
            .collect();
        let picked: Vec<Pick> = runs.iter().map(|run| run.3).collect();
        match self.stream_pass(
            device,
            arena,
            &pass_runs,
            false,
            PassAnswered::EachRun,
            &picked,
        ) {
            Ok((answers, seconds)) => {
                for &(seat, _, tokens, _) in runs {
                    self.pool
                        .set_occupancy(seat, seconds * tokens.len() as f64 / total as f64);
                }
                // the DFlash drafter follows every run from its rows of the pass's taps
                let mut row = 0_usize;
                let followed: Vec<(usize, usize, usize, usize)> = runs
                    .iter()
                    .map(|&(seat, first, tokens, _)| {
                        let run = (seat, first, tokens.len(), row);
                        row += tokens.len();
                        run
                    })
                    .collect();
                self.follow_drafter(device, &followed);
                Ok(answers)
            }
            // (ABI 82) **a packed pass cut at a layer's end committed nothing**: every seat stands where it stood, its
            // blocks mapped for the call that goes on with it
            Err(AppleRefusal::PromptPassCut) if segment.is_some() => {
                Err(AppleRefusal::PromptPassCut)
            }
            Err(refusal) if !self.pass_encoded => {
                // nothing ran: every seat stands where it stood (a seat from zero cleared), past it unmapped again
                self.pool.unmap_past_held(runs.iter().map(|run| run.0));
                Err(refusal)
            }
            Err(refusal) => {
                // the state of a pass the device did not finish is unknown
                for &(seat, ..) in runs {
                    self.pool.set_held(seat, 0);
                    self.forget_dump(seat);
                    self.forget_images(seat);
                }
                Err(refusal)
            }
        }
    }

    /// Whether this engine runs the Metal Stream program.
    pub(crate) fn runs_stream_program(&self) -> bool {
        self.program.is_some()
    }

    /// The seats this engine's pool holds.
    pub(crate) fn seat_count(&self) -> usize {
        self.pool.seats()
    }

    /// **Tests: `seat`'s record as the device holds it**: each recurrent place's bytes in [`HybridEngine::recurrent`]'s
    /// order, each marked whether it is an attention layer's ring (of which only the open block's slots are read: a
    /// slot of a closed block is written again before it is read).
    #[cfg(test)]
    pub(crate) fn stream_record_bytes(&self, seat: usize) -> Vec<(bool, Vec<u8>)> {
        let rings = self
            .program
            .as_deref()
            .map(|program| program.places.rings.clone())
            .unwrap_or_default();
        self.recurrent
            .iter()
            .enumerate()
            .map(|(index, place)| {
                let buffer = if seat == self.active {
                    self.seat.get(*place)
                } else {
                    self.states
                        .get(seat)
                        .and_then(|own| own.get(index))
                        .and_then(Option::as_ref)
                };
                (
                    rings.contains(place),
                    buffer
                        .map(|buffer| buffer.as_bytes().to_vec())
                        .unwrap_or_default(),
                )
            })
            .collect()
    }

    /// **The refusal of `what` for a Stream program engine**, by name, before anything changes; `Ok` for any other.
    pub(crate) fn refuse_for_stream(&self, what: &str) -> AppleResult<()> {
        if self.runs_stream_program() {
            return Err(not_run(what));
        }
        Ok(())
    }

    /// **Keeps the second capture a cut prompt pass's segments write** (the DFlash drafter's, cut at its attach).
    pub(super) fn keep_cut_capture(&mut self, buffer: MetalBuffer) {
        if let Some(program) = self.program.as_deref_mut() {
            program.cut_capture = Some(buffer);
        }
    }

    /// Tests: the engine's capture as `f32` values (the last pass's taps, `stride` rows a tap), `None` where none is kept.
    #[cfg(test)]
    pub(crate) fn drafter_capture_values(&self) -> Option<Vec<f32>> {
        let buffer = self.scratch.kept(CAPTURE)?;
        Some(
            buffer
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect(),
        )
    }

    /// Tests: **the two capture buffers a Stream program's drafter holds**, by address: the live one the scratch keeps and
    /// the cut one the program keeps (`None` where it is not where it rests between passes).
    #[cfg(test)]
    pub(crate) fn drafter_capture_buffers(&self) -> (Option<usize>, Option<usize>) {
        let at = |buffer: &MetalBuffer| buffer.as_bytes().as_ptr() as usize;
        (
            self.scratch.kept(CAPTURE).map(at),
            self.program
                .as_deref()
                .and_then(|program| program.cut_capture.as_ref())
                .map(at),
        )
    }

    /// **Lets the drafter's cut capture go** (the drafter detached), the one a held cut carries with it.
    pub(super) fn drop_cut_capture(&mut self) {
        if let Some(program) = self.program.as_deref_mut() {
            program.cut_capture = None;
            if let Some(cut) = program.pass_cut.as_mut() {
                cut.capture = None;
            }
        }
    }

    /// **The order the delta rule reads its value heads in**: the Stream program's release form's, else llama.cpp's tiled
    /// order (every Qwen3.5-style model). A replay runs the rule in the pass's own order.
    pub(super) fn delta_order(&self) -> crate::shape::ValueHeadOrder {
        self.program
            .as_deref()
            .map_or(crate::shape::ValueHeadOrder::Tiled, |program| {
                crate::stream_program::value_head_order(program.form)
            })
    }

    /// **The rows a replay of `kept` rows from position `first` walks on the Stream program** (one run, the seat's record
    /// bound at its own places), as the kernels read them; `None` for any other engine.
    pub(super) fn stream_replay_rows(
        &self,
        first: usize,
        kept: usize,
    ) -> AppleResult<Option<Vec<u8>>> {
        if self.program.is_none() {
            return Ok(None);
        }
        let rows = StreamRows::new(&[StreamSeatRun {
            first_position: narrow(first, "position")?,
            rows: narrow(kept, "tokens")?,
            record: 0,
            table: 0,
        }])?;
        Ok(Some(rows.bytes()))
    }

    /// **The Stream program's part of a verify's replay** ([`HybridEngine::replay`], the seat brought and its record
    /// restored from its checkpoint): each attention layer's ring takes the kept rows' raw index keys again
    /// (`qsa_ring` over their saved projected rows) and the n-gram layer's history their normed rows (`ngram_keep`), the
    /// pass's own kernels over the kept run alone, so the open block's ring slots and the history are those `kept` plain
    /// steps leave. `saves` is the slot of the first of the program's saved buffers (after the recurrent layers'),
    /// `rows_slot` the kept run's rows ([`Self::stream_replay_rows`]), `row_at` the seat's first row among the call's
    /// saves. Nothing for another engine or no kept row.
    pub(super) fn stream_replay<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        saves: usize,
        rows_slot: usize,
        (first, row_at, kept): (usize, usize, usize),
    ) -> AppleResult<()> {
        let Some(program) = self.program.as_deref() else {
            return Ok(());
        };
        if kept == 0 {
            return Ok(());
        }
        let rows = StreamRows::new(&[StreamSeatRun {
            first_position: narrow(first, "position")?,
            rows: narrow(kept, "tokens")?,
            record: 0,
            table: 0,
        }])?;
        let qsa = QsaShape::for_rows(&rows, QSA_PROJECTED, self.epsilon)?;
        let sk = &program.kernels;
        let rows_length = kept * STREAM_ROW_WORDS * 4;
        let projected_row = QSA_PROJECTED * 4;
        for (ordinal, ring) in program.places.rings.iter().copied().enumerate() {
            let saved = saves + ordinal;
            let run_rows = rows.clone();
            batch.encode(move |set| {
                let ([rows_buffer, projected], [ring]) = set.slots([rows_slot, saved], [ring])?;
                sk.qsa_ring(
                    qsa,
                    &run_rows,
                    MetalView::new(rows_buffer, 0, rows_length)?,
                    MetalView::new(projected, row_at * projected_row, kept * projected_row)?,
                    ring,
                )
            })?;
        }
        let f = program.figures;
        let size = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
        let ngram = NgramShape::new(
            size(f.hidden)?,
            size(f.branches)?,
            size(f.table_conv_kernel)?,
            size(f.table_conv_dilation)?,
            self.epsilon,
        )?;
        let history = program
            .places
            .history
            .ok_or_else(|| malformed("no n-gram history place".to_owned()))?;
        let saved = saves + program.places.rings.len();
        let width = size(f.hidden * f.branches)? * 4;
        batch.encode(move |set| {
            let ([rows_buffer, normed], [history]) = set.slots([rows_slot, saved], [history])?;
            sk.ngram_keep(
                ngram,
                &rows,
                MetalView::new(rows_buffer, 0, rows_length)?,
                MetalView::new(normed, row_at * width, kept * width)?,
                history,
            )
        })?;
        Ok(())
    }

    /// **One pass of the Stream program over `runs`** ([`super::HybridEngine::pass`]'s contract: rows in run order,
    /// [`PassAnswered::All`] every row answered, [`PassAnswered::Last`] the last row of the single run; [`PassAnswered::EachRun`] a
    /// packed prompt pass's, the last row of each run `picked` names, `picked` one entry a run).
    pub(super) fn stream_pass(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[super::PassRun<'_>],
        verify: bool,
        answered: PassAnswered,
        picked: &[Pick],
    ) -> AppleResult<(PassAnswers, f64)> {
        match self.stream_pass_round(device, arena, runs, verify, answered, picked, None)? {
            (PassOutcome::Answered(answers), seconds) => Ok((answers, seconds)),
            (PassOutcome::Chained(_), _) => Err(AppleRefusal::NotComputed(
                "a pass left on the device that was not a chained round".to_owned(),
            )),
        }
    }

    /// **[`Self::stream_pass`], or under `chain` a chained round's pass** (ABI 44 group 41): the same programs, with the
    /// host's words of the pass ([`super::chained::STREAM_LANE_ROLES`]) and its pick buffers in the round's lane,
    /// `chain_tokens_u32` first where a row reads the pick of the round before it (the other lane's records), the work
    /// from the first n-gram layer on waiting on the device for the side rows staged behind the round where it reads its
    /// tokens there (ABI 79, the round's [`crate::engine::BehindWait`]), and the command buffers committed and left on
    /// the device ([`PassOutcome::Chained`]); the seats hold their positions at once.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub(super) fn stream_pass_round(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[super::PassRun<'_>],
        verify: bool,
        answered: PassAnswered,
        picked: &[Pick],
        chain: Option<super::chained::StreamRound<'_>>,
    ) -> AppleResult<(PassOutcome, f64)> {
        // before any refusal: a refused pass encoded nothing, and the callers read the flag to keep the seats' positions
        self.pass_encoded = false;
        // **The layers this pass runs** (ABI 80): every one, or a cut prompt pass's segment; taken whatever it answers
        let segment = self
            .program
            .as_deref_mut()
            .and_then(|program| program.segment_next.take());
        let segment_began = std::time::Instant::now();
        let goes_on = segment.is_some_and(|segment| segment.from > 0);
        let layers = self.plan.layers.len();
        let cutting = segment.is_some_and(|segment| segment.to < layers);
        if goes_on
            && !self
                .program
                .as_deref()
                .is_some_and(|program| program.pass_cut.is_some())
        {
            return Err(malformed(
                "a prompt pass goes on from a cut this engine no longer holds".to_owned(),
            ));
        }
        // a lone cut pass is its active seat's; a packed one (ABI 82) every run's own seat's, each walking a record
        if segment.is_some()
            && (verify
                || (answered != PassAnswered::EachRun
                    && (runs.len() != 1 || runs.iter().any(|run| run.seat != self.active))))
        {
            return Err(malformed(
                "a cut prompt pass that is a verify, of another seat than the active one, or of several runs not packed"
                    .to_owned(),
            ));
        }
        if runs.iter().any(|run| run.images.is_some()) {
            return Err(not_run("image rows"));
        }
        if self.stream.is_some() || arena.stream.is_some() {
            return Err(AppleRefusal::StreamedEngine(
                crate::stream_program::STREAMED_STREAM_PROGRAM,
            ));
        }
        if self.stream_window.is_some() {
            return Err(not_run("a seat whose blocks stand on the disk tier"));
        }
        // **A verify's records** (group 22): a run of more than one row checkpoints its seat's record and saves what a
        // commit of fewer rows replays (the recurrent layers' inputs, each attention layer's projected index rows, the
        // n-gram layer's normed rows), the records taken before the pass takes any buffer, as the hybrid's pass takes them
        let checkpointing: Vec<(usize, usize)> = if verify {
            runs.iter()
                .filter(|run| run.tokens.len() > 1)
                .map(|run| (run.seat, run.tokens.len()))
                .collect()
        } else {
            Vec::new()
        };
        let saved_at = self.take_verify_records(device, &checkpointing)?;
        let saved: Vec<(usize, usize)> = checkpointing
            .iter()
            .zip(&saved_at)
            .map(|(&(seat, _), &at)| (seat, at))
            .collect();
        let save_at_of = |seat: usize| {
            saved
                .iter()
                .find(|(candidate, _)| *candidate == seat)
                .map(|(_, at)| *at)
        };
        // **The DFlash drafter's taps** (TF-P02-140): tap `k` is layer `target_layers[k] + 1`'s attention read (the mixed
        // stream that layer's mixer takes), copied inside the pass right after it, so every road feeds the drafter; a pass
        // the drafter passes over (ABI 48) captures nothing
        // (the shared idle rule) a pass none of whose seats feeds the drafter, every one held plain past its idle passes,
        // captures nothing
        let capture_layers: Vec<usize> = if std::mem::take(&mut self.pass_over)
            || !self.dflash_pass_feeds(runs.iter().map(|run| (run.seat, self.pool.held(run.seat))))
        {
            Vec::new()
        } else {
            self.dflash_capture_layers()
        };
        // **A packed prompt pass** (`step_prompts`): every run a prompt chunk, the last row of each deciding run answered
        let each_run = answered == PassAnswered::EachRun;
        // each run's own pick (a cut keeps them: the call that goes on names the same)
        let run_picks: Vec<Pick> = picked.to_vec();
        if each_run && (verify || !self.prompt_rows || picked.len() != runs.len()) {
            return Err(malformed(
                "a packed prompt pass that is a verify, not marked a prompt's, or of another number of picks than runs"
                    .to_owned(),
            ));
        }
        let all_rows = answered == PassAnswered::All || (runs.len() > 1 && !each_run);
        // **A lone decode row** (`lone-decode-row`, role 23): a pass of one row in all, not a verify, not a prompt chunk;
        // its MLX affine products run in the row's own order (`stream_product`), every larger pass the tile
        let lone = self.lone_decode_row
            && !self.prompt_rows
            && !verify
            && runs.len() == 1
            && runs.iter().all(|run| run.tokens.len() == 1);
        // **A prompt chunk's pass** (the delta rule, as the products choose the prefill product): one seat's chunk
        // marked a prompt's, or of the prefill product's rows at least; its router logits, its MLX affine expert products
        // and its attention run on the matrix units, every other pass's in a decode row's own order
        // (a packed prompt pass of several seats' chunks is a prompt chunk's pass for every run: its rows are the bits of
        // each run's own pass)
        let prompt_pass = !verify
            && (each_run
                || (runs.len() == 1
                    && (self.prompt_rows
                        || runs.iter().all(|run| {
                            run.tokens.len() >= crate::kernels::MPP_MIN_TOKENS as usize
                        }))));
        let active = self.active;
        let program = self
            .program
            .as_deref()
            .ok_or_else(|| malformed("a Stream pass with no program".to_owned()))?;
        let f = program.figures;
        let size = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
        let (hidden, branches, rank) = (size(f.hidden)?, size(f.branches)?, size(f.rank)?);
        let width = hidden * branches;
        let (heads, kv_heads, head_dim) =
            (size(f.query_heads)?, size(f.kv_heads)?, size(f.head_dim)?);
        let (key_heads, value_heads, state) =
            (size(f.key_heads)?, size(f.value_heads)?, size(f.state)?);
        let channels = (2 * key_heads + value_heads) * state;
        let inner = value_heads * state;
        let attended_width = heads * head_dim;
        let kv = kv_heads * head_dim;
        let (experts, top_k, expert_width, shared_width) = (
            size(f.experts)?,
            size(f.top_k)?,
            size(f.expert_width)?,
            size(f.shared_width)?,
        );
        let ple = program.side.values();
        let vocabulary = self.widths.vocabulary;
        let epsilon = self.epsilon;
        // what each run is, and its rows' place among the pass's
        let mut infos: Vec<RunInfo> = Vec::with_capacity(runs.len());
        let mut count = 0_usize;
        let (mut scores_end, mut mask_end) = (0_usize, 0_usize);
        for run in runs {
            if run.tokens.is_empty() || infos.iter().any(|info| info.seat == run.seat) {
                return Err(AppleRefusal::NotComputed(
                    "a pass with an empty run, or two runs of one seat".to_owned(),
                ));
            }
            let first = self.pool.held(run.seat);
            let rows = StreamRows::new(&[StreamSeatRun {
                first_position: narrow(first, "position")?,
                rows: narrow(run.tokens.len(), "tokens")?,
                record: 0,
                table: 0,
            }])?;
            let qsa = QsaShape::for_rows(&rows, QSA_PROJECTED, epsilon)?;
            infos.push(RunInfo {
                seat: run.seat,
                first,
                count: run.tokens.len(),
                offset: count,
                extra_at: None,
                verify_at: None,
                save_at: save_at_of(run.seat),
                scores_at: scores_end,
                mask_at: mask_end,
                qsa,
                rows,
            });
            scores_end += run.tokens.len() * qsa.score_stride() * 4;
            mask_end += run.tokens.len() * qsa.mask_stride() * 4;
            count += run.tokens.len();
        }
        // **The seats forms of a step of several seats** (not a prompt chunk's pass): each per-run launch of an attention
        // layer (the key/value append, the indexer's prep and ring, the scores, the selection, the attention and its
        // combine) and of a recurrent layer (the prework and the delta rule) runs once over every run, a run's ring,
        // window and state its own record by its device address (`MetalBinding::Places`), its table row by its table
        // word, each launch the per-run kernel's own body, so a row's bits are its bits alone. The pass's rows carry
        // each run's index as its record and its seat's table word; the scores and masks are laid out at the pass's
        // widest stride.
        let seat_rows: Option<(StreamRows, QsaShape)> = if !prompt_pass
            && segment.is_none()
            && infos.len() > 1
            && infos.len() <= crate::device::STREAM_MOST_PLACES
            && program.kernels.seats_bind()
            && matches!(
                self.pool.paging().format(),
                crate::shape::KvCacheFormat::Half
            ) {
            let mut seat_runs = Vec::with_capacity(infos.len());
            for (record, info) in infos.iter().enumerate() {
                let (_, word) = self.pool.row_word(info.seat)?;
                seat_runs.push(StreamSeatRun {
                    first_position: narrow(info.first, "position")?,
                    rows: narrow(info.count, "tokens")?,
                    record: narrow(record, "record")?,
                    table: word,
                });
            }
            let seat_rows = StreamRows::new(&seat_runs)?;
            let qsa = QsaShape::for_rows(&seat_rows, QSA_PROJECTED, epsilon)?;
            scores_end = count * qsa.score_stride() * 4;
            mask_end = count * qsa.mask_stride() * 4;
            Some((seat_rows, qsa))
        } else {
            None
        };
        let rows = narrow(count, "tokens")?;
        // the host's side rows of every row, in the pass's order (keyed by seat, token and position)
        let mut keys = Vec::with_capacity(count);
        let mut tokens = Vec::with_capacity(count * branches);
        let mut positions = Vec::with_capacity(count);
        for (run, info) in runs.iter().zip(&infos) {
            for (offset, token) in run.tokens.iter().enumerate() {
                let position = info.first + offset;
                keys.push(SideRowKey {
                    slot: narrow(info.seat, "seat")?,
                    token: *token,
                    position: position as u64,
                });
                tokens.extend(std::iter::repeat_n(*token, branches));
                positions.push(narrow(position, "position")?);
            }
        }
        let mut embedded = vec![0.0_f32; count * ple];
        // (ABI 79) a round that reads its tokens on the device has its rows staged behind it, into these words
        if chain.is_none_or(|chain| chain.behind.is_none()) {
            program.side.decode(&keys, &mut embedded)?;
        }
        let all_runs: Vec<StreamSeatRun> = infos
            .iter()
            .enumerate()
            .map(|(record, info)| StreamSeatRun {
                record: record as u32,
                ..info.rows.runs()[0]
            })
            .collect();
        let pass_rows = StreamRows::new(&all_runs)?;
        let mut run_rows_bytes = Vec::with_capacity(count * STREAM_ROW_WORDS * 4);
        let mut turns = Vec::with_capacity(count * QSA_TURNS);
        for info in &infos {
            run_rows_bytes.extend(info.rows.bytes());
            turns.extend(qsa_turns(&info.rows, self.rope_base));
        }
        // the pass's rows after the runs' own, where the seats forms read them
        if let Some((seat_rows, _)) = &seat_rows {
            run_rows_bytes.extend(seat_rows.bytes());
        }
        let rotary_dim = narrow(self.widths.rotary_dim, "rotary width")?;
        let query_rotary = RotaryShape::new(
            rows,
            narrow(heads, "heads")?,
            narrow(head_dim, "head width")?,
            rotary_dim,
            RotaryPairing::Split,
        )?;
        let key_rotary = RotaryShape::new(
            rows,
            narrow(kv_heads, "key heads")?,
            narrow(head_dim, "head width")?,
            rotary_dim,
            RotaryPairing::Split,
        )?;
        let rotary_table = query_rotary.table(self.rope_base, &positions)?;
        let routed_shape = RoutedShape::new(count, hidden, experts, top_k, expert_width)?;
        // a packed prompt pass answers the runs that decide, each its last row, in run order
        let deciding: Vec<usize> = if each_run {
            (0..runs.len())
                .filter(|run| !matches!(picked[*run], Pick::Nothing))
                .collect()
        } else {
            Vec::new()
        };
        let each_picks: Vec<Pick> = deciding.iter().map(|run| picked[*run]).collect();
        let answer_rows = if all_rows {
            count
        } else if each_run {
            deciding.len()
        } else {
            1
        };
        let picked = if each_run {
            each_picks.as_slice()
        } else {
            picked.get(..answer_rows.min(picked.len())).unwrap_or(&[])
        };
        let headless = if each_run {
            deciding.is_empty()
        } else {
            !all_rows && Pick::none_answered(picked)
        };
        crate::platform::count_headless(headless);
        // **A pass that answers nothing leaves its last layer's tail unrun** (the TF-P02-140 queue's item 6): past the
        // last layer's mixer no row of such a pass is read by anything after it, so it writes that layer's keys and
        // values, its indexer's lane and ring and its recurrent records (what a later step reads) and stops: no query
        // product, no attention, no output product, no write, no routed block and no final read. A verify, an MTP head,
        // a DSpine drafter or a feature dump following the pass keeps it whole; a DFlash drafter's taps are taken at a
        // layer's read, before the tail, so they are unchanged.
        let tail_unrun = headless
            && !verify
            && self.mtp.is_none()
            && self.dspine.is_none()
            && self.dump.is_none();
        let last_layer = layers - 1;
        let pick_list = stage_picks(picked)?;
        let sizes = crate::stream_program::stream_pass_scratch(
            &f,
            self.widths.rotary_dim,
            crate::stream_program::StreamPassNeed {
                rows: count,
                answer_rows,
                score_bytes: scores_end,
                mask_bytes: mask_end,
            },
        )?;
        // **The bf16 activation road** (ADR-0050 amendment of 2026-12-13): a prompt chunk's pass keeps its activations in
        // bf16 where oMLX keeps them (the stream and its normed rows, every product's input and output, the delta rule's
        // rows, the block inputs, the n-gram layer's embedded rows), every sum `f32`; the seats' records, the attention's
        // query and key heads and the head's row stay `f32`. Plan role 2 answering bf16 (the default) runs it;
        // `--prompt-precision exact` keeps every activation `f32`.
        let bf16 = prompt_pass && !lone && self.bf16_road()?;
        let uploads: [(usize, Vec<u8>); 5] = [
            (RUN_ROWS, run_rows_bytes),
            (TURNS, floats_of(&turns)),
            (ROTARY, floats_of(&rotary_table)),
            (
                EMBEDDED,
                if bf16 {
                    bf16_bytes(&embedded)
                } else {
                    floats_of(&embedded)
                },
            ),
            (TOKENS, words_of(&tokens)),
        ];
        let held_picks = match chain {
            Some(chain) => self.chain_lanes.lane(chain.round.lane)?.picks.take(),
            None => self.picks.take(),
        };
        let picks = PickBuffers::staged(held_picks, device, self.pool.seats(), &pick_list)?;
        let pick_params = picks.params_offset();
        // **A cut pass goes on, or is given up** (ABI 80): any other pass naming its seat gives it up, and so does another
        // cut pass's first segment (one set of kept rows); a pass between its segments that names another seat keeps it.
        let mut resumed: Option<PassCut> = None;
        if let Some(program) = self.program.as_deref_mut() {
            let gives_up = program.pass_cut.as_ref().is_some_and(|cut| {
                (!goes_on
                    && runs
                        .iter()
                        .any(|run| cut.runs.iter().any(|held| held.seat == run.seat)))
                    || segment.is_some_and(|segment| segment.from == 0)
            });
            if gives_up {
                program.drop_cut();
            }
            if goes_on {
                resumed = program.pass_cut.take();
            }
        }
        // the rows a cut kept, `STREAM` then `NORMED`, put in their roles' slots in place of the scratch's own
        let mut kept_rows: Vec<MetalBuffer> = resumed
            .as_mut()
            .map(|cut| std::mem::take(&mut cut.kept))
            .unwrap_or_default();
        kept_rows.reverse();
        // the records a cut pass walks, one a run, each put in its run's seat's places' slots for the pass, the seats' own
        // after the pass's rows
        let mut walked: Vec<Vec<MetalBuffer>> = if segment.is_some() {
            self.program
                .as_deref_mut()
                .map(|program| std::mem::take(&mut program.walked))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut own_at: Option<usize> = None;
        // (TF-P02-140) a cut pass's taps go to its own capture, carried from segment to segment and landed at its last
        let mut cut_capture: Option<MetalBuffer> =
            if segment.is_some() && !capture_layers.is_empty() {
                resumed
                    .as_mut()
                    .and_then(|cut| cut.capture.take())
                    .or_else(|| {
                        self.program
                            .as_deref_mut()
                            .and_then(|program| program.cut_capture.take())
                    })
            } else {
                None
            };
        let mut stash_rows: Option<usize> = None;
        let mut captures = false;
        let mut saves_at = 0_usize;
        self.fresh_product_group();
        self.bf16_words.set(bf16);
        self.i8_ready.set(false);
        self.rows_mode
            .set(verify || (runs.len() > 1 && !prompt_pass));
        let mut set = std::mem::take(&mut self.seat);
        let pick_capacity = picks.lend(&mut set);
        let base = set.len();
        let (pick_indices, pick_records) = (base - 2, base - 1);
        let slot = |role: usize| base + role;
        let places = self.recurrent.len();
        let encoded = std::cell::Cell::new(false);
        let outcome = (|| -> AppleResult<(PassOutcome, f64)> {
            {
                let program = self
                    .program
                    .as_deref_mut()
                    .ok_or_else(|| malformed("a Stream pass with no program".to_owned()))?;
                for (role, bytes) in sizes.iter().enumerate() {
                    let buffer = match uploads.iter().find(|(at, _)| *at == role) {
                        // a chained round's own words, in its lane: the round before it may still read the scratch's
                        Some((_, data)) if chain.is_some() => {
                            let lane = chain.map_or(0, |chain| chain.round.lane);
                            self.chain_lanes.upload(device, lane, role, data)?
                        }
                        Some((_, data)) => program.scratch.upload(device, role, data)?,
                        // (ABI 80) a cut pass that goes on reads the rows its segment before kept, and the scratch's
                        // own wait among the spares
                        None if (role == STREAM || role == NORMED) && !kept_rows.is_empty() => {
                            let own = program.scratch.take(device, role, *bytes)?;
                            program.cut_spares.push(own);
                            kept_rows.pop().ok_or(AppleRefusal::OutOfRange)?
                        }
                        None => program.scratch.take(device, role, *bytes)?,
                    };
                    set.push(buffer);
                }
            }
            // **The drafter's capture** (`base + ROLES`): a short pass's into the drafter's stash, its follow planned for
            // later; a cut pass's into its own taps; any other into the engine's capture, read by the follow after the
            // pass (a one-word placeholder where no drafter follows)
            let capture_bytes = capture_layers.len() * hidden * count * 4;
            let capture = if capture_layers.is_empty() {
                self.scratch_take_within(device, CAPTURE, 4)?
            } else if segment.is_some() {
                captures = true;
                // **the cut capture is the attach's, never one allocated while serving** (priced with the drafter,
                // `dspine::dflash_cut_capture_bytes`): a cut pass that finds none as wide is refused by name
                match cut_capture.take() {
                    Some(own) if own.byte_len() >= capture_bytes => own,
                    Some(own) => {
                        if let Some(program) = self.program.as_deref_mut() {
                            program.cut_capture = Some(own);
                        }
                        return Err(malformed(format!(
                            "a cut prompt pass's taps take {capture_bytes} bytes, past the drafter's cut capture"
                        )));
                    }
                    None => {
                        return Err(malformed(
                            "a cut prompt pass's taps with no cut capture held".to_owned(),
                        ));
                    }
                }
            } else {
                captures = true;
                self.capture_stash = None;
                let stash = self
                    .dflash_stash_at(device, count)
                    .and_then(|at| self.dflash_take_stash().map(|stash| (at, stash)));
                match stash {
                    Some((at, stash)) => {
                        stash_rows = Some(at);
                        stash
                    }
                    None => self.scratch_take_within(device, CAPTURE, capture_bytes.max(4))?,
                }
            };
            set.push(capture);
            // **A verify's checkpoints and replay rows** (each checkpointing run's checkpoint, in run order, then the
            // call's replay rows once), before the other seats' places
            for info in &mut infos {
                if info.save_at.is_none() {
                    continue;
                }
                let own = match self.verify.get_mut(info.seat).and_then(Option::take) {
                    Some(buffers) => buffers,
                    None => {
                        return Err(malformed("a verify run with no checkpoint".to_owned()));
                    }
                };
                info.verify_at = Some(set.len());
                set.extend(own.checkpoint);
            }
            saves_at = set.len();
            if let Some(saves) = self.call_saves.as_mut() {
                set.append(&mut saves.buffers);
            }
            for info in &mut infos {
                if info.seat == active {
                    continue;
                }
                info.extra_at = Some(set.len());
                for index in 0..places {
                    let buffer = self
                        .states
                        .get_mut(info.seat)
                        .and_then(|own| own.get_mut(index))
                        .and_then(Option::take)
                        .ok_or(AppleRefusal::OutOfRange)?;
                    set.push(buffer);
                }
            }
            // (ABI 80) **a cut pass walks a copy of each run's seat's record** (ABI 82: a packed pass's every run): the
            // copy in the run's places' slots (the active seat's places, or the run's own past the pass's), the seat's
            // own after every other buffer of the pass, run after run (its first segment copies them in, its last back)
            if segment.is_some() {
                if walked.len() < runs.len()
                    || walked
                        .iter()
                        .take(runs.len())
                        .any(|record| record.len() != places)
                {
                    return Err(malformed(
                        "a cut pass with no walked record a run".to_owned(),
                    ));
                }
                own_at = Some(set.len());
                for (info, record) in infos.iter().zip(walked.iter_mut()) {
                    for (index, (place, copy)) in
                        self.recurrent.iter().zip(record.drain(..)).enumerate()
                    {
                        let at = info.extra_at.map_or(*place, |at| at + index);
                        let own = std::mem::replace(
                            set.get_mut(at).ok_or(AppleRefusal::OutOfRange)?,
                            copy,
                        );
                        set.push(own);
                    }
                }
            }
            let this: &Self = self;
            let program = this
                .program
                .as_deref()
                .ok_or_else(|| malformed("a Stream pass with no program".to_owned()))?;
            let parts = &program.parts;
            let sk = &program.kernels;
            let kernels = &this.kernels;
            let expert_operands = this.expert_operands;
            let vectors = &this.vectors;
            let paging = this.pool.paging();
            let tables: Vec<MetalView<'_>> = infos
                .iter()
                .map(|info| this.pool.row(info.seat))
                .collect::<AppleResult<_>>()?;
            // the whole shared table, which the seats forms read every run's row of by its table word
            let whole_table = this.pool.row_word(infos[0].seat)?.0;
            let place_slot = |run: usize, place: usize| -> AppleResult<usize> {
                match infos[run].extra_at {
                    None => Ok(place),
                    Some(at) => this
                        .recurrent
                        .iter()
                        .position(|candidate| *candidate == place)
                        .map(|index| at + index)
                        .ok_or_else(|| {
                            malformed("a program place that is not a recurrent place".to_owned())
                        }),
                }
            };
            let order = crate::stream_program::value_head_order(program.form);
            let read_shape =
                StreamReadShape::new(count, hidden, branches, rank, branches, epsilon)?;
            let final_shape = StreamReadShape::new(count, hidden, branches, rank, 0, epsilon)?;
            let ngram_shape = NgramShape::new(
                hidden,
                branches,
                size(f.table_conv_kernel)?,
                size(f.table_conv_dilation)?,
                epsilon,
            )?;
            let query_norm = RmsNormShape::new(rows * heads as u32, head_dim as u32, epsilon)?
                .with_input_stride(2 * head_dim as u32)?;
            let key_norm = RmsNormShape::new(rows * kv_heads as u32, head_dim as u32, epsilon)?;
            let attention_gate =
                GateShape::new(rows * heads as u32, head_dim as u32, 2 * head_dim as u32)?;
            let delta_norm = RmsNormShape::new(rows * value_heads as u32, state as u32, epsilon)?;
            let delta_gate = GateShape::new(rows, inner as u32, inner as u32)?;
            let shared_activation = ElementwiseShape::new(narrow(count * shared_width, "shared")?)?;
            let gather = GatherShape::new(
                format_of(this.plan.embedding_kind)?,
                narrow(vocabulary, "vocabulary")?,
                narrow(hidden, "hidden")?,
                narrow(count * branches, "stream rows")?,
            )?
            .with_group_shift(this.embedding_group_shift)?;
            let embedding = arena.view(
                this.weights_base
                    + usize::try_from(this.plan.embedding_offset)
                        .map_err(|_| AppleRefusal::OutOfRange)?,
                gather.table_bytes(),
            )?;
            encoded.set(true);
            // **a lone decode row's pass runs on a serial encoder**: its epochs are one dispatch each but for a few pairs,
            // and a serial encoder's dispatch boundary is cheaper than the concurrent one's barrier (one client's decode
            // +1.5 % at 1K and 8K, `evidence/TF-P02-140/apple-qwen4-dispatch-floor-20261219.md`); the same kernels in a
            // stricter order, so a row's bits do not move. Every other pass keeps its groups side by side.
            let mut batch = device.batch_with(&mut set, !lone)?;
            // (ABI 79) a pass that stops after its wait was encoded lets it go before the batch's drop waits for the
            // device (dropped before the batch): its rows read whatever the lane held, and the seats are given up
            let mut let_go = LetGo(chain.and_then(|chain| chain.behind));
            let (token_slot, stream_slot) = (slot(TOKENS), slot(STREAM));
            // **the slot of run `run`'s `index`-th recurrent place in the pass** (its seat's own, or the walked copy of a
            // cut pass): the active seat's place, else the run's own past the pass's buffers
            let run_slot = |run: usize, index: usize| -> usize {
                let place = this.recurrent[index];
                infos[run].extra_at.map_or(place, |at| at + index)
            };
            // (ABI 80) a cut pass's first segment copies each run's seat's record into the copy it walks
            if let (Some(own), Some(segment)) = (own_at, segment)
                && segment.from == 0
            {
                for run in 0..infos.len() {
                    for index in 0..places {
                        let (source, target) = (own + run * places + index, run_slot(run, index));
                        batch.encode(move |set| {
                            let ([source], [destination]) = set.slots([source], [target])?;
                            kernels.copy_f32((source.byte_len() / 4) as u32, source, destination)
                        })?;
                    }
                }
            }
            // **a verify's checkpoint**: each checkpointing run's record (every recurrent place: the recurrent layers'
            // states and windows, the rings, the n-gram history) copied before the pass writes it
            for (run, info) in infos.iter().enumerate() {
                if let Some(verify_at) = info.verify_at {
                    for (index, place) in this.recurrent.iter().enumerate() {
                        let (source_slot, target) = (place_slot(run, *place)?, verify_at + index);
                        batch.encode(move |set| {
                            let ([source], [destination]) = set.slots([source_slot], [target])?;
                            kernels.copy_f32((source.byte_len() / 4) as u32, source, destination)
                        })?;
                    }
                }
            }
            // a verify's replay rows: each checkpointing run's rows of `source` (`row_bytes` a row) copied to its rows
            // among the call's in `target`
            macro_rules! save_rows {
                ($source:expr, $target:expr, $row_bytes:expr) => {{
                    let (source_slot, target, row_bytes): (usize, usize, usize) =
                        ($source, $target, $row_bytes);
                    for info in &infos {
                        let Some(save_at) = info.save_at else {
                            continue;
                        };
                        let (at, length) = (info.offset * row_bytes, info.count * row_bytes);
                        let saved_at = save_at * row_bytes;
                        batch.encode(move |set| {
                            let ([source], [destination]) = set.slots([source_slot], [target])?;
                            kernels.copy_f32(
                                (length / 4) as u32,
                                MetalView::new(source, at, length)?,
                                MetalViewMut::new(destination, saved_at, length)?,
                            )
                        })?;
                    }
                }};
            }
            // the replay rows' buffers past the recurrent layers' triples: each attention layer's, then the n-gram's
            let recurrent_layers = this
                .seats
                .iter()
                .filter(|seat| matches!(seat, Seat::Recurrence { .. }))
                .count();
            let (index_saves, ngram_saves) = (
                saves_at + 3 * recurrent_layers,
                saves_at + 3 * recurrent_layers + program.places.rings.len(),
            );
            let capture_slot = base + ROLES;
            let capture_stride = stash_rows.map_or(count, |_| super::DFLASH_STASH_ROWS);
            let capture_first = stash_rows.unwrap_or(0);
            // **a chained round's tokens from the picks of the round before it**, on the device, first (one a stream row:
            // the round's sources name each row's record once a branch)
            if let Some(chain) = chain
                && let Some((sources, records)) = this.chain_lanes.reads_previous(chain.round)?
            {
                let words = narrow(vocabulary, "vocabulary")?;
                let rows_named = chain.round.sources.len();
                batch.encode(move |set| {
                    let ([], [tokens]) = set.slots([], [token_slot])?;
                    kernels.chain_tokens_u32(
                        words,
                        crate::shape::PickRecord::Whole,
                        rows_named,
                        sources,
                        tokens,
                        records,
                    )
                })?;
            }
            if !goes_on && bf16 {
                batch.encode(move |set| {
                    let ([tokens], [output]) = set.slots([token_slot], [stream_slot])?;
                    kernels.gather_rows_bf16(gather, embedding, tokens, output)
                })?;
            } else if !goes_on {
                batch.encode(move |set| {
                    let ([tokens], [output]) = set.slots([token_slot], [stream_slot])?;
                    kernels.gather_rows_f32(gather, embedding, tokens, output)
                })?;
            }
            let gain = |offset: u64| vector_view(vectors, offset, width);
            // the first layer's read norm
            let first_gain = parts
                .layers
                .first()
                .ok_or_else(|| malformed("a routed-stream plan of no layers".to_owned()))?
                .attn
                .norm;
            let normed_slot = slot(NORMED);
            // **The norms write the `[down | inject]` product's half copy** where that product reads one (a prompt
            // pass on the matrix units): the bits `f32_to_f16` gives the same floats, one launch and one sweep of the
            // normed stream fewer a read. A pass starts with no half copy given (a cut pass that goes on finds its
            // segment's copy gone with the passes between).
            // **Several decode rows or a verify** (the decode tile, `rows_mode`) take the same copies where every read's
            // `[down | inject]` product reads one: the norms write it, the mix's activations are written only as the
            // `up` product's half copy where that product reads one, and the block input's half copy is written beside
            // it where the product that reads it next does; each the bits `f32_to_f16` gives, so no row's bits move.
            let decode_half = !bf16
                && !lone
                && this.rows_mode.get()
                && segment.is_none()
                && parts
                    .layers
                    .iter()
                    .flat_map(|layer| [(layer.attn, read_shape), (layer.ffn, read_shape)])
                    .chain([(parts.final_mix, final_shape)])
                    .all(|(read, shape)| {
                        this.product_reads_half(
                            lone,
                            read.down_inject,
                            rank + shape.injects(),
                            rows,
                        )
                    });
            let norm_half = !bf16
                && !lone
                && (decode_half
                    || this.prompt_reads_half(
                        parts
                            .layers
                            .first()
                            .map(|layer| layer.attn.down_inject)
                            .ok_or_else(|| {
                                malformed("a routed-stream plan of no layers".to_owned())
                            })?,
                        rows as usize,
                    ));
            this.half_given.set(false);
            let half_slot = slot(HALF);
            // **A lone decode row's reads in two launches each** (split by branch, `stream_read_down_by_branch_affine` and
            // `stream_read_up_by_branch_affine`): where every read of the pass takes them, each read's norm and the block's write
            // before it ride the read (the write stands pending from the block's end to the next read), the partial
            // sums in `NORMED`, the inverses in `DI`, and the reads' write scalars alternate between `SCALARS` and `LOW`
            let read_planes =
                |read: StreamRead, injects: usize| -> Option<(LonePlane, LonePlane)> {
                    Some((
                        this.lone_plane(lone, rows, read.down_inject, rank + injects)?,
                        this.lone_plane(lone, rows, read.up, width)?,
                    ))
                };
            // the places the two launches take (`NORMED` the partial sums, `DI` the inverses, `SCALARS` and `LOW` the
            // scalars in turn), as wide as this pass's scratch cuts them: a shape they do not hold reads in five launches
            let room = crate::stream_kernels::ReadRoom {
                partials: sizes[NORMED],
                inverses: sizes[DI],
                scalars: sizes[SCALARS].min(sizes[LOW]),
            };
            let read_serves = |read: StreamRead, shape: StreamReadShape| {
                read_planes(read, shape.injects())
                    .is_some_and(|planes| sk.read_serves(shape, planes, room))
            };
            // **a lone row's reads split by branch** (role 23, the ADR-0050 amendment of 2026-12-12) where every read of the
            // pass takes them, else every read in its five launches
            let two_launch_reads = lone
                && segment.is_none()
                && parts.layers.iter().all(|layer| {
                    read_serves(layer.attn, read_shape) && read_serves(layer.ffn, read_shape)
                })
                && read_serves(parts.final_mix, final_shape);
            // **Every read folded over the stream** (a whole prompt pass whose reads all fold into their `up` products,
            // `mix_read_fuses`): the norms keep each (row, branch)'s inverse in `LOW` beside the half copy, no `f32`
            // normed rows, and each read makes its normed values again from the stream (`gemm_affine_mix_read_stream`,
            // the same words). A pass cut at its layers keeps the normed rows its segments hand on, and folds each read
            // over them. No `f32` normed rows are written under the fold, so every read's `[down | inject]` product must
            // read the half copy the norm writes (`product_reads_half`), not only the first layer's that `norm_half` asks.
            let fold_stream = {
                let mut folds = !two_launch_reads && norm_half && segment.is_none();
                let reads = parts
                    .layers
                    .iter()
                    .flat_map(|layer| [(layer.attn, read_shape), (layer.ffn, read_shape)])
                    .chain([(parts.final_mix, final_shape)]);
                for (read, shape) in reads {
                    folds = folds
                        && this.product_reads_half(
                            lone,
                            read.down_inject,
                            rank + shape.injects(),
                            rows,
                        )
                        && this
                            .mix_read_fuses(lone, read.up, width, rows, shape)?
                            .is_some();
                }
                folds
            };
            let inverses_slot = slot(LOW);
            // the block's write not yet taken by a read, and the place of the last read's scalars
            let mut pending_write = false;
            let mut scalars_at = slot(SCALARS);
            // (a cut pass that goes on starts from the stream and its next norm its segment before kept)
            if !goes_on && !two_launch_reads {
                if fold_stream {
                    batch.encode(move |set| {
                        let ([stream], [inverses, half]) =
                            set.slots([stream_slot], [inverses_slot, half_slot])?;
                        sk.stream_norm_inverse(
                            read_shape,
                            stream,
                            gain(first_gain)?,
                            (inverses, half),
                        )
                    })?;
                    this.half_given.set(true);
                } else if norm_half {
                    batch.encode(move |set| {
                        let ([stream], [normed, half]) =
                            set.slots([stream_slot], [normed_slot, half_slot])?;
                        sk.stream_norm(read_shape, stream, gain(first_gain)?, normed, Some(half))
                    })?;
                    this.half_given.set(true);
                } else if bf16 {
                    batch.encode(move |set| {
                        let ([stream], [normed]) = set.slots([stream_slot], [normed_slot])?;
                        sk.stream_norm_bf16(read_shape, stream, gain(first_gain)?, normed)
                    })?;
                } else {
                    batch.encode(move |set| {
                        let ([stream], [normed]) = set.slots([stream_slot], [normed_slot])?;
                        sk.stream_norm(
                            read_shape,
                            stream,
                            gain(first_gain)?,
                            normed,
                            None::<MetalViewMut<'_>>,
                        )
                    })?;
                }
            }
            // **A read**: the `[down | inject]` product of the normed stream, the mix's activations and scalars, the
            // `up` product and the block input `BLOCK_INPUT`.
            // **Where the `up` product takes the affine prompt product** (a prompt chunk's pass), the block input is its
            // epilogue (`gemm_affine_mix_read`, the plain read's words): the mix's activations are written only as their
            // half copy, in `UP`, which the folded read reads in place of its rows, and the block input's half copy is
            // written to `HALF` beside it; that copy stands for the next product where `gives` (every layer's read, and
            // the final one where the head reads the block input's every row).
            // whether the product that reads the next read's block input reads a half copy (several decode rows)
            let mut next_reads_half: bool;
            macro_rules! read {
                ($read:expr, $shape:expr, $injects:expr) => {{ read!($read, $shape, $injects, None, true) }};
                ($read:expr, $shape:expr, $injects:expr, $copy:expr) => {{
                    read!($read, $shape, $injects, $copy, true)
                }};
                ($read:expr, $shape:expr, $injects:expr, $copy:expr, $gives:expr) => {{
                    let read: StreamRead = $read;
                    let copy: Option<usize> = $copy;
                    let shape: StreamReadShape = $shape;
                    let gives: bool = $gives;
                    if two_launch_reads {
                        // a lone row's pass: no prompt expert tiles read a copy
                        let _ = copy;
                        let (down, up) = read_planes(read, $injects).ok_or_else(|| {
                            malformed("a read of two launches lost its lone planes".to_owned())
                        })?;
                        let write = std::mem::take(&mut pending_write);
                        let (earlier, next) = (
                            scalars_at,
                            if scalars_at == slot(SCALARS) {
                                slot(LOW)
                            } else {
                                slot(SCALARS)
                            },
                        );
                        scalars_at = next;
                        let (stream, y, partials, inverses, mixed) = (
                            slot(STREAM),
                            slot(Y),
                            slot(NORMED),
                            slot(DI),
                            slot(BLOCK_INPUT),
                        );
                        let norm = read.norm;
                        let (down_weights, up_weights) = (
                            this.weights(arena, read.down_inject)?,
                            this.weights(arena, read.up)?,
                        );
                        batch.encode(move |set| {
                            let ([stream, y, scalars], [partials, inverses]) =
                                set.slots([stream, y, earlier], [partials, inverses])?;
                            sk.read_down(
                                shape,
                                down,
                                write,
                                (stream, y, scalars, gain(norm)?),
                                down_weights,
                                (partials, inverses),
                            )
                        })?;
                        batch.encode(move |set| {
                            let ([y, scalars, partials, inverses], [stream, mixed, next]) = set
                                .slots(
                                    [y, earlier, partials, inverses],
                                    [stream, mixed, next],
                                )?;
                            sk.read_up(
                                shape,
                                (down, up),
                                write,
                                (y, scalars, gain(norm)?, partials, inverses),
                                up_weights,
                                (stream, mixed, next),
                            )
                        })?;
                        // as the lone products leave them: no half copy stands, no quantization is pending
                        this.half_ready.set(false);
                        this.half_given.set(false);
                        this.qdq_pending.set(false);
                        let _ = gives;
                    } else if bf16 {
                    // (the bf16 road) the `[down | inject]` product into bf16 rows, the mix's activations bf16, and the
                    // `up` product with the block input, written once as bf16, in its epilogue
                    let _ = (copy, gives);
                    let up_shape = this.bf16_up_shape(read.up, width, rows, shape)?;
                    this.stream_product(
                        &mut batch,
                        lone,
                        arena,
                        read.down_inject,
                        rank + $injects,
                        rows,
                        slot(NORMED),
                        slot(DI),
                        slot(HALF),
                        true,
                    )?;
                    let (di, low, scalars) = (slot(DI), slot(UP), slot(SCALARS));
                    batch.encode(move |set| {
                        let ([di], [low, scalars]) = set.slots([di], [low, scalars])?;
                        sk.stream_mix_scalars_bf16(shape, di, low, scalars)
                    })?;
                    let up_weights = this.weights(arena, read.up)?;
                    let (normed, mixed) = (slot(NORMED), slot(BLOCK_INPUT));
                    batch.encode(move |set| {
                        let ([low, normed], [mixed]) = set.slots([low, normed], [mixed])?;
                        kernels.gemm_affine_mix_read_bf16(
                            up_shape, shape, up_weights, low, normed, mixed,
                        )
                    })?;
                    } else if let Some(up_shape) = this.mix_read_fuses(lone, read.up, width, rows, shape)? {
                    this.stream_product(
                        &mut batch,
                        lone,
                        arena,
                        read.down_inject,
                        rank + $injects,
                        rows,
                        slot(NORMED),
                        slot(DI),
                        slot(HALF),
                        true,
                    )?;
                    let (di, low, scalars) = (slot(DI), slot(UP), slot(SCALARS));
                    batch.encode(move |set| {
                        let ([di], [low, scalars]) = set.slots([di], [low, scalars])?;
                        sk.stream_mix_scalars(shape, di, (low, true), scalars)
                    })?;
                    let up_weights = this.weights(arena, read.up)?;
                    let (low, normed, mixed, half, copy_at) = (
                        slot(UP),
                        slot(NORMED),
                        slot(BLOCK_INPUT),
                        slot(HALF),
                        copy.unwrap_or(slot(BLOCK_INPUT_BF16)),
                    );
                    let write_copy = copy.is_some();
                    if fold_stream {
                        let (stream, norm) = (slot(STREAM), read.norm);
                        batch.encode(move |set| {
                            let ([low, stream, inverses], [mixed, half, copy]) =
                                set.slots([low, stream, inverses_slot], [mixed, half, copy_at])?;
                            kernels.gemm_affine_mix_read_stream(
                                up_shape,
                                shape,
                                up_weights,
                                low,
                                (stream, gain(norm)?, inverses),
                                (mixed, half, copy),
                                write_copy,
                            )
                        })?;
                    } else {
                        let _ = normed;
                        batch.encode(move |set| {
                            let ([low, normed], [mixed, half, copy]) =
                                set.slots([low, normed], [mixed, half, copy_at])?;
                            kernels.gemm_affine_mix_read(
                                up_shape,
                                shape,
                                up_weights,
                                low,
                                normed,
                                (mixed, half, copy),
                                write_copy,
                            )
                        })?;
                    }
                    // as the `up` product leaves them as a group's first product (`encode_product_at`), then the block
                    // input's half copy standing for the next group's first product where the read gives it
                    this.half_ready.set(false);
                    this.half_given.set(gives);
                    this.qdq_pending.set(false);
                    this.i8_ready.set(false);
                    } else {
                    this.stream_product(
                        &mut batch,
                        lone,
                        arena,
                        read.down_inject,
                        rank + $injects,
                        rows,
                        slot(NORMED),
                        slot(DI),
                        slot(HALF),
                        true,
                    )?;
                    // (several decode rows) the activations written only as the `up` product's half copy where it
                    // reads one: `LOW` is read by nothing else
                    let up_half = decode_half
                        && this.product_reads_half(lone, read.up, width, rows);
                    let (di, low, scalars) = (
                        slot(DI),
                        if up_half { slot(HALF) } else { slot(LOW) },
                        slot(SCALARS),
                    );
                    batch.encode(move |set| {
                        let ([di], [low, scalars]) = set.slots([di], [low, scalars])?;
                        sk.stream_mix_scalars(shape, di, (low, up_half), scalars)
                    })?;
                    if up_half {
                        this.half_given.set(true);
                    }
                    this.stream_product(
                        &mut batch,
                        lone,
                        arena,
                        read.up,
                        width,
                        rows,
                        slot(LOW),
                        slot(UP),
                        slot(HALF),
                        true,
                    )?;
                    let (up, normed, mixed) = (slot(UP), slot(NORMED), slot(BLOCK_INPUT));
                    if let Some(copy) = copy {
                        batch.encode(move |set| {
                            let ([up, normed], [mixed, copy]) =
                                set.slots([up, normed], [mixed, copy])?;
                            sk.stream_mix_read(shape, up, normed, mixed, Some(copy))
                        })?;
                    } else if gives && next_reads_half {
                        // (several decode rows) the block input's half copy for the product that reads it next
                        let half = slot(HALF);
                        batch.encode(move |set| {
                            let ([up, normed], [mixed, half]) =
                                set.slots([up, normed], [mixed, half])?;
                            sk.stream_mix_read_half(shape, up, normed, mixed, half)
                        })?;
                        this.half_given.set(true);
                    } else {
                        batch.encode(move |set| {
                            let ([up, normed], [mixed]) = set.slots([up, normed], [mixed])?;
                            sk.stream_mix_read(shape, up, normed, mixed, None::<&mut MetalBuffer>)
                        })?;
                    }
                    }
                }};
            }
            // **A write and the next read's norm**: `R_b += s_b · Y`, then the stream normed under `next`.
            // (two-launch reads) the write stands pending for the next read; `now` writes it at once (the n-gram layer's
            // stream is the written one)
            macro_rules! write_stream {
                ($next:expr) => {{ write_stream!($next, false) }};
                ($next:expr, $now:expr) => {{
                    let next: u64 = $next;
                    let (stream, output, scalars, normed) =
                        (slot(STREAM), slot(Y), scalars_at, slot(NORMED));
                    if two_launch_reads && !$now {
                        // the next read takes the write (`stream_read_down_by_branch_affine`)
                        let _ = (next, stream, output, scalars, normed);
                        pending_write = true;
                    } else if fold_stream {
                        batch.encode(move |set| {
                            let ([output, scalars], [stream, inverses, half]) =
                                set.slots([output, scalars], [stream, inverses_slot, half_slot])?;
                            sk.stream_write_norm_inverse(
                                read_shape,
                                stream,
                                output,
                                scalars,
                                gain(next)?,
                                (inverses, half),
                            )
                        })?;
                        this.half_given.set(true);
                    } else if norm_half {
                        batch.encode(move |set| {
                            let ([output, scalars], [stream, normed, half]) =
                                set.slots([output, scalars], [stream, normed, half_slot])?;
                            sk.stream_write_norm(
                                read_shape,
                                stream,
                                output,
                                scalars,
                                gain(next)?,
                                normed,
                                Some(half),
                            )
                        })?;
                        this.half_given.set(true);
                    } else if bf16 {
                        batch.encode(move |set| {
                            let ([output, scalars], [stream, normed]) =
                                set.slots([output, scalars], [stream, normed])?;
                            sk.stream_write_norm_bf16(
                                read_shape,
                                stream,
                                output,
                                scalars,
                                gain(next)?,
                                normed,
                            )
                        })?;
                    } else {
                        batch.encode(move |set| {
                            let ([output, scalars], [stream, normed]) =
                                set.slots([output, scalars], [stream, normed])?;
                            sk.stream_write_norm(
                                read_shape,
                                stream,
                                output,
                                scalars,
                                gain(next)?,
                                normed,
                                None::<MetalViewMut<'_>>,
                            )
                        })?;
                    }
                }};
            }
            let mut attention_ordinal = 0_usize;
            let mut recurrent_ordinal = 0_usize;
            for (layer_index, (layer, kind)) in this.plan.layers.iter().zip(&this.seats).enumerate()
            {
                let stream_layer = parts
                    .layers
                    .get(layer_index)
                    .ok_or_else(|| malformed("a layer with no stream part".to_owned()))?;
                // a test's layer instrument reads the stream a stopped pass leaves in the `STREAM` role: a write the
                // two-launch reads left pending for the next read is written there first, as the n-gram layer writes it
                // (so a lone decode row stopped by the instrument still runs its reads in two launches; the instrument's
                // own check, `qwen4_35b_a3b_stream_follows_the_oracle_layer_by_layer`, stops prompt passes, which read in
                // five)
                #[cfg(test)]
                if program.cut_before == Some(layer_index) {
                    if std::mem::take(&mut pending_write) {
                        write_stream!(stream_layer.attn.norm, true);
                    }
                    program.cut_bf16.set(bf16);
                    break;
                }
                // **a cut pass's segment runs its own layers** (ABI 80): the ones before it ran in the segments before,
                // the attention layers' ordinal stepping past them as those segments' did
                if let Some(segment) = segment {
                    if layer_index >= segment.to {
                        break;
                    }
                    if layer_index < segment.from {
                        if matches!(kind, Seat::Attention { .. }) {
                            attention_ordinal += 1;
                        } else {
                            recurrent_ordinal += 1;
                        }
                        continue;
                    }
                }
                if count <= FLUSH_MAX_ROWS
                    && layer_index > 0
                    && (layer_index == 2 || layer_index % FLUSH_LAYERS == 0)
                {
                    batch.flush()?;
                }
                // **The n-gram layer** adds its rows to the stream before the mixer's read, which norms it again.
                if layer_index == parts.ngram.layer {
                    // (ABI 79) a round whose tokens were read on the device waits here for its side rows, staged behind it
                    if let Some(wait) = chain.and_then(|chain| chain.behind) {
                        let (event, value) = wait.event();
                        batch.flush_behind(event, value)?;
                    }
                    let ngram = parts.ngram;
                    let history = program
                        .places
                        .history
                        .ok_or_else(|| malformed("no n-gram history place".to_owned()))?;
                    // (two-launch reads) the gate reads the written stream: a pending write is written here
                    if std::mem::take(&mut pending_write) {
                        write_stream!(stream_layer.attn.norm, true);
                    }
                    // its products read the embedded rows: the norm's half copy before them is not theirs (the norm
                    // after them makes the read's again)
                    this.half_given.set(false);
                    this.stream_product(
                        &mut batch,
                        lone,
                        arena,
                        ngram.key,
                        width,
                        rows,
                        slot(EMBEDDED),
                        slot(NGRAM_KEYS),
                        slot(HALF),
                        true,
                    )?;
                    this.stream_product(
                        &mut batch,
                        lone,
                        arena,
                        ngram.value,
                        hidden,
                        rows,
                        slot(EMBEDDED),
                        slot(NGRAM_VALUES),
                        slot(HALF),
                        false,
                    )?;
                    let (keys_slot, values_slot, gated_slot, nnormed_slot) = (
                        slot(NGRAM_KEYS),
                        slot(NGRAM_VALUES),
                        slot(NGRAM_GATED),
                        slot(NGRAM_NORMED),
                    );
                    let gated_rows = pass_rows.clone();
                    batch.encode(move |set| {
                        let ([stream, keys, values], [gated, normed]) = set.slots(
                            [stream_slot, keys_slot, values_slot],
                            [gated_slot, nnormed_slot],
                        )?;
                        if bf16 {
                            return sk.ngram_gate_bf16(
                                ngram_shape,
                                &gated_rows,
                                stream,
                                keys,
                                values,
                                [
                                    gain(ngram.norm_key)?,
                                    gain(ngram.norm_query)?,
                                    gain(ngram.norm_conv)?,
                                ],
                                gated,
                                normed,
                            );
                        }
                        sk.ngram_gate(
                            ngram_shape,
                            &gated_rows,
                            stream,
                            keys,
                            values,
                            [
                                gain(ngram.norm_key)?,
                                gain(ngram.norm_query)?,
                                gain(ngram.norm_conv)?,
                            ],
                            gated,
                            normed,
                        )
                    })?;
                    // a verify's normed n-gram rows, which a shorter commit's history replays from
                    save_rows!(nnormed_slot, ngram_saves, width * 4);
                    let taps = ngram_shape.taps();
                    for (run, info) in infos.iter().enumerate() {
                        let history_slot = place_slot(run, history)?;
                        let run_rows = info.rows.clone();
                        let (at, length) = (info.offset * width * 4, info.count * width * 4);
                        // the stream's own rows (two bytes a value on the bf16 road)
                        let word = if bf16 { 2 } else { 4 };
                        let (stream_at, stream_length) =
                            (info.offset * width * word, info.count * width * word);
                        let rows_at = info.offset * STREAM_ROW_WORDS * 4;
                        let rows_length = info.count * STREAM_ROW_WORDS * 4;
                        let rows_slot = slot(RUN_ROWS);
                        batch.encode(move |set| {
                            let ([rows_buffer, normed, gated, history], [stream]) = set.slots(
                                [rows_slot, nnormed_slot, gated_slot, history_slot],
                                [stream_slot],
                            )?;
                            let (rows_view, normed, gated, conv, stream) = (
                                MetalView::new(rows_buffer, rows_at, rows_length)?,
                                MetalView::new(normed, at, length)?,
                                MetalView::new(gated, at, length)?,
                                vector_view(vectors, ngram.conv, width * taps)?,
                                MetalViewMut::new(stream, stream_at, stream_length)?,
                            );
                            if bf16 {
                                return sk.ngram_conv_bf16(
                                    ngram_shape,
                                    &run_rows,
                                    rows_view,
                                    normed,
                                    gated,
                                    history,
                                    conv,
                                    stream,
                                );
                            }
                            sk.ngram_conv(
                                ngram_shape,
                                &run_rows,
                                rows_view,
                                normed,
                                gated,
                                history,
                                conv,
                                stream,
                            )
                        })?;
                        let run_rows = info.rows.clone();
                        batch.encode(move |set| {
                            let ([rows_buffer, normed], [history]) =
                                set.slots([rows_slot, nnormed_slot], [history_slot])?;
                            sk.ngram_keep(
                                ngram_shape,
                                &run_rows,
                                MetalView::new(rows_buffer, rows_at, rows_length)?,
                                MetalView::new(normed, at, length)?,
                                history,
                            )
                        })?;
                    }
                    let norm = stream_layer.attn.norm;
                    if two_launch_reads {
                        // the read norms the stream itself
                    } else if fold_stream {
                        batch.encode(move |set| {
                            let ([stream], [inverses, half]) =
                                set.slots([stream_slot], [inverses_slot, half_slot])?;
                            sk.stream_norm_inverse(
                                read_shape,
                                stream,
                                gain(norm)?,
                                (inverses, half),
                            )
                        })?;
                        this.half_given.set(true);
                    } else if norm_half {
                        batch.encode(move |set| {
                            let ([stream], [normed, half]) =
                                set.slots([stream_slot], [normed_slot, half_slot])?;
                            sk.stream_norm(read_shape, stream, gain(norm)?, normed, Some(half))
                        })?;
                        this.half_given.set(true);
                    } else if bf16 {
                        batch.encode(move |set| {
                            let ([stream], [normed]) = set.slots([stream_slot], [normed_slot])?;
                            sk.stream_norm_bf16(read_shape, stream, gain(norm)?, normed)
                        })?;
                    } else {
                        batch.encode(move |set| {
                            let ([stream], [normed]) = set.slots([stream_slot], [normed_slot])?;
                            sk.stream_norm(
                                read_shape,
                                stream,
                                gain(norm)?,
                                normed,
                                None::<MetalViewMut<'_>>,
                            )
                        })?;
                    }
                }
                // the mixer's first product: a recurrent layer's `qkv`, an attention layer's query (its key where the
                // last layer projects no query)
                next_reads_half = decode_half
                    && match (layer.qkv, layer.query, layer.key) {
                        (Some(qkv), None, _) => this.product_reads_half(lone, qkv, channels, rows),
                        (None, Some(query), Some(key)) => {
                            this.product_reads_half(lone, query, 2 * attended_width, rows)
                                && this.product_reads_half(lone, key, kv, rows)
                        }
                        _ => false,
                    };
                read!(stream_layer.attn, read_shape, branches);
                // **A DFlash tap** (TF-P02-140): the drafter's target layer `L` is read as layer `L + 1`'s mixed stream,
                // the block input its mixer takes, `stride` rows a tap
                if let Some(captured) = capture_layers
                    .iter()
                    .position(|target| target + 1 == layer_index)
                {
                    let source_slot = slot(BLOCK_INPUT);
                    let row_bytes = count * hidden * 4;
                    let at_bytes = (captured * capture_stride + capture_first) * hidden * 4;
                    let words = narrow(count * hidden, "capture")?;
                    batch.encode(move |set| {
                        let ([source], [target]) = set.slots([source_slot], [capture_slot])?;
                        let target = MetalViewMut::new(target, at_bytes, row_bytes)?;
                        // the drafter reads `f32` taps: the bf16 road's block input widened exactly
                        if bf16 {
                            return kernels.widen_bf16_f32(
                                words,
                                MetalView::new(source, 0, row_bytes / 2)?,
                                target,
                            );
                        }
                        kernels.copy_f32(words, MetalView::new(source, 0, row_bytes)?, target)
                    })?;
                }
                match (*kind, layer.qkv, layer.query) {
                    (
                        Seat::Recurrence {
                            state: state_place,
                            window,
                        },
                        Some(qkv_plane),
                        None,
                    ) => {
                        let (Some(z_plane), Some(alpha_plane), Some(beta_plane), Some(out_plane)) =
                            (layer.gate, layer.alpha, layer.beta, layer.ssm_out)
                        else {
                            return Err(malformed(
                                "a recurrent layer lost one of its planes".to_owned(),
                            ));
                        };
                        let products = [
                            (qkv_plane, channels, slot(MIXED)),
                            (z_plane, inner, slot(Z)),
                            (alpha_plane, value_heads, slot(ALPHA)),
                            (beta_plane, value_heads, slot(BETA)),
                        ];
                        // **A lone decode row's recurrent mixer in two launches** (`stream_lone_rows_conv_affine`,
                        // `stream_gdn_step_h16` or `_f32` by the state, the launches' words): the four products with the convolution, then the
                        // norms, the delta rule and the gated output norm, a threadgroup a value head
                        let gdn_taps = size(f.conv_kernel)?;
                        let gdn_planes = {
                            let mut planes = Vec::with_capacity(4);
                            for (plane, rows_read, _) in products {
                                if let Some(lone_plane) =
                                    this.lone_plane(lone, rows, plane, rows_read)
                                {
                                    planes.push(lone_plane);
                                }
                            }
                            <[LonePlane; 4]>::try_from(planes).ok()
                        };
                        let gdn_fused = lone
                            && state == 128
                            && infos.len() == 1
                            && infos
                                .iter()
                                .all(|info| info.count == 1 && info.save_at.is_none())
                            && gdn_planes.is_some_and(|planes| {
                                planes
                                    .iter()
                                    .all(|plane| plane.columns == planes[0].columns)
                                    && u32::try_from(gdn_taps).is_ok_and(|taps| {
                                        sk.recurrent_two_launches_serve(kernels, &planes, taps)
                                    })
                            });
                        let attended = slot(ATTENDED);
                        if let (true, Some(planes)) = (gdn_fused, gdn_planes) {
                            let weights = [
                                this.weights(arena, products[0].0)?,
                                this.weights(arena, products[1].0)?,
                                this.weights(arena, products[2].0)?,
                                this.weights(arena, products[3].0)?,
                            ];
                            let (convolved, z) = (slot(CONVOLVED), slot(Z));
                            let (alpha, beta) = (slot(ALPHA), slot(BETA));
                            let window_slot = place_slot(0, window)?;
                            let state_slot = place_slot(0, state_place)?;
                            let (conv_weight, ssm_a, dt_bias, ssm_norm) =
                                (layer.conv, layer.ssm_a, layer.dt_bias, layer.ssm_norm);
                            let taps = narrow(gdn_taps, "taps")?;
                            let block_input = slot(BLOCK_INPUT);
                            batch.encode(move |set| {
                                let ([source], [convolved, z, alpha, beta, history]) = set.slots(
                                    [block_input],
                                    [convolved, z, alpha, beta, window_slot],
                                )?;
                                sk.lone_rows_conv(
                                    planes,
                                    weights,
                                    source,
                                    [convolved, z, alpha, beta],
                                    (
                                        vector_view(vectors, conv_weight, channels * gdn_taps)?,
                                        taps,
                                    ),
                                    history,
                                )
                            })?;
                            // as the lone road leaves them: no half copy stands, no quantization is pending
                            this.half_ready.set(false);
                            this.half_given.set(false);
                            this.qdq_pending.set(false);
                            let delta = DeltaShape::new(
                                1,
                                narrow(key_heads, "key heads")?,
                                narrow(value_heads, "value heads")?,
                                narrow(state, "state")?,
                                (state as f32).sqrt().recip(),
                            )?
                            .with_order(order)?;
                            let norm_epsilon = delta_norm.epsilon();
                            batch.encode(move |set| {
                                let ([convolved, alpha, beta, gate], [state_view, output]) =
                                    set.slots([convolved, alpha, beta, z], [state_slot, attended])?;
                                sk.gdn_step(
                                    kernels,
                                    delta,
                                    (epsilon, norm_epsilon),
                                    (
                                        convolved,
                                        alpha,
                                        beta,
                                        vector_view(vectors, dt_bias, value_heads)?,
                                        vector_view(vectors, ssm_a, value_heads)?,
                                    ),
                                    state_view,
                                    (vector_view(vectors, ssm_norm, state)?, gate),
                                    output,
                                )
                            })?;
                            recurrent_ordinal += 1;
                        } else {
                            let fused = this.stream_lone_four(
                                &mut batch,
                                sk,
                                lone,
                                rows,
                                arena,
                                products,
                                slot(BLOCK_INPUT),
                            )?;
                            for (index, (plane, rows_read, output)) in
                                products.into_iter().enumerate().filter(|_| !fused)
                            {
                                this.stream_product(
                                    &mut batch,
                                    lone,
                                    arena,
                                    plane,
                                    rows_read,
                                    rows,
                                    slot(BLOCK_INPUT),
                                    output,
                                    slot(HALF),
                                    index == 0,
                                )?;
                            }
                            let (mixed, convolved, z) = (slot(MIXED), slot(CONVOLVED), slot(Z));
                            let (alpha, beta, delta_out) = (slot(ALPHA), slot(BETA), slot(DELTA));
                            let (conv_weight, ssm_a, dt_bias, ssm_norm) =
                                (layer.conv, layer.ssm_a, layer.dt_bias, layer.ssm_norm);
                            let taps = size(f.conv_kernel)?;
                            // a row's bytes in the activations' word (two on the bf16 road)
                            let word = if bf16 { 2 } else { 4 };
                            let (channel_row, gate_row, inner_row) =
                                (channels * word, value_heads * word, inner * word);
                            // a verify's inputs of the recurrence, which a shorter commit replays from
                            let saves = saves_at + 3 * recurrent_ordinal;
                            save_rows!(mixed, saves, channel_row);
                            save_rows!(alpha, saves + 1, gate_row);
                            save_rows!(beta, saves + 2, gate_row);
                            // **the convolution and the query and key heads' l2 norms in one launch** where the heads
                            // are whole SIMD rows (`gdn_prework_f32`, the two kernels' words), else the two launches
                            let (state_width, normed_heads) =
                                (narrow(state, "state")?, narrow(2 * key_heads, "key heads")?);
                            // **(the seats form) every run's prework and delta rule in one launch each** where every run
                            // has the same rows, its heads are whole SIMD rows and its pass is the parts kernel's
                            let run_rows = infos.first().map_or(0, |info| info.count);
                            let seats_prework = PreworkShape::new(
                                ConvShape::new(
                                    narrow(run_rows, "tokens")?,
                                    narrow(channels, "channels")?,
                                    narrow(taps, "taps")?,
                                )?,
                                state_width,
                                normed_heads,
                                epsilon,
                            )
                            .ok()
                            .filter(|_| {
                                seat_rows.is_some()
                                    && state == 128
                                    && run_rows <= crate::kernels::DELTA_PARTS_MOST_TOKENS as usize
                                    && infos.iter().all(|info| info.count == run_rows)
                            });
                            if let Some(prework) = seats_prework {
                                let windows: Vec<usize> = (0..infos.len())
                                    .map(|run| place_slot(run, window))
                                    .collect::<AppleResult<_>>()?;
                                let states: Vec<usize> = (0..infos.len())
                                    .map(|run| place_slot(run, state_place))
                                    .collect::<AppleResult<_>>()?;
                                batch.encode(move |set| {
                                    let ([input], [output], windows) =
                                        set.slots_and_places([mixed], [convolved], &windows)?;
                                    sk.prework_seats(
                                        prework,
                                        input,
                                        vector_view(vectors, conv_weight, channels * taps)?,
                                        windows,
                                        output,
                                    )
                                })?;
                                let delta = DeltaShape::new(
                                    narrow(run_rows, "tokens")?,
                                    narrow(key_heads, "key heads")?,
                                    narrow(value_heads, "value heads")?,
                                    narrow(state, "state")?,
                                    (state as f32).sqrt().recip(),
                                )?
                                .with_order(order)?;
                                let half = kernels.state_is_half(128);
                                batch.encode(move |set| {
                                    let ([input, alpha, beta], [output], states) = set
                                        .slots_and_places(
                                            [convolved, alpha, beta],
                                            [delta_out],
                                            &states,
                                        )?;
                                    sk.delta_seats(
                                        delta,
                                        half,
                                        (input, alpha, beta),
                                        (
                                            vector_view(vectors, dt_bias, value_heads)?,
                                            vector_view(vectors, ssm_a, value_heads)?,
                                        ),
                                        states,
                                        output,
                                    )
                                })?;
                            } else {
                                // each run's own word: a run the fused launch took has its norms already
                                let mut fused = vec![false; infos.len()];
                                let mut first_dispatch = true;
                                for (run, info) in infos.iter().enumerate() {
                                    let run_rows = narrow(info.count, "tokens")?;
                                    let conv_shape = ConvShape::new(
                                        run_rows,
                                        narrow(channels, "channels")?,
                                        narrow(taps, "taps")?,
                                    )?;
                                    let prework = PreworkShape::new(
                                        conv_shape,
                                        state_width,
                                        normed_heads,
                                        epsilon,
                                    )
                                    .ok();
                                    fused[run] = prework.is_some();
                                    let window_slot = place_slot(run, window)?;
                                    let (at, length) =
                                        (info.offset * channel_row, info.count * channel_row);
                                    encode_grouped!(batch, first_dispatch, |set| {
                                        let ([input], [history, output]) =
                                            set.slots([mixed], [window_slot, convolved])?;
                                        let (input, weight, output) = (
                                            MetalView::new(input, at, length)?,
                                            vector_view(vectors, conv_weight, channels * taps)?,
                                            MetalViewMut::new(output, at, length)?,
                                        );
                                        match prework {
                                            Some(prework) if bf16 => kernels.gdn_prework_bf16(
                                                prework, input, weight, history, output,
                                            ),
                                            Some(prework) => kernels.gdn_prework_f32(
                                                prework, input, weight, history, output,
                                            ),
                                            None if bf16 => {
                                                Err(crate::error::MetalError::InvalidShape {
                                                    kernel: "gdn_prework_bf16",
                                                    reason:
                                                        "the bf16 road's heads are whole SIMD rows"
                                                            .to_owned(),
                                                })
                                            }
                                            None => kernels.causal_conv_silu_f32(
                                                conv_shape, input, weight, history, output,
                                            ),
                                        }
                                    });
                                }
                                let mut first_dispatch = true;
                                for (_, info) in
                                    infos.iter().enumerate().filter(|(run, _)| !fused[*run])
                                {
                                    let l2 = L2NormShape::new(
                                        narrow(info.count * 2 * key_heads, "l2 rows")?,
                                        narrow(state, "state")?,
                                        epsilon,
                                    )?
                                    .grouped(
                                        narrow(2 * key_heads, "key heads")?,
                                        narrow(channels, "channels")?,
                                    )?;
                                    let (at, length) =
                                        (info.offset * channel_row, info.count * channel_row);
                                    encode_grouped!(batch, first_dispatch, |set| {
                                        let ([], [values]) = set.slots([], [convolved])?;
                                        kernels
                                            .l2_norm_f32(l2, MetalViewMut::new(values, at, length)?)
                                    });
                                }
                                let mut first_dispatch = true;
                                for (run, info) in infos.iter().enumerate() {
                                    let delta = DeltaShape::new(
                                        narrow(info.count, "tokens")?,
                                        narrow(key_heads, "key heads")?,
                                        narrow(value_heads, "value heads")?,
                                        narrow(state, "state")?,
                                        (state as f32).sqrt().recip(),
                                    )?
                                    .with_order(order)?;
                                    let state_slot = place_slot(run, state_place)?;
                                    let (at, length) =
                                        (info.offset * channel_row, info.count * channel_row);
                                    let (gate_at, gate_length) =
                                        (info.offset * gate_row, info.count * gate_row);
                                    let (out_at, out_length) =
                                        (info.offset * inner_row, info.count * inner_row);
                                    encode_grouped!(batch, first_dispatch, |set| {
                                        let ([input, alpha, beta], [state, output]) = set.slots(
                                            [convolved, alpha, beta],
                                            [state_slot, delta_out],
                                        )?;
                                        if bf16 {
                                            return kernels.gated_delta_bf16(
                                                delta,
                                                MetalView::new(input, at, length)?,
                                                MetalView::new(alpha, gate_at, gate_length)?,
                                                MetalView::new(beta, gate_at, gate_length)?,
                                                vector_view(vectors, dt_bias, value_heads)?,
                                                vector_view(vectors, ssm_a, value_heads)?,
                                                state,
                                                MetalViewMut::new(output, out_at, out_length)?,
                                            );
                                        }
                                        kernels.gated_delta_f32(
                                            delta,
                                            MetalView::new(input, at, length)?,
                                            MetalView::new(alpha, gate_at, gate_length)?,
                                            MetalView::new(beta, gate_at, gate_length)?,
                                            vector_view(vectors, dt_bias, value_heads)?,
                                            vector_view(vectors, ssm_a, value_heads)?,
                                            state,
                                            MetalViewMut::new(output, out_at, out_length)?,
                                        )
                                    });
                                }
                            }
                            recurrent_ordinal += 1;
                            // the output norm and its sigmoid gate in one launch (`stream_norm_gate_f32`, the two kernels'
                            // words), with the half copy the output product reads where it reads one
                            // (`stream_norm_gate_f16`, `f32_to_f16`'s bits)
                            if bf16 {
                                batch.encode(move |set| {
                                    let ([input, gate], [output]) =
                                        set.slots([delta_out, z], [attended])?;
                                    sk.norm_gate_bf16(
                                        delta_norm,
                                        delta_gate,
                                        (input, vector_view(vectors, ssm_norm, state)?, gate),
                                        output,
                                    )
                                })?;
                            } else if this.product_reads_half(lone, out_plane, hidden, rows) {
                                let half = slot(HALF);
                                batch.encode(move |set| {
                                    let ([input, gate], [output, half]) =
                                        set.slots([delta_out, z], [attended, half])?;
                                    sk.norm_gate(
                                        delta_norm,
                                        delta_gate,
                                        (input, vector_view(vectors, ssm_norm, state)?, gate),
                                        output,
                                        Some(half),
                                    )
                                })?;
                                this.half_given.set(true);
                            } else {
                                batch.encode(move |set| {
                                    let ([input, gate], [output]) =
                                        set.slots([delta_out, z], [attended])?;
                                    sk.norm_gate(
                                        delta_norm,
                                        delta_gate,
                                        (input, vector_view(vectors, ssm_norm, state)?, gate),
                                        output,
                                        None::<&mut MetalBuffer>,
                                    )
                                })?;
                            }
                        }
                        this.stream_out_product(
                            &mut batch,
                            sk,
                            lone,
                            arena,
                            out_plane,
                            hidden,
                            rows,
                            (attended, slot(Y), slot(HALF)),
                        )?;
                    }
                    (Seat::Attention { keys, values }, None, Some(query_plane)) => {
                        let (Some(key_plane), Some(value_plane), Some(output_plane)) =
                            (layer.key, layer.value, layer.output)
                        else {
                            return Err(malformed(
                                "an attention layer lost one of its planes".to_owned(),
                            ));
                        };
                        let (Some(index), Some(index_plane)) = (
                            stream_layer.index,
                            program.index_planes.get(layer_index).copied().flatten(),
                        ) else {
                            return Err(malformed(
                                "an attention layer of the Stream program with no indexer"
                                    .to_owned(),
                            ));
                        };
                        let lane = *program
                            .places
                            .lanes
                            .get(attention_ordinal)
                            .ok_or(AppleRefusal::OutOfRange)?;
                        let ring = *program
                            .places
                            .rings
                            .get(attention_ordinal)
                            .ok_or(AppleRefusal::OutOfRange)?;
                        attention_ordinal += 1;
                        let products = [
                            (query_plane, 2 * attended_width, slot(QPROJ)),
                            (key_plane, kv, slot(KEY)),
                            (value_plane, kv, slot(VALUE)),
                            (index_plane, QSA_PROJECTED, slot(INDEX)),
                        ];
                        let fused = this.stream_lone_four(
                            &mut batch,
                            sk,
                            lone,
                            rows,
                            arena,
                            products,
                            slot(BLOCK_INPUT),
                        )?;
                        // (item 6) the last layer of a pass that answers nothing projects no query: its keys, values and
                        // index rows only, the key product the group's first
                        let tail = tail_unrun && layer_index == last_layer;
                        let first_product = usize::from(tail);
                        for (index, (plane, rows_read, output)) in products
                            .into_iter()
                            .enumerate()
                            .filter(|(index, _)| !fused && *index >= first_product)
                        {
                            this.stream_product(
                                &mut batch,
                                lone,
                                arena,
                                plane,
                                rows_read,
                                rows,
                                slot(BLOCK_INPUT),
                                output,
                                slot(HALF),
                                index == first_product,
                            )?;
                        }
                        let (projection, key, value) = (slot(QPROJ), slot(KEY), slot(VALUE));
                        let (query, key_normed, attended) =
                            (slot(QUERY), slot(KEY_NORMED), slot(ATTENDED));
                        let (q_norm, k_norm) = (layer.q_norm, layer.k_norm);
                        let rotary = slot(ROTARY);
                        // (item 6) where no query launch stands before the key's to order it behind the products, the
                        // key's norm and rotation wait on their own
                        macro_rules! key_launches {
                            ($encode:ident) => {{
                                batch.$encode(move |set| {
                                    let ([input], [output]) = set.slots([key], [key_normed])?;
                                    let weight = vector_view(vectors, k_norm, head_dim)?;
                                    if bf16 {
                                        return kernels
                                            .rms_norm_bf16_f32(key_norm, input, weight, output);
                                    }
                                    kernels.rms_norm_f32(key_norm, input, weight, output)
                                })?;
                            }};
                            ($encode:ident, rotary) => {{
                                batch.$encode(move |set| {
                                    let ([table], [values]) = set.slots([rotary], [key_normed])?;
                                    kernels.rotary_f32(key_rotary, values, table)
                                })?;
                            }};
                        }
                        // **a lone decode row's prep in one launch** (`stream_attn_prep_one_row_f32`): the norms, the
                        // turns and the keys' and values' append, those launches' words
                        let prep_fused = lone
                            && !bf16
                            && !tail
                            && seat_rows.is_none()
                            && infos.len() == 1
                            && infos[0].count == 1
                            && sk.attn_prep_serves(
                                (
                                    narrow(heads, "heads")?,
                                    narrow(kv_heads, "key heads")?,
                                    narrow(head_dim, "head width")?,
                                    query_rotary.pairs(),
                                ),
                                paging,
                            );
                        if prep_fused {
                            let (heads, kv_heads, width) = (
                                narrow(heads, "heads")?,
                                narrow(kv_heads, "key heads")?,
                                narrow(head_dim, "head width")?,
                            );
                            let pairs = query_rotary.pairs();
                            let position = narrow(infos[0].first, "position")?;
                            let table = tables[0];
                            batch.encode(move |set| {
                                let (
                                    [input, key_in, value_in, table_values],
                                    [query, key_normed, key_cache, value_cache],
                                ) = set.slots(
                                    [projection, key, value, rotary],
                                    [query, key_normed, keys, values],
                                )?;
                                sk.attn_prep_one_row(
                                    (heads, kv_heads, width, pairs, epsilon),
                                    paging,
                                    position,
                                    (input, key_in, value_in),
                                    (
                                        vector_view(vectors, q_norm, head_dim)?,
                                        vector_view(vectors, k_norm, head_dim)?,
                                        table_values,
                                    ),
                                    (query, key_normed),
                                    table,
                                    (key_cache, value_cache),
                                )
                            })?;
                        } else if tail {
                            key_launches!(encode);
                            key_launches!(encode, rotary);
                        } else {
                            batch.encode(move |set| {
                                let ([input], [output]) = set.slots([projection], [query])?;
                                let weight = vector_view(vectors, q_norm, head_dim)?;
                                if bf16 {
                                    return kernels
                                        .rms_norm_bf16_f32(query_norm, input, weight, output);
                                }
                                kernels.rms_norm_f32(query_norm, input, weight, output)
                            })?;
                            key_launches!(encode_unordered);
                            batch.encode(move |set| {
                                let ([table], [values]) = set.slots([rotary], [query])?;
                                kernels.rotary_f32(query_rotary, values, table)
                            })?;
                            key_launches!(encode_unordered, rotary);
                        }
                        if prep_fused {
                            // (the keys and values went in with the prep)
                        } else if let Some((seat_rows, _)) = &seat_rows {
                            // (the seats form) every run's keys and values in one launch
                            let rows_seats = seat_rows.clone();
                            let rows_slot = slot(RUN_ROWS);
                            let seats_at = count * STREAM_ROW_WORDS * 4;
                            batch.encode(move |set| {
                                let ([rows_buffer, keys_in, values_in], [key_cache, value_cache]) =
                                    set.slots([rows_slot, key_normed, value], [keys, values])?;
                                sk.kv_append_rows(
                                    paging,
                                    &rows_seats,
                                    MetalView::new(rows_buffer, seats_at, seats_at)?,
                                    (keys_in, values_in),
                                    whole_table,
                                    (key_cache, value_cache),
                                )
                            })?;
                        } else {
                            let mut first_dispatch = true;
                            // the normed keys are `f32` on either road, the values bf16 on the bf16 road
                            for (source_slot, cache, plane, source_bf16) in [
                                (key_normed, keys, KvPlane::Key, false),
                                (value, values, KvPlane::Value, bf16),
                            ] {
                                let kv_row_bytes = kv * if source_bf16 { 2 } else { 4 };
                                for (run, info) in infos.iter().enumerate() {
                                    let table = tables[run];
                                    let append = PagedAppendShape::new(
                                        paging,
                                        narrow(info.first, "position")?,
                                        narrow(info.count, "tokens")?,
                                    )?;
                                    let (at, length) =
                                        (info.offset * kv_row_bytes, info.count * kv_row_bytes);
                                    encode_grouped!(batch, first_dispatch, |set| {
                                        let ([source], [cache]) =
                                            set.slots([source_slot], [cache])?;
                                        if source_bf16 {
                                            return kernels.kv_append_paged_bf16(
                                                append,
                                                plane,
                                                MetalView::new(source, at, length)?,
                                                table,
                                                cache,
                                            );
                                        }
                                        kernels.kv_append_paged(
                                            append,
                                            plane,
                                            MetalView::new(source, at, length)?,
                                            table,
                                            cache,
                                        )
                                    });
                                }
                            }
                        }
                        let (index_slot, queries_slot, scores_slot, mask_slot) =
                            (slot(INDEX), slot(INDEX_QUERIES), slot(SCORES), slot(MASK));
                        let (rows_slot, turns_slot, partials_slot) =
                            (slot(RUN_ROWS), slot(TURNS), slot(PARTIALS));
                        // **The output gate inside the attention's writes** (`MaskedAttentionShape::gated`): where the
                        // gate is `sigmoid_gate_f32` (no bf16 road, no half copy for the output product, not a prompt
                        // chunk, not a tail left unrun), each output is written gated by the attention or its combine,
                        // the gate's expression on the same value, and the gate's launch goes. The gates are the query
                        // product's rows past each head's query: (row, head)'s at `(row · heads + head) · 2 · head_dim
                        // + head_dim`.
                        let gate_inside = !prompt_pass
                            && !bf16
                            && !tail
                            && !this.product_reads_half(lone, output_plane, hidden, rows);
                        let gate_stride = 2 * head_dim;
                        let gated = |attention: MaskedAttentionShape| {
                            if gate_inside {
                                attention.gated(gate_stride)
                            } else {
                                Ok(attention)
                            }
                        };
                        let (gate_slot, gate_first) = if gate_inside {
                            (projection, head_dim * 4)
                        } else {
                            (query, 0)
                        };
                        let (query_gain, key_gain) = (index.query_norm, index.key_norm);
                        // a verify's projected index rows, whose raw keys a shorter commit's ring replays from
                        save_rows!(
                            index_slot,
                            index_saves + attention_ordinal - 1,
                            QSA_PROJECTED * 4
                        );
                        if let Some((seat_rows, qsa)) = &seat_rows {
                            let qsa = *qsa;
                            let n = count;
                            let rings: Vec<usize> = (0..infos.len())
                                .map(|run| place_slot(run, ring))
                                .collect::<AppleResult<_>>()?;
                            // **No selection where no row selects**: the attention walks every block each row
                            // attends, what the selection's mask gives it there (`MaskedAttentionShape::every_block`)
                            let selects = index_scored_pass(
                                infos.iter().map(|info| (info.first, info.count)),
                            );
                            let attention = gated(MaskedAttentionShape::new(
                                heads,
                                kv_heads,
                                head_dim,
                                qsa.mask_stride(),
                            )?)?;
                            let attention = if selects {
                                attention
                            } else {
                                attention.every_block()
                            };
                            let rows_view = (n * STREAM_ROW_WORDS * 4, n * STREAM_ROW_WORDS * 4);
                            let projected = (0, n * QSA_PROJECTED * 4);
                            let turns_view = (0, n * QSA_TURNS * 4);
                            let index_queries = (0, n * INDEX_HEADS * INDEX_WIDTH * 4);
                            let scores = (0, n * qsa.score_stride() * 4);
                            let mask = (0, n * qsa.mask_stride() * 4);
                            let main = (0, n * attended_width * 4);
                            let gate_view = if gate_inside {
                                (gate_first, attention.gate_bytes(n))
                            } else {
                                main
                            };
                            let parts = (0, attention.partial_bytes(n));
                            let run_rows = seat_rows.clone();
                            let prep_rings = rings.clone();
                            batch.encode(move |set| {
                                let (
                                    [rows_buffer, projected_buffer, turns],
                                    [queries, lane],
                                    rings,
                                ) = set.slots_and_places(
                                    [rows_slot, index_slot, turns_slot],
                                    [queries_slot, lane],
                                    &prep_rings,
                                )?;
                                sk.qsa_prep_seats(
                                    qsa,
                                    &run_rows,
                                    MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                    MetalView::new(projected_buffer, projected.0, projected.1)?,
                                    MetalView::new(turns, turns_view.0, turns_view.1)?,
                                    [
                                        vector_view(vectors, query_gain, INDEX_WIDTH)?,
                                        vector_view(vectors, key_gain, INDEX_WIDTH)?,
                                    ],
                                    rings,
                                    whole_table,
                                    MetalViewMut::new(queries, index_queries.0, index_queries.1)?,
                                    lane,
                                )
                            })?;
                            // every run one row: the prep wrote the rings (`StreamRows::rings_in_prep`)
                            if !seat_rows.rings_in_prep() {
                                let run_rows = seat_rows.clone();
                                batch.encode(move |set| {
                                    let ([rows_buffer, projected_buffer], [], rings) =
                                        set.slots_and_places([rows_slot, index_slot], [], &rings)?;
                                    sk.qsa_ring_seats(
                                        qsa,
                                        &run_rows,
                                        MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                        MetalView::new(projected_buffer, projected.0, projected.1)?,
                                        rings,
                                    )
                                })?;
                            }
                            // (item 6) the lanes and the rings written, the tail's rows attend nothing
                            if !tail {
                                // the scores and the selection only where a row selects (`index_scored_pass`)
                                if selects {
                                    let run_rows = seat_rows.clone();
                                    batch.encode(move |set| {
                                        let ([rows_buffer, queries, lane], [scores_buffer]) = set
                                            .slots(
                                            [rows_slot, queries_slot, lane],
                                            [scores_slot],
                                        )?;
                                        sk.qsa_scores(
                                            qsa,
                                            &run_rows,
                                            MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                            MetalView::new(
                                                queries,
                                                index_queries.0,
                                                index_queries.1,
                                            )?,
                                            lane,
                                            whole_table,
                                            MetalViewMut::new(scores_buffer, scores.0, scores.1)?,
                                        )
                                    })?;
                                    let run_rows = seat_rows.clone();
                                    batch.encode(move |set| {
                                        let ([rows_buffer, scores_buffer], [mask_buffer]) =
                                            set.slots([rows_slot, scores_slot], [mask_slot])?;
                                        sk.qsa_select(
                                            qsa,
                                            &run_rows,
                                            MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                            MetalView::new(scores_buffer, scores.0, scores.1)?,
                                            MetalViewMut::new(mask_buffer, mask.0, mask.1)?,
                                        )
                                    })?;
                                }
                                let run_rows = seat_rows.clone();
                                batch.encode(move |set| {
                                    let (
                                        [
                                            rows_buffer,
                                            query_buffer,
                                            keys,
                                            values,
                                            mask_buffer,
                                            gate_buffer,
                                        ],
                                        [output, partials],
                                    ) = set.slots(
                                        [rows_slot, query, keys, values, mask_slot, gate_slot],
                                        [attended, partials_slot],
                                    )?;
                                    sk.masked_attention(
                                        attention,
                                        &run_rows,
                                        MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                        MetalView::new(query_buffer, main.0, main.1)?,
                                        [keys, values],
                                        whole_table,
                                        MetalView::new(mask_buffer, mask.0, mask.1)?,
                                        (
                                            MetalViewMut::new(output, main.0, main.1)?,
                                            MetalViewMut::new(partials, parts.0, parts.1)?,
                                        ),
                                        MetalView::new(gate_buffer, gate_view.0, gate_view.1)?,
                                    )
                                })?;
                                let run_rows = seat_rows.clone();
                                batch.encode(move |set| {
                                    let ([rows_buffer, partials, gate_buffer], [output]) = set
                                        .slots([rows_slot, partials_slot, gate_slot], [attended])?;
                                    sk.masked_combine(
                                        attention,
                                        &run_rows,
                                        MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                        MetalView::new(partials, parts.0, parts.1)?,
                                        MetalViewMut::new(output, main.0, main.1)?,
                                        MetalView::new(gate_buffer, gate_view.0, gate_view.1)?,
                                    )
                                })?;
                            }
                        } else {
                            // **A lone row's index runs beside its attention's prep** (one run, the prep in one
                            // launch): the index's prep reads the index rows, the turns and the ring and writes the
                            // index queries and the lane, none of which the attention's prep reads or writes, and the
                            // index's scores read the queries and the lane, not the ring its ring launch writes. Every
                            // launch keeps its words; two barriers an attention layer go.
                            let beside = prep_fused && infos.len() == 1;
                            for (run, info) in infos.iter().enumerate() {
                                let table = tables[run];
                                let ring_slot = place_slot(run, ring)?;
                                let qsa = info.qsa;
                                // **No selection where no row selects** (not a prompt chunk, whose attention reads
                                // the mask): every block each row attends (`MaskedAttentionShape::every_block`)
                                let selects = prompt_pass || index_scored(info);
                                let attention = gated(MaskedAttentionShape::new(
                                    heads,
                                    kv_heads,
                                    head_dim,
                                    qsa.mask_stride(),
                                )?)?;
                                let attention = if selects {
                                    attention
                                } else {
                                    attention.every_block()
                                };
                                let n = info.count;
                                let rows_view =
                                    (info.offset * STREAM_ROW_WORDS * 4, n * STREAM_ROW_WORDS * 4);
                                let projected_word = if bf16 { 2 } else { 4 };
                                let projected = (
                                    info.offset * QSA_PROJECTED * projected_word,
                                    n * QSA_PROJECTED * projected_word,
                                );
                                let turns_view = (info.offset * QSA_TURNS * 4, n * QSA_TURNS * 4);
                                let index_queries = (
                                    info.offset * INDEX_HEADS * INDEX_WIDTH * 4,
                                    n * INDEX_HEADS * INDEX_WIDTH * 4,
                                );
                                let scores = (info.scores_at, n * qsa.score_stride() * 4);
                                let mask = (info.mask_at, n * qsa.mask_stride() * 4);
                                let main =
                                    (info.offset * attended_width * 4, n * attended_width * 4);
                                let gate_view = if gate_inside {
                                    (
                                        info.offset * 2 * attended_width * 4 + gate_first,
                                        attention.gate_bytes(n),
                                    )
                                } else {
                                    main
                                };
                                let run_rows = info.rows.clone();
                                let rings_in_prep = info.rows.rings_in_prep();
                                batch.encode_beside(beside, move |set| {
                                    let (
                                        [rows_buffer, projected_buffer, turns],
                                        [queries, lane, ring],
                                    ) = set.slots(
                                        [rows_slot, index_slot, turns_slot],
                                        [queries_slot, lane, ring_slot],
                                    )?;
                                    let (rows_buffer, projected_buffer, turns, gains, queries) = (
                                        MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                        MetalView::new(projected_buffer, projected.0, projected.1)?,
                                        MetalView::new(turns, turns_view.0, turns_view.1)?,
                                        [
                                            vector_view(vectors, query_gain, INDEX_WIDTH)?,
                                            vector_view(vectors, key_gain, INDEX_WIDTH)?,
                                        ],
                                        MetalViewMut::new(
                                            queries,
                                            index_queries.0,
                                            index_queries.1,
                                        )?,
                                    );
                                    if bf16 {
                                        return sk.qsa_prep_bf16(
                                            qsa,
                                            &run_rows,
                                            rows_buffer,
                                            projected_buffer,
                                            turns,
                                            gains,
                                            ring,
                                            table,
                                            queries,
                                            lane,
                                        );
                                    }
                                    sk.qsa_prep(
                                        qsa,
                                        &run_rows,
                                        rows_buffer,
                                        projected_buffer,
                                        turns,
                                        gains,
                                        ring,
                                        table,
                                        queries,
                                        lane,
                                    )
                                })?;
                                // a run of one row: the prep wrote its ring (`StreamRows::rings_in_prep`)
                                let run_rows = info.rows.clone();
                                if !rings_in_prep {
                                    batch.encode(move |set| {
                                        let ([rows_buffer, projected_buffer], [ring]) =
                                            set.slots([rows_slot, index_slot], [ring_slot])?;
                                        let (rows_buffer, projected_buffer) = (
                                            MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                            MetalView::new(
                                                projected_buffer,
                                                projected.0,
                                                projected.1,
                                            )?,
                                        );
                                        if bf16 {
                                            return sk.qsa_ring_bf16(
                                                qsa,
                                                &run_rows,
                                                rows_buffer,
                                                projected_buffer,
                                                ring,
                                            );
                                        }
                                        sk.qsa_ring(
                                            qsa,
                                            &run_rows,
                                            rows_buffer,
                                            projected_buffer,
                                            ring,
                                        )
                                    })?;
                                }
                                // (item 6) the lane and the ring written, the tail's rows attend nothing
                                if tail {
                                    continue;
                                }
                                // the scores only where the run's last row selects (`index_scored`)
                                if index_scored(info) {
                                    let run_rows = info.rows.clone();
                                    // beside the ring launch, after the prep's barrier; where the prep wrote the ring,
                                    // ordered behind the prep itself
                                    batch.encode_beside(beside && !rings_in_prep, move |set| {
                                        let ([rows_buffer, queries, lane], [scores_buffer]) = set
                                            .slots(
                                            [rows_slot, queries_slot, lane],
                                            [scores_slot],
                                        )?;
                                        sk.qsa_scores(
                                            qsa,
                                            &run_rows,
                                            MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                            MetalView::new(
                                                queries,
                                                index_queries.0,
                                                index_queries.1,
                                            )?,
                                            lane,
                                            table,
                                            MetalViewMut::new(scores_buffer, scores.0, scores.1)?,
                                        )
                                    })?;
                                }
                                if selects {
                                    let run_rows = info.rows.clone();
                                    batch.encode(move |set| {
                                        let ([rows_buffer, scores_buffer], [mask_buffer]) =
                                            set.slots([rows_slot, scores_slot], [mask_slot])?;
                                        sk.qsa_select(
                                            qsa,
                                            &run_rows,
                                            MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                            MetalView::new(scores_buffer, scores.0, scores.1)?,
                                            MetalViewMut::new(mask_buffer, mask.0, mask.1)?,
                                        )
                                    })?;
                                }
                                // **A prompt chunk's rows** (the delta rule) attend on the matrix units over the blocks
                                // their masks select (`attention_prompt_selected`); every other pass's rows walk the bitmap
                                // in a decode row's own order
                                if prompt_pass {
                                    // in one launch of each kind over the run (`causal_prompt_rows`: the rows before
                                    // `SELECTED_LIST_FROM` causal, the rest each its own list): a row's bits are its own in
                                    // any launch (its position, its mask and the cache)
                                    let mask_stride = qsa.mask_stride();
                                    let scale = 1.0 / (head_dim as f32).sqrt();
                                    let causal = crate::kernels::causal_prompt_rows(
                                        narrow(info.first, "position")?,
                                        narrow(n, "tokens")?,
                                    ) as usize;
                                    for (from, count) in [(0, causal), (causal, n - causal)] {
                                        if count == 0 {
                                            continue;
                                        }
                                        let selected = AttentionShape::new(
                                            narrow(heads, "query heads")?,
                                            narrow(kv_heads, "key heads")?,
                                            narrow(head_dim, "a head")?,
                                            narrow(count, "tokens")?,
                                            narrow(info.first + from, "position")?,
                                            scale,
                                        )?;
                                        let rows_view = (
                                            main.0 + from * attended_width * 4,
                                            count * attended_width * 4,
                                        );
                                        let mask_view = (
                                            mask.0 + from * mask_stride * 4,
                                            count * mask_stride * 4,
                                        );
                                        batch.encode(move |set| {
                                            let (
                                                [query_buffer, keys, values, mask_buffer],
                                                [output],
                                            ) = set.slots(
                                                [query, keys, values, mask_slot],
                                                [attended],
                                            )?;
                                            kernels.attention_prompt_selected(
                                                selected,
                                                paging,
                                                (
                                                    MetalView::new(
                                                        query_buffer,
                                                        rows_view.0,
                                                        rows_view.1,
                                                    )?,
                                                    table,
                                                    MetalView::new(
                                                        mask_buffer,
                                                        mask_view.0,
                                                        mask_view.1,
                                                    )?,
                                                ),
                                                (keys, values),
                                                MetalViewMut::new(
                                                    output,
                                                    rows_view.0,
                                                    rows_view.1,
                                                )?,
                                                mask_stride,
                                            )
                                        })?;
                                    }
                                    continue;
                                }
                                let run_rows = info.rows.clone();
                                let parts = (
                                    attention.partial_bytes(info.offset),
                                    attention.partial_bytes(n),
                                );
                                batch.encode(move |set| {
                                    let (
                                        [
                                            rows_buffer,
                                            query_buffer,
                                            keys,
                                            values,
                                            mask_buffer,
                                            gate_buffer,
                                        ],
                                        [output, partials],
                                    ) = set.slots(
                                        [rows_slot, query, keys, values, mask_slot, gate_slot],
                                        [attended, partials_slot],
                                    )?;
                                    sk.masked_attention(
                                        attention,
                                        &run_rows,
                                        MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                        MetalView::new(query_buffer, main.0, main.1)?,
                                        [keys, values],
                                        table,
                                        MetalView::new(mask_buffer, mask.0, mask.1)?,
                                        (
                                            MetalViewMut::new(output, main.0, main.1)?,
                                            MetalViewMut::new(partials, parts.0, parts.1)?,
                                        ),
                                        MetalView::new(gate_buffer, gate_view.0, gate_view.1)?,
                                    )
                                })?;
                                let run_rows = info.rows.clone();
                                batch.encode(move |set| {
                                    let ([rows_buffer, partials, gate_buffer], [output]) = set
                                        .slots([rows_slot, partials_slot, gate_slot], [attended])?;
                                    sk.masked_combine(
                                        attention,
                                        &run_rows,
                                        MetalView::new(rows_buffer, rows_view.0, rows_view.1)?,
                                        MetalView::new(partials, parts.0, parts.1)?,
                                        MetalViewMut::new(output, main.0, main.1)?,
                                        MetalView::new(gate_buffer, gate_view.0, gate_view.1)?,
                                    )
                                })?;
                            }
                        }
                        // (item 6) a tail left unrun ends the pass here: its keys, values, lane and ring are written
                        if tail {
                            continue;
                        }
                        let gate_offset = head_dim * 4;
                        // with the half copy the output product reads where it reads one (`sigmoid_gate_f16`,
                        // `f32_to_f16`'s bits); on the bf16 road the gates are the query product's bf16 rows and the
                        // gated rows' bf16 rounding, in `HALF`, is the output product's operand
                        let gated_input = if bf16 { slot(HALF) } else { attended };
                        if bf16 {
                            let half = slot(HALF);
                            batch.encode(move |set| {
                                let ([projection], [values, copy]) =
                                    set.slots([projection], [attended, half])?;
                                let gates = MetalView::new(
                                    projection,
                                    head_dim * 2,
                                    attention_gate.gate_bytes() / 2,
                                )?;
                                kernels.sigmoid_gate_bf16(attention_gate, gates, values, copy)
                            })?;
                        } else if this.product_reads_half(lone, output_plane, hidden, rows) {
                            let half = slot(HALF);
                            batch.encode(move |set| {
                                let ([projection], [values, half]) =
                                    set.slots([projection], [attended, half])?;
                                let gates = MetalView::new(
                                    projection,
                                    gate_offset,
                                    attention_gate.gate_bytes(),
                                )?;
                                kernels.sigmoid_gate_f16(attention_gate, gates, values, half)
                            })?;
                            this.half_given.set(true);
                        } else if !gate_inside {
                            batch.encode(move |set| {
                                let ([projection], [values]) =
                                    set.slots([projection], [attended])?;
                                let gates = MetalView::new(
                                    projection,
                                    gate_offset,
                                    attention_gate.gate_bytes(),
                                )?;
                                kernels.sigmoid_gate_f32(attention_gate, gates, values)
                            })?;
                        }
                        this.stream_out_product(
                            &mut batch,
                            sk,
                            lone,
                            arena,
                            output_plane,
                            hidden,
                            rows,
                            (gated_input, slot(Y), slot(HALF)),
                        )?;
                    }
                    _ => {
                        return Err(malformed(
                            "a layer's planes disagree with its seat's kind".to_owned(),
                        ));
                    }
                }
                // (item 6) a recurrent last layer of a pass that answers nothing has written its records: its output
                // goes nowhere
                if tail_unrun && layer_index == last_layer {
                    continue;
                }
                write_stream!(stream_layer.ffn.norm);
                let (gate_stack, gate_view) = this.expert_stack(arena, layer.ffn_gate, experts)?;
                let (up_stack, up_view) = this.expert_stack(arena, layer.ffn_up, experts)?;
                let (down_stack, down_view) = this.expert_stack(arena, layer.ffn_down, experts)?;
                // **A prompt chunk's MLX affine expert tiles** (the delta rule) on bf16 operands read the block input's
                // bf16 copy, written beside it by the read (`stream_mix_read_bf16`)
                let prompt_tiles = prompt_pass && gate_stack.is_affine() && down_stack.is_affine();
                // (the bf16 road's block input is that copy itself)
                let tiles_copy = (prompt_tiles
                    && !bf16
                    && matches!(expert_operands, crate::kernels::ExpertOperands::Bf16))
                .then(|| slot(BLOCK_INPUT_BF16));
                // the routed block's first product: the shared expert's gate
                next_reads_half = decode_half
                    && this.product_reads_half(lone, stream_layer.shared[0], shared_width, rows);
                read!(stream_layer.ffn, read_shape, branches, tiles_copy);
                // **The routed block**: the route, the slot order, the grouped expert products, the shared expert and
                // the combine.
                let routed = layer
                    .routed
                    .ok_or_else(|| malformed("a routed-stream layer with no router".to_owned()))?;
                let (x, ids, weights, gates) =
                    (slot(BLOCK_INPUT), slot(IDS), slot(WEIGHTS), slot(GATES));
                let (order_slot, slot_of, offsets, work, items) = (
                    slot(ORDER),
                    slot(SLOT_OF),
                    slot(OFFSETS),
                    slot(WORK),
                    slot(ITEMS),
                );
                let (activated, outputs) = (slot(ACTIVATED), slot(OUTPUTS));
                let (router, shared_gate) = (routed.router, stream_layer.shared_gate);
                // the router as the release stores it: a bf16 router two values a word, each route kernel widening it
                // exactly as it reads it
                let routed_shape = routed_shape.with_router_bf16(routed.router_bf16);
                let router_words = routed_shape.router_bytes() / 4;
                let route_logits = slot(ROUTE_LOGITS);
                let [shared_gate_plane, shared_up_plane, shared_down_plane] = stream_layer.shared;
                let (sgate, sup, sact, shared) = (
                    slot(SHARED_GATE),
                    slot(SHARED_UP),
                    slot(SHARED_ACT),
                    slot(SHARED),
                );
                let next = parts
                    .layers
                    .get(layer_index + 1)
                    .map_or(parts.final_mix.norm, |next| next.attn.norm);
                // **A lone decode row's routed block in MLX's `qmv` order** (role 23, the ADR-0050 amendment of 2026-12-12,
                // decision 3): the router's logits, then the route with the routed and the shared gate and up products,
                // then the routed and the shared down products with the combine, three launches one after another (their
                // bits `test_support::lone_route_logits_oracle`'s and `lone_qmv_oracle`'s); where its stacks and the shared
                // expert's planes are a pair the launches take. Every other pass (a verify, `--decode-precision exact`, a
                // prompt chunk, several rows) and a lone row of another pair runs the launches below.
                let lone_shared = [
                    (shared_gate_plane, shared_width),
                    (shared_up_plane, shared_width),
                    (shared_down_plane, hidden),
                ]
                .map(|(plane, plane_rows)| this.lone_plane(lone, rows, plane, plane_rows));
                if let [
                    Some(shared_gate_lone),
                    Some(shared_up_lone),
                    Some(shared_down_lone),
                ] = lone_shared
                    && !prompt_pass
                    && sk.lone_routed_serves(
                        routed_shape,
                        (gate_stack, up_stack, down_stack),
                        [shared_gate_lone, shared_up_lone, shared_down_lone],
                    )
                {
                    let stacks = (gate_stack, up_stack, down_stack);
                    let lone_planes = [shared_gate_lone, shared_up_lone, shared_down_lone];
                    let (shared_gate_weights, shared_up_weights, shared_down_weights) = (
                        this.weights(arena, shared_gate_plane)?,
                        this.weights(arena, shared_up_plane)?,
                        this.weights(arena, shared_down_plane)?,
                    );
                    batch.encode(move |set| {
                        let ([input], [logits]) = set.slots([x], [route_logits])?;
                        sk.lone_route_logits(
                            routed_shape,
                            input,
                            vector_view(vectors, router, router_words)?,
                            vector_view(vectors, shared_gate, hidden)?,
                            logits,
                        )
                    })?;
                    batch.encode(move |set| {
                        let (
                            [logits, input],
                            [
                                ids,
                                weights,
                                gates,
                                order,
                                slot_of,
                                offsets,
                                work,
                                items,
                                activated,
                                shared_activated,
                            ],
                        ) = set.slots(
                            [route_logits, x],
                            [
                                ids, weights, gates, order_slot, slot_of, offsets, work, items,
                                activated, sact,
                            ],
                        )?;
                        sk.lone_route_gate_up(
                            routed_shape,
                            stacks,
                            lone_planes,
                            (gate_view, up_view, shared_gate_weights, shared_up_weights),
                            (logits, input),
                            (ids, weights, gates),
                            (order, slot_of, offsets, work, items),
                            (activated, shared_activated),
                        )
                    })?;
                    let y = slot(Y);
                    batch.encode(move |set| {
                        let ([activated, shared_activated, ids, weights, gates], [combined]) =
                            set.slots([activated, sact, ids, weights, gates], [y])?;
                        sk.lone_down_combine(
                            routed_shape,
                            stacks,
                            lone_planes,
                            (down_view, shared_down_weights),
                            (activated, shared_activated, ids, weights, gates),
                            combined,
                        )
                    })?;
                    // as the lone products leave them: no half copy stands, no quantization is pending
                    this.half_ready.set(false);
                    this.half_given.set(false);
                    this.qdq_pending.set(false);
                    write_stream!(next);
                    continue;
                }
                // **Two chains side by side**: the shared expert (gate and up, the activation, down) and the route
                // (logits, rule, order), each step of one beside the same step of the other, so neither waits behind
                // the other's barriers; then the routed products and the combine. No dispatch of one chain reads or
                // writes what the other's write.
                // a lone decode row's gate, up and activation are one launch (`stream_lone_gated_affine`)
                let shared_fused = this.stream_lone_gated(
                    &mut batch,
                    sk,
                    lone,
                    rows,
                    arena,
                    (shared_gate_plane, shared_up_plane, shared_width),
                    (x, sact),
                )?;
                for (index, (plane, output)) in [(shared_gate_plane, sgate), (shared_up_plane, sup)]
                    .into_iter()
                    .enumerate()
                    .filter(|_| !shared_fused)
                {
                    this.stream_product(
                        &mut batch,
                        lone,
                        arena,
                        plane,
                        shared_width,
                        rows,
                        x,
                        output,
                        slot(HALF),
                        index == 0,
                    )?;
                }
                batch.encode_unordered(move |set| {
                    let ([input], [logits]) = set.slots([x], [route_logits])?;
                    if bf16 {
                        // the bf16 road's router on the matrix units over the bf16 block input (series item (d))
                        return kernels.route_logits_prompt_bf16(
                            routed_shape,
                            input,
                            vector_view(vectors, router, router_words)?,
                            vector_view(vectors, shared_gate, hidden)?,
                            logits,
                        );
                    }
                    sk.route_logits(
                        routed_shape,
                        prompt_pass,
                        input,
                        vector_view(vectors, router, router_words)?,
                        vector_view(vectors, shared_gate, hidden)?,
                        logits,
                    )
                })?;
                // **A pass of one row** routes and orders its slots in one launch
                // (`stream_route_order_one_row`, the two kernels' words); with the shared expert's gate, up and
                // activation one launch beside the logits, the route waits on the logits behind its own barrier and the
                // shared down product runs beside it
                let one_row = routed_shape.rows() == 1;
                // **A pass of one row's routed block in three launches** (`stream_route_gate_up_one_row_affine`,
                // `stream_down_combine_one_row_affine`, the one-row launches' words): the route with the routed gate and
                // up products, then the routed down products with the combine. It runs for every pass of one row that is
                // no prompt chunk, not only a lone decode row (role 23): a one-row verify, a one-row decode under
                // `--decode-precision exact` and a one-row pass of a seat beside none take it too. It moves no bit on any
                // of them: its words are those the one-row launches it replaces write on that pass
                // (`stream_route_order_one_row`, `stream_expert_gate_up_one_row_affine`, `stream_expert_down_affine`,
                // the combine), held word for word by `a_one_rows_routed_block_in_three_launches_is_its_launches_words`
                let routed_fused = one_row
                    && !prompt_pass
                    && sk.routed_one_row_serves(routed_shape, (gate_stack, up_stack, down_stack));
                // with the half copy the shared down product reads where it reads one (`gated_silu_f16`,
                // `f32_to_f16`'s bits); no dispatch between them makes or reads another copy
                let shared_half = !bf16
                    && !shared_fused
                    && this.product_reads_half(lone, shared_down_plane, hidden, rows);
                if bf16 {
                    batch.encode(move |set| {
                        let ([gate, up], [output]) = set.slots([sgate, sup], [sact])?;
                        kernels.gated_silu_bf16(shared_activation, gate, up, output)
                    })?;
                } else if shared_half {
                    let half = slot(HALF);
                    batch.encode(move |set| {
                        let ([gate, up], [output, half]) = set.slots([sgate, sup], [sact, half])?;
                        kernels.gated_silu_convert_f16(shared_activation, gate, up, output, half)
                    })?;
                } else if !shared_fused {
                    batch.encode(move |set| {
                        let ([gate, up], [output]) = set.slots([sgate, sup], [sact])?;
                        kernels.gated_silu_f32(shared_activation, gate, up, output)
                    })?;
                }
                if routed_fused {
                    macro_rules! route_gate_up {
                        ($encode:ident) => {
                            batch.$encode(move |set| {
                                let (
                                    [logits, input],
                                    [
                                        ids,
                                        weights,
                                        gates,
                                        order,
                                        slot_of,
                                        offsets,
                                        work,
                                        items,
                                        activated,
                                    ],
                                ) = set.slots(
                                    [route_logits, x],
                                    [
                                        ids, weights, gates, order_slot, slot_of, offsets, work,
                                        items, activated,
                                    ],
                                )?;
                                sk.route_gate_up_one_row(
                                    routed_shape,
                                    (gate_stack, up_stack),
                                    (gate_view, up_view),
                                    (logits, input),
                                    (ids, weights, gates),
                                    (order, slot_of, offsets, work, items),
                                    activated,
                                )
                            })?
                        };
                    }
                    if shared_fused {
                        route_gate_up!(encode);
                    } else {
                        route_gate_up!(encode_unordered);
                    }
                } else if one_row {
                    macro_rules! route_order {
                        ($encode:ident) => {
                            batch.$encode(move |set| {
                                let (
                                    [logits],
                                    [ids, weights, gates, order, slot_of, offsets, work, items],
                                ) = set.slots(
                                    [route_logits],
                                    [
                                        ids, weights, gates, order_slot, slot_of, offsets, work,
                                        items,
                                    ],
                                )?;
                                sk.route_order_one_row(
                                    routed_shape,
                                    logits,
                                    (ids, weights, gates),
                                    order,
                                    slot_of,
                                    offsets,
                                    work,
                                    items,
                                )
                            })?
                        };
                    }
                    if shared_fused {
                        route_order!(encode);
                    } else {
                        route_order!(encode_unordered);
                    }
                } else if shared_fused {
                    batch.encode(move |set| {
                        let ([logits], [ids, weights, gates]) =
                            set.slots([route_logits], [ids, weights, gates])?;
                        sk.route(routed_shape, logits, ids, weights, gates)
                    })?;
                } else {
                    batch.encode_unordered(move |set| {
                        let ([logits], [ids, weights, gates]) =
                            set.slots([route_logits], [ids, weights, gates])?;
                        sk.route(routed_shape, logits, ids, weights, gates)
                    })?;
                }
                if shared_half {
                    this.half_given.set(true);
                }
                this.stream_product(
                    &mut batch,
                    lone,
                    arena,
                    shared_down_plane,
                    hidden,
                    rows,
                    sact,
                    shared,
                    slot(HALF),
                    // the fused gate and up left no half copy and no pending quantization: a down plane off the lone
                    // road makes its own conversion
                    !(shared_fused
                        && this
                            .lone_plane(lone, rows, shared_down_plane, hidden)
                            .is_some()),
                )?;
                if !one_row {
                    // a prompt chunk's slots spread over a threadgroup a block, each block's experts counted first; a
                    // batched decode step's are one block, one launch
                    let order_counts = slot(ORDER_COUNTS);
                    let blocks = routed_shape.order_blocks() > 1;
                    if blocks {
                        batch.encode_unordered(move |set| {
                            let ([ids], [counts]) = set.slots([ids], [order_counts])?;
                            sk.order_count(routed_shape, ids, counts)
                        })?;
                    }
                    macro_rules! place {
                        () => {
                            move |set| {
                                let ([ids, counts], [order, slot_of, offsets, work, items]) = set
                                    .slots(
                                    [ids, order_counts],
                                    [order_slot, slot_of, offsets, work, items],
                                )?;
                                sk.order(
                                    routed_shape,
                                    (ids, counts),
                                    order,
                                    slot_of,
                                    offsets,
                                    work,
                                    items,
                                )
                            }
                        };
                    }
                    // the counts' readers wait for them; one block's order runs beside the shared expert
                    if blocks {
                        batch.encode(place!())?;
                    } else {
                        batch.encode_unordered(place!())?;
                    }
                }
                // **A prompt chunk's MLX affine expert products** (the delta rule) run over the pass's slots sorted by
                // expert, as MLX's `gather_qmm`: bf16 operands on the matrix units by default, `f32` ones under
                // `--prompt-precision exact`; every other pass's in a decode row's own order
                if prompt_tiles {
                    // the bf16 road's tiles read the block input's bf16 copy, the exact road's the `f32` rows
                    let input = tiles_copy.unwrap_or(x);
                    batch.encode(move |set| {
                        let ([input, order, offsets], [activated]) =
                            set.slots([input, order_slot, offsets], [activated])?;
                        kernels.expert_gate_up_prompt(
                            routed_shape,
                            (gate_stack, up_stack),
                            (gate_view, up_view),
                            input,
                            (order, offsets),
                            activated,
                            expert_operands,
                        )
                    })?;
                    batch.encode(move |set| {
                        let ([activated, offsets], [outputs]) =
                            set.slots([activated, offsets], [outputs])?;
                        kernels.expert_down_prompt(
                            routed_shape,
                            down_stack,
                            down_view,
                            activated,
                            offsets,
                            outputs,
                            // the bf16 road's down tiles write bf16, as oMLX's `gather_qmm` does, and its combine
                            // reads them (series item (d))
                            (expert_operands, bf16),
                        )
                    })?;
                } else if routed_fused {
                    // the route and the gate and up ran above; the down products and the combine write the block's output
                    let y = slot(Y);
                    batch.encode(move |set| {
                        let ([activated, ids, weights, shared, gates], [combined]) =
                            set.slots([activated, ids, weights, shared, gates], [y])?;
                        sk.down_combine_one_row(
                            routed_shape,
                            down_stack,
                            down_view,
                            (activated, ids, weights, shared, gates),
                            combined,
                        )
                    })?;
                } else if one_row
                    && gate_stack.pairs_with(up_stack)
                    && matches!(gate_stack.format, BlockFormat::Affine(setting) if sk.gate_up_one_row_serves(setting))
                {
                    // a pass of one row: each work item one slot, the gate's and the up's partial sums on SIMD groups
                    // of their own (`stream_expert_gate_up_one_row_affine`, the grouped kernel's words)
                    batch.encode(move |set| {
                        let ([input, order, work, items], [activated]) =
                            set.slots([x, order_slot, work, items], [activated])?;
                        sk.gate_up_one_row(
                            routed_shape,
                            gate_stack,
                            up_stack,
                            (gate_view, up_view),
                            input,
                            (order, work, items),
                            activated,
                        )
                    })?;
                    batch.encode(move |set| {
                        let ([activated, work, items], [outputs]) =
                            set.slots([activated, work, items], [outputs])?;
                        sk.down(
                            routed_shape,
                            down_stack,
                            down_view,
                            activated,
                            work,
                            items,
                            outputs,
                        )
                    })?;
                } else {
                    batch.encode(move |set| {
                        let ([input, order, work, items], [activated]) =
                            set.slots([x, order_slot, work, items], [activated])?;
                        sk.gate_up(
                            routed_shape,
                            gate_stack,
                            up_stack,
                            gate_view,
                            up_view,
                            input,
                            order,
                            work,
                            items,
                            activated,
                        )
                    })?;
                    batch.encode(move |set| {
                        let ([activated, work, items], [outputs]) =
                            set.slots([activated, work, items], [outputs])?;
                        sk.down(
                            routed_shape,
                            down_stack,
                            down_view,
                            activated,
                            work,
                            items,
                            outputs,
                        )
                    })?;
                }
                let y = slot(Y);
                if !routed_fused {
                    batch.encode(move |set| {
                        let ([outputs, slot_of, weights, shared, gates], [combined]) =
                            set.slots([outputs, slot_of, weights, shared, gates], [y])?;
                        if bf16 {
                            return sk.combine_bf16(
                                routed_shape,
                                outputs,
                                slot_of,
                                weights,
                                shared,
                                gates,
                                combined,
                            );
                        }
                        sk.combine(
                            routed_shape,
                            outputs,
                            slot_of,
                            weights,
                            shared,
                            gates,
                            combined,
                        )
                    })?;
                }
                write_stream!(next);
            }
            let _ = (attention_ordinal, recurrent_ordinal);
            // (ABI 80) **a cut pass's segment ends**: one cut before the last layer keeps its rows (below, after the
            // batch) and answers nothing; the last copies the record the segments walked over the seat's own
            if let Some(own) = own_at
                && !cutting
            {
                for run in 0..infos.len() {
                    for index in 0..places {
                        let (source, target) = (run_slot(run, index), own + run * places + index);
                        batch.encode(move |set| {
                            let ([source], [destination]) = set.slots([source], [target])?;
                            kernels.copy_f32((source.byte_len() / 4) as u32, source, destination)
                        })?;
                    }
                }
            }
            // the final mixer's read: the model's last norm (there is no other), then the head
            if !cutting && !tail_unrun {
                next_reads_half = false;
                read!(parts.final_mix, final_shape, 0, None, all_rows);
            }
            let (x, last, logits) = (slot(BLOCK_INPUT), slot(LAST), slot(LOGITS));
            // the head reads `f32` rows on either road: the bf16 road's block input is widened exactly into `LAST`, and
            // the head's product is the exact road's
            this.bf16_words.set(false);
            if !headless && !cutting && bf16 {
                let widened: Vec<(usize, usize, usize)> = if all_rows {
                    vec![(0, 0, count)]
                } else if each_run {
                    deciding
                        .iter()
                        .enumerate()
                        .map(|(row, run)| {
                            let info = &infos[*run];
                            (info.offset + info.count - 1, row, 1)
                        })
                        .collect()
                } else {
                    vec![(count - 1, 0, 1)]
                };
                for (from, to, many) in widened {
                    let words = narrow(many * hidden, "hidden")?;
                    batch.encode(move |set| {
                        let ([source], [target]) = set.slots([x], [last])?;
                        kernels.widen_bf16_f32(
                            words,
                            MetalView::new(source, from * hidden * 2, many * hidden * 2)?,
                            MetalViewMut::new(target, to * hidden * 4, many * hidden * 4)?,
                        )
                    })?;
                }
                if each_run {
                    this.rows_mode.set(true);
                }
                this.stream_product(
                    &mut batch,
                    lone,
                    arena,
                    this.plan.head,
                    vocabulary,
                    narrow(answer_rows, "answered rows")?,
                    last,
                    logits,
                    slot(HALF),
                    true,
                )?;
                encode_picks(
                    &mut batch,
                    kernels,
                    &pick_list,
                    vocabulary,
                    pick_params,
                    (logits, pick_indices, pick_records),
                    (answer_rows, this.suppressed.as_ref()),
                )?;
            } else if !headless && !cutting {
                let input = if all_rows {
                    x
                } else if each_run {
                    // each deciding run's last row, in run order; the head then takes the decode tile at any row count,
                    // as a lone prompt pass's one row does, so each row is the bits of its run's own pass
                    let words = narrow(hidden, "hidden")?;
                    for (row, run) in deciding.iter().enumerate() {
                        let info = &infos[*run];
                        let at = (info.offset + info.count - 1) * hidden * 4;
                        let to = row * hidden * 4;
                        batch.encode(move |set| {
                            let ([source], [target]) = set.slots([x], [last])?;
                            kernels.copy_f32(
                                words,
                                MetalView::new(source, at, hidden * 4)?,
                                MetalViewMut::new(target, to, hidden * 4)?,
                            )
                        })?;
                    }
                    this.rows_mode.set(true);
                    last
                } else {
                    let (at, length) = ((count - 1) * hidden * 4, hidden * 4);
                    let words = narrow(hidden, "hidden")?;
                    batch.encode(move |set| {
                        let ([source], [target]) = set.slots([x], [last])?;
                        kernels.copy_f32(words, MetalView::new(source, at, length)?, target)
                    })?;
                    last
                };
                this.stream_product(
                    &mut batch,
                    lone,
                    arena,
                    this.plan.head,
                    vocabulary,
                    narrow(answer_rows, "answered rows")?,
                    input,
                    logits,
                    slot(HALF),
                    true,
                )?;
                encode_picks(
                    &mut batch,
                    kernels,
                    &pick_list,
                    vocabulary,
                    pick_params,
                    (logits, pick_indices, pick_records),
                    (answer_rows, this.suppressed.as_ref()),
                )?;
            }
            if chain.is_some() {
                // SAFETY: every buffer of the set goes back to the engine below and stays allocated until the round is
                // completed (the round's lane, the seats' places, and the two scratches, which hold what they would drop
                // while a round is in flight, `PassScratch::hold_dropped`); the host writes nothing the round reads
                // before then: a word that could completes the engine's rounds first (`executor::chained_words`), the
                // next round writes its own lane, and the side rows staged behind this one land before its wait ends.
                let_go.0 = None;
                #[allow(unsafe_code)]
                let flight = unsafe { batch.detach() };
                return Ok((PassOutcome::Chained(flight), 0.0));
            }
            let report = batch.finish()?;
            let answers = if headless || cutting {
                PassAnswers {
                    vocabulary,
                    ..PassAnswers::default()
                }
            } else {
                read_answers(
                    &set[logits],
                    &set[pick_records],
                    vocabulary,
                    answer_rows,
                    picked,
                )?
            };
            Ok((PassOutcome::Answered(answers), report.gpu_seconds))
        })();
        self.pass_encoded = encoded.get();
        // **a cut capture the pass never reached is restored** (a refusal before it was set, an allocation of the
        // scratch failing): the drafter's second capture is the attach's, never lost to a failed pass
        if let Some(own) = cut_capture.take()
            && let Some(program) = self.program.as_deref_mut()
        {
            program.cut_capture = Some(own);
        }
        // (ABI 80) each run's seat's own record back in its slots, the walked copies back to the program
        if let Some(own) = own_at {
            let mut owns = set.split_off(own.min(set.len())).into_iter();
            for (info, record) in infos.iter().zip(walked.iter_mut()) {
                for (index, place) in self.recurrent.iter().enumerate() {
                    let at = info.extra_at.map_or(*place, |at| at + index);
                    if let (Some(mine), Some(slot)) = (owns.next(), set.get_mut(at)) {
                        record.push(std::mem::replace(slot, mine));
                    }
                }
            }
        }
        // the working buffers go back to the program's scratch, the other seats' places to their seats
        let mut working: Vec<MetalBuffer> = if set.len() > base {
            set.split_off(base)
        } else {
            Vec::new()
        };
        let mut tail = if working.len() > ROLES {
            working.split_off(ROLES).into_iter()
        } else {
            Vec::new().into_iter()
        };
        // **the drafter's capture**: the stash back to the drafter, its follow planned; a cut segment's taps kept with
        // its cut, the last segment's landed as the engine's capture; any other read by the follow after the pass. A capture
        // no follow read goes back to the scratch, never dropped (it is one of the drafter's two)
        if let Some(unread) = self.capture.take() {
            self.scratch.keep_within(CAPTURE, unread, self.capture_kept);
        }
        let mut cut_taps: Option<MetalBuffer> = None;
        if let Some(capture) = tail.next() {
            if !captures {
                self.scratch.keep_within(
                    CAPTURE,
                    capture,
                    kept_bound(CAPTURE, self.partials_kept, self.capture_kept),
                );
            } else if stash_rows.is_some() {
                self.dflash_return_stash(capture);
                self.capture_stash = stash_rows;
            } else if segment.is_some() {
                if cutting && outcome.is_ok() {
                    cut_taps = Some(capture);
                } else if outcome.is_ok() {
                    // **the two captures swap** (TF-P02-140): the cut one, holding the last segment's taps, is the live
                    // one the follow reads and the scratch keeps; the live one the scratch held is the next cut pass's.
                    // Nothing is allocated or dropped: the attach's two buffers stay the only two
                    // (a live one the scratch did not hold as wide, none taken: the next cut pass then finds no cut
                    // capture and runs whole, `cuts_prompt_passes`)
                    let live = self
                        .scratch
                        .role_bytes(CAPTURE)
                        .is_some_and(|bytes| bytes >= capture.byte_len())
                        .then(|| self.scratch.take_kept(CAPTURE))
                        .flatten();
                    if let Some(program) = self.program.as_deref_mut() {
                        program.cut_capture = live;
                    }
                    self.capture = Some(capture);
                } else if let Some(program) = self.program.as_deref_mut() {
                    program.cut_capture = Some(capture);
                }
            } else {
                self.capture = Some(capture);
            }
        }
        // a verify's checkpoints back to their seats, its replay rows to the call
        for info in &infos {
            if info.verify_at.is_none() {
                continue;
            }
            let checkpoint: Vec<MetalBuffer> = tail.by_ref().take(places).collect();
            if let Some(slot) = self.verify.get_mut(info.seat) {
                *slot = Some(VerifyBuffers { checkpoint });
            }
        }
        self.keep_call_saves(tail.by_ref(), outcome.is_ok(), &saved);
        // (ABI 80) a segment cut before the last layer keeps its stream rows and their next norm, the spares taking
        // their roles in the scratch
        let mut cut_kept = Vec::new();
        if let Some(program) = self.program.as_deref_mut() {
            if segment.is_some() {
                program.walked = std::mem::take(&mut walked);
            }
            for (role, buffer) in working.into_iter().enumerate() {
                if let Some(chain) = chain
                    && super::chained::STREAM_LANE_ROLES.contains(&role)
                {
                    self.chain_lanes.keep(chain.round.lane, role, buffer);
                    continue;
                }
                if cutting
                    && outcome.is_ok()
                    && (role == STREAM || role == NORMED)
                    && let Some(spare) = program.cut_spares.pop()
                {
                    cut_kept.push(buffer);
                    program.scratch.keep(role, spare);
                } else {
                    program.scratch.keep(role, buffer);
                }
            }
            program.cut_spares.append(&mut kept_rows);
        }
        let picks = PickBuffers::take_back(&mut set, pick_capacity);
        match chain {
            Some(chain) => {
                if let Ok(lane) = self.chain_lanes.lane(chain.round.lane) {
                    lane.picks = picks;
                }
            }
            None => self.picks = picks,
        }
        self.seat = set;
        for info in &infos {
            if info.extra_at.is_none() {
                continue;
            }
            for index in 0..places {
                if let (Some(buffer), Some(parked)) = (
                    tail.next(),
                    self.states
                        .get_mut(info.seat)
                        .and_then(|own| own.get_mut(index)),
                ) {
                    *parked = Some(buffer);
                }
            }
        }
        self.rows_mode.set(false);
        // a norm's half copy no product of this pass read (a cut segment's last norm, a pass that failed between a norm
        // and its product) is never given to the next pass of the engine (the drafter's passes among them)
        self.fresh_product_group();
        let answer = outcome?;
        // **a cut segment committed nothing** (ABI 80): the call goes on from the layer it reached, its time a layer
        // sizing the next segment; the seat stands where it stood
        if let Some(segment) = segment {
            // the call a cut goes on with: each run as it named it, over the blocks its seat holds now
            let cut_runs = cutting.then(|| {
                infos
                    .iter()
                    .zip(runs)
                    .enumerate()
                    .map(|(at, (info, run))| {
                        Ok(CutRun {
                            seat: info.seat,
                            first: info.first,
                            tokens: run.tokens.to_vec(),
                            pick: run_picks.get(at).copied().unwrap_or(Pick::Nothing),
                            blocks: self.pool.row(info.seat)?.as_bytes().to_vec(),
                        })
                    })
                    .collect::<AppleResult<Vec<_>>>()
            });
            if let Some(program) = self.program.as_deref_mut() {
                #[cfg(test)]
                {
                    program.segments_run += 1;
                }
                if let Some(cut_runs) = cut_runs {
                    let ran = u32::try_from(segment.to - segment.from).unwrap_or(1).max(1);
                    program.cut_layer_time = Some((segment_began.elapsed() / ran, count));
                    program.pass_cut = Some(PassCut {
                        runs: cut_runs?,
                        next: segment.to,
                        kept: cut_kept,
                        capture: cut_taps,
                    });
                    return Err(AppleRefusal::PromptPassCut);
                }
            }
        }
        // a verify's seats stand where their commit puts them
        if !verify {
            for info in &infos {
                self.pool.set_held(info.seat, info.first + info.count);
            }
        }
        Ok(answer)
    }

    /// **A product of the Stream pass**: in a lone decode row's pass (`lone`) an MLX affine plane of 32-row groups runs
    /// `vec_decode_affine_lone_row` over the row's floats, the row's own `f32` order and no half copy (the exception of
    /// ADR-0050's amendments of 2026-12-07 and 2026-12-10, its bits `test_support::lone_row_affine_oracle`'s); every other
    /// product is the hybrid's `encode_product`. A later product of the group then makes its own half copy. A product
    /// that shares its group's input (`convert` false) is encoded unordered, as the hybrid's are.
    #[allow(clippy::too_many_arguments)]
    fn stream_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        lone: bool,
        arena: &ArenaView<'s>,
        plane: Plane,
        rows: usize,
        tokens: u32,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        let format = format_of(plane.kind)?;
        let columns = narrow(plane.columns, "plane columns")?;
        // **the bf16 road's product** (ADR-0050 amendment of 2026-12-13): the affine prompt product over the bf16 rows of
        // `input` into bf16 rows of `output`, no half copy made or read (`bf16_road` admitted every plane before the pass)
        if self.bf16_words.get() {
            let shape =
                crate::shape::GemmShape::new(format, tokens, narrow(rows, "plane rows")?, columns)?
                    .with_group_shift(plane.group_shift)?;
            if plane.tensor_scale.to_bits() != 1.0_f32.to_bits() {
                return Err(malformed(
                    "a bf16 road's product of a plane with a tensor scale".to_owned(),
                ));
            }
            let weights = self.weights(arena, plane)?;
            let kernels = &self.kernels;
            if convert {
                batch.encode(move |set| {
                    let ([source], [target]) = set.slots([input], [output])?;
                    kernels.gemm_affine_bf16(shape, weights, source, target)
                })?;
            } else {
                batch.encode_unordered(move |set| {
                    let ([source], [target]) = set.slots([input], [output])?;
                    kernels.gemm_affine_bf16(shape, weights, source, target)
                })?;
            }
            let _ = half;
            self.half_ready.set(false);
            self.half_given.set(false);
            self.qdq_pending.set(false);
            return Ok(());
        }
        if lone
            && tokens == 1
            && matches!(format, BlockFormat::Affine(_))
            && plane.group_shift == 5
            && plane.tensor_scale.to_bits() == 1.0_f32.to_bits()
            && self.kernels.lone_row_serves(format, columns)
        {
            let shape = GemvShape::new(format, narrow(rows, "plane rows")?, columns)?
                .with_group_shift(plane.group_shift)?;
            let weights = self.weights(arena, plane)?;
            let kernels = &self.kernels;
            // a product that shares its group's input reads nothing the group's earlier products write
            if convert {
                batch.encode(move |set| {
                    let ([source], [target]) = set.slots([input], [output])?;
                    kernels.gemv_lone_row(shape, weights, source, target)
                })?;
            } else {
                batch.encode_unordered(move |set| {
                    let ([source], [target]) = set.slots([input], [output])?;
                    kernels.gemv_lone_row(shape, weights, source, target)
                })?;
            }
            // the lone product reads the `f32` row and quantizes nothing: no half copy stands for the next product, and no
            // quantization is left pending for it (as `fresh_product_group` clears them)
            self.half_ready.set(false);
            self.half_given.set(false);
            self.qdq_pending.set(false);
            return Ok(());
        }
        self.encode_product(
            batch,
            (arena, LayerSource::Arena),
            plane,
            rows,
            tokens,
            input,
            output,
            half,
            convert,
        )
    }

    /// **Whether this engine's prompt passes run the bf16 activation road** (ADR-0050 amendment of 2026-12-13): the
    /// metadata runs it ([`bf16_road_serves`], the one rule the load chose the engine's `f32` recurrent state by), the
    /// state is that `f32` state of heads of 128 (plan role 2 answering bf16; `--prompt-precision exact` keeps the half
    /// state and the `f32` road), the expert operands are bf16, the pool is half, and no int8 product, MTP head, DSpine
    /// drafter or feature dump stands beside the passes. It is the engine's answer, never a pass's: every prompt row takes
    /// the road whatever the pass's width, its tail's length or a prefix hit before it (the products of a pass under the
    /// matrix units' floor run the same kernels, `KernelSet::gemm_affine_bf16`).
    pub(super) fn bf16_road(&self) -> AppleResult<bool> {
        let Some(program) = self.program.as_deref() else {
            return Ok(false);
        };
        let state_f32 = program.figures.state == 128 && !self.kernels.state_is_half(128);
        // one decision with the load's: the cut keeps the state `f32` only where the metadata runs the road
        // (`LoadPrecision::decide_stream_road`, `HybridEngine::new`'s check)
        debug_assert!(
            !state_f32 || program.bf16_serves,
            "an f32 recurrent state cut for a model whose metadata does not run the bf16 road"
        );
        Ok(state_f32
            && program.bf16_serves
            && matches!(self.expert_operands, crate::kernels::ExpertOperands::Bf16)
            && self.i8.is_none()
            && self.mtp.is_none()
            && self.dspine.is_none()
            && self.dump.is_none()
            && matches!(
                self.pool.paging().format(),
                crate::shape::KvCacheFormat::Half
            ))
    }

    /// **The bf16 road's `up` product shape for a read** ([`crate::kernels::KernelSet::gemm_affine_mix_read_bf16`]): an
    /// MLX affine plane with no tensor scale whose folded product takes the read `read` at any number of rows (no decode
    /// tile, no lone road: the road's every prompt row runs the one product).
    fn bf16_up_shape(
        &self,
        plane: Plane,
        rows: usize,
        tokens: u32,
        read: StreamReadShape,
    ) -> AppleResult<crate::shape::GemmShape> {
        let shape = bf16_up_shape_of(plane, rows, tokens)?;
        if !self.kernels.mix_read_product_serves_bf16(shape, read) {
            return Err(malformed(
                "a bf16 read whose `up` product does not fold".to_owned(),
            ));
        }
        Ok(shape)
    }

    /// **The `up` product's shape where a read folds the block input into it** ([`crate::kernels::KernelSet::gemm_affine_mix_read`]):
    /// where [`Self::stream_product`] would run `plane` on this pass as the affine prompt product (no lone road, no int8
    /// product, no decode tile, no tensor scale) and the folded product takes the read `read`; `None` elsewhere.
    pub(super) fn mix_read_fuses(
        &self,
        lone: bool,
        plane: Plane,
        rows: usize,
        tokens: u32,
        read: StreamReadShape,
    ) -> AppleResult<Option<crate::shape::GemmShape>> {
        let format = format_of(plane.kind)?;
        let columns = narrow(plane.columns, "plane columns")?;
        if self.lone_plane(lone, tokens, plane, rows).is_some()
            || self.int8_takes(plane, rows, tokens)
            || self.decode_tile_takes(format, columns, tokens)
            || plane.kind == tenta_schedule::plane::Kind::Mxfp4
            || plane.tensor_scale.to_bits() != 1.0_f32.to_bits()
            || !self.kernels.mpp_gemm_serves(format, tokens, columns)
        {
            return Ok(None);
        }
        let shape =
            crate::shape::GemmShape::new(format, tokens, narrow(rows, "plane rows")?, columns)?
                .with_group_shift(plane.group_shift)?;
        Ok(self
            .kernels
            .mix_read_product_serves(shape, read)
            .then_some(shape))
    }

    /// Whether the int8 product runs `plane` on this pass ([`Self::encode_i8_product`]'s rule).
    fn int8_takes(&self, plane: Plane, rows: usize, tokens: u32) -> bool {
        self.i8.as_ref().is_some_and(|i8| {
            !(self.rows_mode.get()
                || (tokens < crate::kernels::MPP_MIN_TOKENS && !self.prompt_rows))
                && i8.rows_of(plane.offset) == Some(rows)
        })
    }

    /// Whether the decode tile runs a product of `format` on this pass ([`Self::encode_product_at`]'s rule).
    fn decode_tile_takes(&self, format: BlockFormat, columns: u32, tokens: u32) -> bool {
        self.kernels.nax_decode_serves(format, columns)
            && (self.rows_mode.get() || tokens < crate::kernels::MPP_MIN_TOKENS)
    }

    /// **Whether [`Self::stream_product`] reads `plane`'s input as a half copy on this pass** (the decode tile or the
    /// prompt product on the matrix units; not the lone road, the int8 product or an MXFP4 plane's quantized copy): the
    /// kernel before it then writes that copy itself and gives it (`half_given`), the bits `f32_to_f16` gives. The
    /// producers that ask it (the norms, the gates, the shared expert) therefore write their half copy on a decode-tile
    /// pass too (several decode rows, a verify, a prompt chunk under the matrix units' floor), not only on a prompt pass.
    pub(super) fn product_reads_half(
        &self,
        lone: bool,
        plane: Plane,
        rows: usize,
        tokens: u32,
    ) -> bool {
        let (Ok(format), Ok(columns)) = (format_of(plane.kind), u32::try_from(plane.columns))
        else {
            return false;
        };
        self.lone_plane(lone, tokens, plane, rows).is_none()
            && !self.int8_takes(plane, rows, tokens)
            && plane.kind != tenta_schedule::plane::Kind::Mxfp4
            && (self.decode_tile_takes(format, columns, tokens)
                || self.kernels.mpp_gemm_serves(format, tokens, columns))
    }

    /// **The lone plane of a product** where [`Self::stream_product`] would run it as a lone decode row's
    /// (`vec_decode_affine_lone_row`): an MLX affine plane of 32-row groups, no tensor scale, whole 128-wide steps.
    fn lone_plane(&self, lone: bool, tokens: u32, plane: Plane, rows: usize) -> Option<LonePlane> {
        let format = format_of(plane.kind).ok()?;
        let columns = u32::try_from(plane.columns).ok()?;
        match format {
            BlockFormat::Affine(setting)
                if lone
                    && tokens == 1
                    && plane.group_shift == 5
                    && plane.tensor_scale.to_bits() == 1.0_f32.to_bits()
                    && self.kernels.lone_row_serves(format, columns) =>
            {
                Some(LonePlane {
                    setting,
                    rows: u32::try_from(rows).ok()?,
                    columns,
                })
            }
            _ => None,
        }
    }

    /// **Four products of one input in one launch** (a lone decode row, `stream_lone_rows_affine`): each output row the
    /// bits [`Self::stream_product`]'s lone road gives it. Answers false, encoding nothing, where any of the four would
    /// not take that road or the four differ in setting or input width; the caller then runs them one by one.
    #[allow(clippy::too_many_arguments)]
    fn stream_lone_four<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        sk: &'s StreamKernels,
        lone: bool,
        tokens: u32,
        arena: &ArenaView<'s>,
        products: [(Plane, usize, usize); 4],
        input: usize,
    ) -> AppleResult<bool> {
        let mut planes = Vec::with_capacity(4);
        for (plane, rows, _) in products {
            match self.lone_plane(lone, tokens, plane, rows) {
                Some(lone_plane) => planes.push(lone_plane),
                None => return Ok(false),
            }
        }
        if !sk.lone_rows_serve(planes[0].setting).0
            || planes.iter().any(|plane| {
                plane.setting != planes[0].setting || plane.columns != planes[0].columns
            })
        {
            return Ok(false);
        }
        let planes: [LonePlane; 4] = [planes[0], planes[1], planes[2], planes[3]];
        let weights = [
            self.weights(arena, products[0].0)?,
            self.weights(arena, products[1].0)?,
            self.weights(arena, products[2].0)?,
            self.weights(arena, products[3].0)?,
        ];
        let outputs = products.map(|(_, _, output)| output);
        batch.encode(move |set| {
            let ([source], targets) = set.slots([input], outputs)?;
            sk.lone_rows(planes, weights, source, targets)
        })?;
        // as the lone road leaves them (`stream_product`): no half copy stands, no quantization is pending
        self.half_ready.set(false);
        self.half_given.set(false);
        self.qdq_pending.set(false);
        Ok(true)
    }

    /// **An out-projection of the Stream pass** (the recurrent mixer's and the attention's): on the lone road
    /// ([`Self::lone_plane`]) where the device runs the plane's setting, one plane of `stream_lone_rows_affine` in MLX's
    /// `qmv` order (the ADR-0050 amendment of 2026-12-14, its bits `test_support::lone_qmv_oracle`'s); every other pass,
    /// and a setting the device does not run that way, is [`Self::stream_product`]'s.
    #[allow(clippy::too_many_arguments)]
    fn stream_out_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        sk: &'s StreamKernels,
        lone: bool,
        arena: &ArenaView<'s>,
        plane: Plane,
        rows: usize,
        tokens: u32,
        (input, output, half): (usize, usize, usize),
    ) -> AppleResult<()> {
        if !self.bf16_words.get()
            && let Some(lone_plane) = self.lone_plane(lone, tokens, plane, rows)
            && sk.lone_rows_serve(lone_plane.setting).0
        {
            let weights = self.weights(arena, plane)?;
            batch.encode(move |set| {
                let ([source], [target]) = set.slots([input], [output])?;
                sk.lone_row(lone_plane, weights, source, target)
            })?;
            // as the lone road leaves them (`stream_product`): no half copy stands, no quantization is pending
            self.half_ready.set(false);
            self.half_given.set(false);
            self.qdq_pending.set(false);
            return Ok(());
        }
        self.stream_product(
            batch, lone, arena, plane, rows, tokens, input, output, half, true,
        )
    }

    /// **The shared expert's gate and up with its activation in one launch** (a lone decode row,
    /// `stream_lone_gated_affine`): `activated` the bits the two lone products and `gated_silu_f32` give it. Answers
    /// false, encoding nothing, where either product would not take the lone road or the two differ.
    #[allow(clippy::too_many_arguments)]
    fn stream_lone_gated<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        sk: &'s StreamKernels,
        lone: bool,
        tokens: u32,
        arena: &ArenaView<'s>,
        (gate, up, rows): (Plane, Plane, usize),
        (input, activated): (usize, usize),
    ) -> AppleResult<bool> {
        let (Some(plane), Some(up_plane)) = (
            self.lone_plane(lone, tokens, gate, rows),
            self.lone_plane(lone, tokens, up, rows),
        ) else {
            return Ok(false);
        };
        if plane != up_plane || !sk.lone_rows_serve(plane.setting).1 {
            return Ok(false);
        }
        let (gate, up) = (self.weights(arena, gate)?, self.weights(arena, up)?);
        batch.encode(move |set| {
            let ([source], [target]) = set.slots([input], [activated])?;
            sk.lone_gated(plane, (gate, up), source, target)
        })?;
        self.half_ready.set(false);
        self.half_given.set(false);
        self.qdq_pending.set(false);
        Ok(true)
    }

    /// **An expert tensor's stack and its planes in the arena**: every expert's plane of the tensor, from its offset.
    fn expert_stack<'a>(
        &self,
        arena: &ArenaView<'a>,
        plane: Plane,
        experts: usize,
    ) -> AppleResult<(ExpertStack, MetalView<'a>)> {
        let stack = ExpertStack::of(&plane, format_of(plane.kind)?)?;
        let offset = usize::try_from(plane.offset)
            .ok()
            .and_then(|offset| offset.checked_add(self.weights_base))
            .ok_or(AppleRefusal::OutOfRange)?;
        Ok((stack, arena.view(offset, stack.stack_bytes(experts))?))
    }
}

/// `values` as bf16 words (round to nearest even, a NaN kept a quiet NaN), the bytes `bfloat(float)` writes on the device.
/// A long run is packed over the host's cores, each value its own word (one thread took 4 ms a 4,096-row pass).
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    fn pack(values: &[f32], bytes: &mut [u8]) {
        for (value, out) in values.iter().zip(bytes.as_chunks_mut::<2>().0) {
            let bits = value.to_bits();
            let word = if value.is_nan() {
                (bits >> 16) | 0x40
            } else {
                (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
            };
            *out = (word as u16).to_le_bytes();
        }
    }
    let mut bytes = vec![0_u8; values.len() * 2];
    let lanes = crate::stream_side_rows::host_lanes(values.len(), BF16_PACK_A_LANE);
    if lanes <= 1 {
        pack(values, &mut bytes);
        return bytes;
    }
    let per = values.len().div_ceil(lanes);
    std::thread::scope(|scope| {
        for (values, bytes) in values.chunks(per).zip(bytes.chunks_mut(per * 2)) {
            scope.spawn(move || pack(values, bytes));
        }
    });
    bytes
}

/// **The fewest values a host thread of [`bf16_bytes`] packs**.
const BF16_PACK_A_LANE: usize = 1 << 18;

#[cfg(test)]
mod prompt_pass_lengths_tests {
    use super::prompt_pass_lengths;

    /// **A prompt's passes**: of the chunk alone; in the wide word's passes, a tail of the chunk grid under the prompt
    /// product's floor kept a pass of its own (it takes the decode tile there as its passes of the chunk give it), any
    /// other tail joined; nothing for a chunk of zero.
    #[test]
    fn a_wide_road_keeps_a_short_tail_of_the_chunk_grid_a_pass_of_its_own() {
        assert_eq!(prompt_pass_lengths(1_300, 512, None), [512, 512, 276]);
        assert_eq!(prompt_pass_lengths(1_300, 512, Some(512)), [512, 512, 276]);
        assert_eq!(prompt_pass_lengths(1_300, 512, Some(2_048)), [1_300]);
        assert_eq!(
            prompt_pass_lengths(12_500, 512, Some(4_096)),
            [4_096, 4_096, 4_096, 212]
        );
        assert_eq!(prompt_pass_lengths(1_044, 512, Some(2_048)), [1_024, 20]);
        assert_eq!(
            prompt_pass_lengths(4_096 + 31, 512, Some(2_048)),
            [2_048, 2_048, 31]
        );
        assert_eq!(prompt_pass_lengths(20, 512, Some(2_048)), [20]);
        assert_eq!(prompt_pass_lengths(4_096, 512, Some(8_192)), [4_096]);
        assert!(prompt_pass_lengths(100, 0, Some(2_048)).is_empty());
    }
}
