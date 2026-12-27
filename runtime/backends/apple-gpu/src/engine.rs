// =============================================================================
// File: engine.rs
// Description: The dense Metal engine (TF-P02-077, B2): one seat of a Llama-style decoder (Bielik)
//              run over a sealed arena, prompt and continuation, with an f16 key-value cache paged
//              by a block table.
// Example: let mut engine = DenseEngine::new(&device, plan, weights_base, capacity)?;
//          let logits = engine.step(&device, arena, &tokens)?;
// =============================================================================

//! **What this is and is not.** The plan is the neutral `tenta_schedule::dense::dense_plan`, read
//! from the metadata the arena was sealed against and admitted at this backend's strides; the
//! weights are read in place from the sealed arena through views; every dispatch goes through
//! [`KernelSet`]'s checked constructors. One seat only: the seat rules and batched passes come with
//! the ABI words (B3). Each group of dispatches that Rust's borrows allow to share a command buffer
//! shares one; the rest run as separate command buffers, which is correct and not yet fast (B8
//! measures it).

use crate::device::{MetalBatch, MetalBuffer, MetalDevice, MetalInFlight, MetalView, MetalViewMut};
use crate::hybrid::{DflashDrive, FLUSH_LAYERS, FLUSH_MAX_ROWS};
use crate::kernels::KernelSet;
use crate::kv_stream;
use crate::refusal::{AppleHandleKind, AppleRefusal, AppleResult};
use crate::shape::{
    AttentionShape, BlockFormat, ElementwiseShape, GatherShape, GemmShape, GemvShape,
    PagedAppendShape, RmsNormShape, RotaryPairing, RotaryShape,
};
mod chained;

/// **The passes of a pipelined prompt that read a seat at once**: the passes left on the device and the one being
/// mapped. `prefill_pipelined` keeps at most `CHAIN_LANES` on the device, and its deciding pass is mapped behind as many
/// with the ring's head where the commit before them left it; a ring pool's wide word is this many prompt words.
pub(crate) const PIPELINED_PROMPT_PASSES: usize = chained::CHAIN_LANES + 1;
pub(crate) use chained::{BehindWait, ChainLanes, ChainPass, ChainRound, PassOutcome};
mod cut;
mod dflash;
pub(crate) mod gemma4;
pub(crate) mod picks;
mod seat_image;
mod token_int8;
#[cfg(test)]
pub(crate) use token_int8::TokenInt8Planes;
mod transfer;

use crate::pass_scratch::PassScratch;
pub(crate) use crate::platform::{PassAnswers, Pick};
pub(crate) use picks::{PickBuffers, encode_picks, read_answers, stage_picks};

use tenta_pool_runtime::RunKind;
use tenta_pool_runtime::weights::{StagingSlots, StreamStep, WeightStream};
use tenta_schedule::dense::{DensePlan, dense_plan};
use tenta_schedule::plane::{Kind, Plane};
use tenta_spill::SpillFile;

/// **The arena a step reads, as the engine sees it** (`tenta_pool_runtime::weights::StreamArena`): the resident buffer, the
/// tail buffer and where it starts when layers stream, and the spill file and the plan of the
/// streamed run.
pub(crate) struct ArenaView<'a> {
    pub(crate) resident: &'a MetalBuffer,
    pub(crate) tail: Option<(&'a MetalBuffer, usize)>,
    pub(crate) stream: Option<(&'a SpillFile, &'a tenta_pool_runtime::weights::WeightPlan)>,
}

impl<'a> ArenaView<'a> {
    /// **The bytes `[at, at + length)` of the arena, held in memory**: the resident buffer below
    /// the run, the tail buffer past it. A streamed layer's bytes are never read through here.
    pub(crate) fn view(&self, at: usize, length: usize) -> AppleResult<MetalView<'a>> {
        match self.tail {
            Some((tail, start)) if at >= start => Ok(MetalView::new(tail, at - start, length)?),
            _ => Ok(MetalView::new(self.resident, at, length)?),
        }
    }
}

/// **What the engine keeps to stream a run of layers** (ADR-0040): the shared driver
/// (`tenta_pool_runtime::weights::WeightStream`: the slot ledger and the first fault) and where its
/// two staging slots sit in the pass's set (a unit is read straight into its slot and checked
/// there, so there is no buffer of its own to read into).
pub(crate) struct EngineStream {
    pub(crate) driver: WeightStream,
    /// The set index of slot 0; slot 1 follows it.
    pub(crate) slot_base: usize,
}

/// **The staging slots of a pass's set**, as the shared driver writes them: shared-storage Metal
/// buffers the host addresses, read into straight from the spill file. No byte of a leaf that does
/// not match is ever read by a pass: a slot is staged before the command buffer that names it is
/// opened, and a refusal leaves it all zeros.
pub(crate) struct SetSlots<'a> {
    pub(crate) set: &'a mut [MetalBuffer],
    pub(crate) base: usize,
}

impl StagingSlots for SetSlots<'_> {
    fn slot_host(&mut self, slot: usize) -> Option<&mut [u8]> {
        self.set
            .get_mut(self.base + slot)
            .map(MetalBuffer::as_bytes_mut)
    }
}

/// A streamed layer's failure, as the typed refusal it crosses the plugin as.
pub(crate) fn stream_refusal(error: &std::io::Error) -> AppleRefusal {
    match error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<tenta_spill::StagedLeafMismatch>())
    {
        Some(mismatch) => AppleRefusal::ModelChunkMismatch {
            tensor: mismatch.tensor.clone(),
            leaf: mismatch.leaf,
        },
        None => AppleRefusal::WeightTiers(error.to_string()),
    }
}

/// Where one layer's planes are read from in a pass.
#[derive(Clone, Copy)]
pub(crate) enum LayerSource {
    /// The arena held in memory.
    Arena,
    /// A staging slot of the pass's set (its index there), holding streamed unit `unit`.
    Slot { index: usize, unit: usize },
}

/// Positions one block of the key-value cache holds.
pub(crate) const CACHE_BLOCK_POSITIONS: u32 = crate::placement::METAL_BLOCK_POSITIONS as u32;

/// **The stride this backend's matrix kernels read one super-block of `kind` at.** `Q5` is the whole 176-byte `Q5_K` block (code 121) and `Q8` ADR-0016's
/// 272-byte step (code 6), both read by the hybrid engine (`crate::hybrid`).
#[must_use]
pub(crate) const fn kernel_block_bytes(kind: Kind) -> usize {
    match kind {
        Kind::Q4 => BlockFormat::Q4K.block_bytes(),
        Kind::Q5 => BlockFormat::Q5K.block_bytes(),
        Kind::Q6 => BlockFormat::Q6K.block_bytes(),
        Kind::Q8 => BlockFormat::Q8Step.block_bytes(),
        Kind::Nvfp4 => BlockFormat::Nvfp4.block_bytes(),
        Kind::Mxfp4 => BlockFormat::Mxfp4.block_bytes(),
        Kind::Bf16 => BlockFormat::Bf16.block_bytes(),
        // FP8 E4M3 a row's step: 256 one-byte codes (the row scales follow the codes); no Metal
        // kernel reads it yet (`format_of` refuses it by name).
        Kind::Fp8 => 256,
        // `Q4_0` eight blocks a 256-value step, as Gemma 4's file stores it (`q4_0_product`)
        Kind::Q40 => BlockFormat::Q40.block_bytes(),
        // a row-major half-precision step, Gemma 4's per-layer projection (`f16_product`)
        Kind::F16 => BlockFormat::F16.block_bytes(),
        Kind::Affine(setting) => setting.step_bytes(),
    }
}

pub(crate) fn format_of(kind: Kind) -> AppleResult<BlockFormat> {
    match kind {
        Kind::Q4 => Ok(BlockFormat::Q4K),
        Kind::Q5 => Ok(BlockFormat::Q5K),
        Kind::Q6 => Ok(BlockFormat::Q6K),
        Kind::Q8 => Ok(BlockFormat::Q8Step),
        Kind::Nvfp4 => Ok(BlockFormat::Nvfp4),
        Kind::Mxfp4 => Ok(BlockFormat::Mxfp4),
        Kind::Bf16 => Ok(BlockFormat::Bf16),
        Kind::Q40 => Ok(BlockFormat::Q40),
        Kind::F16 => Ok(BlockFormat::F16),
        Kind::Fp8 => Err(AppleRefusal::NotComputed(
            "an FP8 E4M3 plane of one scale a row (resident code 199): the Apple GPU has no kernel \
             for it yet"
                .to_owned(),
        )),
        Kind::Affine(setting) => Ok(BlockFormat::Affine(setting)),
    }
}

pub(crate) fn narrow(value: usize, what: &str) -> AppleResult<u32> {
    u32::try_from(value)
        .map_err(|_| AppleRefusal::ModelManifest(format!("{what} {value} exceeds a u32")))
}

pub(crate) fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A device buffer holding `bytes`, written once.
pub(crate) fn uploaded(device: &MetalDevice, bytes: &[u8]) -> AppleResult<MetalBuffer> {
    let mut buffer = device.allocate(bytes.len())?;
    buffer.write(bytes)?;
    Ok(buffer)
}

/// Positions of the longest run past which a decode row runs the split attention: below it the one
/// dispatch of the plain attention is faster (Bielik 7B at 50 positions: 67 -> 77 tok/s; at 550 the
/// split attention is faster, 60 against 51).
/// Rows from which a prompt chunk walks the attention chunks itself (one dispatch) instead of
/// running them side by side; the bits are the same.
pub(crate) const ATTENTION_PROMPT_MIN_ROWS: usize = 32;

/// **What a dense engine's pass computes** (ADR-0016 amendment of 2026-12-02, slice 7): the seats, the pool and its block
/// table, the chunking, the batching, the picks and the plugin words are the engine's whatever the program; only the walk
/// of the layers and the pass's scratch are the program's.
pub(crate) enum EngineProgram {
    /// The Llama-family decoder of `tenta_schedule::dense::dense_plan` (Bielik and its kin): a pool row a layer.
    Dense(Box<DensePlan>),
    /// Gemma 4's text decoder ([`gemma4::Gemma4Program`]): a pool row a `tenta_pool_runtime::KvRows` row, each owning
    /// layer's keys and values at its place in one.
    Gemma4(Box<gemma4::Gemma4Program>),
}

/// **One seat of a dense model on the Metal device.**
pub(crate) struct DenseEngine {
    kernels: KernelSet,
    /// The tokens no pick of the model's rows answers (ABI 85), masked out of every row the head answers; `None` for
    /// a model that names none.
    pub(crate) suppressed: Option<crate::engine::picks::SuppressedList>,
    program: EngineProgram,
    /// Where the weights span starts in the arena: every plane offset is relative to it.
    weights_base: usize,
    /// The Llama-family layers' norms (empty under Gemma 4, whose layers hold their own).
    attention_norms: Vec<MetalBuffer>,
    feed_forward_norms: Vec<MetalBuffer>,
    /// The output norm the head reads, whatever the program.
    output_norm: MetalBuffer,
    /// The seat's key-value cache, one paged f16 buffer each: the keys of pool row `r` at `2r`, its values at `2r + 1`
    /// (a pool row is a layer of the Llama-family program, a `KvRows` row of Gemma 4's).
    caches: Vec<MetalBuffer>,
    /// **The workspace's seats over one shared paged pool** (TF-P02-077 slice S2): each seat's
    /// block table row and the positions it holds; the caches above are cut for the pool.
    pool: crate::seats::SeatPool,
    query_heads: u32,
    kv_heads: u32,
    head_width: u32,
    /// The streamed run's state, when layers stream.
    stream: Option<EngineStream>,
    /// Whether the pass being encoded is a verify pass: products take the multi-row kernels.
    rows_mode: bool,
    /// **Whether the passes being encoded are a prompt chunk's** (a group 31/33 chunk not marked a decode row, ABI 65;
    /// the coordinator's decision of 2026-12-03): under the W8A8 plan such a pass takes the int8 product at any row count,
    /// so a prompt's tail under the prompt product's floor is a prompt token's bits, never the decode tile's. Every other
    /// call (a step word, a batch of seats, a verify) is a decode road and leaves it off.
    prompt_rows: bool,
    /// **Whether a pass of one decode row runs its `Q4_0` products in that row's own order** (`lone-decode-row`, role 23;
    /// the owner's exception of 2026-12-05, ADR-0050 amendment of 2026-12-05), set when the engine is cut
    /// ([`Self::set_lone_decode_row`]): a pass of one row in all (`one_row_pass`), not a prompt chunk (`prompt_rows`).
    /// Off, every decode row runs the tile a batch shares.
    lone_decode_row: bool,
    /// **Whether the pass being encoded is one row in all**: one run of one token, not a verify. A pass of more rows
    /// whose walk answers a row alone (Gemma 4's last row past the prefill skip) is not one.
    one_row_pass: bool,
    /// **Whether the decode products run on the matrix units** (TF-P02-096): one kernel for the
    /// single step, a verify pass and a batch of seats, every row the same whatever the others
    /// are. Set while the workspace has several seats; one seat keeps the exact fp32 vector
    /// product, which one token reads at memory speed.
    matrix_decode: bool,
    /// Whether the half copy of the current group's shared input has been made: the products of
    /// a group share one conversion, but only if an earlier product of the group made it.
    half_ready: std::cell::Cell<bool>,
    /// The next product's input already has its half copy (the activation kernel made it).
    half_given: std::cell::Cell<bool>,
    /// Set by a writer that wrote only the half copy of the next product's input (Gemma 4's GELU gates): that product
    /// refuses every road that would read the floats, which were never written.
    floats_absent: std::cell::Cell<bool>,
    /// **Whether the W8A8 prompt product runs** (the plan's required `int8` prompt activation,
    /// `--prompt-precision w8a8`; see `hybrid::i8`), set when the engine is cut
    /// ([`Self::set_prompt_int8`]).
    prompt_int8: bool,
    /// The planes the W8A8 prefill product reads under its plan, whether the current group's input is quantised
    /// already, and the pass's scratch slots (the codes, the blocks' scales, the blocks' sums).
    i8: Option<Box<crate::hybrid::i8::I8Planes>>,
    i8_ready: std::cell::Cell<bool>,
    i8_slots: std::cell::Cell<(usize, usize, usize)>,
    /// **Muse Glimmer's per-token INT8 road** ([`Self::set_token_int8`]): the planes it reads, and whether the current
    /// group's input is quantised already (its scratch is the W8A8 road's slots, [`Self::i8_slots`]).
    token_int8: Option<Box<token_int8::TokenInt8Planes>>,
    token_int8_ready: std::cell::Cell<bool>,
    /// The launch before a group's first product wrote the group's codes itself (`product_reads_codes`).
    token_int8_given: std::cell::Cell<bool>,
    /// **Whether the set being encoded holds no INT8 scratch** (a DFlash draft pass's own set, whose head is the
    /// target's): its products take neither INT8 road, whose codes live in the target pass's slots ([`Self::i8_slots`]),
    /// and run the exact road; a drafter's activations are each backend's speed choice (ADR-0050 amendment of
    /// 2026-12-19, decision 8).
    no_int8_scratch: std::cell::Cell<bool>,
    /// Per seat: the verify pass it has not committed yet — the positions it held before and the
    /// rows that were run.
    pending: Vec<Option<(usize, usize)>>,
    /// **The persistent pick buffers** (ABI group 33): lent to every pass's set and given back;
    /// `None` only inside a pass, or after a pass that failed before giving them back.
    picks: Option<PickBuffers>,
    /// **A chained round's own buffers** (ABI 44 group 41): the host's words of a pass and its pick buffers, one lane a
    /// round in flight, so the round behind reads the one before it on the device.
    chain_lanes: chained::ChainLanes,
    /// **A prompt's passes left on the device behind one another** ([`Self::prefill`]): the host's words of each pass,
    /// one lane a pass in flight, apart from the decode rounds' lanes.
    prompt_lanes: chained::ChainLanes,
    /// Tests: the prompt pass (counted from zero) whose completion answers a device fault ([`Self::prefill`]).
    #[cfg(test)]
    pub(crate) fault_at_prompt_pass: Option<usize>,
    /// **The DFlash block-diffusion drafter, when attached** (TF-P02-104, the Bielik drafters).
    dflash: Option<Box<crate::hybrid::DflashState>>,
    /// The captured residual rows of the last pass, made when a DFlash drafter is attached.
    capture: Option<MetalBuffer>,
    /// **The stash row the last pass captured into** (Gemma 4's program, whose short passes plan their drafter follows
    /// in the drafter's stash, a chained round's included), or `None` where it captured into [`Self::capture`].
    capture_stash: Option<usize>,
    /// **Each seat's draft asks against its chained steps** (Gemma 4's program with a drafter): a seat that drafts takes
    /// no chained step, and a seat chaining breaks its chain once a block ([`dflash::DraftGate`]).
    draft_gate: dflash::DraftGate,
    /// The bytes the attached DFlash drafter's rings are charged to the pool's budget
    /// (`OneBudget(P)`).
    dflash_ring_bytes: u64,
    /// **The pass's working buffers, kept from pass to pass** (the memory contract's C1.3: one scratch, not a set allocated
    /// every pass): one a role, [`PASS_ROLES`] of them in the set's order, each the widest a pass has asked of it, but the split
    /// attention's partials (they grow with the rows' context), the W8A8 scratch and the capture, kept up to [`kept_bound`].
    scratch: PassScratch,
    /// **The split attention's partials the scratch keeps**: [`crate::placement::PASS_PARTIALS_KEPT_BYTES`], or a verify's
    /// partials at the pool's window once a drafter is attached ([`Self::keep_verify_partials`]; the coordinator's ruling
    /// of 2026-12-04: the growth is charged with the drafter, and a start that cannot verify keeps none).
    partials_kept: u64,
    /// **A verify's partials at the pool's window** ([`crate::placement::verify_partials_kept_bytes`]), read at the cut.
    verify_partials: u64,
    /// Whether a drafter is attached, so the scratch keeps [`Self::verify_partials`].
    verifies: bool,
    /// **The bytes the capture role is kept at**: the one-word placeholder, or the rows a DFlash drafter's follow reads at
    /// the widest pass once one is attached (`crate::dspine::dflash_capture_bytes`), kept from pass to pass as its charge
    /// prices them.
    capture_kept: u64,
    /// The prompt pass's rows the scratch was cut for ([`Self::cut_pass_scratch`]), the DFlash drafter's widest follow.
    pass_chunk: u64,
    /// **The stream window a pass reads a seat's blocks on the disk tier through** (ADR-0069 B3, commit 3), cut only
    /// where the pool has a disk store ([`Self::cut_stream_window`]).
    stream_window: Option<kv_stream::StreamWindow>,
    /// **The prompt pass cut by its layers** (ABI 80, [`cut::PromptCuts`]).
    cuts: cut::PromptCuts,
}

/// **The dense pass's working roles, in the order its set holds them**: the eight row roles (hidden, spare, normed, query,
/// key, value, attended, projected), the three feed-forward roles, the last normed rows, the logits, the tokens, the rotary
/// table, the split attention's partials, the half copy, the three W8A8 roles and the capture.
const PASS_ROLES: usize = 21;
/// The role a pass of the Llama family's program writes its drafter's taps into, the last of [`PASS_ROLES`].
const CAPTURE_ROLE: usize = PASS_ROLES - 1;

/// **One run of a pass**: its seat, where it starts, how many rows it has and where they start among the pass's rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassRun {
    pub(crate) seat: usize,
    pub(crate) first: usize,
    pub(crate) count: usize,
    pub(crate) offset: usize,
}

/// **What a program hands the engine it is cut into** ([`DenseEngine::assemble`]): the pool's row width and rows, the
/// heads, the norms the engine holds, the streamed run and the pass's scratch roles.
struct Cut<'a> {
    row_elements: u32,
    pool_rows: usize,
    /// Query heads, key/value heads and the head width (the widest head under Gemma 4).
    heads: (u32, u32, u32),
    /// The attention norms, the feed-forward norms and the output norm.
    norms: (Vec<MetalBuffer>, Vec<MetalBuffer>, MetalBuffer),
    streaming: Option<&'a tenta_pool_runtime::weights::WeightPlan>,
    pass_roles: usize,
    /// **The lanes the pool is laid out by** (Gemma 4's ring lanes, ADR-0069 amendment of 2026-12-05); `None` a pool of
    /// one lane, a seat its row.
    lanes: Option<tenta_pool_runtime::KvLanes>,
}
/// **The planes the dense engine's W8A8 product rewrites** (`hybrid::i8`): every product of the layers but the down
/// projection ([`crate::hybrid::i8::DOWN_IN_HALF`]). One list for the engine that makes the copies and for the
/// working set that prices them.
pub(crate) fn dense_i8_candidates(plan: &DensePlan) -> Vec<Plane> {
    let mut wanted: Vec<Plane> = Vec::new();
    for layer in &plan.layers {
        wanted.extend([
            layer.query,
            layer.key,
            layer.value,
            layer.output,
            layer.gate,
            layer.up,
        ]);
        if !crate::hybrid::i8::DOWN_IN_HALF {
            wanted.push(layer.down);
        }
    }
    wanted
}

/// **The most bytes a role is kept at from pass to pass** ([`crate::pass_scratch::PassScratch::take_within`]): the row
/// roles and the half copy whatever a pass asked; the split attention's partials (`15`) up to `partials`, their priced
/// figure (`DenseEngine::partials_kept`); the W8A8
/// scratch (`17` to `19`) as the one-word placeholder of a pass that does not use them, a pass that does cutting its own
/// for itself alone; the capture ([`CAPTURE_ROLE`]) up to `capture` (`DenseEngine::capture_kept`).
const fn kept_bound(role: usize, partials: u64, capture: u64) -> u64 {
    match role {
        15 => partials,
        17..=19 => crate::placement::PASS_PLACEHOLDER_BYTES,
        CAPTURE_ROLE => capture,
        _ => u64::MAX,
    }
}

use crate::placement::VERIFY_MAX_ROWS;

/// **The plane of `count` rows of `plane` from row `first`**, both whole groups of its interleave: the rows' own bytes,
/// so a product over them answers those rows' words of the whole plane's.
pub(crate) fn plane_rows(plane: Plane, first: u32, count: u32) -> AppleResult<Plane> {
    let group = 1_u32 << plane.group_shift;
    if !first.is_multiple_of(group) || !count.is_multiple_of(group) || count == 0 {
        return Err(AppleRefusal::OutOfRange);
    }
    let columns = narrow(plane.columns, "plane columns")?;
    let bytes_of = |rows: u32| -> AppleResult<usize> {
        if rows == 0 {
            return Ok(0);
        }
        Ok(GemvShape::new(format_of(plane.kind)?, rows, columns)?
            .with_group_shift(plane.group_shift)?
            .weight_bytes())
    };
    let (before, bytes) = (bytes_of(first)?, bytes_of(count)?);
    if before + bytes > plane.bytes {
        return Err(AppleRefusal::OutOfRange);
    }
    Ok(Plane {
        offset: plane.offset + before as u64,
        bytes,
        rows: count as usize,
        groups: (count as usize).div_ceil(32),
        ..plane
    })
}

impl DenseEngine {
    #[cfg(test)]
    pub(crate) fn report_host_backings(&self) {
        let owner = "dense-until-host-owner-and-final-binding-drop";
        let EngineProgram::Dense(plan) = &self.program else {
            return;
        };
        crate::host_backings::vector(owner, "plan.layers", &plan.layers);
        crate::host_backings::vector(owner, "plan.output_norm", &plan.output_norm);
        crate::host_backings::vector(owner, "plan.arena_sources", &plan.arena_sources);
        for (index, layer) in plan.layers.iter().enumerate() {
            crate::host_backings::vector(
                owner,
                &format!("plan.layer[{index}].attention_norm"),
                &layer.attention_norm,
            );
            crate::host_backings::vector(
                owner,
                &format!("plan.layer[{index}].feed_forward_norm"),
                &layer.feed_forward_norm,
            );
        }
    }

    /// The engine for the dense model `metadata` describes, over an arena whose weights span starts
    /// at `weights_base` and whose constants span is `constants`: `seats.seats` seats of
    /// `seats.window` positions over a pool of `seats.pool_blocks` blocks. A Gemma 4 text image
    /// (`metadata.gemma4`) is cut with its own program ([`gemma4::Gemma4Program`]) over the same seats and pool.
    pub(crate) fn new(
        device: &MetalDevice,
        metadata: &tenta_execution_artifact::ResidentMetadata,
        constants: &[u8],
        weights_base: usize,
        seats: crate::placement::SeatPlan,
        streaming: Option<&tenta_pool_runtime::weights::WeightPlan>,
    ) -> AppleResult<Self> {
        if metadata.gemma4.is_some() || metadata.muse_glimmer.is_some() {
            // **no Gemma 4 layer streams yet** (no prompt part of its program reads a staging slot): refused by name
            // before anything is allocated
            if streaming.is_some_and(tenta_pool_runtime::weights::WeightPlan::streams) {
                return Err(AppleRefusal::StreamedEngine(
                    crate::refusal::STREAMED_GEMMA4,
                ));
            }
            if seats.cache != crate::placement::CacheKind::Half {
                return Err(AppleRefusal::PrecisionRefused(
                    gemma4::GEMMA4_FP8_CACHE_REFUSED.to_owned(),
                ));
            }
            let (program, output_norm) = gemma4::Gemma4Program::new(device, metadata, constants)?;
            let figures = program.figures();
            let lanes = program.lanes().clone();
            // **a block is one lane's rows**: the plan's whole-position blocks are `L` lane blocks each, at most the
            // table's ceiling
            let mut seats = seats;
            seats.pool_blocks = crate::placement::gemma4_lane_blocks(
                seats.pool_blocks as u64,
                lanes.lanes().len() as u64,
            )
            .and_then(|blocks| usize::try_from(blocks).ok())
            .ok_or(AppleRefusal::OutOfRange)?;
            return Self::assemble(
                device,
                EngineProgram::Gemma4(Box::new(program)),
                weights_base,
                seats,
                Cut {
                    row_elements: figures.row_elements,
                    pool_rows: figures.pool_rows,
                    heads: (figures.query_heads, figures.kv_heads, figures.widest_head),
                    norms: (Vec::new(), Vec::new(), output_norm),
                    streaming: None,
                    pass_roles: gemma4::GEMMA4_PASS_ROLES,
                    lanes: Some(lanes),
                },
            );
        }
        let mut plan = dense_plan(metadata, constants, kernel_block_bytes)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?;
        let query_heads = narrow(plan.shape.query_heads, "query heads")?;
        let hidden = plan.shape.hidden;
        if query_heads == 0 || hidden % plan.shape.query_heads != 0 {
            return Err(AppleRefusal::ModelManifest(format!(
                "a width of {hidden} is not {query_heads} whole heads"
            )));
        }
        let head_width = narrow(hidden / plan.shape.query_heads, "head width")?;
        if plan.shape.kv_elements % head_width as usize != 0 {
            return Err(AppleRefusal::ModelManifest(format!(
                "{} key-value elements is not a whole number of {head_width}-element heads",
                plan.shape.kv_elements
            )));
        }
        let kv_heads = narrow(
            plan.shape.kv_elements / head_width as usize,
            "key-value heads",
        )?;
        let mut attention_norms = Vec::with_capacity(plan.layer_count);
        let mut feed_forward_norms = Vec::with_capacity(plan.layer_count);
        for layer in &plan.layers {
            attention_norms.push(uploaded(device, &floats(&layer.attention_norm))?);
            feed_forward_norms.push(uploaded(device, &floats(&layer.feed_forward_norm))?);
        }
        let output_norm = uploaded(device, &floats(&plan.output_norm))?;
        // the device holds the norms now; the host keeps no second copy (the memory contract's C5)
        plan.output_norm = Vec::new();
        for layer in &mut plan.layers {
            layer.attention_norm = Vec::new();
            layer.feed_forward_norm = Vec::new();
        }
        let (row_elements, pool_rows) = (
            narrow(plan.shape.kv_elements, "key-value elements")?,
            plan.layer_count,
        );
        Self::assemble(
            device,
            EngineProgram::Dense(Box::new(plan)),
            weights_base,
            seats,
            Cut {
                row_elements,
                pool_rows,
                heads: (query_heads, kv_heads, head_width),
                norms: (attention_norms, feed_forward_norms, output_norm),
                streaming,
                pass_roles: PASS_ROLES,
                lanes: None,
            },
        )
    }

    /// **The engine around a program**: the seats' pool of `cut.pool_rows` rows of `cut.row_elements` elements a
    /// position (each row a keys buffer and a values buffer), started lazily and held under the pool's one budget where
    /// the plan names one, a streamed run's two staging slots after the caches, the pick buffers and the kernels.
    fn assemble(
        device: &MetalDevice,
        program: EngineProgram,
        weights_base: usize,
        seats: crate::placement::SeatPlan,
        cut: Cut<'_>,
    ) -> AppleResult<Self> {
        let Cut {
            row_elements,
            pool_rows,
            heads: (query_heads, kv_heads, head_width),
            norms: (attention_norms, feed_forward_norms, output_norm),
            streaming,
            pass_roles,
            lanes,
        } = cut;
        // a ring pool is cut for the widest prompt word until the seal names the policy's ([`Self::set_ring_word`])
        let mut pool = crate::seats::SeatPool::new_in_lanes(
            device,
            row_elements,
            head_width,
            seats,
            lanes
                .as_ref()
                .map(|lanes| (lanes, crate::placement::METAL_PROMPT_PASS as usize)),
        )?;
        // **Under `OneBudget(P)`** the caches and the drafter's rings are charged to one budget,
        // and the caches start no larger than it holds.
        let cache_buffers = 2 * pool_rows as u64;
        let budget = match seats.budget {
            Some(bytes) => Some((
                bytes,
                crate::platform::page_bytes().ok_or(AppleRefusal::OutOfRange)?,
            )),
            None => None,
        };
        let start = budget.map_or(crate::seats::INITIAL_COMMIT_BLOCKS, |(bytes, page)| {
            crate::seats::INITIAL_COMMIT_BLOCKS
                .min(pool.cache_blocks_within(pool.first_cut_bytes(bytes), cache_buffers, page))
                .max(1)
        });
        pool.start_lazy(start, cache_buffers as usize)?;
        let paging = pool.paging();
        if let Some((bytes, page)) = budget {
            pool.hold_under(device.budget_ledger(), bytes, cache_buffers, page)?;
        }
        let mut caches = Vec::with_capacity(2 * pool_rows);
        let whole = pool.paging_at(pool.pool_blocks())?;
        for _ in 0..pool_rows {
            for (bytes, reach) in [
                (paging.key_cache_bytes(), whole.key_cache_bytes()),
                (paging.value_cache_bytes(), whole.value_cache_bytes()),
            ] {
                caches.push(device.allocate_growing(pool.holding(), bytes, reach)?);
            }
        }
        // **Two staging slots in the pass's set**, after the caches, when layers stream: a pass
        // reads a streamed layer from the slot its unit was staged into, and the slots are written
        // only between command buffers.
        let stream = match streaming.filter(|plan| plan.streams()) {
            Some(tiers) => {
                let slot_bytes =
                    usize::try_from(tiers.slot_bytes).map_err(|_| AppleRefusal::OutOfRange)?;
                let slot_base = caches.len();
                for _ in 0..tenta_spill::STAGING_SLOTS {
                    caches.push(device.allocate(slot_bytes)?);
                }
                Some(EngineStream {
                    driver: WeightStream::default(),
                    slot_base,
                })
            }
            None => None,
        };
        let seats_total = pool.seats();
        let matrix_decode = true;
        let picks = PickBuffers::new(device, seats_total)?;
        Ok(Self {
            kernels: KernelSet::compile(device)?,
            suppressed: None,
            program,
            weights_base,
            attention_norms,
            feed_forward_norms,
            output_norm,
            caches,
            pool,
            query_heads,
            kv_heads,
            head_width,
            stream,
            rows_mode: false,
            prompt_rows: false,
            lone_decode_row: false,
            one_row_pass: false,
            matrix_decode,
            half_ready: std::cell::Cell::new(false),
            half_given: std::cell::Cell::new(false),
            floats_absent: std::cell::Cell::new(false),
            prompt_int8: false,
            i8: None,
            i8_ready: std::cell::Cell::new(false),
            i8_slots: std::cell::Cell::new((0, 0, 0)),
            token_int8: None,
            token_int8_ready: std::cell::Cell::new(false),
            token_int8_given: std::cell::Cell::new(false),
            no_int8_scratch: std::cell::Cell::new(false),
            pending: vec![None; seats_total],
            picks: Some(picks),
            chain_lanes: chained::ChainLanes::default(),
            prompt_lanes: chained::ChainLanes::default(),
            #[cfg(test)]
            fault_at_prompt_pass: None,
            dflash: None,
            capture: None,
            capture_stash: None,
            draft_gate: dflash::DraftGate::default(),
            dflash_ring_bytes: 0,
            scratch: PassScratch::new(pass_roles),
            partials_kept: crate::placement::PASS_PARTIALS_KEPT_BYTES,
            verify_partials: crate::placement::PASS_PARTIALS_KEPT_BYTES,
            verifies: false,
            capture_kept: crate::placement::PASS_PLACEHOLDER_BYTES,
            pass_chunk: crate::placement::METAL_PROMPT_PASS,
            stream_window: None,
            cuts: cut::PromptCuts::default(),
        })
    }

    /// **The Llama-family plan**, or the refusal of an operation that program alone runs (the DFlash drafter, the
    /// stream window) on Gemma 4's.
    pub(crate) fn dense_plan(&self) -> AppleResult<&DensePlan> {
        match &self.program {
            EngineProgram::Dense(plan) => Ok(plan.as_ref()),
            EngineProgram::Gemma4(_) => Err(AppleRefusal::NotComputed(
                gemma4::GEMMA4_LLAMA_ONLY_REFUSED.to_owned(),
            )),
        }
    }

    /// The pool's rows: a layer of the Llama-family program each, a `KvRows` row of Gemma 4's.
    fn pool_rows(&self) -> usize {
        match &self.program {
            EngineProgram::Dense(plan) => plan.layer_count,
            EngineProgram::Gemma4(program) => program.figures().pool_rows,
        }
    }

    /// **Cuts the pass's kept scratch for passes of at most `chunk` rows**, each role at what
    /// [`crate::placement::dense_pass_scratch_buffers`] prices it for `shape` and the pool's window (the memory contract's
    /// C1.3 and C6: the device holds the working set the plan priced from the cut, and no pass allocates a kept role; a
    /// verify's partials side by side are kept up to their priced figure).
    /// **Cuts a ring pool's rings for the policy's prompt word of `word` rows** (`SeatPool::set_ring_word`); nothing on
    /// a pool of one lane.
    pub(crate) fn set_ring_word(&mut self, word: usize) -> AppleResult<()> {
        let EngineProgram::Gemma4(program) = &self.program else {
            return Ok(());
        };
        let lanes = program.lanes().clone();
        self.pool.set_ring_word(&lanes, word)
    }

    pub(crate) fn cut_pass_scratch(
        &mut self,
        device: &MetalDevice,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        chunk: u64,
    ) -> AppleResult<()> {
        self.pass_chunk = chunk;
        self.verify_partials =
            crate::placement::verify_partials_kept_bytes(shape, self.pool.window() as u64)?;
        let (roles, priced): (&[usize], Vec<u64>) =
            if let EngineProgram::Gemma4(program) = &self.program {
                (
                    &crate::placement::GEMMA4_PASS_SCRATCH_ROLES,
                    crate::placement::gemma4_pass_scratch_buffers(
                        program.block(),
                        chunk,
                        program.muse_glimmer(),
                    )
                    .ok_or(AppleRefusal::OutOfRange)?,
                )
            } else {
                (
                    &crate::placement::DENSE_PASS_SCRATCH_ROLES,
                    crate::placement::dense_pass_scratch_buffers(shape, chunk)
                        .ok_or(AppleRefusal::OutOfRange)?,
                )
            };
        let partials = self.partials_role();
        self.partials_kept = if self.verifies {
            self.verify_partials
        } else {
            crate::placement::PASS_PARTIALS_KEPT_BYTES
        };
        let kept = self.partials_kept;
        self.scratch.cut(
            device,
            roles
                .iter()
                .zip(priced)
                .map(|(role, bytes)| (*role, if *role == partials { kept } else { bytes })),
        )?;
        // (ABI 80) the spares a cut prompt pass's kept rows trade places with, priced with the scratch
        self.cut_prompt_cut_spares(device, chunk)
    }

    /// The scratch role of the split attention's partials.
    fn partials_role(&self) -> usize {
        match &self.program {
            EngineProgram::Gemma4(_) => gemma4::PARTIALS_ROLE,
            EngineProgram::Dense(_) => 15,
        }
    }

    /// **Keeps a verify's partials at the pool's window**, a drafter being attached (the coordinator's ruling of
    /// 2026-12-04): its verifies keep their rows side by side, and the host charges the growth with the drafter
    /// (`crate::placement::verify_partials_growth_bytes`). The role is cut now, at the figure the last scratch cut read (a cut after the attach keeps it).
    pub(crate) fn keep_verify_partials(&mut self, device: &MetalDevice) -> AppleResult<()> {
        self.verifies = true;
        self.partials_kept = self.verify_partials;
        let role = self.partials_role();
        self.scratch.cut(device, [(role, self.partials_kept)])
    }

    /// **Gives back what a drafter grew**, the drafter detached: the partials cut back to
    /// [`crate::placement::PASS_PARTIALS_KEPT_BYTES`] and the capture to its placeholder, so the device holds the target's
    /// own price again (the host charges the drafter no more).
    pub(crate) fn drop_drafter_scratch(&mut self, device: &MetalDevice) -> AppleResult<()> {
        let grown = self.verifies || self.capture_kept != crate::placement::PASS_PLACEHOLDER_BYTES;
        self.verifies = false;
        self.partials_kept = crate::placement::PASS_PARTIALS_KEPT_BYTES;
        self.capture_kept = crate::placement::PASS_PLACEHOLDER_BYTES;
        if !grown {
            return Ok(());
        }
        let partials = self.partials_role();
        self.scratch
            .narrow(device, partials, self.partials_kept as usize)?;
        let capture = self.capture_role();
        self.scratch
            .narrow(device, capture, self.capture_kept as usize)
    }

    /// Tests: what the kept partials grew by past [`crate::placement::PASS_PARTIALS_KEPT_BYTES`], in whole pages.
    #[cfg(test)]
    pub(crate) fn verify_partials_growth(&self) -> u64 {
        let page = crate::ffi::page_bytes() as u64;
        crate::placement::charged(self.partials_kept, page).saturating_sub(
            crate::placement::charged(crate::placement::PASS_PARTIALS_KEPT_BYTES, page),
        )
    }

    /// Tests: poison every kept pass working buffer before each pass takes it ([`crate::pass_scratch::PassScratch`]).
    #[cfg(test)]
    pub(crate) fn poison_pass_scratch(&mut self, poison: bool) {
        self.scratch.set_poison(poison);
    }

    /// Tests: the bytes the pass's kept working buffers hold.
    #[cfg(test)]
    pub(crate) fn pass_scratch_bytes(&self) -> usize {
        self.scratch.kept_bytes() + self.prompt_cut_bytes()
    }

    /// The vocabulary the head answers.
    pub(crate) fn vocabulary(&self) -> usize {
        match &self.program {
            EngineProgram::Dense(plan) => plan.vocabulary,
            EngineProgram::Gemma4(program) => program.figures().vocabulary,
        }
    }

    /// The plane's bytes inside the arena held in memory.
    fn weights<'a>(&self, arena: &ArenaView<'a>, plane: Plane) -> AppleResult<MetalView<'a>> {
        let offset = usize::try_from(plane.offset)
            .ok()
            .and_then(|offset| offset.checked_add(self.weights_base))
            .ok_or(AppleRefusal::OutOfRange)?;
        arena.view(offset, plane.bytes)
    }

    /// **The layers' key and value caches, and nothing else of the pass's set**: a streamed run's two
    /// staging slots stand after them in [`Self::caches`] and are no layer's cache, so the image roads
    /// (a park, a prefix transfer, a seat image) and the pool's view read through here.
    pub(crate) fn layer_caches(&self) -> impl Iterator<Item = &MetalBuffer> {
        self.caches.iter().take(2 * self.pool_rows())
    }

    /// [`Self::layer_caches`], to write.
    pub(crate) fn layer_caches_mut(&mut self) -> impl Iterator<Item = &mut MetalBuffer> {
        let layers = 2 * self.pool_rows();
        self.caches.iter_mut().take(layers)
    }

    /// Whether each staging slot holds nothing but zeros (tests only): what a refused staging leaves.
    #[cfg(test)]
    pub(crate) fn staging_slots_zeroed(&self) -> Vec<bool> {
        self.stream.as_ref().map_or_else(Vec::new, |stream| {
            (0..tenta_spill::STAGING_SLOTS)
                .filter_map(|slot| self.caches.get(stream.slot_base + slot))
                .map(|slot| slot.as_bytes().iter().all(|byte| *byte == 0))
                .collect()
        })
    }

    /// Whether a product of `plane` over `rows` held in memory reads the half copy of its input ([`Self::encode_product`]'s
    /// road for it): the kernel that writes that input may then write the copy itself and set `half_given`. Where the
    /// writer writes the copy beside its floats, a wrong answer costs only time: a copy no product reads is a write too
    /// many, and a product given none converts. Gemma 4's GELU gates write only the copy where it answers yes
    /// (`floats_absent`): a product that would read the floats there refuses instead.
    pub(super) fn arena_product_reads_half(&self, plane: Plane, rows: u32) -> bool {
        // the per-token INT8 road quantises the floats
        if self
            .token_int8
            .as_ref()
            .is_some_and(|planes| planes.shape_of(plane).is_some())
        {
            return false;
        }
        let int8 = self.i8.as_ref().is_some_and(|i8| {
            !(self.rows_mode || (rows < crate::kernels::MPP_MIN_TOKENS && !self.prompt_rows))
                && i8.rows_of(plane.offset).is_some()
        });
        let (Ok(format), Ok(columns)) = (format_of(plane.kind), u32::try_from(plane.columns))
        else {
            return false;
        };
        if int8 || !self.matrix_decode {
            return false;
        }
        if self.kernels.nax_decode_serves(format, columns) && self.takes_decode_tile(format, rows) {
            // a lone decode row's product reads the floats, whatever its tile would read
            return !self.kernels.nax_decode_reads_f32(format)
                && !self.lone_row(format, columns, rows);
        }
        self.prompt_product_serves(format, rows, columns)
    }

    /// **Encodes `output = input · planeᵀ`** with the plane read from the arena held in memory, or
    /// — for a streamed layer — from the staging slot its unit was staged into.
    #[allow(clippy::too_many_arguments)]
    fn encode_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        arena: &ArenaView<'s>,
        source: LayerSource,
        plane: Plane,
        rows: u32,
        input: usize,
        output: usize,
        (half, convert): (usize, bool),
    ) -> AppleResult<()> {
        // A product that starts a group of products sharing an input drops the previous group's
        // conversion, whether or not it makes one itself.
        if convert {
            self.half_ready.set(self.half_given.take());
        }
        // a road that reads the floats of an input whose writer wrote only its half copy is refused, never run
        let floats_absent = convert && self.floats_absent.take();
        let floats_read = |road: &str| -> AppleResult<()> {
            if floats_absent {
                return Err(AppleRefusal::NotComputed(format!(
                    "a product's {road} road reads floats its input's writer did not write (only the half copy)"
                )));
            }
            Ok(())
        };
        match source {
            LayerSource::Arena => {
                let weights = self.weights(arena, plane)?;
                let int8_scratch = !self.no_int8_scratch.get();
                // Muse Glimmer's per-token INT8 road, at every row count: one order whatever the pass
                if int8_scratch
                    && self.encode_token_int8_product(
                        batch, weights, plane, rows, input, output, convert,
                    )?
                {
                    floats_read("per-token int8")?;
                    if convert {
                        self.half_ready.set(false);
                    }
                    return Ok(());
                }
                if self.laid_token_int8(plane) {
                    return Err(AppleRefusal::NotComputed(
                        "a product other than the per-token INT8 one reads a plane laid in its tiles"
                            .to_owned(),
                    ));
                }
                if int8_scratch
                    && self
                        .encode_i8_product(batch, weights, plane, rows, input, output, convert)?
                {
                    floats_read("int8")?;
                    if convert {
                        self.half_ready.set(false);
                    }
                    return Ok(());
                }
                // **The decode product** (TF-P02-096): one matrix-unit kernel for the single step,
                // a verify pass and a batch of seats, so every row is the row that token alone
                // gives; a prefill chunk of 32 tokens or more takes the prefill product instead.
                let format = format_of(plane.kind)?;
                let columns = narrow(plane.columns, "plane columns")?;
                if self.matrix_decode
                    && self.kernels.nax_decode_serves(format, columns)
                    && self.takes_decode_tile(format, rows)
                {
                    let shape = GemvShape::new(format, narrow(plane.rows, "plane rows")?, columns)?
                        .with_group_shift(plane.group_shift)?;
                    // A tile that reads the float activations makes no conversion: a product that starts its group
                    // waits for the activations' writer, one that shares them does not wait for the one before. A lone
                    // decode row reads the same floats in its own order (a `Q4_0` or an affine plane's lone row).
                    let lone = self.lone_row(format, columns, rows);
                    if lone || self.kernels.nax_decode_reads_f32(format) {
                        floats_read("float decode tile")?;
                        macro_rules! product {
                            () => {
                                move |set| {
                                    let ([source], [output]) = set.slots([input], [output])?;
                                    if lone {
                                        self.kernels.gemv_lone_row(shape, weights, source, output)
                                    } else {
                                        self.kernels.gemv_nax_decode_f32(
                                            shape, rows, weights, source, output,
                                        )
                                    }
                                }
                            };
                        }
                        if convert {
                            batch.encode(product!())?;
                        } else {
                            batch.encode_unordered(product!())?;
                        }
                        return Ok(());
                    }
                    // A product that made the conversion waits for it; one that shares it does
                    // not wait for the product that came before.
                    let mut ordered = convert;
                    if !self.half_ready.get() {
                        floats_read("conversion")?;
                        batch.encode(move |set| {
                            let ([source], [copy]) = set.slots([input], [half])?;
                            self.kernels.convert_f16(rows * columns, source, copy)
                        })?;
                        self.half_ready.set(true);
                        ordered = true;
                    }
                    if ordered {
                        batch.encode(move |set| {
                            let ([copy], [output]) = set.slots([half], [output])?;
                            self.kernels
                                .gemv_nax_decode(shape, rows, weights, copy, output)
                        })?;
                    } else {
                        batch.encode_unordered(move |set| {
                            let ([copy], [output]) = set.slots([half], [output])?;
                            self.kernels
                                .gemv_nax_decode(shape, rows, weights, copy, output)
                        })?;
                    }
                    return Ok(());
                }
                // **A prefill chunk on the matrix units** reads a half copy of its input, made first
                // (and shared by the products of a group).
                if self.matrix_decode && self.prompt_product_serves(format, rows, columns) {
                    let mut ordered = convert;
                    if !self.half_ready.get() {
                        floats_read("conversion")?;
                        batch.encode(move |set| {
                            let ([source], [copy]) = set.slots([input], [half])?;
                            self.kernels.convert_f16(rows * columns, source, copy)
                        })?;
                        self.half_ready.set(true);
                        ordered = true;
                    }
                    let shape =
                        GemmShape::new(format, rows, narrow(plane.rows, "plane rows")?, columns)?
                            .with_group_shift(plane.group_shift)?;
                    if ordered {
                        batch.encode(move |set| {
                            let ([copy], [output]) = set.slots([half], [output])?;
                            self.prompt_product(shape, weights, copy, output)
                        })?;
                    } else {
                        batch.encode_unordered(move |set| {
                            let ([copy], [output]) = set.slots([half], [output])?;
                            self.prompt_product(shape, weights, copy, output)
                        })?;
                    }
                    return Ok(());
                }
                Err(KernelSet::product_refusal(format, columns).into())
            }
            LayerSource::Slot { index, unit } => {
                let offset = arena
                    .stream
                    .ok_or_else(|| {
                        AppleRefusal::WeightTiers(
                            "a streamed layer with no stream to read it from".to_owned(),
                        )
                    })?
                    .1
                    .offset_in_unit(unit, plane.offset, plane.bytes as u64)
                    .map_err(|error| stream_refusal(&error))?;
                // The same matrix-unit products as a layer held in memory, reading the plane from
                // its staging slot, so a streamed run answers what the whole model does.
                let format = format_of(plane.kind)?;
                let columns = narrow(plane.columns, "plane columns")?;
                let plane_rows = narrow(plane.rows, "plane rows")?;
                let decode = self.matrix_decode
                    && self.kernels.nax_decode_serves(format, columns)
                    && self.takes_decode_tile(format, rows);
                let prefill = !decode
                    && self.matrix_decode
                    && self.prompt_product_serves(format, rows, columns);
                // the decode tile that reads the float activations, as a layer held in memory takes it
                let lone = decode && self.lone_row(format, columns, rows);
                if decode && (lone || self.kernels.nax_decode_reads_f32(format)) {
                    floats_read("float decode tile")?;
                    macro_rules! product {
                        () => {
                            move |set| {
                                let ([source, slot], [output]) =
                                    set.slots([input, index], [output])?;
                                let shape = GemvShape::new(format, plane_rows, columns)?
                                    .with_group_shift(plane.group_shift)?;
                                let weights = MetalView::new(slot, offset, plane.bytes)?;
                                if lone {
                                    self.kernels.gemv_lone_row(shape, weights, source, output)
                                } else {
                                    self.kernels
                                        .gemv_nax_decode_f32(shape, rows, weights, source, output)
                                }
                            }
                        };
                    }
                    if convert {
                        batch.encode(product!())?;
                    } else {
                        batch.encode_unordered(product!())?;
                    }
                    return Ok(());
                }
                if decode || prefill {
                    let mut ordered = convert;
                    if !self.half_ready.get() {
                        floats_read("conversion")?;
                        batch.encode(move |set| {
                            let ([source], [copy]) = set.slots([input], [half])?;
                            self.kernels.convert_f16(rows * columns, source, copy)
                        })?;
                        self.half_ready.set(true);
                        ordered = true;
                    }
                    macro_rules! product {
                        () => {
                            move |set| {
                                let ([copy, slot], [output]) =
                                    set.slots([half, index], [output])?;
                                let weights = MetalView::new(slot, offset, plane.bytes)?;
                                if decode {
                                    self.kernels.gemv_nax_decode(
                                        GemvShape::new(format, plane_rows, columns)?
                                            .with_group_shift(plane.group_shift)?,
                                        rows,
                                        weights,
                                        copy,
                                        output,
                                    )
                                } else {
                                    self.prompt_product(
                                        GemmShape::new(format, rows, plane_rows, columns)?
                                            .with_group_shift(plane.group_shift)?,
                                        weights,
                                        copy,
                                        output,
                                    )
                                }
                            }
                        };
                    }
                    if ordered {
                        batch.encode(product!())?;
                    } else {
                        batch.encode_unordered(product!())?;
                    }
                    return Ok(());
                }
                Err(KernelSet::product_refusal(format, columns).into())
            }
        }
    }

    /// **The planes the W8A8 product rewrites** (`hybrid::i8`): every product of the layers but the
    /// down projection, whose input the gated activation's outliers make too wide for one scale a
    /// token ([`crate::hybrid::i8::DOWN_IN_HALF`]), under either program ([`dense_i8_candidates`],
    /// [`gemma4::gemma4_i8_candidates`]). [`crate::hybrid::i8::takes_i8`] filters them.
    fn i8_candidates(&self) -> Vec<Plane> {
        match &self.program {
            EngineProgram::Dense(plan) => dense_i8_candidates(plan),
            EngineProgram::Gemma4(program) => program.i8_planes().to_vec(),
        }
    }

    /// **Turns the W8A8 prompt product on or off** (the plan's required `int8` prompt activation,
    /// [`crate::precision::LoadPrecision::prompt_int8`]), when the engine is cut. Refused by name
    /// where it cannot run: layers that stream from disk (the product reads the resident planes),
    /// no matrix units, or no plane that takes the block product.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::PrecisionRefused`] naming why, with nothing changed.
    /// Sets [`Self::lone_decode_row`] from the load's plan.
    pub(crate) fn set_lone_decode_row(&mut self, on: bool) {
        self.lone_decode_row = on;
    }

    /// **Whether a prompt row and a decode row of this engine take different orders** ([`Self::affine_order_by_kind`] over
    /// its layers' planes): the execute word, which names no kind, refuses an unbound step of such a model.
    pub(crate) fn orders_rows_by_kind(&self) -> bool {
        match &self.program {
            EngineProgram::Gemma4(program) => program
                .query_kind()
                .and_then(|kind| format_of(kind).ok())
                .is_some_and(|format| self.affine_order_by_kind(format)),
            EngineProgram::Dense(_) => false,
        }
    }

    /// **Whether Gemma 4's affine plane of `format` takes its order by the rows' kind** (ADR-0050 amendment of
    /// 2026-12-15): a prompt chunk's rows ([`Self::prompt_rows`], the delta rule's mark) the one-chain prompt product
    /// ([`KernelSet::gemm_affine_prompt_chain`]) at any row count, every other row (a decode step, a verify, a batch of
    /// seats) the decode tile in the matrix's table split, at any row count; so a row's bits are a function of its kind
    /// alone, never of the pass, the batch or the call it lands in. Every other program and format keeps one order for
    /// both kinds and the count rule.
    fn affine_order_by_kind(&self, format: BlockFormat) -> bool {
        matches!(self.program, EngineProgram::Gemma4(_))
            && self.kernels.affine_prompt_chain_serves(format)
    }

    /// **Whether a product of `rows` over a `format` plane takes the decode tile** rather than the prompt product:
    /// by kind where [`Self::affine_order_by_kind`] holds, else a verify, a batch of seats or a pass under
    /// [`crate::kernels::MPP_MIN_TOKENS`] rows (one order for both, so the count chooses only the speed).
    fn takes_decode_tile(&self, format: BlockFormat, rows: u32) -> bool {
        if self.affine_order_by_kind(format) {
            return !self.prompt_rows;
        }
        self.rows_mode || rows < crate::kernels::MPP_MIN_TOKENS
    }

    /// **Whether the prompt product computes `rows` over a `format` plane of `columns`**: at any row count where
    /// [`Self::affine_order_by_kind`] holds (a prompt row takes it however few rows its pass has: the head's one row,
    /// a hit's short tail), else from [`crate::kernels::MPP_MIN_TOKENS`] rows ([`KernelSet::mpp_gemm_serves`]).
    fn prompt_product_serves(&self, format: BlockFormat, rows: u32, columns: u32) -> bool {
        let rows = if self.affine_order_by_kind(format) {
            rows.max(crate::kernels::MPP_MIN_TOKENS)
        } else {
            rows
        };
        self.kernels.mpp_gemm_serves(format, rows, columns)
    }

    /// **The prompt product of `shape`**: the one chain where [`Self::affine_order_by_kind`] holds, else the matrix's
    /// own order ([`KernelSet::gemm_mpp_f16`]).
    fn prompt_product<'a>(
        &'a self,
        shape: GemmShape,
        weights: impl crate::device::KernelInput<'a>,
        input: impl crate::device::KernelInput<'a>,
        output: impl crate::device::KernelOutput<'a>,
    ) -> Result<crate::device::MetalDispatch<'a>, crate::error::MetalError> {
        if self.affine_order_by_kind(shape.matrix().format()) {
            self.kernels
                .gemm_affine_prompt_chain(shape, weights, input, output)
        } else {
            self.kernels.gemm_mpp_f16(shape, weights, input, output)
        }
    }

    /// **Whether a product of `rows` over a `format` plane of `columns` is a lone decode row's** ([`Self::lone_decode_row`]).
    fn lone_row(&self, format: BlockFormat, columns: u32, rows: u32) -> bool {
        self.lone_decode_row
            && self.one_row_pass
            && rows == 1
            && !self.prompt_rows
            && self.kernels.lone_row_serves(format, columns)
    }

    /// Whether the W8A8 prompt product runs ([`Self::set_prompt_int8`]).
    pub(crate) const fn prompt_int8_runs(&self) -> bool {
        self.prompt_int8
    }

    pub(crate) fn set_prompt_int8(&mut self, on: bool) -> AppleResult<()> {
        if on {
            if self.stream.is_some() {
                return Err(AppleRefusal::PrecisionRefused(
                    "the W8A8 prompt product (--prompt-precision w8a8) reads the resident planes, and this \
                     dense run streams layers from disk"
                        .to_owned(),
                ));
            }
            crate::hybrid::i8::cannot_compute(
                self.kernels.i8_serves(BlockFormat::Q4K, 256),
                self.i8_candidates()
                    .into_iter()
                    .map(|plane| (plane, plane.rows)),
                "dense",
            )?;
        }
        self.prompt_int8 = on;
        self.i8 = on.then(|| {
            Box::new(crate::hybrid::i8::I8Planes::of(
                self.i8_candidates()
                    .into_iter()
                    .map(|plane| (plane, plane.rows)),
            ))
        });
        Ok(())
    }

    /// **The W8A8 product of `plane`** when this chunk takes it ([`crate::hybrid::i8::encode_block_product`]). `false`
    /// when it does not (the caller then encodes the half-precision product).
    #[allow(clippy::too_many_arguments)]
    fn encode_i8_product<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        weights: MetalView<'s>,
        plane: Plane,
        tokens: u32,
        input: usize,
        output: usize,
        convert: bool,
    ) -> AppleResult<bool> {
        // a group's first product clears the quantised input before any early return, so a later product of the group
        // never reads the previous group's
        if convert {
            self.i8_ready.set(false);
        }
        let Some(i8) = self.i8.as_ref() else {
            return Ok(false);
        };
        // a prompt chunk's pass takes it at any row count (the blocks' scales are a token's own and the int32 sums
        // exact, so a row's bits are its own); a decode road's short pass keeps the decode tile
        if self.rows_mode || (tokens < crate::kernels::MPP_MIN_TOKENS && !self.prompt_rows) {
            return Ok(false);
        }
        if i8.rows_of(plane.offset) != Some(plane.rows) {
            return Ok(false);
        }
        crate::hybrid::i8::encode_block_product(
            &self.kernels,
            batch,
            &self.i8_ready,
            self.i8_slots.get(),
            plane,
            plane.rows,
            weights,
            tokens,
            input,
            output,
        )?;
        Ok(true)
    }

    /// **Cuts the caches down past the live blocks where another workspace of the device can use the bytes** (the memory
    /// plan's A12, [`crate::seats::SeatPool::trim_target`]): after a seat or a prefix gave blocks back, so a give-back the
    /// room broker asked for returns its bytes to the device's ledger. The blocks held past the cut move below it first
    /// (the shared manager's relocation and cut, `crate::pool_view::trim_to`), each block's bytes copied into its new place in the smaller buffers, so a cached prefix
    /// above the freed blocks does not keep them; answers the moves `(from, to)`, which the caller applies to every prefix
    /// handle and seat import. A word's work under the backend's lock: no pass of this engine is in flight.
    pub(crate) fn trim_released(&mut self, device: &MetalDevice) -> AppleResult<Vec<(u32, u32)>> {
        let Some(target) = self.pool.trim_target() else {
            return Ok(Vec::new());
        };
        // the new buffers are made beside the old before anything is charged: a device that cannot give them leaves the
        // caches as they are, and a refused allocation changes nothing (no rewind, no shrink of the budget)
        let (_, bytes) = self.pool.cut_paging(target)?;
        if self
            .pool
            .past_device(bytes, || crate::seats::device_can_give(device))
            .is_some()
        {
            return Ok(Vec::new());
        }
        // every block past the target moves below it first (the shared manager's relocation under this device's rule):
        // a cached prefix above the blocks a release freed would otherwise keep them all; a trim that cannot bring the
        // held blocks below it is not asked
        if !self.pool.renumbers_below(target) {
            return Ok(Vec::new());
        }
        crate::pool_view::trim_to(self, device, target)
    }

    /// **Refits the pool's block limit to its account's reach now** (`OneBudget(P)`), before the host reads the seat
    /// figures: another workspace's map or give-back shows in the free blocks.
    pub(crate) fn refit_budget(&mut self) {
        self.pool.refit_budget();
    }

    /// **Promises `seat` room for `positions`, or answers the shortfall**, the caches cut for what the promise lacks
    /// first (ADR-0069 A2-3, [`crate::pool_view::reserve_backed`]).
    pub(crate) fn reserve(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
    ) -> AppleResult<Option<(usize, usize)>> {
        self.pool.recover(|| crate::seats::device_can_give(device));
        crate::pool_view::reserve_backed(self, device, |engine| {
            engine.pool.reserve(seat, positions)
        })
    }

    /// **Replaces the key and value caches for `target` blocks**, larger or smaller (never below a live
    /// block), keeping every byte below it, with `moves` made in the same replacement (the shared manager's cut,
    /// ADR-0069 A2): each moved block's bytes are copied once from its old place in the old buffers into its new place
    /// in the new ones; the map already names the targets (the manager relocated it first), so no live block lies past
    /// `target`. A growth is held to the device's room, then charges the pool's budget
    /// ([`crate::seats::SeatPool::plan_up`]); a cut down builds the smaller buffers first and credits them after
    /// ([`crate::seats::SeatPool::plan_down`]). Between command buffers. **Reached only through
    /// [`crate::pool_view::ArenaHost::recut`] and `recut_moving`**, which order it behind the card's jobs and swap the
    /// copy queue's places after.
    fn cut_caches_for(
        &mut self,
        device: &MetalDevice,
        target: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        let before = self.pool.committed_blocks();
        if target < before {
            // **a cut down builds the smaller buffers first and commits after**: the commit credits the bytes the old
            // buffers hold, so it comes only once they can be dropped; a refusal before it changes nothing
            let paging = self
                .pool
                .plan_down(target, || crate::seats::device_can_give(device))?;
            let regrown = self.recut_caches(device, paging, moves)?;
            self.pool.commit(target)?;
            device.replace(&mut self.caches, regrown.into_iter().enumerate());
            return Ok(());
        }
        // **a growth past what the device can give is refused before it is made, and before it is charged** (plan
        // 3.5; [`crate::seats::SeatPool::plan_up`]): the device's room counts what the ledger backs, so a charged growth
        // would be counted twice
        let free = || crate::seats::device_can_give(device);
        let paging = self.pool.paging_at(target)?;
        let in_place = crate::seats::grow_in_place(
            self.cache_cuts(paging)?
                .iter()
                .map(|&(cache, bytes, _)| (cache, bytes)),
        );
        self.pool.plan_up(target, in_place, free)?;
        let charged = self.pool.budget_caches();
        // the budget is charged next: a growth past it is refused before anything is cut
        self.pool.commit(target)?;
        let grown = self
            .pool
            .budget_caches()
            .zip(charged)
            .map_or(0, |(now, was)| now.saturating_sub(was));
        match self.recut_caches(device, self.pool.paging(), moves) {
            Ok(regrown) => {
                device.replace(&mut self.caches, regrown.into_iter().enumerate());
                Ok(())
            }
            Err(error) => {
                // a growth the device refused shrinks the budget by what it asked (plan 3.5)
                self.pool.rewind_commit(before)?;
                self.pool.backed(grown, free, Err(error))
            }
        }
    }

    /// The key and value caches re-cut for `paging`, each holding what the old one held below it.
    fn recut_caches(
        &self,
        device: &MetalDevice,
        paging: crate::shape::KvPaging,
        moves: &[(u32, u32)],
    ) -> AppleResult<Vec<MetalBuffer>> {
        crate::seats::recut_set(
            device,
            self.pool.holding(),
            &self.cache_cuts(paging)?,
            moves,
        )
    }

    /// Every key and value cache with its bytes under `paging` and those of a block of it.
    fn cache_cuts(
        &self,
        paging: crate::shape::KvPaging,
    ) -> AppleResult<Vec<(&MetalBuffer, usize, usize)>> {
        (0..2 * self.pool_rows())
            .map(|place| {
                let old = self.caches.get(place).ok_or(AppleRefusal::OutOfRange)?;
                Ok(if place % 2 == 0 {
                    (old, paging.key_cache_bytes(), paging.key_block_bytes())
                } else {
                    (old, paging.value_cache_bytes(), paging.value_block_bytes())
                })
            })
            .collect()
    }

    /// **Makes room under the pool's budget for a record of `bytes`** (`OneBudget(P)`): the caches
    /// are cut down past their live blocks where that is what it takes; refused when it does not fit.
    pub(crate) fn room_for_record(&mut self, device: &MetalDevice, bytes: u64) -> AppleResult<()> {
        // what refused maps took comes back where the device has it again (plan 3.5)
        self.pool.recover(|| crate::seats::device_can_give(device));
        match self.pool.record_room(bytes) {
            crate::seats::RecordRoom::Now => Ok(()),
            crate::seats::RecordRoom::AfterRecut(target) => {
                crate::pool_view::ArenaHost::recut(self, device, target)?;
                if self.pool.record_room(bytes) == crate::seats::RecordRoom::Now {
                    Ok(())
                } else {
                    Err(no_room(&self.pool, bytes))
                }
            }
            crate::seats::RecordRoom::None(_) => Err(no_room(&self.pool, bytes)),
        }
    }

    /// The bytes `buffers` ring buffers of `bytes` each are charged (0 without a budget).
    pub(crate) fn ring_charge(&self, buffers: usize, bytes: usize) -> u64 {
        self.pool.budget().map_or(0, |budget| {
            buffers as u64 * crate::seats::paged(bytes, budget.granule())
        })
    }

    /// **What of the pool's budget this engine cannot give an imported image** (the rule of
    /// [`crate::seats::SeatPool::import_fit`]): one ring of an attached DFlash drafter, cut at its attach and held
    /// until it is detached (the rings cut later are for seats that follow, counted as theirs). The dense engine
    /// draws nothing else from its pool's budget, and nothing without one.
    pub(crate) fn import_fixed_bytes(&self) -> u64 {
        use crate::hybrid::DrafterHost as _;
        let cut = self
            .dflash_slot()
            .as_ref()
            .map_or(0, |state| state.rings_cut());
        self.dflash_ring_bytes / (cut.max(1) as u64)
    }

    /// **Charges the attached drafter's allocated rings** to the pool's budget.
    pub(crate) fn hold_drafter_rings(&mut self, bytes: u64) -> AppleResult<()> {
        if self.pool.budget().is_none() {
            return Ok(());
        }
        // the difference to what is charged: a refusal leaves the charge as it was
        let held = self.dflash_ring_bytes;
        if bytes >= held {
            self.pool.hold_record(bytes - held)?;
        } else {
            self.pool.release_record(held - bytes)?;
        }
        self.dflash_ring_bytes = bytes;
        Ok(())
    }

    /// Gives a detached drafter's rings back to the pool's budget.
    pub(crate) fn release_drafter_rings(&mut self) {
        let bytes = std::mem::take(&mut self.dflash_ring_bytes);
        if bytes > 0 {
            let _ = self.pool.release_record(bytes);
        }
    }

    /// **Puts an empty engine's pool under one budget of `bytes`** (`OneBudget(P)`, a test's way to the
    /// budget ABI 50's `POOL_ONE_BUDGET` cuts the pool under): refused while any seat holds anything.
    /// The caches are first cut down to what the budget can hold, where they are cut larger.
    #[cfg(test)]
    pub(crate) fn hold_under_budget(
        &mut self,
        device: &MetalDevice,
        bytes: u64,
    ) -> AppleResult<()> {
        if (0..self.pool.seats()).any(|seat| self.pool.held_blocks(seat) != 0)
            || self.dflash.is_some()
        {
            return Err(AppleRefusal::StillHeld(
                crate::refusal::AppleHandleKind::Model,
            ));
        }
        let page = crate::platform::page_bytes().ok_or(AppleRefusal::OutOfRange)?;
        let buffers = 2 * self.pool_rows() as u64;
        let fits = self.pool.cache_blocks_within(bytes, buffers, page).max(1);
        if fits < self.pool.held_extent()? {
            // a published prefix's blocks stand past what the budget holds
            return Err(AppleRefusal::StillHeld(
                crate::refusal::AppleHandleKind::Model,
            ));
        }
        if self.pool.committed_blocks() > fits {
            crate::pool_view::ArenaHost::recut(self, device, fits)?;
        }
        self.pool
            .hold_under(device.budget_ledger(), bytes, buffers, page)
    }

    /// Tests: the pool's budget figures.
    #[cfg(test)]
    pub(crate) fn budget_figures(&self) -> Option<crate::seats::BudgetFigures> {
        self.pool.budget_figures()
    }

    /// Tests: what the device allocated for everything the pool's budget charges (the caches and
    /// the DFlash rings).
    #[cfg(test)]
    pub(crate) fn allocated_request_bytes(&self) -> u64 {
        // the layers' caches, not a streamed run's staging slots past them
        let caches: usize = self
            .caches
            .iter()
            .take(2 * self.pool_rows())
            .map(MetalBuffer::allocated_bytes)
            .sum();
        caches as u64
            + self
                .dflash
                .as_ref()
                .map_or(0, |state| state.ring_allocated_bytes())
    }

    /// The workspace's seats and their pool.
    pub(crate) const fn seats(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    /// What the pool's key and value caches occupy, over every layer.
    pub(crate) fn cache_bytes(&self) -> u64 {
        (self.pool_rows()
            * (self.pool.paging().key_cache_bytes() + self.pool.paging().value_cache_bytes()))
            as u64
    }

    /// **One seat's figures and its pool's**, read at one instant.
    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<crate::placement::SeatFigures> {
        self.pool.admit(seat)?;
        Ok(crate::placement::SeatFigures {
            held_positions: self.pool.held(seat) as u64,
            held_blocks: self.pool.held_blocks(seat) as u64,
            pool_blocks: self.pool.pool_blocks() as u64,
            free_blocks: self.pool.room_blocks() as u64,
            cache_bytes: self.cache_bytes(),
            occupancy: self.pool.occupancy(seat),
            rewinds: true,
        })
    }

    /// The workspace's seats and their pool, to reserve, truncate and release.
    pub(crate) const fn seats_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    /// Tests: the stream window, where the disk tier is attached.
    #[cfg(test)]
    pub(crate) const fn stream_window(&self) -> Option<&kv_stream::StreamWindow> {
        self.stream_window.as_ref()
    }

    /// **Cuts the stream window** (ADR-0069 B3; the dense engine under the disk tier, the amendment of 2026-11-25) once
    /// the pool has its disk store, for passes of at most `rows` rows: one attention layer's blocks
    /// ([`kv_stream::StreamWindow::for_steps`], the hybrid engine's figures over this engine's widths), Gemma 4's one
    /// lane slot's, a full lane's plan at a time (`kv_stream::encode_gemma4_attention`).
    ///
    /// # Errors
    /// A pool with no store, or a buffer the device refuses.
    pub(crate) fn cut_stream_window(
        &mut self,
        device: &MetalDevice,
        rows: usize,
    ) -> AppleResult<()> {
        // Gemma 4's walk keeps its own carry at its widest head; the Llama-family walk its own at the head
        let (head, carry_bytes): (u32, fn(usize, usize, usize) -> usize) = match &self.program {
            EngineProgram::Dense(_) => (self.head_width, crate::shape::prompt_carry_bytes),
            EngineProgram::Gemma4(program) => (
                program.figures().widest_head,
                crate::shape::gemma4_prompt_carry_bytes,
            ),
        };
        self.stream_window = Some(kv_stream::StreamWindow::for_steps(
            device,
            &self.pool,
            (self.query_heads as usize, head as usize),
            rows,
            carry_bytes,
        )?);
        Ok(())
    }

    /// **Runs a prompt in passes of at most `chunk` tokens** and answers the last position's logits,
    /// or (`pick`) its greedy pick, computed on the device.
    ///
    /// macOS stops a command buffer that holds the GPU too long (TF-P02-074's risk note), so a long
    /// prompt is cut into passes, each its own command buffer; the cut is the backend's own and
    /// invisible to the caller. Each pass continues the seat where the last one left it.
    pub(crate) fn prefill(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        tokens: &[u32],
        chunk: usize,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        if chunk == 0 {
            return Err(AppleRefusal::NotComputed(
                "a prompt pass of zero tokens".to_owned(),
            ));
        }
        // a seat of ring lanes runs passes no wider than the word its rings are bound for (decision 4; a pass's bits are
        // the same wherever the passes are cut)
        let chunk = if self.pool.laned() {
            chunk.min(self.pool.ring_word())
        } else {
            chunk
        };
        let passes = tokens.len().div_ceil(chunk);
        // a ring seat's pipelined passes are promised its rings for the wide word first; a pool short of it runs the
        // passes one at a time
        if passes > 1
            && self.prompt_pipelines(seat, tokens.len())
            && self.ring_pipeline_ready(seat, chunk)
        {
            let answer = self.prefill_pipelined(device, arena, seat, tokens, chunk, pick);
            // the seat's rings promised for its own word again, on every answer (`SeatPool::ring_pipeline_ended`)
            self.pool.ring_pipeline_ended(seat, chunk);
            return answer;
        }
        let mut answers = None;
        for (index, pass) in tokens.chunks(chunk).enumerate() {
            let deciding = if index + 1 == passes {
                pick
            } else {
                Pick::Nothing
            };
            answers = Some(self.step(device, arena, seat, pass, deciding)?);
        }
        answers.ok_or_else(|| AppleRefusal::NotComputed("an empty prompt".to_owned()))
    }

    /// **Whether a prompt of `count` tokens at `seat`'s next position runs its passes behind one another**
    /// ([`Self::prefill_pipelined`]): Gemma 4's program, on a pool with no store below the device and no block of the
    /// prompt left to back (a pass would map past what the passes on the device read, nothing more), with no drafter
    /// following its passes.
    pub(crate) fn prompt_pipelines(&self, seat: usize, count: usize) -> bool {
        matches!(self.program, EngineProgram::Gemma4(_))
            && self.stream.is_none()
            // (a drafter's follows go behind the passes, `DflashDrive::dflash_follow_behind`)
            && !self.pool.jobs().has_store()
            // (a ring pool's passes may still grow it: each growth waits for the passes on the device,
            // `Self::prefill_pipelined`)
            && (self.pool.laned()
                || self
                    .pool
                    .backing_for(&[(seat, self.pool.held(seat) + count)])
                    .is_none())
    }

    /// **A ring seat's pipelined prompt is ready** (a pool of one lane always is): its rings promised for the wide word
    /// before any pass is on the device, the seat's word the pipeline's until it ended (`SeatPool::ring_pipeline`). A
    /// pool short of it runs the passes one at a time.
    fn ring_pipeline_ready(&mut self, seat: usize, chunk: usize) -> bool {
        !self.pool.laned()
            || self
                .pool
                .ring_pipeline(seat, PIPELINED_PROMPT_PASSES * chunk)
                .is_ok()
    }

    /// **A prompt's passes, each encoded while the one before it runs**: every pass but the last is committed and left
    /// on the device (a chained pass in a prompt lane of its own, [`chained::ChainRound`]'s `prompt`), at most
    /// [`chained::CHAIN_LANES`] of them at once, and the last, deciding pass runs as [`Self::step`] behind them. The
    /// queue runs them in order over the engine's buffers (its hazard tracking); the host's words of a pass (its tokens
    /// and angle tables) are its lane's, written again only once that lane's pass completed, and what the scratch lets
    /// go of is held until every pass completed. **The bits are the passes' own**: the same programs in the same order.
    ///
    /// **A pass that fails** leaves the seat holding the passes completed before it, and every pass behind it no
    /// effect: the positions it and they wrote are past what the seat holds, and the answer is the first failure. The
    /// host waits for every pass it committed before it answers. The seat's device time is the sum of every pass's.
    fn prefill_pipelined(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        tokens: &[u32],
        chunk: usize,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        let pieces: Vec<&[u32]> = tokens.chunks(chunk).collect();
        let Some((last, ahead)) = pieces.split_last() else {
            return Err(AppleRefusal::NotComputed("an empty prompt".to_owned()));
        };
        let held_before = self.scratch.holds_dropped();
        self.scratch.hold_dropped(true);
        // **an attached drafter's follows go behind the passes** (2026-12-17): each pass's follow is committed after it
        // and waited for only before the drafter's buffers are touched again, so the passes stay on the device back to
        // back (a follow waited for after each pass cost Gemma 4 12B's prompt 2 % at 10K and 4 % at 1K); the seat's ring
        // is made now, before any pass is on the device
        self.dflash_follow_behind(device, seat, true);
        // the passes on the device, oldest first: each one's index and the positions the seat holds once it completed
        let mut flights: std::collections::VecDeque<(usize, MetalInFlight, usize)> =
            std::collections::VecDeque::with_capacity(chained::CHAIN_LANES);
        let mut completed = self.pool.held(seat);
        // the device time of the passes left on the device, summed
        let mut ahead_seconds = 0.0_f64;
        let mut failure: Option<AppleRefusal> = None;
        let mut deciding_marked = false;
        let finish = |engine: &Self,
                      (index, flight, end): (usize, MetalInFlight, usize),
                      (completed, seconds): (&mut usize, &mut f64),
                      failure: &mut Option<AppleRefusal>| {
            let report = flight.finish().map_err(AppleRefusal::from);
            #[cfg(test)]
            let report = match engine.fault_at_prompt_pass {
                Some(at) if at == index => Err(AppleRefusal::NotComputed(format!(
                    "an injected device fault at prompt pass {index}"
                ))),
                _ => report,
            };
            #[cfg(not(test))]
            let _ = (index, engine);
            match report {
                Ok(report) if failure.is_none() => {
                    *completed = end;
                    *seconds += report.gpu_seconds;
                    true
                }
                Ok(_) => false,
                Err(refusal) => {
                    failure.get_or_insert(refusal);
                    false
                }
            }
        };
        for (index, piece) in ahead.iter().enumerate() {
            if flights.len() == chained::CHAIN_LANES
                && let Some(oldest) = flights.pop_front()
            {
                let ran = finish(
                    self,
                    oldest,
                    (&mut completed, &mut ahead_seconds),
                    &mut failure,
                );
                // its rings drop before the next pass maps
                self.pool.prompt_completed(ran);
            }
            // **a pass that grows the pool waits for every pass on the device** (a growth re-cuts the buffers they
            // read and write; a ring pool's passes reach past what the prompt's start could back without backing it
            // whole): the passes complete and commit first, so its rings drop before the growth is read
            if !flights.is_empty()
                && self
                    .pool
                    .backing_for(&[(seat, self.pool.held(seat) + piece.len())])
                    .is_some()
            {
                while let Some(oldest) = flights.pop_front() {
                    let ran = finish(
                        self,
                        oldest,
                        (&mut completed, &mut ahead_seconds),
                        &mut failure,
                    );
                    self.pool.prompt_completed(ran);
                }
            }
            if failure.is_some() {
                break;
            }
            let round = chained::ChainRound {
                lane: index % chained::CHAIN_LANES,
                sources: vec![crate::kernels::CHAIN_SOURCE_GIVEN],
                prompt: true,
            };
            let end = self.pool.held(seat) + piece.len();
            match self.gemma4_pass(
                device,
                arena,
                &[(seat, piece, RunKind::Prompt)],
                false,
                &[Pick::Nothing],
                Some(&round),
            ) {
                Ok(chained::PassOutcome::Chained(flight)) => {
                    flights.push_back((index, flight, end))
                }
                Ok(chained::PassOutcome::Answered(_)) => {
                    failure = Some(AppleRefusal::NotComputed(
                        "a prompt pass left on the device answered on the host".to_owned(),
                    ));
                }
                Err(refusal) => failure = Some(refusal),
            }
            if failure.is_some() {
                break;
            }
        }
        // the deciding pass, behind every pass on the device, while none has failed yet (a growth waits for them)
        if failure.is_none()
            && !flights.is_empty()
            && self
                .pool
                .backing_for(&[(seat, self.pool.held(seat) + last.len())])
                .is_some()
        {
            while let Some(oldest) = flights.pop_front() {
                let ran = finish(
                    self,
                    oldest,
                    (&mut completed, &mut ahead_seconds),
                    &mut failure,
                );
                self.pool.prompt_completed(ran);
            }
        }
        let answer = if failure.is_none() {
            let queued = self.pool.prompt_marks_queued();
            self.pool.defer_marks(true);
            let answer = self.step(device, arena, seat, last, pick);
            self.pool.defer_marks(false);
            // (a deciding pass that ran left its marks behind the flights'; one refused before it ran left none)
            deciding_marked = self.pool.prompt_marks_queued() > queued;
            Some(answer)
        } else {
            None
        };
        // the queue ran every pass before the deciding one: each is complete, or failed
        while let Some(oldest) = flights.pop_front() {
            let ran = finish(
                self,
                oldest,
                (&mut completed, &mut ahead_seconds),
                &mut failure,
            );
            self.pool.prompt_completed(ran);
        }
        // the deciding pass's marks, once every pass before it completed
        if deciding_marked {
            self.pool
                .prompt_completed(failure.is_none() && matches!(answer, Some(Ok(_))));
        }
        // the last follow stays on the device: what it reads is the drafter's own, the capture held until it settles
        self.dflash_follow_behind(device, seat, false);
        if !held_before {
            self.scratch.hold_dropped(false);
        }
        match (failure, answer) {
            (None, Some(answer)) => {
                // the deciding pass recorded its own device time; the seat's is every pass's
                let deciding = self.pool.occupancy(seat) as f64 / 1e9;
                self.pool.set_occupancy(seat, deciding + ahead_seconds);
                answer
            }
            (failure, answer) => {
                // the seat holds the passes completed before the first failure, never a position a later pass wrote; so
                // does its drafter context
                self.pool.set_held(seat, completed);
                self.dflash_hold_at_most(device, seat, completed);
                Err(failure.unwrap_or_else(|| match answer {
                    Some(Err(refusal)) => refusal,
                    _ => AppleRefusal::NotComputed("a prompt pass answered nothing".to_owned()),
                }))
            }
        }
    }

    /// Marks the passes that follow as a prompt chunk's or not ([`Self::prompt_rows`]).
    pub(crate) fn set_prompt_rows(&mut self, prompt: bool) {
        self.prompt_rows = prompt;
    }

    /// **Runs `tokens` from position `first` and answers the last one's logits**: the step a host
    /// names through the ABI. A dense model's cache is rewritten from `first`, so a step at or
    /// before the positions the seat holds is a rewind the attention allows; a step past them would
    /// attend over positions nothing wrote, and is refused. A prompt longer than `chunk` is cut into
    /// passes ([`Self::prefill`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_from(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        first: usize,
        tokens: &[u32],
        chunk: usize,
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        self.pool.admit(seat)?;
        // A seat with a verify pass to commit takes no other step (ABI 20: BUSY).
        if self.verify_pending(seat) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let held = self.pool.held(seat);
        let capacity = self.pool.window();
        // **Every refusal a step can be refused for is decided before the seat moves** (TF-P02-077
        // review): a position past what the seat holds, an empty step, a pass of no tokens, a step
        // past the seat's capacity. What can still fail after this is the device itself; then the
        // seat holds exactly the passes that completed — `held` is advanced pass by pass — so it
        // never claims positions nothing wrote.
        if first > held {
            return Err(AppleRefusal::NotComputed(format!(
                "a step from position {first} of a seat that holds {held}: the positions between \
                 were never written"
            )));
        }
        if tokens.is_empty() || chunk == 0 || first + tokens.len() > capacity {
            return Err(AppleRefusal::NotComputed(format!(
                "{} tokens from position {first} in passes of {chunk} do not fit a seat of \
                 {capacity} positions",
                tokens.len(),
            )));
        }
        // **A lone prompt chunk's pass cut at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass
        // cut by its layers): the layers it runs within the word's budget, from where a cut of the same call left it,
        // read before the seat moves; a pass that goes on leaves the seat where it stands (its blocks past it mapped by
        // the segment before)
        let segment = self.cut_segment_of(seat, first, tokens, chunk, pick);
        if !segment.is_some_and(|segment| segment.from > 0) {
            self.pool.step_at(seat, first)?;
        }
        self.set_cut_segment_next(segment);
        let answer = self.prefill(device, arena, seat, tokens, chunk, pick);
        self.set_cut_segment_next(None);
        answer
    }

    /// **Runs `tokens` at the seat's next positions and answers the logits of the last one.**
    ///
    /// The prompt is the first call; each continuation is a call of one token. Refused when the
    /// positions would pass the capacity the engine was cut for. A pass whose layers are all held
    /// in memory is one command buffer ([`MetalBatch`]): the set holds the seat's caches and this
    /// pass's working buffers.
    ///
    /// **When layers stream** (ADR-0040), the pass is cut at each slot reuse: before a command
    /// buffer is opened, every streamed layer it will read is staged into its slot — read from the
    /// spill file, every leaf compared with the manifest — and a streamed layer whose slot the
    /// open plan already names ends the command buffer there. Only after that buffer completes is
    /// the slot written again ([`SlotLedger`]); the hidden state crosses the cut in the set. A
    /// staging fault poisons the stream: it and every later step answer the first fault.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn step(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        tokens: &[u32],
        pick: Pick,
    ) -> AppleResult<PassAnswers> {
        let kind = self.lone_run_kind(tokens.len());
        self.run_pass(device, arena, &[(seat, tokens, kind)], false, &[pick])
    }

    /// **What a lone run of `rows` rows writes**: a prompt where the host marked it so ([`Self::set_prompt_rows`]) or its word
    /// carries more than one token, else a decode row (AMD reads the same word so).
    const fn lone_run_kind(&self, rows: usize) -> RunKind {
        if self.prompt_rows || rows > 1 {
            RunKind::Prompt
        } else {
            RunKind::Decode
        }
    }

    /// **Admits a pass's runs and maps their blocks**, whatever the program: each run's seat admitted, its rows inside
    /// the seat's window and past its frozen positions, the seats' bases asked of the shared write word, the caches backed
    /// and the whole pass's claim admitted before any seat maps a block. Answers the runs and the pass's tokens in run
    /// order; a refusal leaves nothing mapped.
    fn admit_pass(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, &[u32], RunKind)],
    ) -> AppleResult<(Vec<PassRun>, Vec<u32>)> {
        let capacity = self.pool.window();
        let mut infos: Vec<PassRun> = Vec::with_capacity(runs.len());
        let mut count = 0_usize;
        for &(seat, run_tokens, _) in runs {
            self.pool.admit(seat)?;
            let first = self.pool.held(seat);
            if run_tokens.is_empty()
                || first + run_tokens.len() > capacity
                || infos.iter().any(|info| info.seat == seat)
            {
                return Err(AppleRefusal::NotComputed(format!(
                    "{} tokens at position {first} do not fit a seat of {capacity} positions, \
                     or two runs of one seat",
                    run_tokens.len()
                )));
            }
            // **A shared block is never written** (ADR-0052): another seat may be reading it. A
            // pass that starts below a seat's frozen positions is refused before anything moves.
            let frozen = self.pool.frozen_positions(seat);
            if first < frozen {
                return Err(AppleRefusal::NotComputed(format!(
                    "a pass from position {first} would write a shared prefix block (the first \
                     {frozen} positions of this seat are frozen)"
                )));
            }
            infos.push(PassRun {
                seat,
                first,
                count: run_tokens.len(),
                offset: count,
            });
            count += run_tokens.len();
        }
        // a seat of ring lanes steps only where its rings hold the window, in runs no wider than their word (ADR-0069
        // amendment of 2026-12-05, decisions 4 and 6)
        self.pool
            .admit_ring_runs(infos.iter().map(|info| (info.seat, info.first, info.count)))?;
        // **a decoding seat's rings are promised at the decode word** (`SeatPool::ring_runs`): a decode, verify or chained
        // run lowers the promise once the rings' heads dropped there, a prompt chunk asks the prompt word's back, before
        // any block is written, backed or mapped; a refused raise is an ordinary `BUSY` that changed no seat's word (a
        // pipelined prompt's seat keeps the pipeline's wide word)
        let worded: Vec<(usize, usize, RunKind)> = runs
            .iter()
            .map(|&(seat, tokens, kind)| (seat, tokens.len(), kind))
            .collect();
        if self.pool.ring_runs(&worded).is_err() {
            self.back_ring_words(device, &worded)?;
        }
        self.pool.ring_runs(&worded)?;
        let tokens: Vec<u32> = runs
            .iter()
            .flat_map(|&(_, run_tokens, _)| run_tokens.iter().copied())
            .collect();
        // **The seats' blocks are mapped through every position this pass writes**, and their rows
        // sent, before any command buffer is encoded: refused, with nothing more mapped, when the
        // pool cannot hold them.
        // what refused maps took comes back first, where the device has it again (plan 3.5)
        self.pool.recover(|| crate::seats::device_can_give(device));
        // the caches are cut for every block the pass maps before the table hands one out (ADR-0069 A2-3: the
        // shared backing); a growth refused maps nothing
        // each run writes from its own first position (a rewind's below what its seat holds)
        // **a step below what its seat holds writes no block below the card** (ADR-0069's amendment of 2026-11-25,
        // decision 2): each run's base asked of the shared word first, its blocks past the base cut and the block it
        // begins inside filled back, the pass an ordinary `BUSY` while that fill is in flight (nothing on a pool with no
        // store)
        let bases: Vec<(usize, usize)> = infos.iter().map(|info| (info.seat, info.first)).collect();
        crate::pool_spill::write_ready(self, device, &bases)?;
        let writes: Vec<(usize, usize, usize)> = infos
            .iter()
            .map(|info| (info.seat, info.first, info.first + info.count))
            .collect();
        crate::pool_view::back_for(self, device, &writes)?;
        // the whole pass's claim admitted before any seat maps (a claim short of blocks is an ordinary `BUSY` that moved
        // nothing, `SeatPool::admit_batch`): a later seat's refusal never leaves an earlier one's block mapped
        let reaches: Vec<(usize, usize)> = infos
            .iter()
            .map(|info| (info.seat, info.first + info.count))
            .collect();
        self.pool.admit_batch(&reaches)?;
        for info in &infos {
            self.pool.map_through(info.seat, info.first + info.count)?;
        }
        Ok((infos, tokens))
    }

    /// **Grows the caches by what a refused raise of `runs`' ring promises lacks**, asked again at most once a run (each
    /// refusal names one seat's lack), in the order a pass's own blocks are backed ([`crate::pool_view::back_pass`]): a
    /// decoding seat takes no record another seat is promised. Without it a verify run past the decode word was refused
    /// beside free budget in every round (read off the R9700's Gemma 4 12B, 2026-12-26). The caller asks the raise itself.
    fn back_ring_words(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, RunKind)],
    ) -> AppleResult<()> {
        for _ in 0..runs.len() {
            let Some((wanted, room)) = self.pool.ring_shortfall(runs)? else {
                break;
            };
            let limit = self.pool.block_limit();
            match crate::pool_view::back_pass(self, device, limit + wanted.saturating_sub(room)) {
                Err(error) if crate::pool_view::ordinary_busy(&error) => break,
                answered => answered?,
            }
            if self.pool.block_limit() <= limit {
                break;
            }
        }
        Ok(())
    }

    /// **Commits a pass that ran**, whatever the program: each run's seat holds the positions it wrote, and the pass's
    /// device time is shared among them.
    fn commit_pass(&mut self, infos: &[PassRun], gpu_seconds: f64) {
        // `TF_HOT_TRACE=1` only: the device time of a decode pass (one row a seat), against the call that carried it.
        if tenta_device::hot_trace::enabled() && infos.iter().all(|info| info.count == 1) {
            tenta_device::hot_trace::add(
                tenta_device::hot_trace::Point::BatchDeviceTime,
                (gpu_seconds * 1e9) as u64,
            );
        }
        self.cuts.committed(infos.iter().map(|info| info.seat));
        for info in infos {
            self.pool.set_held(info.seat, info.first + info.count);
            self.pool
                .set_occupancy(info.seat, gpu_seconds / infos.len() as f64);
        }
    }

    /// One pass over one run per seat: an ordinary step, or (`verify`) a speculative verify
    /// answering every row. Several runs are several seats stepped together: their rows are one
    /// pass, so the weights are read once for all of them, and each row is bit for bit what that
    /// seat's own pass answers (the multi-row vector product, one attention dispatch a run).
    /// A pass that is not a verify answers the last row of each run. An answered row `picked` flags
    /// answers its greedy pick, computed on the device (`pick_rows_f32`), and its logits are not
    /// read back.
    /// Gemma 4's program runs its own walk over the same prelude and epilogue ([`Self::run_gemma4_pass`]).
    #[allow(clippy::too_many_lines)]
    fn run_pass(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, &[u32], RunKind)],
        verify: bool,
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        if matches!(self.program, EngineProgram::Gemma4(_)) {
            return self.run_gemma4_pass(device, arena, runs, verify, picked);
        }
        // **(ABI 80) the layers this pass runs** where `step_from` cuts a lone prompt chunk's one pass
        let segment = self.cuts.take_segment(runs.len() == 1 && !verify);
        let segment_began = std::time::Instant::now();
        let (infos, tokens) = self.admit_pass(device, runs)?;
        let count = tokens.len();
        if let Some(stream) = self.stream.as_mut() {
            stream
                .driver
                .admit()
                .map_err(|error| stream_refusal(&error))?;
            if arena.stream.is_none() {
                return Err(AppleRefusal::WeightTiers(
                    "the engine was cut for a streamed run and the arena names none".to_owned(),
                ));
            }
            stream
                .driver
                .begin_pass()
                .map_err(|error| stream_refusal(&error))?;
        }
        // every pass starts its conversions afresh: a pass that failed between a half copy (or an int8 quantisation) and its
        // product must not make this one read the rows it left in the kept scratch
        self.half_ready.set(false);
        self.half_given.set(false);
        self.i8_ready.set(false);
        self.token_int8_ready.set(false);
        self.token_int8_given.set(false);
        self.rows_mode = verify || runs.len() > 1;
        self.one_row_pass = !verify && count == 1;
        let rows = narrow(count, "tokens")?;
        // the plan's figures this pass reads before its walk (the walk reads the plan through the engine)
        let (hidden, kv, feed_forward, epsilon) = {
            let plan = self.dense_plan()?;
            (
                plan.shape.hidden,
                plan.shape.kv_elements,
                plan.feed_forward,
                plan.rms_epsilon,
            )
        };
        let (embedding_row_bytes, embedding_offset, vocabulary, layer_count, head, rope_base) = {
            let plan = self.dense_plan()?;
            (
                plan.embedding_row_bytes,
                plan.embedding_offset,
                plan.vocabulary,
                plan.layers.len(),
                plan.head,
                plan.rope_frequency_base,
            )
        };
        let hidden_u32 = narrow(hidden, "width")?;
        let bytes = |elements: usize| elements * count * 4;
        let (from, to) = segment.map_or((0, layer_count), |segment| (segment.from, segment.to));
        let (goes_on, cutting) = (from > 0, to < layer_count);
        self.cuts
            .begin(infos.iter().map(|info| info.seat), segment)?;

        let mut positions: Vec<u32> = Vec::with_capacity(count);
        for info in &infos {
            for position in info.first..info.first + info.count {
                positions.push(narrow(position, "position")?);
            }
        }
        let query_rotary = RotaryShape::new(
            rows,
            self.query_heads,
            self.head_width,
            self.head_width,
            RotaryPairing::Adjacent,
        )?;
        let key_rotary = RotaryShape::new(
            rows,
            self.kv_heads,
            self.head_width,
            self.head_width,
            RotaryPairing::Adjacent,
        )?;
        let embedding_format = if embedding_row_bytes
            == hidden / 256 * BlockFormat::Q4K.block_bytes()
        {
            BlockFormat::Q4K
        } else if embedding_row_bytes == hidden / 256 * BlockFormat::Q6K.block_bytes() {
            BlockFormat::Q6K
        } else {
            return Err(AppleRefusal::NotComputed(format!(
                "an embedding row of {embedding_row_bytes} bytes is neither Q4_K nor Q6_K at width {hidden}",
            )));
        };
        let gather = GatherShape::new(
            embedding_format,
            narrow(vocabulary, "vocabulary")?,
            hidden_u32,
            rows,
        )?;
        let embedding = arena.view(
            self.weights_base
                + usize::try_from(embedding_offset).map_err(|_| AppleRefusal::OutOfRange)?,
            gather.table_bytes(),
        )?;
        let norm_shape = RmsNormShape::new(rows, hidden_u32, epsilon)?;
        let last_norm = RmsNormShape::new(1, hidden_u32, epsilon)?;
        let residual = ElementwiseShape::new(narrow(hidden * count, "residual")?)?;
        let activation = ElementwiseShape::new(narrow(feed_forward * count, "activation")?)?;
        // Each run's cache-append shape, and its attention in pieces. A decode row (one token, or
        // each row of a verify pass) past `ATTENTION_SPLIT_MIN_POSITIONS` runs the split attention,
        // before that the plain one (one dispatch, faster at a short context): decided by the
        // row's own position, so a row of a verify pass runs the kernel that row alone would. The
        // pieces' partials do not overlap, so their attention can run side by side.
        let mut attention_runs: Vec<kv_stream::AttentionRun> = Vec::with_capacity(infos.len());
        let mut partials_end = 0_usize;
        for info in &infos {
            let append = PagedAppendShape::new(
                self.pool.paging(),
                narrow(info.first, "position")?,
                narrow(info.count, "tokens")?,
            )?;
            // The attention of a run is one dispatch pair or one dispatch, chosen by its shape
            // alone (the chunks of a few rows run side by side, a prompt's rows walk them): the
            // chunked attention gives every row the same bits whichever it is.
            let wants_split = verify || info.count < ATTENTION_PROMPT_MIN_ROWS;
            let attention = AttentionShape::new(
                self.query_heads,
                self.kv_heads,
                self.head_width,
                narrow(info.count, "tokens")?,
                narrow(info.first, "position")?,
                (self.head_width as f32).sqrt().recip(),
            )?;
            let split = wants_split && KernelSet::attention_chunk_serves(attention);
            let partials_at = partials_end;
            if split {
                partials_end += KernelSet::attention_chunk_bytes(attention).next_multiple_of(256);
            }
            attention_runs.push(kv_stream::AttentionRun {
                append,
                attention,
                split,
                partials_at,
                offset: info.offset,
                rows: info.count,
            });
        }
        // **A pass whose seats hold blocks on the disk tier reads them through the stream window** (ADR-0069 B3,
        // commit 3): the shared plan of its rows, or nothing at all where no seat is on disk (today's dispatches)
        let stream_runs: Vec<(usize, usize, usize)> = infos
            .iter()
            .map(|info| (info.seat, info.first, info.count))
            .collect();
        let pass_stream = kv_stream::StreamedPass::of(
            device,
            &self.pool,
            self.stream_window.as_ref(),
            &stream_runs,
            0,
        )?;
        // a streamed pass stages through the store's queue while the engine is borrowed for the encoding: the carry and
        // the store are taken out for the pass and given back after it, whatever it answers (a carry lost to a refusal
        // before the set is made again by the next streamed pass; the store is taken where nothing after can refuse)
        let mut carry = match (&pass_stream, self.stream_window.as_mut()) {
            (Some(stream), Some(window)) => {
                Some(window.take_carry(device, stream.carries(&attention_runs).1)?)
            }
            _ => None,
        };
        let kv_row_bytes = kv * 4;
        let query_row_bytes = self.query_heads as usize * self.head_width as usize * 4;
        // A pass answers the last row of each run, or every row of a verify.
        let answered = if verify { count } else { runs.len() };
        let picked = picked.get(..answered.min(picked.len())).unwrap_or(&[]);
        // **a pass that answers nothing runs no head** (`Pick::Nothing`): no last-row norm, head or pick
        let headless = !verify && Pick::none_answered(picked);
        crate::platform::count_headless(headless);
        let pick_list = stage_picks(picked)?;
        let picks = PickBuffers::staged(self.picks.take(), device, self.pool.seats(), &pick_list)?;
        let pick_params = picks.params_offset();

        // The set: the seat's caches (keys of layer `l` at `2l`, values at `2l + 1`) and the two
        // staging slots when layers stream, then the pick buffers, then this pass's working buffers.
        let mut store = if pass_stream.is_some() {
            self.pool.jobs_mut().take_store()
        } else {
            None
        };
        let mut set = std::mem::take(&mut self.caches);
        let pick_capacity = picks.lend(&mut set);
        let base = set.len();
        let (pick_indices, pick_records) = (base - 2, base - 1);
        let slot = |offset: usize| base + offset;
        let (mut hidden_slot, mut spare_slot) = (slot(0), slot(1));
        let (normed, query, key, value) = (slot(2), slot(3), slot(4), slot(5));
        let (attended, projected, gate, up) = (slot(6), slot(7), slot(8), slot(9));
        let (activated, last_normed, logits, token_slot, rotary) =
            (slot(10), slot(11), slot(12), slot(13), slot(14));
        let partials_slot = slot(15);
        let half_slot = slot(16);
        self.i8_slots.set((slot(17), slot(18), slot(19)));
        let capture_slot = slot(CAPTURE_ROLE);
        // (a pass none of whose seats feeds the drafter, every one let go by the idle rule, captures nothing)
        let capture_layers = self.segment_captures(segment, &infos);
        // (ABI 80) a cut pass's segments write the drafter's taps into a buffer of their own
        let cuts_capture = segment.is_some() && !capture_layers.is_empty();
        let capture_bytes = (capture_layers.len() * hidden * count * 4).max(4);
        let [i8_codes, i8_scales, i8_sums] = self.i8.as_ref().map_or([4; 3], |planes| {
            planes.scratch(count).map(|bytes| bytes.max(4))
        });
        let carry_slot = slot(PASS_ROLES);
        let carried = carry.is_some();
        let mut gpu_seconds = 0.0_f64;
        let outcome = (|| -> AppleResult<PassAnswers> {
            // the kept roles, in the set's order ([`PASS_ROLES`])
            let mut role = 0;
            for elements in [
                hidden,
                hidden,
                hidden,
                hidden,
                kv,
                kv,
                hidden,
                hidden,
                feed_forward,
                feed_forward,
                feed_forward,
            ] {
                let own = self.scratch.take(device, role, bytes(elements))?;
                set.push(self.cuts.resume(goes_on, role, own));
                role += 1;
            }
            set.push(self.scratch.take(device, 11, hidden * answered * 4)?);
            set.push(self.scratch.take(device, 12, head.rows * answered * 4)?);
            set.push(
                self.scratch.upload(
                    device,
                    13,
                    &tokens
                        .iter()
                        .flat_map(|token| token.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?,
            );
            set.push(self.scratch.upload(
                device,
                14,
                &floats(&query_rotary.table(rope_base, &positions)?),
            )?);
            debug_assert_eq!(role, 11);
            set.push(self.scratch.take_within(
                device,
                15,
                partials_end.max(4),
                self.partials_kept,
            )?);
            // The half copy of the widest input a product of the pass reads.
            set.push(self.scratch.take(
                device,
                16,
                (hidden.max(feed_forward) * count * 2).max(4),
            )?);
            // The W8A8 product's codes, their blocks' scales and their blocks' sums.
            for (role, bytes) in [(17, i8_codes), (18, i8_scales), (19, i8_sums)] {
                set.push(self.scratch.take_within(
                    device,
                    role,
                    bytes,
                    kept_bound(role, self.partials_kept, self.capture_kept),
                )?);
            }
            // The residual rows of the layers a DFlash drafter reads, layer after layer.
            set.push(if cuts_capture {
                self.cuts.take_capture(goes_on, capture_bytes)?
            } else {
                self.scratch.take_within(
                    device,
                    CAPTURE_ROLE,
                    capture_bytes,
                    kept_bound(CAPTURE_ROLE, self.partials_kept, self.capture_kept),
                )?
            });

            if goes_on {
                self.cuts.resumed();
            }
            // the streamed pass's carry, after the kept roles (taken back before they are)
            if let Some(carry) = carry.take() {
                set.push(carry);
            }

            // (a cut pass runs its segment's layers, from the residual rows the segment before kept)
            let mut next = from;
            loop {
                // **Stage what this command buffer reads**, up to the first streamed layer whose
                // slot the open plan already names.
                // (the shared driver: `tenta_pool_runtime::weights::WeightStream`)
                if let (Some(stream), Some((spill, tiers))) = (self.stream.as_mut(), arena.stream) {
                    let from = next.saturating_sub(tiers.first_layer);
                    stream
                        .driver
                        .stage_from(
                            from,
                            tiers,
                            spill,
                            &mut SetSlots {
                                set: &mut set,
                                base: stream.slot_base,
                            },
                        )
                        .map_err(|error| stream_refusal(&error))?;
                }
                let mut sources = Vec::new();
                let mut end = next;
                while end < to {
                    let source = match (self.stream.as_ref(), arena.stream) {
                        (Some(stream), Some((_, tiers))) => match stream.driver.step(end, tiers) {
                            StreamStep::Arena => LayerSource::Arena,
                            StreamStep::Slot { slot, unit } => LayerSource::Slot {
                                index: stream.slot_base + slot,
                                unit,
                            },
                            StreamStep::CutFirst => break,
                        },
                        (None, _) => LayerSource::Arena,
                        (Some(_), None) => {
                            return Err(AppleRefusal::WeightTiers(
                                "a streamed layer with no stream to read it from".to_owned(),
                            ));
                        }
                    };
                    sources.push(source);
                    end += 1;
                }
                let this: &Self = self;
                let plan = this.dense_plan()?;
                let kernels = &this.kernels;
                // a streamed run binds its card table (its row, no store id); every other run the pool's own row
                let tables: Vec<MetalView<'_>> = infos
                    .iter()
                    .enumerate()
                    .map(|(run, info)| {
                        pass_stream
                            .as_ref()
                            .and_then(|stream| stream.card_table(run))
                            .map_or_else(|| this.pool.row(info.seat), Ok)
                    })
                    .collect::<AppleResult<_>>()?;
                let mut batch = device.batch_with(&mut set, true)?;
                if next == 0 {
                    batch.encode(move |set| {
                        let ([tokens], [output]) = set.slots([token_slot], [hidden_slot])?;
                        kernels.gather_rows_f32(gather, embedding, tokens, output)
                    })?;
                }
                let mut norm_done = false;
                // Whether a product of `plane` reads the half copy of its input from the matrix-unit decode kernel: the
                // norm before it may then write the copy itself.
                // A tile that reads the float activations (`nax_decode_reads_f32`) reads no copy.
                let reads_half = |plane: Plane| {
                    this.matrix_decode
                        && (this.rows_mode || rows < crate::kernels::MPP_MIN_TOKENS)
                        && format_of(plane.kind).is_ok_and(|format| {
                            !kernels.nax_decode_reads_f32(format)
                                && u32::try_from(plane.columns).is_ok_and(|columns| {
                                    kernels.nax_decode_serves(format, columns)
                                        && !this.lone_row(format, columns, rows)
                                })
                        })
                };
                for (index, source) in (next..end).zip(sources) {
                    // A narrow pass is bound by the device's own time: what is encoded goes to the
                    // device now and the rest follows in the next command buffer of the queue.
                    if count <= FLUSH_MAX_ROWS
                        && index > next
                        && (index - next).is_multiple_of(FLUSH_LAYERS)
                    {
                        batch.flush()?;
                    }
                    let layer = &plan.layers[index];
                    let (keys, values) = (2 * index, 2 * index + 1);
                    let attention_norm = &this.attention_norms[index];
                    let feed_forward_norm = &this.feed_forward_norms[index];
                    // The previous layer's closing residual add made this norm in the same dispatch.
                    if !std::mem::take(&mut norm_done) {
                        batch.encode(move |set| {
                            let ([input], [output]) = set.slots([hidden_slot], [normed])?;
                            kernels.rms_norm_f32(norm_shape, input, attention_norm, output)
                        })?;
                    }
                    for (index, (plane, output)) in
                        [(layer.query, query), (layer.key, key), (layer.value, value)]
                            .into_iter()
                            .enumerate()
                    {
                        this.encode_product(
                            &mut batch,
                            arena,
                            source,
                            plane,
                            rows,
                            normed,
                            output,
                            (half_slot, index == 0),
                        )?;
                    }
                    batch.encode(move |set| {
                        let ([table], [values]) = set.slots([rotary], [query])?;
                        kernels.rotary_f32(query_rotary, values, table)
                    })?;
                    batch.encode_unordered(move |set| {
                        let ([table], [values]) = set.slots([rotary], [key])?;
                        kernels.rotary_f32(key_rotary, values, table)
                    })?;
                    let streamed = match (&pass_stream, this.stream_window.as_ref(), store.as_mut())
                    {
                        (Some(stream), Some(window), Some(store)) => Some(kv_stream::Streamed {
                            stream,
                            window,
                            store,
                            carry: carry_slot,
                            layer: index,
                        }),
                        (None, ..) => None,
                        _ => {
                            return Err(AppleRefusal::NotComputed(
                                "a streamed pass with no stream window or no disk store".to_owned(),
                            ));
                        }
                    };
                    kv_stream::encode_layer(
                        &mut batch,
                        kernels,
                        this.pool.paging(),
                        &attention_runs,
                        &tables,
                        kv_stream::LayerSlots {
                            key_rows: key,
                            value_rows: value,
                            keys,
                            values,
                            query,
                            attended,
                            partials: partials_slot,
                            kv_row_bytes,
                            query_row_bytes,
                        },
                        streamed,
                    )?;
                    this.encode_product(
                        &mut batch,
                        arena,
                        source,
                        layer.output,
                        rows,
                        attended,
                        projected,
                        (half_slot, true),
                    )?;
                    // The residual add and the norm that follows it are one dispatch.
                    if reads_half(layer.gate) {
                        batch.encode(move |set| {
                            let ([left, right], [sum, output, copy]) = set
                                .slots([hidden_slot, projected], [spare_slot, normed, half_slot])?;
                            kernels.residual_rms_norm_f16_f32(
                                norm_shape,
                                left,
                                right,
                                sum,
                                feed_forward_norm,
                                output,
                                copy,
                            )
                        })?;
                        this.half_given.set(true);
                    } else {
                        batch.encode(move |set| {
                            let ([left, right], [sum, output]) =
                                set.slots([hidden_slot, projected], [spare_slot, normed])?;
                            kernels.residual_rms_norm_f32(
                                norm_shape,
                                left,
                                right,
                                sum,
                                feed_forward_norm,
                                output,
                            )
                        })?;
                    }
                    std::mem::swap(&mut hidden_slot, &mut spare_slot);
                    for (index, (plane, output)) in
                        [(layer.gate, gate), (layer.up, up)].into_iter().enumerate()
                    {
                        this.encode_product(
                            &mut batch,
                            arena,
                            source,
                            plane,
                            rows,
                            normed,
                            output,
                            (half_slot, index == 0),
                        )?;
                    }
                    // The matrix-unit down product reads the half copy: the activation makes it.
                    if this.matrix_decode
                        && (this.rows_mode || rows < crate::kernels::MPP_MIN_TOKENS)
                        && format_of(layer.down.kind).is_ok_and(|format| {
                            u32::try_from(layer.down.columns)
                                .is_ok_and(|columns| kernels.nax_decode_serves(format, columns))
                        })
                    {
                        batch.encode(move |set| {
                            let ([gate, up], [output, copy]) =
                                set.slots([gate, up], [activated, half_slot])?;
                            kernels.gated_silu_convert_f16(activation, gate, up, output, copy)
                        })?;
                        this.half_given.set(true);
                    } else {
                        batch.encode(move |set| {
                            let ([gate, up], [output]) = set.slots([gate, up], [activated])?;
                            kernels.gated_silu_f32(activation, gate, up, output)
                        })?;
                    }
                    this.encode_product(
                        &mut batch,
                        arena,
                        source,
                        layer.down,
                        rows,
                        activated,
                        projected,
                        (half_slot, true),
                    )?;
                    if index + 1 < end {
                        let next_norm = &this.attention_norms[index + 1];
                        if reads_half(plan.layers[index + 1].query) {
                            batch.encode(move |set| {
                                let ([left, right], [sum, output, copy]) = set.slots(
                                    [hidden_slot, projected],
                                    [spare_slot, normed, half_slot],
                                )?;
                                kernels.residual_rms_norm_f16_f32(
                                    norm_shape, left, right, sum, next_norm, output, copy,
                                )
                            })?;
                            this.half_given.set(true);
                        } else {
                            batch.encode(move |set| {
                                let ([left, right], [sum, output]) =
                                    set.slots([hidden_slot, projected], [spare_slot, normed])?;
                                kernels.residual_rms_norm_f32(
                                    norm_shape, left, right, sum, next_norm, output,
                                )
                            })?;
                        }
                        norm_done = true;
                    } else {
                        batch.encode(move |set| {
                            let ([left, right], [output]) =
                                set.slots([hidden_slot, projected], [spare_slot])?;
                            kernels.residual_add_f32(residual, left, right, output)
                        })?;
                    }
                    std::mem::swap(&mut hidden_slot, &mut spare_slot);
                    // A layer the DFlash drafter reads: its residual rows are kept for the context.
                    if let Some(captured) =
                        capture_layers.iter().position(|wanted| *wanted == index)
                    {
                        let source_slot = hidden_slot;
                        let row_bytes = count * hidden * 4;
                        let words = narrow(count * hidden, "capture")?;
                        batch.encode(move |set| {
                            let ([source], [target]) = set.slots([source_slot], [capture_slot])?;
                            kernels.copy_f32(
                                words,
                                source,
                                MetalViewMut::new(target, captured * row_bytes, row_bytes)?,
                            )
                        })?;
                    }
                }
                if end == layer_count && !headless {
                    // The head reads every row of a verify, or the last row of each run.
                    let head_rows = narrow(answered, "answered rows")?;
                    if verify {
                        batch.encode(move |set| {
                            let ([input], [output]) = set.slots([hidden_slot], [last_normed])?;
                            kernels.rms_norm_f32(norm_shape, input, &this.output_norm, output)
                        })?;
                    } else if infos.len() == 1 {
                        let last = (count - 1) * hidden * 4;
                        batch.encode(move |set| {
                            let ([input], [output]) = set.slots([hidden_slot], [last_normed])?;
                            kernels.rms_norm_f32(
                                last_norm,
                                MetalView::new(input, last, hidden * 4)?,
                                &this.output_norm,
                                output,
                            )
                        })?;
                    } else {
                        let mut first_dispatch = true;
                        for (answer, info) in infos.iter().enumerate() {
                            let last = (info.offset + info.count - 1) * hidden * 4;
                            encode_grouped!(batch, first_dispatch, |set| {
                                let ([input], [output]) =
                                    set.slots([hidden_slot], [last_normed])?;
                                kernels.rms_norm_f32(
                                    last_norm,
                                    MetalView::new(input, last, hidden * 4)?,
                                    &this.output_norm,
                                    MetalViewMut::new(output, answer * hidden * 4, hidden * 4)?,
                                )
                            });
                        }
                    }
                    this.encode_product(
                        &mut batch,
                        arena,
                        LayerSource::Arena,
                        head,
                        head_rows,
                        last_normed,
                        logits,
                        (half_slot, true),
                    )?;
                    encode_picks(
                        &mut batch,
                        &kernels.picks,
                        &pick_list,
                        vocabulary,
                        pick_params,
                        (logits, pick_indices, pick_records),
                        (head_rows as usize, this.suppressed.as_ref()),
                    )?;
                }
                gpu_seconds += batch.finish()?.gpu_seconds;
                if let Some(stream) = self.stream.as_mut() {
                    stream.driver.cut();
                }
                next = end;
                if end == to {
                    break;
                }
            }
            if headless || cutting {
                return Ok(PassAnswers {
                    vocabulary,
                    ..PassAnswers::default()
                });
            }
            read_answers(
                &set[logits],
                &set[pick_records],
                vocabulary,
                answered,
                picked,
            )
        })();
        // the streamed pass's carry and store go back first (the carry is the set's last)
        if carried && set.len() > carry_slot {
            let carry = set.remove(carry_slot);
            if let Some(window) = self.stream_window.as_mut() {
                window.keep_carry(carry);
            }
        }
        if let Some(store) = store.take() {
            self.pool.jobs_mut().set_store(store);
        }
        // a pass refused before its set held the carry keeps it all the same
        if let (Some(carry), Some(window)) = (carry.take(), self.stream_window.as_mut()) {
            window.keep_carry(carry);
        }
        self.capture = None;
        // (ABI 80) the taps a cut segment captured, held with the cut
        let mut cut_taps = None;
        if set.len() > capture_slot {
            if cuts_capture {
                (cut_taps, self.capture) = self.cuts.land_capture(
                    set.remove(capture_slot),
                    (cutting, outcome.is_ok()),
                    &mut self.scratch,
                    CAPTURE_ROLE,
                );
            } else if !capture_layers.is_empty() && outcome.is_ok() {
                self.capture = Some(set.remove(capture_slot));
            }
        }
        // the pass's working buffers go back to the scratch, the per-pass ones with the set
        // (a capture a drafter reads was taken out of the set above: the roles after it do not move, it is the last)
        // (a segment that stops before the last layer keeps its residual rows for the next, a spare in their place)
        let mut kept = Vec::new();
        for (role, buffer) in set.drain(base..).enumerate() {
            if role == 0
                && cutting
                && outcome.is_ok()
                && let Some(spare) = self.cuts.take_spare(buffer.byte_len())
            {
                kept.push((role, buffer));
                self.scratch.keep(role, spare);
                continue;
            }
            self.scratch.keep_within(
                role,
                buffer,
                kept_bound(role, self.partials_kept, self.capture_kept),
            );
        }
        self.picks = PickBuffers::take_back(&mut set, pick_capacity);
        self.caches = set;
        self.rows_mode = false;
        self.one_row_pass = false;
        let answer = match outcome {
            Ok(answer) => answer,
            Err(refusal) => {
                // (a resumed cut refused while its rows were entering the set may have handed them to the scratch)
                if goes_on {
                    self.cuts.drop_held();
                }
                return Err(refusal);
            }
        };
        // **a cut segment committed nothing** (ABI 80): the call goes on from the layer it reached, the seat where it stood
        if let Some(segment) = segment {
            #[cfg(test)]
            {
                self.cuts.segments_run += 1;
            }
            if cutting {
                let info = infos[0];
                let cut = cut::HeldCut {
                    seat: info.seat,
                    first: info.first,
                    tokens,
                    pick: picked.first().copied().unwrap_or_default(),
                    rows: self.seat_rows(info.seat).unwrap_or_default(),
                    next: segment.to,
                    kept,
                    capture: cut_taps,
                };
                return Err(self.cuts.stop(segment, (segment_began, count), cut, 1));
            }
        } else {
            self.cuts.ran_whole(&infos, layer_count, segment_began);
        }
        self.commit_pass(&infos, gpu_seconds);
        if self.dflash.is_some() {
            let chosen: Vec<(usize, usize, usize)> = infos
                .iter()
                .map(|info| (info.seat, info.first, info.count))
                .collect();
            self.note_selected(&chosen, &answer);
            let counted: Vec<(usize, usize, usize, usize)> = infos
                .iter()
                .map(|info| (info.seat, info.first, info.count, info.offset))
                .collect();
            self.follow_drafter(device, &counted, false);
        }
        Ok(answer)
    }

    /// **One decode step for each of several seats in one pass**: seat `seat` takes `token` at
    /// position `first` (at or before the positions it holds), and every seat's logits come back
    /// row after row in step order. The weights are read once for all the seats; each row is bit
    /// for bit what that seat's single step answers. Everything a refusal can name is checked
    /// before any seat moves. A streamed run's seats share the pass too: each streamed layer is
    /// staged once for all of them.
    pub(crate) fn step_batch(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        steps: &[(usize, usize, u32)],
        chunk: usize,
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        if steps.len() < 2 {
            let mut answers = PassAnswers::default();
            for (index, &(seat, first, token)) in steps.iter().enumerate() {
                let pick = picked.get(index).copied().unwrap_or_default();
                answers.extend(self.step_from(
                    device,
                    arena,
                    seat,
                    first,
                    &[token],
                    chunk,
                    pick,
                )?);
            }
            return Ok(answers);
        }
        let capacity = self.pool.window();
        for (index, &(seat, first, token)) in steps.iter().enumerate() {
            self.pool.admit(seat)?;
            if self.verify_pending(seat) {
                return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
            }
            let held = self.pool.held(seat);
            if first > held || first + 1 > capacity {
                return Err(AppleRefusal::NotComputed(format!(
                    "a step at position {first} of a seat that holds {held} in {capacity} positions"
                )));
            }
            if token as usize >= self.vocabulary() {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {}-token vocabulary",
                    self.vocabulary()
                )));
            }
            if steps[..index].iter().any(|other| other.0 == seat) {
                return Err(AppleRefusal::NotComputed(
                    "a batch that names one seat twice".to_owned(),
                ));
            }
        }
        for &(seat, first, _) in steps {
            self.pool.step_at(seat, first)?;
        }
        let tokens: Vec<[u32; 1]> = steps.iter().map(|step| [step.2]).collect();
        let runs: Vec<(usize, &[u32], RunKind)> = steps
            .iter()
            .zip(&tokens)
            .map(|(step, token)| (step.0, token.as_slice(), RunKind::Decode))
            .collect();
        self.run_pass(device, arena, &runs, false, picked)
    }

    /// **What one pass of several seats' runs carries** (group 31's `prefill_rows` of several chunks,
    /// [`Self::step_prompts`]): Gemma 4's program, at most a prompt pass of rows in all, a run no wider than its seat's
    /// rings are bound for. `None` under the Llama family's program and beside a disk tier's window, whose passes read their
    /// blocks a run at a time.
    pub(crate) fn prompt_packing(&self) -> Option<crate::stream_program::PromptPacking> {
        if !matches!(self.program, EngineProgram::Gemma4(_)) || self.stream_window.is_some() {
            return None;
        }
        let rows = usize::try_from(self.pass_chunk).ok()?;
        let runs = usize::try_from(crate::placement::PASS_ANSWER_ROWS).ok()?;
        let most = if self.pool.laned() {
            rows.min(self.pool.ring_word())
        } else {
            rows
        };
        Some(crate::stream_program::PromptPacking {
            rows,
            runs: runs.min(rows),
            least: 1,
            most,
        })
    }

    /// **Whether a decode row answers its step's bits inside a prompt pass**: Gemma 4's program where a prompt row and a
    /// decode row take one order. A plane that orders them by their kind, and an int8 prompt product, give a row other bits
    /// in a pass marked a prompt's, so a decode row keeps a pass of its own there.
    pub(crate) fn decode_rows_ride(&self) -> bool {
        matches!(self.program, EngineProgram::Gemma4(_))
            && !self.orders_rows_by_kind()
            && !self.prompt_int8
            && self.token_int8.is_none()
    }

    /// **Several seats' prompt chunks, and the decode rows riding them, in one pass** (group 31's `prefill_rows`): each run
    /// from its own position, its last row answered where its pick asks one, every row bit for bit the row of its seat's own
    /// pass. A run of [`ATTENTION_PROMPT_MIN_ROWS`] rows walks the prompt's attention and a shorter one a step's
    /// (`gemma4::layer_attention`), and the products take the prompt's tile over all the rows together.
    ///
    /// Everything a refusal can name is decided before any seat moves, and the whole pass's blocks before any is mapped
    /// ([`Self::admit_pass`]).
    pub(crate) fn step_prompts(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[crate::platform::PackedPrompt<'_>],
    ) -> AppleResult<PassAnswers> {
        let packing = self.prompt_packing().ok_or_else(|| {
            AppleRefusal::NotComputed(
                "a packed prompt pass of a dense model that is not Gemma 4, or beside a disk tier"
                    .to_owned(),
            )
        })?;
        let total: usize = runs.iter().map(|run| run.tokens.len()).sum();
        if runs.is_empty() || runs.len() > packing.runs || total > packing.rows {
            return Err(AppleRefusal::NotComputed(format!(
                "a packed prompt pass of {} runs and {total} rows, past its {} runs or {} rows",
                runs.len(),
                packing.runs,
                packing.rows
            )));
        }
        let capacity = self.pool.window();
        let vocabulary = self.vocabulary();
        for (index, run) in runs.iter().enumerate() {
            self.pool.admit(run.seat)?;
            if self.verify_pending(run.seat) {
                return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
            }
            let held = self.pool.held(run.seat);
            if run.first > held
                || !packing.takes(run.tokens.len())
                || run.first + run.tokens.len() > capacity
            {
                return Err(AppleRefusal::NotComputed(format!(
                    "a packed run of {} tokens from position {} of a seat that holds {held} in {capacity} positions, \
                     at most {} a run",
                    run.tokens.len(),
                    run.first,
                    packing.most
                )));
            }
            if let Some(token) = run
                .tokens
                .iter()
                .find(|token| **token as usize >= vocabulary)
            {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {vocabulary}-token vocabulary"
                )));
            }
            if runs[..index].iter().any(|other| other.seat == run.seat) {
                return Err(AppleRefusal::NotComputed(
                    "a packed prompt pass that names one seat twice".to_owned(),
                ));
            }
        }
        for run in runs {
            self.pool.step_at(run.seat, run.first)?;
        }
        let passes: Vec<(usize, &[u32], RunKind)> = runs
            .iter()
            .map(|run| (run.seat, run.tokens, run.kind))
            .collect();
        let picked: Vec<Pick> = runs.iter().map(|run| run.pick).collect();
        self.run_pass(device, arena, &passes, false, &picked)
    }

    /// **A speculative verify over several seats in one pass**: `(seat, position, tokens)` per run,
    /// every row's logits in run then token order, each row bit for bit what that seat's own
    /// verify answers. Every run is checked as [`Self::verify_from`] checks it, before any runs.
    /// `picked` flags the rows (run then token order) answered by their device pick.
    pub(crate) fn verify_batch(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, usize, &[u32])],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        if runs.len() < 2 {
            let mut answers = PassAnswers::default();
            for &(seat, first, tokens) in runs {
                answers.extend(self.verify_from(device, arena, seat, first, tokens, picked)?);
            }
            return Ok(answers);
        }
        for (index, &(seat, first, tokens)) in runs.iter().enumerate() {
            self.check_verify(seat, first, tokens)?;
            if runs[..index].iter().any(|other| other.0 == seat) {
                return Err(AppleRefusal::NotComputed(
                    "a batch that names one seat twice".to_owned(),
                ));
            }
        }
        let passes: Vec<(usize, &[u32], RunKind)> = runs
            .iter()
            .map(|&(seat, _, tokens)| (seat, tokens, RunKind::Decode))
            .collect();
        let logits = self.run_pass(device, arena, &passes, true, picked)?;
        for &(seat, first, tokens) in runs {
            if let Some(slot) = self.pending.get_mut(seat) {
                *slot = Some((first, tokens.len()));
            }
        }
        Ok(logits)
    }

    /// The rows of the verify pass `seat` has not committed, if it has one.
    pub(crate) fn pending_rows(&self, seat: usize) -> Option<usize> {
        self.pending
            .get(seat)
            .copied()
            .flatten()
            .map(|(_, rows)| rows)
    }

    /// A released seat has no verify to commit.
    pub(crate) fn clear_pending(&mut self, seat: usize) {
        if let Some(slot) = self.pending.get_mut(seat) {
            *slot = None;
        }
    }

    /// Whether `seat` has a verify pass nobody has committed.
    pub(crate) fn verify_pending(&self, seat: usize) -> bool {
        self.pending.get(seat).is_some_and(Option::is_some)
    }

    /// What a verify of `tokens` from `first` on `seat` must satisfy, decided before anything moves.
    fn check_verify(&self, seat: usize, first: usize, tokens: &[u32]) -> AppleResult<()> {
        self.pool.admit(seat)?;
        if self.verify_pending(seat) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let held = self.pool.held(seat);
        if first != held {
            return Err(AppleRefusal::NotComputed(format!(
                "a verify from position {first} of a seat that holds {held}"
            )));
        }
        if tokens.is_empty()
            || tokens.len() > VERIFY_MAX_ROWS
            || first + tokens.len() > self.pool.window()
        {
            return Err(AppleRefusal::NotComputed(format!(
                "{} tokens from position {first} do not fit a verify of at most {VERIFY_MAX_ROWS} \
                 rows in a seat of {} positions",
                tokens.len(),
                self.pool.window(),
            )));
        }
        if let Some(token) = tokens
            .iter()
            .find(|token| **token as usize >= self.vocabulary())
        {
            return Err(AppleRefusal::NotComputed(format!(
                "token {token} is outside a {}-token vocabulary",
                self.vocabulary()
            )));
        }
        Ok(())
    }

    /// **A speculative verify pass** (ABI 20 group 22): `tokens` run from position `first`, which
    /// the seat holds exactly, in one pass whose every row is bit for bit what a single step of
    /// that token at that position answers; every row's logits answered. **A streamed run verifies
    /// as a resident one does** (ADR-0040): the pass stages each streamed layer once for every row of
    /// the run, which is the cheapest a streamed token gets. The seat then holds
    /// `first + tokens.len()` positions and is verify-pending until [`Self::commit_verified`].
    pub(crate) fn verify_from(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        first: usize,
        tokens: &[u32],
        picked: &[Pick],
    ) -> AppleResult<PassAnswers> {
        self.check_verify(seat, first, tokens)?;
        let logits = self.run_pass(
            device,
            arena,
            &[(seat, tokens, RunKind::Decode)],
            true,
            picked,
        )?;
        if let Some(slot) = self.pending.get_mut(seat) {
            *slot = Some((first, tokens.len()));
        }
        Ok(logits)
    }

    /// **Ends `seat`'s verify keeping its first `kept` rows**: the positions above are given back
    /// (a dense cache keeps nothing else).
    pub(crate) fn commit_verified(&mut self, seat: usize, kept: usize) -> AppleResult<()> {
        self.pool.admit(seat)?;
        let (first, rows) =
            self.pending
                .get(seat)
                .copied()
                .flatten()
                .ok_or(AppleRefusal::NotComputed(
                    "a commit of a seat with no verify pending".to_owned(),
                ))?;
        if kept > rows || (rows == 1 && kept != 1) {
            return Err(AppleRefusal::NotComputed(format!(
                "a commit of {kept} rows of a verify of {rows}"
            )));
        }
        if let Some(slot) = self.pending.get_mut(seat) {
            *slot = None;
        }
        if kept < rows {
            self.pool.truncate(seat, first + kept)?;
        }
        self.dflash_commit(seat, first, kept);
        Ok(())
    }
}

/// The refusal of a record the pool's budget cannot hold (`OneBudget(P)`).
/// **A record the pool's budget cannot hold**: a shortfall the host resolves (`BUSY`), never the
/// caller's error.
fn no_room(pool: &crate::seats::SeatPool, bytes: u64) -> AppleRefusal {
    AppleRefusal::BudgetShort {
        asked: bytes,
        free: pool.budget().map_or(0, crate::seats::PoolBudget::free),
    }
}

impl crate::pool_view::ArenaHost for DenseEngine {
    fn pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    fn pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    fn arenas(&self) -> Vec<(tenta_pool_runtime::ArenaKind, &MetalBuffer)> {
        self.layer_caches()
            .enumerate()
            .map(|(place, buffer)| {
                let layer = (place / 2) as u32;
                let kind = if place % 2 == 0 {
                    tenta_pool_runtime::ArenaKind::Key { layer }
                } else {
                    tenta_pool_runtime::ArenaKind::Value { layer }
                };
                (kind, buffer)
            })
            .collect()
    }

    fn arenas_mut(&mut self) -> Vec<&mut MetalBuffer> {
        self.layer_caches_mut().collect()
    }

    fn replace_arenas(&mut self, device: &MetalDevice, blocks: usize) -> AppleResult<()> {
        self.cut_caches_for(device, blocks, &[])
    }

    fn replace_arenas_moving(
        &mut self,
        device: &MetalDevice,
        blocks: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        self.cut_caches_for(device, blocks, moves)
    }

    fn pending_verify(&self) -> bool {
        self.pending.iter().any(Option::is_some)
    }
}
