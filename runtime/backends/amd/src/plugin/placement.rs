// =============================================================================
// File: placement.rs
// Description: What this card is, for placement, answered before anything is loaded on it
//              (ADR-0039, ABI 14 group 18): its two tiers, what it charges and aligns an allocation
//              by, the headroom a fit leaves, what a key and value pool block costs, and the working
//              set each engine opens for a model shape.
// Example: let figures = placement::capabilities(context)?;
// =============================================================================

//! **Descriptive, and nothing more.** Every answer here is a figure the backend already uses
//! somewhere else — the granule, the page and the headroom are [`crate::kernels::chunk::CHARGE`],
//! which the engines' fits read; a block's cost is the row formats the pools are cut in; the working
//! set is the byte lists the two engines allocate from — so what a host is told before a load is
//! what the load then does. No word here reserves memory, opens an engine or decides a placement:
//! the arithmetic that reads these figures is the host's and `tenta-placement`'s.
//!
//! **The working set is counted the way the placement ledger counts it** — each device allocation
//! rounded up to the page, as `MemoryBuffer::allocate` charges the ledger — and, beside it, what a
//! budget is charged for it: every allocation, each rounded up to the granule, as KFD charges them.
//! The first is the figure `PlacementLedgerRepr::working` reports once the engine is open, and
//! ADR-0039 requires the two to be equal on the card. The second charges the dispatch runner too
//! (its code, argument arenas and end-of-pipe buffer) in every pool
//! kind since 2026-11-17: the runner is allocated at the load, after every reading the host plans
//! by, on one card and on every card of a span or a group.

use tenta_cache::one_budget::PoolMode;
use tenta_core_types::{ModelShape, MoeShape, RecurrenceShape};
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, ModelShapeRepr, PlacementCapabilitiesRepr, StreamingWindowRepr,
    WorkingSetRepr,
};

use crate::kernels::catalogue::CacheRow;
use crate::kernels::chunk::{
    ATTENTION_DECODE_PROGRAM_HEADS, CHARGE, DenseWorkingBytes, HIDDEN, KV_BLOCK_POSITIONS,
    KV_ELEMENTS, MAX_FEED_FORWARD, dense_geometry,
};
use crate::kernels::qwen::{DispatchRunner, GEMM_Q6_BLOCK_BYTES};
use crate::kernels::resident::{Q8_BLOCK, Q8_BLOCKS_PER_STEP};
use crate::kernels::schedule::{
    NO_RECURRENCE, ScheduleEngine, mixed_vector_elements, pass_tokens, routed_rows,
    routed_vector_elements, routed_working_bytes, runs_attention_only,
};
use crate::kernels::tiers::STAGING_SLOTS;
use crate::plugin::{AmdPluginRefusal, AmdPluginResult};
use crate::submit::NativeContext;

fn unanswered(why: impl Into<String>) -> AmdPluginRefusal {
    AmdPluginRefusal::PlacementUnanswered(why.into())
}

/// **The card's free memory, read now**: the smaller of KFD's available counter and the card's own
/// counter, at most the card's total. The one figure group 18's `device_free` and, under the one
/// byte budget, the placement report's `card_free` answer (the memory plan's S3: `start_free`,
/// `free0` and `free1` are one function), so the host's `held_nonpool` never mixes two sources.
///
/// # Errors
///
/// What reading the card refuses, and a total the driver does not expose.
pub(crate) fn device_free(context: &NativeContext) -> AmdPluginResult<u64> {
    let free = context
        .device_memory()
        .map_err(|error| AmdPluginRefusal::Device(error.to_string()))?
        .available();
    let total = context
        .memory_totals()
        .device_total
        .ok_or_else(|| unanswered("the card does not expose mem_info_vram_total"))?;
    Ok(free.min(total))
}

/// **What this card is, for placement, now.**
///
/// Tier one is the card's own memory: free is [`crate::submit::DeviceMemory::available`] — the
/// smaller of KFD's figure and the card's own counter, the reading every fit on this card divides
/// ([`device_free`]) —
/// and total is the card's `mem_info_vram_total`. Tier two is the host memory the card can be given
/// (its GTT): total and total less used. The granule, the alignment and the headroom are
/// [`CHARGE`]'s, and a block holds [`KV_BLOCK_POSITIONS`] positions.
///
/// # Errors
///
/// What reading the card refuses, and a total the driver does not expose: a tier this backend
/// cannot size is not reported as some other size.
pub(crate) fn capabilities(context: &NativeContext) -> AmdPluginResult<PlacementCapabilitiesRepr> {
    let free = device_free(context)?;
    let totals = context.memory_totals();
    let device_total = totals
        .device_total
        .ok_or_else(|| unanswered("the card does not expose mem_info_vram_total"))?;
    let (Some(host_total), Some(host_used)) = (totals.host_total, totals.host_used) else {
        return Err(unanswered(
            "the card does not expose mem_info_gtt_total and mem_info_gtt_used",
        ));
    };
    Ok(PlacementCapabilitiesRepr {
        struct_size: std::mem::size_of::<PlacementCapabilitiesRepr>(),
        tier_count: PlacementCapabilitiesRepr::TWO_TIERS,
        reserved: 0,
        // KFD's figure can run ahead of the card's own total by what it has not yet charged; a free
        // figure above the total is one the host refuses, so the total bounds it.
        device_free: free.min(device_total),
        device_total,
        host_free: host_total.saturating_sub(host_used),
        host_total,
        allocation_granule: CHARGE.granule(),
        alignment: CHARGE.page(),
        driver_headroom: CHARGE.headroom(),
        block_positions: KV_BLOCK_POSITIONS as u64,
        // ABI 19: the prompt pass this backend's engines are cut for; a policy asking for a longer
        // one is refused at load (`plugin::executor::admit_prefill_chunk`). A bidirectional
        // encoder's own pass is wider (`kernels::schedule::pass_tokens`, TF-P02-079) and is not
        // this figure: the host never cuts a prompt for it — its encode word reads each input whole
        // in one pass — and what that pass costs is in the shape's working set (`working_set`).
        // ABI 22: the longest, since each model's own pass is its plan's.
        prefill_chunk_positions: crate::kernels::working::longest_pass() as u64,
    })
}

/// **ABI 19's cache-encoding row**: the key and value pairs the catalogue says this board runs
/// (`kernels::catalogue::CATALOGUE`, every entry with `runs`), over the ABI's three tags. A pair
/// whose stream names no ABI tag cannot be named here and is left out.
#[must_use]
pub(crate) fn cache_encodings() -> tenta_device::plugin::repr::CacheEncodingRowRepr {
    use tenta_device::plugin::repr::{CacheEncodingRowRepr, KvBlockBytesRepr as Kv};
    let tag = |alias: &str| match alias {
        "fp16" => Some(Kv::ENCODING_FP16),
        "int4" => Some(Kv::ENCODING_INT4),
        "fp8-e4m3" => Some(Kv::ENCODING_FP8_E4M3),
        _ => None,
    };
    let pairs = crate::kernels::catalogue::CATALOGUE
        .iter()
        .filter(|entry| entry.runs.is_some())
        .filter_map(|entry| match (tag(entry.keys), tag(entry.values)) {
            (Some(key), Some(value)) => CacheEncodingRowRepr::bit(key, value),
            _ => None,
        })
        .fold(0_u64, |pairs, bit| pairs | bit);
    CacheEncodingRowRepr {
        struct_size: std::mem::size_of::<CacheEncodingRowRepr>(),
        pairs,
        reserved: 0,
    }
}

/// **A model shape as this backend's engines read it**, or the refusal that says which figure does
/// not fit this platform's words. The host admitted the shape's rules; this is the conversion.
pub(crate) fn shape_of(repr: &ModelShapeRepr) -> AmdPluginResult<ModelShape> {
    // **A Gemma 4 text shape is priced by its rows, never by these figures** (ADR-0016 amendment of 2026-12-02):
    // `ModelShapeRepr` carries its widest figures (35 layers of 512 key/value elements on E2B, 3.9 times what its owning
    // layers hold), so the words that answer it ([`kv_block_bytes`], the plan's working set over the image's metadata)
    // read `tenta_pool_runtime::KvRows` of the shape `tenta_pool_runtime::layered_of` recognises by its layout (ABI 75)
    // first, and every other word refuses a shape that states one: a size by the roads it has, a layout of no size by
    // the shared sentence (`tenta_pool_runtime::LAYOUT_OF_NO_SIZE`)
    if crate::kernels::gemma4::muse::layered_on_gemma4_road(repr)
        .map_err(unanswered)?
        .is_some()
    {
        return Err(unanswered(GEMMA4_PRICED_BY_ITS_ROWS));
    }
    shape_figures(repr)
}

/// The shape's figures as the wire states them, its layout block read back ([`shape_of`]'s).
fn shape_figures(repr: &ModelShapeRepr) -> AmdPluginResult<ModelShape> {
    if repr.gdp != [0; 4] {
        return Err(unanswered(
            "a recurrence with a GDP schedule is priced as the NemoChonk Nano pair alone: by its pool block, its \
             working set under a plan and its tensor placement",
        ));
    }
    let word = |value: u64| {
        usize::try_from(value).map_err(|_| unanswered("a shape figure past this platform's word"))
    };
    let recurrence = if repr.recurrence_present == 1 {
        Some(RecurrenceShape {
            gdp: None,
            state: word(repr.recurrence_state)?,
            key_heads: word(repr.recurrence_key_heads)?,
            value_heads: word(repr.recurrence_value_heads)?,
            conv_kernel: word(repr.recurrence_conv_kernel)?,
            full_attention_interval: word(repr.recurrence_full_attention_interval)?,
        })
    } else {
        None
    };
    Ok(ModelShape {
        kv_layout: repr.kv_layout.layout(repr.layers),
        moe: repr.moe.shape(),
        stream: repr.stream.shape(),
        layers: word(repr.layers)?,
        hidden: word(repr.hidden)?,
        feed_forward: word(repr.feed_forward)?,
        query_heads: word(repr.query_heads)?,
        kv_heads: word(repr.kv_heads)?,
        head_dim: word(repr.head_dim)?,
        kv_elements: word(repr.kv_elements)?,
        rotary_dim: word(repr.rotary_dim)?,
        rope_base: f32::from_bits(repr.rope_base_bits),
        epsilon: f32::from_bits(repr.epsilon_bits),
        context: word(repr.context)?,
        vocabulary: word(repr.vocabulary)?,
        recurrence,
    })
}

/// **Whether the dense engine runs this shape**, by the rules its constructor refuses on: the
/// width and the key-and-value row its prefill programs are emitted for, the query-head count of its
/// decode program, and a feed-forward width that is a positive multiple of 256 and at most
/// [`MAX_FEED_FORWARD`].
fn dense_runs(shape: &ModelShape) -> AmdPluginResult<()> {
    if shape.hidden != HIDDEN
        || shape.kv_elements != KV_ELEMENTS
        || shape.query_heads != ATTENTION_DECODE_PROGRAM_HEADS
        || shape.feed_forward == 0
        || !shape.feed_forward.is_multiple_of(256)
        || shape.feed_forward > MAX_FEED_FORWARD
    {
        return Err(unanswered(format!(
            "the dense engine runs a width of {HIDDEN}, a key-and-value row of {KV_ELEMENTS}, \
             {ATTENTION_DECODE_PROGRAM_HEADS} query heads and a feed-forward width that is a \
             multiple of 256 up to {MAX_FEED_FORWARD}; this shape is {}, {}, {} and {}",
            shape.hidden, shape.kv_elements, shape.query_heads, shape.feed_forward
        )));
    }
    Ok(())
}

/// **Whether the mixed engine runs this shape**: a cache row of whole heads, an interval that
/// leaves whole blocks of recurrent and attention layers, and attention heads its programs are
/// written for ([`crate::kernels::schedule::runs_attention`]).
fn mixed_runs(shape: &ModelShape, recurrence: &RecurrenceShape) -> AmdPluginResult<()> {
    if shape.kv_heads * shape.head_dim != shape.kv_elements
        || recurrence.full_attention_interval == 0
        || !shape
            .layers
            .is_multiple_of(recurrence.full_attention_interval)
    {
        return Err(unanswered(
            "the mixed engine runs a cache row of whole heads and an interval that divides the \
             layers",
        ));
    }
    crate::kernels::schedule::runs_attention(shape).map_err(|error| {
        unanswered(format!(
            "the AMD backend runs no hybrid of these widths yet: {error}"
        ))
    })
}

/// **Whether the engine of a manifest's schedule class runs a model's shape**, as a load is
/// refused: the questions the placement reports answer, asked again when a load's first weights
/// write cuts the engine, so a shape the class's engine does not run is a named refusal of that
/// load — never an error of the device, which would fence the backend for every other model
/// (TF-P02-077 review M-6). The class decides the engine, not the shape: schedule class 0 is the
/// dense engine, class 1 the mixed engine (a recurrence, or the attention-only schedule of a shape
/// with none), so a class-0 manifest of a shape only the mixed engine runs is refused here rather
/// than handed to the dense cut (the second review's LOW 2). A non-finite or non-positive RMS
/// epsilon, which both cuts refuse, is refused here too.
pub(crate) fn admit_shape(schedule_class: u32, shape: &ModelShape) -> AmdPluginResult<()> {
    let manifest = |engine: &str, why: String| {
        AmdPluginRefusal::ModelManifest(format!(
            "the AMD backend's {engine} (schedule class {schedule_class}) does not run this model's \
             shape: {why}"
        ))
    };
    // **A routed-stream shape is schedule class 5's, and class 5 a routed-stream shape's** (ADR-0068): the mixed
    // engine runs it with the stream's reads and writes; no other class's engine reads its stream.
    if shape.stream.is_some()
        != (schedule_class == tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS)
    {
        return Err(AmdPluginRefusal::ModelManifest(stream_refusal()));
    }
    // **The sparse attention's figures are the ones its programs are written for** (ADR-0068 §9,
    // `tenta_schedule::qsa`): four index heads of 128 over one raw key, blocks of four, a budget of 512 blocks
    if let Some(stream) = shape.stream.as_ref()
        && stream.index_heads > 0
        && (stream.index_heads != tenta_schedule::qsa::INDEX_HEADS
            || stream.index_kv_heads != 1
            || stream.index_head_dim != tenta_schedule::qsa::INDEX_WIDTH
            || stream.index_block != tenta_schedule::qsa::BLOCK_POSITIONS
            || stream.index_budget / tenta_schedule::qsa::BLOCK_POSITIONS
                != tenta_schedule::qsa::BUDGET_BLOCKS)
    {
        return Err(manifest(
            "mixed engine",
            format!(
                "its sparse attention's indexer is {} heads of {} over {} keys, blocks of {} and a budget of {} \
                 positions; the programs are written for 4 of 128 over 1, blocks of 4 and 2,048",
                stream.index_heads,
                stream.index_head_dim,
                stream.index_kv_heads,
                stream.index_block,
                stream.index_budget
            ),
        ));
    }
    // **A routed shape is the routed engine's, and only class 4's**: no other class's engine runs
    // its feed-forward, and a class-4 manifest of a shape without one is not a routed model.
    if shape.moe.is_some()
        != matches!(
            schedule_class,
            tenta_execution_artifact::MOE_SCHEDULE_CLASS
                | tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS
        )
    {
        return Err(manifest(
            "engine",
            "a routed (mixture-of-experts) shape is schedule class 4's or 5's, and those classes are \
             a routed shape's alone"
                .to_owned(),
        ));
    }
    if !shape.epsilon.is_finite() || shape.epsilon <= 0.0 {
        return Err(manifest(
            "engine",
            format!(
                "an RMS epsilon of {} is not finite and positive",
                shape.epsilon
            ),
        ));
    }
    let why = |refusal: AmdPluginRefusal| match refusal {
        AmdPluginRefusal::PlacementUnanswered(why) => why,
        other => other.to_string(),
    };
    match (schedule_class, &shape.recurrence) {
        (0, _) => dense_runs(shape).map_err(|refusal| manifest("dense engine", why(refusal))),
        (1, Some(recurrence)) => {
            mixed_runs(shape, recurrence).map_err(|refusal| manifest("mixed engine", why(refusal)))
        }
        (1, None) => {
            runs_attention_only(shape).map_err(|error| manifest("mixed engine", error.to_string()))
        }
        (tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS, Some(recurrence)) => {
            mixed_runs(shape, recurrence).map_err(|refusal| manifest("mixed engine", why(refusal)))
        }
        (tenta_execution_artifact::MOE_SCHEDULE_CLASS, _) => match &shape.moe {
            Some(moe) => routed_runs(shape, moe)
                .and_then(|()| {
                    runs_attention_only(shape).map_err(|error| unanswered(error.to_string()))
                })
                .map_err(|refusal| manifest("routed engine", why(refusal))),
            None => Err(manifest("routed engine", "no routed block".to_owned())),
        },
        (other, _) => Err(AmdPluginRefusal::ModelManifest(format!(
            "schedule class {other} has no engine in this backend"
        ))),
    }
}

/// **Why the AMD backend refuses a routed-stream load, by name** (ADR-0068 section 13.4): the
/// profile `qwen4-exp` (kind 14), schedule class 5 and a shape with a stream block go together, and
/// only the mixed engine runs them.
pub(crate) fn stream_refusal() -> String {
    use tenta_device::plugin::repr::stream_profile;
    format!(
        "the {} profile (resident profile kind {}, schedule class {}, a shape with a residual-stream \
         block; ADR-0068) is the AMD mixed engine's only where the class and the stream block go together",
        stream_profile::NAME,
        stream_profile::KIND,
        stream_profile::SCHEDULE_CLASS
    )
}

/// **Why a placement word other than those that price a Gemma 4 shape by its rows refuses it**: a span, a tensor
/// group, a stage's working set and the streaming window have no Gemma 4 road on this backend.
pub(crate) const GEMMA4_PRICED_BY_ITS_ROWS: &str = "a Gemma 4 text shape (profile kind 16) is priced by its key/value \
     rows on one AMD card (the pool block and the working set beside its metadata); no span, tensor group or weight \
     stream of it is served on this backend yet";

/// **The shape a precision plan is resolved against** (ABI 22): a Gemma 4 shape's honest one, every other shape as
/// [`shape_of`] reads it.
pub(crate) fn plan_shape(repr: &ModelShapeRepr) -> AmdPluginResult<ModelShape> {
    crate::kernels::gemma4::muse::layered_on_gemma4_road(repr)
        .map_err(unanswered)?
        .map_or_else(|| shape_of(repr), |(shape, _)| Ok(shape))
}

/// **A Gemma 4 pool's block** (profile kind 16, AMD's dense engine): `tenta_pool_runtime::KvRows` rows of its widest
/// owning layer's width (E2B: 9 rows of 512), half precision keys and values, [`KV_BLOCK_POSITIONS`] positions a block
/// and the dense engine's slack rows, as `NativePrefillEngine::with_gemma4` cuts it. Half precision, or where every
/// layer's attention reads it (the 31B, `gemma4_fp8_cache_runs`) the FP8 cache's plain codes, a byte an element
/// (ADR-0050 amendment of 2026-12-07).
fn gemma4_block_bytes(
    shape: &ModelShape,
    key_encoding: u32,
    value_encoding: u32,
) -> AmdPluginResult<KvBlockBytesRepr> {
    use KvBlockBytesRepr as Kv;
    let element = match (key_encoding, value_encoding) {
        (Kv::ENCODING_FP16, Kv::ENCODING_FP16) => CacheRow::Half,
        (Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3)
            if crate::kernels::gemma4::gemma4_fp8_cache_runs(shape) =>
        {
            CacheRow::Fp8Values
        }
        _ => {
            return Err(unanswered(format!(
                "a Gemma 4 pool is cut in half precision, or as the FP8 cache where its layers' attention reads it, \
                 on this backend; keys encoded {key_encoding} beside values encoded {value_encoding} are not read"
            )));
        }
    };
    let rows = tenta_pool_runtime::KvRows::of(shape)
        .ok_or_else(|| unanswered("the Gemma 4 shape states no key/value rows"))?;
    let row = element.bytes(rows.row_elements()) as u64;
    let block = KV_BLOCK_POSITIONS as u64 * row;
    // (a table block is one lane's: a lane holds `rows / lanes` of the rows, so the table's blocks reach `lanes` times
    // fewer bytes than a block of every row)
    let lanes = crate::kernels::gemma4::gemma4_lanes(&rows)
        .lanes()
        .len()
        .max(1) as u64;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding,
        value_encoding,
        block_positions: KV_BLOCK_POSITIONS as u64,
        cache_layers: rows.rows() as u64,
        key_bytes_per_block: block,
        value_bytes_per_block: block,
        key_slack_bytes: crate::kernels::chunk::CACHE_SLACK_ROWS as u64 * row,
        value_slack_bytes: crate::kernels::chunk::CACHE_SLACK_ROWS as u64 * row,
        most_pool_bytes: tenta_pool_runtime::table_reach(
            crate::kernels::chunk::gemma4_program::GEMMA4_BLOCK_OFFSET,
            &[block],
            2 * block * rows.rows() as u64 / lanes,
        ),
    })
}

/// Why no span answers for a routed shape (ADR-0066 §7).
/// **Why a routed stream's group is refused a placement asked without its resident metadata** (ABI 83): its ranks hold
/// the arena its plan re-lays, which the manifest alone does not name.
pub(crate) const STREAM_GROUP_WITHOUT_METADATA: &str = "a routed-stream model's tensor group is placed from its \
     resident metadata (ABI 83), which this question does not carry: the manifest's arena is not the one its ranks hold";

/// **Why a routed-stream model is refused a span** (schedule class 5): it is served whole on one card or as a tensor
/// group in one process; no span by layers or member across instances of it yet.
pub(crate) const STREAM_SPAN_REFUSAL: &str = "a routed-stream model (schedule class 5) is served whole on one card \
     or as a tensor group in one process: no span by layers or member of it yet";

pub(crate) const ROUTED_SPAN_REFUSAL: &str = "a mixture-of-experts model is served whole on one card: no expert- or tensor-parallel span \
     answers for it until a span ADR exists (ADR-0066 section 7)";

/// **Which engine runs a shape, as the placement reports read it.**
///
/// A recurrence is the mixed engine's. A shape with none is the dense engine's when that engine
/// is cut for it, and otherwise the mixed engine's attention-only schedule with the neutral
/// recurrence widths (`amd-qwen3-dense`, TF-P02-079) — the manifests the serving producer writes
/// make the same choice by profile: schedule class 0 for the one width the dense engine runs,
/// class 1 for dense `qwen3`. A shape neither runs is refused with both engines' reasons.
///
/// **A routed shape is the routed engine's** (schedule class 4, ADR-0066 amendment of 2026-11-05):
/// the mixed engine's attention-only schedule at the one-query-head-a-key-head geometry, each
/// layer's feed-forward the routed block. Placement only: [`admit_shape`] refuses its load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShapeEngine {
    Dense,
    Mixed(RecurrenceShape),
    Routed(MoeShape),
}

/// **Whether the routed engine is written for a shape**: no recurrence, sixteen query heads of
/// 128 over sixteen key heads (its attention programs' geometry, a cache row of 2,048), widths
/// that are whole 256-element blocks, every layer routed, no shared expert and `top_k` at most
/// the experts. Anything else is refused by name.
fn routed_runs(shape: &ModelShape, moe: &MoeShape) -> AmdPluginResult<()> {
    if shape.recurrence.is_some()
        || shape.head_dim != ROUTED_HEAD_DIM
        || shape.query_heads != ROUTED_HEADS
        || shape.kv_heads != ROUTED_HEADS
        || shape.kv_elements != ROUTED_HEADS * ROUTED_HEAD_DIM
        || shape.hidden == 0
        || !shape.hidden.is_multiple_of(256)
    {
        return Err(unanswered(format!(
            "the routed engine's attention is {ROUTED_HEADS} query heads of {ROUTED_HEAD_DIM} over \
             {ROUTED_HEADS} key heads with no recurrence and a model width that is a multiple of \
             256; this shape is {} heads of {} over {}, a width of {}{}",
            shape.query_heads,
            shape.head_dim,
            shape.kv_heads,
            shape.hidden,
            if shape.recurrence.is_some() {
                " and a recurrence"
            } else {
                ""
            }
        )));
    }
    if moe.expert_count == 0
        || moe.top_k == 0
        || moe.top_k > moe.expert_count
        || moe.expert_width == 0
        || !moe.expert_width.is_multiple_of(256)
        || moe.shared_experts != 0
        || moe.shared_width != 0
        || moe.moe_layers != shape.layers
    {
        return Err(unanswered(format!(
            "the routed engine runs every layer routed, no shared expert, top_k from one to the \
             experts and an expert width that is a multiple of 256; this shape routes {} of {} \
             layers over {} experts, top_k {}, expert width {} and {} shared experts",
            moe.moe_layers,
            shape.layers,
            moe.expert_count,
            moe.top_k,
            moe.expert_width,
            moe.shared_experts
        )));
    }
    Ok(())
}

/// The routed engine's attention geometry (ADR-0066 amendment of 2026-11-05): heads of 128, as
/// many key heads as query heads.
const ROUTED_HEAD_DIM: usize = 128;
const ROUTED_HEADS: usize = 16;

/// **Whether the dense engine holds the FP8 cache for a model of `shape`** (ADR-0050 amendment of
/// 2026-11-27): the dense engine's shape, its row whole key heads of 128, which the four FP8
/// programs and their sixteen share forms are written for. Asked before a plan is taken, so a
/// preferred FP8 cache of another shape falls back instead of failing the load.
pub(crate) fn dense_fp8_cache_runs(shape: &ModelShape) -> bool {
    matches!(engine_of(shape), Ok(ShapeEngine::Dense))
        && shape.head_dim == crate::kernels::chunk::DENSE_HEAD_DIM
        && shape.kv_heads * shape.head_dim == shape.kv_elements
}

fn engine_of(shape: &ModelShape) -> AmdPluginResult<ShapeEngine> {
    // **A routed-stream shape is the mixed engine's** (ADR-0068, schedule class 5): the hybrid's layers, its routed
    // block and its stream priced beside them
    if let (Some(_), Some(recurrence)) = (&shape.stream, &shape.recurrence) {
        return Ok(ShapeEngine::Mixed(*recurrence));
    }
    if let Some(moe) = &shape.moe {
        routed_runs(shape, moe)?;
        return Ok(ShapeEngine::Routed(*moe));
    }
    match &shape.recurrence {
        Some(recurrence) => {
            mixed_runs(shape, recurrence)?;
            Ok(ShapeEngine::Mixed(*recurrence))
        }
        None => match dense_runs(shape) {
            Ok(()) => Ok(ShapeEngine::Dense),
            Err(dense) => match runs_attention_only(shape) {
                Ok(()) => Ok(ShapeEngine::Mixed(NO_RECURRENCE)),
                Err(mixed) => Err(unanswered(format!(
                    "{dense}; and the mixed engine: {mixed}"
                ))),
            },
        },
    }
}

/// **What one block of a key and value pool costs in an encoding pair, for a shape**, as the engine
/// that runs the shape cuts its pool: the rows of [`CacheRow`], [`KV_BLOCK_POSITIONS`] positions a
/// block, and the engine's own rows of slack past the last block.
///
/// The pairs are the readers this backend has: sixteen-bit halves; four-bit keys beside sixteen-bit
/// values (the dense engine only); four-bit keys beside eight-bit values. Anything else is refused,
/// as the catalogue refuses it.
///
/// # Errors
///
/// A tag this backend does not cut in that half, a pair no reader of its reads, a narrow row this
/// backend's narrow programs are not written for, or a shape neither engine runs.
pub(crate) fn kv_block_bytes(
    repr: &ModelShapeRepr,
    key_encoding: u32,
    value_encoding: u32,
) -> AmdPluginResult<KvBlockBytesRepr> {
    use KvBlockBytesRepr as Kv;
    if repr
        .admit_nemochonk(tenta_device::plugin::groups::GroupFunction::GetKvBlockBytes)
        .is_ok()
    {
        return super::nano::placement::block(key_encoding, value_encoding);
    }
    if let Some((shape, block)) =
        crate::kernels::gemma4::muse::layered_on_gemma4_road(repr).map_err(unanswered)?
    {
        // a shape a layer of which no tiled attention program is written for is refused by name before any pool is cut
        let rows = tenta_pool_runtime::KvRows::of(&shape)
            .ok_or_else(|| unanswered("the Gemma 4 shape states no key/value rows"))?;
        if block.layers.iter().any(|layer| {
            crate::kernels::gemma4::layer_attention(&block, layer, rows.row_elements()).is_none()
        }) {
            return Err(unanswered(crate::kernels::gemma4::TILED_SHAPE_REFUSED));
        }
        return gemma4_block_bytes(&shape, key_encoding, value_encoding);
    }
    let shape = shape_of(repr)?;
    let engine = match engine_of(&shape) {
        Ok(engine) => engine,
        // **An encoder no decoder engine runs** (no rotary, no recurrence, no experts: the post-norm
        // cross-encoder, profile kind 15) holds no pool; the host sizes its pool block before any
        // load, so it is answered the nominal half-precision block of its rows, as the CPU answers
        // its encoders (`encoder_sizing::kv`). Only the post-norm block's own geometry is answered (as many key heads as
        // query heads, the heads filling the width): a rotary-less decoder with grouped heads is still refused.
        Err(_)
            if shape.rotary_dim == 0
                && shape.recurrence.is_none()
                && shape.moe.is_none()
                && shape.kv_elements > 0
                && shape.kv_heads == shape.query_heads
                && shape.kv_heads * shape.head_dim == shape.kv_elements
                && shape.kv_elements == shape.hidden
                && key_encoding == Kv::ENCODING_FP16
                && value_encoding == Kv::ENCODING_FP16 =>
        {
            let block = KV_BLOCK_POSITIONS as u64 * CacheRow::Half.bytes(shape.kv_elements) as u64;
            return Ok(KvBlockBytesRepr {
                struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
                key_encoding,
                value_encoding,
                block_positions: KV_BLOCK_POSITIONS as u64,
                cache_layers: shape.layers as u64,
                key_bytes_per_block: block,
                value_bytes_per_block: block,
                key_slack_bytes: 0,
                value_slack_bytes: 0,
                most_pool_bytes: 0,
            });
        }
        Err(refusal) => return Err(refusal),
    };
    let (cache_layers, slack_rows, mixed) = match engine {
        ShapeEngine::Mixed(recurrence) => (
            shape.layers / recurrence.full_attention_interval,
            crate::kernels::schedule::CACHE_SLACK_ROWS,
            true,
        ),
        ShapeEngine::Dense => (shape.layers, crate::kernels::chunk::CACHE_SLACK_ROWS, false),
        // every layer attends, over the attention-only schedule's cache and its slack; its one
        // reader is half precision, so every narrow pair is refused below as for dense `qwen3`
        ShapeEngine::Routed(_) => (
            shape.layers,
            crate::kernels::schedule::CACHE_SLACK_ROWS,
            true,
        ),
    };
    let (key_row, value_row) = match (key_encoding, value_encoding) {
        (Kv::ENCODING_FP16, Kv::ENCODING_FP16) => (CacheRow::Half, CacheRow::Half),
        (Kv::ENCODING_INT4, Kv::ENCODING_FP16) if !mixed => (CacheRow::Int4Keys, CacheRow::Half),
        // The attention-only schedule has one reader, over half precision (`ScheduleEngine::cut`).
        (Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3) if shape.recurrence.is_some() || !mixed => {
            (CacheRow::Int4Keys, CacheRow::Fp8Values)
        }
        // The hybrid engine's FP8 prototype (TF-P02-095 S14): both rows E4M3 under a scale a
        // position and key head of 256, for the shapes its programs are written for alone (the
        // cut refuses every other).
        (Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3)
            if shape.recurrence.is_some() && crate::kernels::schedule::fp8_cache_admits(&shape) =>
        {
            (CacheRow::Fp8Scaled, CacheRow::Fp8Scaled)
        }
        // The dense engine's FP8 cache (ADR-0050 amendment of 2026-11-27): scaled keys by heads
        // of 128 beside plain value codes, each stream in blocks of its own bytes.
        (Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3) if dense_fp8_cache_runs(&shape) => {
            crate::kernels::catalogue::CacheStreams::FP8.dense_rows()
        }
        _ => {
            return Err(unanswered(format!(
                "no reader of this backend reads keys encoded {key_encoding} beside values \
                 encoded {value_encoding} in this model's engine"
            )));
        }
    };
    // **The sparse attention's key row** (ADR-0068 §9): a routed stream whose attention carries an indexer keeps a row
    // of block keys past each key block's sixteen positions, in half precision only
    let key_row = match shape.stream.as_ref() {
        Some(stream) if stream.index_heads > 0 && key_row == CacheRow::Half => {
            CacheRow::HalfIndexed
        }
        Some(stream) if stream.index_heads > 0 => {
            return Err(unanswered(
                "the sparse attention's cache is half precision: its key blocks carry a row of block keys",
            ));
        }
        _ => key_row,
    };
    if key_row == CacheRow::Int4Keys && shape.kv_elements != KV_ELEMENTS {
        return Err(unanswered(format!(
            "the narrow cache programs are written for a row of {KV_ELEMENTS} elements, and this \
             shape's row is {}",
            shape.kv_elements
        )));
    }
    // **One card's block, every key head of it** (ABI 23): what a rank of a tensor-parallel group
    // caches — its share of the key heads, or its slice's blocks of a grid — is group 25's
    // `get_tensor_placement`, by the residency rule its cut follows ([`tensor_placement`]).
    let row = |format: CacheRow| format.bytes(shape.kv_elements) as u64;
    Ok(KvBlockBytesRepr {
        struct_size: std::mem::size_of::<KvBlockBytesRepr>(),
        key_encoding,
        value_encoding,
        block_positions: KV_BLOCK_POSITIONS as u64,
        cache_layers: cache_layers as u64,
        key_bytes_per_block: KV_BLOCK_POSITIONS as u64 * row(key_row),
        value_bytes_per_block: KV_BLOCK_POSITIONS as u64 * row(value_row),
        key_slack_bytes: slack_rows as u64 * row(key_row),
        value_slack_bytes: slack_rows as u64 * row(value_row),
        most_pool_bytes: tenta_pool_runtime::table_reach(
            tenta_pool_runtime::BlockOffset::Bits32,
            &[
                KV_BLOCK_POSITIONS as u64 * row(key_row),
                KV_BLOCK_POSITIONS as u64 * row(value_row),
            ],
            KV_BLOCK_POSITIONS as u64 * (row(key_row) + row(value_row)) * cache_layers as u64,
        ),
    })
}

/// **What every rank of a tensor group of `query.ranks` cards holds of a model of `repr` whose
/// manifest is `manifest`** (ABI 23 group 25 `get_tensor_placement`), before anything is loaded:
/// by the residency rule each rank's cut follows (`tenta_tensor_parallel::residency`, which the cut
/// refuses a split against by name: `admit_attention_residency`, `admit_shards`) over the cache the
/// query's encoding pair names and this process's diagnostics —
///
/// - the attention layout ([`tenta_tensor_parallel::residency::attention_split`]) and each rank's
///   cached key heads and sequence slices;
/// - a pool block's cost to each rank: [`kv_block_bytes`]' one-card block over the key heads the
///   rank does not cache and the slices it does not hold, rounded up (a block is linear in its key
///   heads, and a grid's rank holds one block of every `s`);
/// - each rank's weight bytes, its shards and every replicated tensor of the manifest
///   (`ShardModel::rank_weight_bytes` at the layout's cut);
/// - the exchange a rank holds: the hybrid engine's own buffers
///   ([`crate::kernels::schedule::exchange_device_bytes`]: its partial, two receive slots a sender,
///   the rank tree's sums and the split head's logits rows, in whole granules), the dense engine's
///   `residency::exchange_bytes`; and the working set a rank of the group opens
///   ([`working_set_in_mode`] at `precision` and the group's size, its runner charged).
///
/// # Errors
///
/// A manifest that does not decode or is not `manifest_hash`, a shape or schedule class neither
/// engine runs, an encoding pair no reader of this backend reads, or a group the model's units
/// cannot give every rank a share of — by name.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tensor_placement(
    repr: &ModelShapeRepr,
    (manifest_bytes, manifest_hash): (&[u8], tenta_device::plugin::repr::ContentHashRepr),
    metadata: Option<&tenta_execution_artifact::ResidentMetadata>,
    query: &tenta_device::plugin::repr::TensorPlacementQueryRepr,
    (plan, precision): (
        &[tenta_device::plugin::repr::PrecisionRoleRepr],
        &crate::kernels::precision::ModelPrecision,
    ),
    card_total: Option<u64>,
) -> AmdPluginResult<Vec<tenta_device::plugin::repr::TensorPlacementRepr>> {
    use tenta_device::plugin::repr::{KvBlockBytesRepr as Kv, TensorPlacementRepr as Rank};
    use tenta_tensor_parallel::residency::{
        AttentionInputs, AttentionSplit, ShapeFacts, ShardEngine, ShardModel, WholeAttention,
    };
    let refused = |why: String| {
        eprintln!("tenta-backend-amd tensor placement refused: {why}");
        AmdPluginRefusal::SpanRefused(why)
    };
    let manifest = tenta_execution_artifact::ExecutionManifest::decode(manifest_bytes)
        .map_err(|error| unanswered(format!("the manifest: {error}")))?;
    let address = manifest
        .content_address()
        .map_err(|error| unanswered(format!("the manifest's address: {error}")))?;
    if tenta_device::plugin::repr::ContentHashRepr::of(&address)
        .map_err(|_| AmdPluginRefusal::ArtifactHashMismatch)?
        != manifest_hash
    {
        return Err(AmdPluginRefusal::ArtifactHashMismatch);
    }
    // **A routed model is served whole on one card or as a tensor group** (ADR-0049 amendment of
    // 2026-12-07, every expert split by its width): the shape the routed engine runs, or no group
    let routed = repr.moe.shape().is_some();
    if routed {
        // (a routed stream's shape is class 5's, ADR-0068, as a tensor group of the hybrid engine as well)
        let shape = shape_of(repr)?;
        admit_shape(
            if shape.stream.is_some() {
                tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS
            } else {
                tenta_execution_artifact::MOE_SCHEDULE_CLASS
            },
            &shape,
        )?;
    }
    // **A post-norm encoder runs whole on one card** (its load refuses a group by name): no group is planned for it
    if manifest.profile.name == tenta_execution_artifact::POST_NORM_PROFILE_NAME {
        return Err(refused(
            "a post-norm encoder runs whole on one card: no span, group or weight tier".to_owned(),
        ));
    }
    let ranks = usize::try_from(query.ranks).map_err(|_| unanswered("a group past usize"))?;
    super::tensor::admit_group_cards(true, ranks, manifest.schedule_class)?;
    // **The refusals `span_tensor` makes of the same group, made here first** (S24-12a review L5):
    // a plan whose required exchange row names another group, and the dense pair's pipelined
    // prompt, so the host is told why before it plans a load the span would refuse
    if let Some(why) = super::precision::exchange_group_refusal(plan, ranks) {
        return Err(refused(why));
    }
    let engine = ShardEngine::of_schedule_class(manifest.schedule_class)
        .map_err(|error| refused(error.to_string()))?;
    let facts = ShapeFacts::of_abi(repr, engine).map_err(|error| refused(error.to_string()))?;
    // **a group that would hold its attention or cache whole on a rank is refused by name** (the owner's rule: a
    // tensor group's cache is always split), before any figure is priced for it: what keeps it whole is the cache the
    // pair names, read as each rank's cut reads it
    let inputs = AttentionInputs::of_cache(
        query.key_encoding == Kv::ENCODING_INT4,
        query.key_encoding == Kv::ENCODING_FP8_E4M3
            && query.value_encoding == Kv::ENCODING_FP8_E4M3,
    );
    if let Some(why) = tenta_tensor_parallel::residency::whole_cache_refusal(&facts, ranks, inputs)
    {
        return Err(refused(why));
    }
    // **a Gemma 4 share its engine refuses is refused here first, by the engine's rule** (the review of `463f0f7d7`), so
    // the host never plans a group a rank's cut would refuse
    if facts.layer_kinds.is_some() {
        admit_gemma4_shares(&facts, ranks).map_err(|error| refused(error.to_string()))?;
        return gemma4_tensor_placement(repr, &manifest, &facts, query, (ranks, precision.w4a8()));
    }
    // **the engine the shape reads**, not the class's: a shape of layer kinds is the dense
    // engine's whatever its schedule class names (ADR-0049 amendment of 2026-12-06)
    let engine = facts.engine;
    let block = kv_block_bytes(repr, query.key_encoding, query.value_encoding)?;
    let split = tenta_tensor_parallel::residency::attention_split(&facts, ranks, inputs);
    // **a routed stream's group splits its cache by key head, or is refused** (the owner's rule of 2026-12-11, as its
    // engine refuses it at the cut): no card holds every key head's cache
    if shape_of(repr)?.stream.is_some()
        && !matches!(
            split,
            tenta_tensor_parallel::residency::AttentionSplit::KeyHeads(_)
        )
    {
        return Err(refused(
            crate::kernels::schedule::STREAM_WHOLE_ATTENTION_REFUSAL.to_owned(),
        ));
    }
    let keys = tenta_tensor_parallel::residency::cache_key_heads(&facts, ranks, inputs);
    let slices = tenta_tensor_parallel::residency::cache_slices(&facts, ranks, inputs);
    // **A routed stream's ranks hold the arena its plan re-lays** (ABI 83): each rank's shards and replicated tensors cut
    // from the plan its resident metadata names, as the rank's engine cuts its window
    // (`kernels::schedule::shard_model`), not from the manifest's arena, which the engine re-lays as its tensors land
    let stream_plan = if shape_of(repr)?.stream.is_some() {
        let Some(metadata) = metadata else {
            return Err(refused(STREAM_GROUP_WITHOUT_METADATA.to_owned()));
        };
        Some(
            crate::kernels::plan::stream_plan(metadata)
                .map_err(|error| unanswered(error.to_string()))?,
        )
    } else {
        None
    };
    let model = match &stream_plan {
        Some(plan) => crate::kernels::schedule::shard_model(
            &plan.layers,
            &plan.shape,
            &plan.recurrence,
            plan.arena_bytes,
            plan.stream.as_deref(),
        )
        .map_err(|error| refused(error.to_string()))?,
        None => ShardModel::of_manifest(&manifest, &facts)
            .map_err(|error| refused(error.to_string()))?,
    };
    // **whether the group splits the head**, read off the plan where the placement has one (a routed stream's row-major
    // `Q8_0` head splits, so its rank holds a buffer of logits rows); elsewhere the buffer is priced as an upper bound
    let splits_head = stream_plan.as_ref().is_none_or(|plan| {
        crate::kernels::schedule::head_splits(&plan.head, plan.vocabulary, ranks)
    });
    // **The exchange a rank holds**: the hybrid engine's own buffers, as its `tensor_prepare` cuts
    // them (the memory contract's C1: what the card holds, not the 256 MiB the pair's figure had
    // "with room to spare"); the dense engine keeps the residency's figure
    let exchange = match engine {
        ShardEngine::Hybrid => {
            let word = |value: u64| {
                usize::try_from(value).map_err(|_| unanswered("a figure past this platform's word"))
            };
            // (a routed stream's rank runs its engine's own pass tensor-parallel, as its cut reads it:
            // `schedule::group_width` over `pass_tokens`)
            let shape = shape_of(repr)?;
            let widest = crate::kernels::schedule::group_width(
                precision.pass,
                shape
                    .stream
                    .is_some()
                    .then(|| pass_tokens(&shape, 0, card_total, precision.pass)),
            );
            crate::kernels::schedule::exchange_device_bytes(
                widest,
                word(repr.hidden)?,
                word(repr.vocabulary)?,
                ranks,
                CHARGE.granule(),
                splits_head,
            )
            // a routed group's slot of zeros its combine reads (ADR-0049 amendment of 2026-12-07)
            .saturating_add(if routed {
                crate::kernels::schedule::exchange_slot_bytes(widest, word(repr.hidden)?)
                    .next_multiple_of(CHARGE.granule().max(1))
            } else {
                0
            })
        }
        ShardEngine::Dense => tenta_tensor_parallel::residency::exchange_bytes(ranks)
            .map_err(|error| refused(error.to_string()))?,
    };
    // **The busiest rank's recurrent state** (TF-P02-099): a rank holds the state of the value
    // heads it walks, by the rule its cut reads off the same planes
    let working = working_set_in_mode(
        super::precision::pool_mode_of(plan),
        repr,
        query.seats,
        query.positions,
        precision,
        card_total,
        Some((ranks, model.busiest_state_heads(ranks))),
    )?;
    let (layout, whole_reason, key_groups) = match &split {
        AttentionSplit::Whole(why) => (
            Rank::LAYOUT_WHOLE,
            match why {
                WholeAttention::OneCard | WholeAttention::Shape => Rank::WHOLE_SHAPE,
                WholeAttention::NarrowCache => Rank::WHOLE_NARROW_CACHE,
                WholeAttention::Diagnostic => Rank::WHOLE_DIAGNOSTIC,
                WholeAttention::Share => Rank::WHOLE_SHARE,
                WholeAttention::GridCache => Rank::WHOLE_GRID_CACHE,
                WholeAttention::GridEngine => Rank::WHOLE_GRID_ENGINE,
                WholeAttention::GridOutput => Rank::WHOLE_GRID_OUTPUT,
                WholeAttention::GridSlices => Rank::WHOLE_GRID_SLICES,
                WholeAttention::GridMerge => Rank::WHOLE_GRID_MERGE,
            },
            1,
        ),
        AttentionSplit::KeyHeads(_) => (Rank::LAYOUT_KEY_HEADS, 0, 1),
        AttentionSplit::Grid(places) => {
            let slices = places.first().map_or(1, |place| place.slices).max(1);
            (Rank::LAYOUT_GRID, 0, places.len() / slices)
        }
    };
    let whole_block = block.key_bytes_per_block + block.value_bytes_per_block;
    // **the sparse attention's block keys are on every card** (ADR-0049 amendment of 2026-12-11): the indexer is
    // replicated, so a key block's rows of block keys are not cut with its key heads
    let block_keys = match shape_of(repr)?.stream {
        Some(stream) if stream.index_heads > 0 => {
            let row = KV_BLOCK_POSITIONS * facts.kv_heads * facts.head_dim;
            (CacheRow::HalfIndexed.bytes(row) - CacheRow::Half.bytes(row)) as u64
        }
        _ => 0,
    };
    let word = |value: usize| u32::try_from(value).map_err(|_| unanswered("a figure past u32"));
    let mut answer = Vec::with_capacity(ranks);
    for rank in 0..ranks {
        let held = keys.get(rank).copied().unwrap_or(facts.kv_heads);
        let slice = slices.get(rank).copied().unwrap_or(1).max(1);
        // the block over the key heads the rank does not cache and the slices it does not hold
        let cache_bytes_per_block = tenta_tensor_parallel::residency::rank_block_bytes(
            whole_block - block_keys,
            facts.kv_heads,
            held,
            slice,
        ) + block_keys;
        let weight_bytes = model
            .rank_weight_bytes(rank, ranks, split.cut())
            .map_err(|error| refused(error.to_string()))?;
        answer.push(Rank {
            struct_size: std::mem::size_of::<Rank>(),
            rank: word(rank)?,
            layout,
            whole_reason,
            cached_key_heads: word(held)?,
            key_groups: word(key_groups)?,
            slices: word(slice)?,
            cache_bytes_per_block,
            weight_bytes,
            exchange_bytes: exchange,
            working_allocations: working.allocations,
            working_bytes: working.bytes,
            working_budgeted: working.budgeted,
        });
    }
    Ok(answer)
}

/// **Every rank of a Gemma 4 group of `ranks` as its cut holds it** (ADR-0049 amendment of 2026-12-06,
/// `cut_gemma4_ranks`): its weights the residency's window under each layer's own cut (`AttentionCut::Layered`, the
/// bytes `gemma4_rank_window` packs), its pool block its own shape's (`gemma4_rank_shape`) over the rows its pool caches,
/// stated a row of the model's block word (rounded up: the host multiplies by the model's rows), its exchange its group
/// state on the card (`gemma4_group_state_bytes`: the partial, the receive slots and the rank tree's sums) and its
/// working set the whole program's over its own pool's lanes (`gemma4_working_set_of`: a rank's scratch and tables are
/// the model's, its row table one a lane of its pool).
/// Each layer is cut by its own kind, so the layout is stated as key-head shares of the rank's widest kind.
fn gemma4_tensor_placement(
    repr: &ModelShapeRepr,
    manifest: &tenta_execution_artifact::ExecutionManifest,
    facts: &tenta_tensor_parallel::residency::ShapeFacts,
    query: &tenta_device::plugin::repr::TensorPlacementQueryRepr,
    (ranks, fp8_prompt): (usize, bool),
) -> AmdPluginResult<Vec<tenta_device::plugin::repr::TensorPlacementRepr>> {
    use tenta_device::plugin::repr::TensorPlacementRepr as Rank;
    let refused = |why: String| AmdPluginRefusal::SpanRefused(why);
    let word = |value: usize| u32::try_from(value).map_err(|_| unanswered("a figure past u32"));
    let Some((shape, block)) =
        crate::kernels::gemma4::muse::layered_on_gemma4_road(repr).map_err(unanswered)?
    else {
        return Err(unanswered(tenta_pool_runtime::LAYOUT_OF_NO_SIZE));
    };
    let model = tenta_tensor_parallel::residency::ShardModel::of_manifest(manifest, facts)
        .map_err(|error| refused(error.to_string()))?;
    // (a group's ranks cut the half-precision cache where a rank's layers have no FP8 program, ADR-0049 amendment of
    // 2026-12-07: priced as `cut_gemma4` cuts them, the 31B's pair reading the FP8 cache; a written FP8 cache elsewhere
    // is refused by name at the cut)
    let ranks_read_codes = (0..ranks).all(|rank| {
        crate::kernels::gemma4::gemma4_rank_shape(&shape, rank, ranks)
            .is_ok_and(|own| crate::kernels::gemma4::gemma4_fp8_cache_runs(&own))
    });
    let encodings = if ranks_read_codes {
        (query.key_encoding, query.value_encoding)
    } else {
        (
            KvBlockBytesRepr::ENCODING_FP16,
            KvBlockBytesRepr::ENCODING_FP16,
        )
    };
    let whole = gemma4_block_bytes(&shape, encodings.0, encodings.1)?;
    let constants = manifest
        .tensors
        .iter()
        .filter(|tensor| tensor.span == 1)
        .map(|tensor| tensor.offset + tensor.length)
        .max()
        .unwrap_or(0);
    let figure = |value: u64| {
        usize::try_from(value).map_err(|_| unanswered("a figure past this platform's word"))
    };
    // (and its buffer of whole logits rows where the group splits the head: `gemma4_head_shares`)
    let exchange = crate::kernels::gemma4::gemma4_group_state_bytes(block.hidden as usize, ranks)
        + crate::kernels::gemma4::gemma4_head_rows_bytes(
            block.vocabulary as usize,
            crate::kernels::gemma4::gemma4_manifest_head_tile(repr, manifest),
            ranks,
        );
    // (the release's resident MXFP4 planes, by name: the FP8 prompt holds one reference byte a row of them and splits
    // every other layer plane, `Q4_0`)
    let mxfp4: std::collections::HashSet<&str> = manifest
        .tensors
        .iter()
        .filter(|tensor| {
            tensor.span == tenta_execution_artifact::COMPONENT_WEIGHTS
                && tensor.encoding == tenta_core_types::encoding_code::MXFP4_RESIDENT
        })
        .map(|tensor| tensor.name.as_str())
        .collect();
    // (and its affine planes, split in their own 128-column steps)
    let affine: std::collections::HashSet<&str> = manifest
        .tensors
        .iter()
        .filter(|tensor| {
            tensor.span == tenta_execution_artifact::COMPONENT_WEIGHTS
                && tensor.encoding == tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT
        })
        .map(|tensor| tensor.name.as_str())
        .collect();
    let resident = |name: &str| {
        use crate::kernels::gemma4::Fp8Plane;
        if mxfp4.contains(name) {
            Fp8Plane::Referenced
        } else if affine.contains(name) {
            Fp8Plane::Split(128)
        } else {
            Fp8Plane::Split(256)
        }
    };
    // (a lone prompt runs wide waves on every road its products take, never on a group cut in sequence slices)
    let waves = crate::kernels::gemma4::Gemma4Waves::of(
        &shape,
        ranks,
        crate::kernels::gemma4::muse::reads_as_muse(&block),
    );
    let mut answer = Vec::with_capacity(ranks);
    let mut widest_slices = 1;
    // **a group cut in sequence slices** (ADR-0049 amendment of 2026-12-12, the uniform cut): each card caches its key-head
    // group's heads over one slice of every block, so a block of the group's pool costs it its row over the slices
    let slices = tenta_tensor_parallel::residency::layered_slices(facts, ranks);
    for rank in 0..ranks {
        let own = crate::kernels::gemma4::gemma4_rank_shape(&shape, rank, ranks)
            .map_err(|error| refused(error.to_string()))?;
        // (a rank's pool is laid by its pool shape's rows: a sliced group's the model's, `gemma4_pool_shape`; the widest
        // kind's cut is the layout it answers)
        let pooled = crate::kernels::gemma4::gemma4_pool_shape(&shape, rank, ranks)
            .map_err(|error| refused(error.to_string()))?;
        let mine = gemma4_block_bytes(&pooled, encodings.0, encodings.1)?;
        let widest = crate::kernels::gemma4::gemma4_widest_place(&shape, rank, ranks)
            .map_err(|error| refused(error.to_string()))?;
        widest_slices = widest.slices;
        // (the whole program's scratch and tables, its row table a lane of the rank's own pool, and the FP8 prompt
        // products' buffers over the rank's planes where the plan names them)
        let fp8 = if fp8_prompt {
            crate::kernels::gemma4::gemma4_rank_fp8_prompt_bytes(
                &block,
                &shape,
                (rank, ranks),
                &resident,
            )
            .map_err(|error| refused(error.to_string()))?
        } else {
            Vec::new()
        };
        let working = crate::kernels::gemma4::gemma4_working_set_of(
            &block,
            &pooled,
            constants,
            (figure(query.seats)?, figure(query.positions)?),
            waves,
            &fp8,
            (
                crate::kernels::gemma4::gemma4_rank_spread_bytes(&block, &shape, rank, ranks)
                    .map_err(|error| refused(error.to_string()))?,
                crate::kernels::gemma4::gemma4_rank_table(&shape, rank, ranks)
                    .map_err(|error| refused(error.to_string()))?,
            ),
        )
        .map_err(|error| unanswered(error.to_string()))?;
        // the rank's bytes a block over every row it caches, a row of the model's word
        let cache_bytes_per_block = ((mine.key_bytes_per_block + mine.value_bytes_per_block)
            * mine.cache_layers)
            .div_ceil(whole.cache_layers.max(1))
            .div_ceil(slices as u64);
        let weight_bytes = model
            .rank_weight_bytes(
                rank,
                ranks,
                tenta_tensor_parallel::residency::AttentionCut::Layered,
            )
            .map_err(|error| refused(error.to_string()))?;
        answer.push(Rank {
            struct_size: std::mem::size_of::<Rank>(),
            rank: word(rank)?,
            layout: if widest.sliced() {
                Rank::LAYOUT_GRID
            } else {
                Rank::LAYOUT_KEY_HEADS
            },
            whole_reason: 0,
            cached_key_heads: word(own.kv_heads)?,
            key_groups: if widest.sliced() {
                word(ranks / widest.slices)?
            } else {
                1
            },
            slices: word(widest.slices)?,
            cache_bytes_per_block,
            weight_bytes,
            exchange_bytes: exchange,
            working_allocations: working.allocations,
            working_bytes: working.bytes,
            working_budgeted: working.budgeted,
        });
    }
    // **The ranks' key heads add up to the widest kind's** (the host's rule, `admit_tensor_placement`): no rank caches a
    // key head another of its slice holds, a sliced group's key-head groups each holding it over their slices
    let cached: u64 = answer
        .iter()
        .map(|rank| u64::from(rank.cached_key_heads))
        .sum::<u64>()
        / widest_slices.max(1) as u64;
    if cached != repr.kv_heads {
        return Err(refused(format!(
            "a Gemma 4 group of {ranks} caches {cached} key heads of the widest kind over its ranks, not the shape's {} \
             in shares",
            repr.kv_heads
        )));
    }
    Ok(answer)
}

/// **Every rank's heads of a Gemma 4 group of `ranks`, by the rule its engine cuts them by**
/// (`crate::kernels::gemma4::rank_heads_of`, over the facts the placement read off the wire): a group cut in sequence
/// slices of no power of two or past one merge (every three-card group), a share that splits a key head's group over
/// several key heads (`RANK_UNALIGNED_REFUSED`) or a layer the rule keeps whole is refused by the engine's own sentence.
fn admit_gemma4_shares(
    facts: &tenta_tensor_parallel::residency::ShapeFacts,
    ranks: usize,
) -> std::io::Result<()> {
    for rank in 0..ranks {
        crate::kernels::gemma4::rank_heads_of(facts, rank, ranks)?;
    }
    Ok(())
}

/// **The working set the engine that runs `shape` opens, for `seats` seats over `positions`
/// positions** — every device allocation its runner and its constructor make beside the weights and
/// the cache, from the byte lists those allocations are cut from, on a card whose memory totals
/// `card_total` bytes.
///
/// **The mixed engine's pass is the one its cut reads** ([`pass_tokens`], over the same window and the
/// same card total): one chunk for a causal model, and for a bidirectional encoder the window's
/// power of two up to [`crate::kernels::schedule::ENCODE_PASS_CAP`] (TF-P02-079, Nemotron long
/// inputs). `chunk_tokens` is the host's prompt pass, which a bidirectional encoder never receives.
///
/// Counted as the placement ledger counts an allocation (rounded up to the page), and as the driver
/// charges a budget for one (rounded up to the granule), the runner's code, argument arenas and
/// queue buffers in both: they are this engine's, on the card, in the ledger's `working`, and
/// allocated after every reading the host plans by.
///
/// # Errors
///
/// A chunk this backend does not cut — a power of two from 256 to 8192 — a shape neither engine
/// runs, or a figure that does not fit sixty-four bits.
pub(crate) fn working_set(
    repr: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    card_total: Option<u64>,
) -> AmdPluginResult<WorkingSetRepr> {
    // **ABI 14 names a pass and no plan**: the native path at the pass asked
    // for — a pass this backend cuts (ABI 22 lets each model's plan name its own).
    let mut precision = crate::kernels::precision::ModelPrecision::native()
        .map_err(|error| unanswered(error.to_string()))?;
    let asked = usize::try_from(chunk_tokens).unwrap_or(usize::MAX);
    if !crate::kernels::working::is_pass(asked) {
        return Err(unanswered(format!(
            "this backend cuts prefill chunks of powers of two from {} to {} positions and answers \
             for no other chunk; {chunk_tokens} was asked for",
            crate::kernels::working::CHUNK_TOKENS,
            crate::kernels::working::PASS_LIMIT,
        )));
    }
    precision.pass = asked;
    working_set_under(repr, seats, positions, &precision, card_total)
}

/// **ABI 22's `plan_working_set_bytes`**: [`working_set`] for a model whose plan resolved to
/// `precision` — its pass, and the FP8 cache's partials where its cache is FP8.
pub(crate) fn working_set_under(
    repr: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    precision: &crate::kernels::precision::ModelPrecision,
    card_total: Option<u64>,
) -> AmdPluginResult<WorkingSetRepr> {
    working_set_in_group(repr, seats, positions, precision, card_total, None)
}

/// **[`working_set_under`] for a rank of a tensor group of `ranks` cards** (ADR-0049 S24-7): the
/// FP8 cache's partials are cut at the query heads the busiest card attends — its share of the key
/// heads where the group's cut splits them, every head where it stays whole (five to eight cards of
/// Qwen 3.8) — and a grid's records and gate rows are counted. `None` is one card's figure, the
/// placement words' (groups 18 and 24); group 25's `get_tensor_placement` and the emulated reserve
/// ask with the group's size (ABI 23), and with the value heads of the recurrent state its busiest
/// rank holds (TF-P02-099, `ShardModel::busiest_state_heads`; `None` every head), which its
/// state and verify shadow are cut for.
pub(crate) fn working_set_in_group(
    repr: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    precision: &crate::kernels::precision::ModelPrecision,
    card_total: Option<u64>,
    group: Option<(usize, Option<usize>)>,
) -> AmdPluginResult<WorkingSetRepr> {
    working_set_in_mode(
        PoolMode::Seats,
        repr,
        seats,
        positions,
        precision,
        card_total,
        group,
    )
}

/// [`working_set_in_group`] under `mode`: a whole model's, on one card or a group's rank.
#[allow(clippy::too_many_arguments)]
pub(crate) fn working_set_in_mode(
    mode: PoolMode,
    repr: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    precision: &crate::kernels::precision::ModelPrecision,
    card_total: Option<u64>,
    group: Option<(usize, Option<usize>)>,
) -> AmdPluginResult<WorkingSetRepr> {
    card_working_set(
        mode, repr, seats, positions, precision, card_total, group, None, false,
    )
}

/// **A stage of a span by layers a working set is answered for** (ABI 56 `plan_stage_working_set`):
/// its layers, and whether its card receives the stage before it's peer seam (every stage past the
/// first, [`crate::kernels::stage::LinkLease`]: `LINK_SLOTS` slots of the stages' seam in the
/// receiving card's memory).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StageAsk {
    pub(crate) layers: std::ops::Range<usize>,
    pub(crate) receives_seam: bool,
}

/// **What one card holds beside its weights and its cache** for a whole model (`stage` `None`),
/// a group's rank (`group`), or one stage of a span by layers (`stage`): its own recurrent layers'
/// buffers, no transfer banks (a span moves no prefix image), and the peer seam its card receives
/// counted as exchange. `disk_tier` is whether the plan names a key/value disk tier (role 21): a load that names one
/// cuts no prompt pass at a layer's end and holds no region for it ([`crate::kernels::schedule::cut_working_bytes`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn card_working_set(
    mode: PoolMode,
    repr: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    precision: &crate::kernels::precision::ModelPrecision,
    card_total: Option<u64>,
    group: Option<(usize, Option<usize>)>,
    stage: Option<&StageAsk>,
    disk_tier: bool,
) -> AmdPluginResult<WorkingSetRepr> {
    use tenta_pool_runtime::Pricing as _;
    AmdPricing.working_set(
        repr,
        &CardQuery {
            mode,
            seats,
            positions,
            precision: *precision,
            card_total,
            group,
            stage: stage.cloned(),
            disk_tier,
        },
    )
}

/// **[`card_working_set`]'s allocations, by part** ([`AmdPricing`]'s `parts`), before the shared model prices them.
#[allow(clippy::too_many_arguments)]
fn card_working_parts(
    mode: PoolMode,
    repr: &ModelShapeRepr,
    seats: u64,
    positions: u64,
    precision: &crate::kernels::precision::ModelPrecision,
    card_total: Option<u64>,
    group: Option<(usize, Option<usize>)>,
    stage: Option<&StageAsk>,
    disk_tier: bool,
) -> AmdPluginResult<tenta_pool_runtime::WorkingParts> {
    // **Under one budget every step buffer is cut for the widest step a host makes**
    // (`ONE_BUDGET_STEP_SEATS`, whatever the id bound: ABI 50 lets only the id-bound tables grow with
    // the ids) and holds no state record or shadow (records of `P`). It was priced at `PASS_SEATS`
    // rows while the cut cut the id bound's, twice the cut's at the server's 128 ids (2026-11-16,
    // the memory contract's C6). The dense engine's figures do not move with the ids.
    let pooled = mode == PoolMode::OneBudget;
    let ranks = group.map(|(ranks, _)| ranks);
    let state_heads = group.and_then(|(_, heads)| heads);
    let chunk = precision.pass;
    let shape = shape_of(repr)?;
    let word = |value: u64| {
        usize::try_from(value).map_err(|_| unanswered("a figure past this platform's word"))
    };
    let (seats, positions) = (word(seats)?, word(positions)?);
    // the ids the schedule's step buffers are cut for
    let row_seats = crate::kernels::schedule::step_seats(mode, seats);
    let kind = engine_of(&shape)?;
    // **A routed-stream model is whole on one card or a tensor group in one process** (ADR-0068 beside ADR-0049): no
    // stage of a span by layers is priced
    if shape.stream.is_some() && stage.is_some() {
        return Err(unanswered(STREAM_SPAN_REFUSAL));
    }
    // **A stage's own recurrent layers** (ABI 56): the per-layer state, window and saved-input
    // buffers it cuts for them alone
    let recurrent_here = stage.map(|ask| {
        ask.layers
            .clone()
            .filter(|index| {
                !matches!(
                    shape.kind_of(*index),
                    tenta_core_types::LayerKind::FullAttention
                )
            })
            .count()
    });
    // **A text engine whose prefixes move to the host tiers holds its card's transfer banks** (ABI
    // 28 group 30): host memory, kept from the card's first transfer for the engine's life. Only
    // where the model moves an image at all (A0's review L5): the dense engine of a model whose
    // seats rewind and that is no rank of a group, and the mixed engine of a recurrent model (its
    // snapshots); a mixed engine whose seats rewind (an encoder, an attention-only schedule) and the
    // routed engine move none
    let transfers = stage.is_none() && transfers_images(&kind, shape.rewinds(), ranks.is_some());
    let (runner, engine, tables) = match kind {
        ShapeEngine::Mixed(recurrence) => {
            let pass = pass_tokens(&shape, positions, card_total, chunk);
            let tables = ScheduleEngine::working_tables(
                &shape,
                &recurrence,
                row_seats,
                shape.vocabulary,
                mixed_vector_elements(&shape, &recurrence),
                pass,
                chunk,
                state_heads,
                recurrent_here,
            );
            let mut engine = if pooled {
                ScheduleEngine::working_allocations_pooled(
                    &shape,
                    &recurrence,
                    row_seats,
                    shape.vocabulary,
                    mixed_vector_elements(&shape, &recurrence),
                    pass,
                    chunk,
                    state_heads,
                    recurrent_here,
                )
            } else {
                ScheduleEngine::working_allocations(
                    &shape,
                    &recurrence,
                    row_seats,
                    shape.vocabulary,
                    mixed_vector_elements(&shape, &recurrence),
                    pass,
                    chunk,
                    state_heads,
                    recurrent_here,
                )
            };
            // **A routed-stream model's routed block and stream** (ADR-0068), cut after every other buffer
            if let (Some(moe), Some(_)) = (&shape.moe, &shape.stream) {
                let rows = routed_rows(pass, row_seats, true);
                engine.extend(routed_working_bytes(moe, shape.hidden, rows));
                engine.extend(crate::kernels::schedule::stream_working_bytes(
                    &shape,
                    crate::kernels::schedule::stream_rows(pass, row_seats),
                    positions,
                ));
            }
            // **the regions a cut prompt pass keeps** (ABI 80), only for a load that can cut, by the predicate the
            // engine's `finish` cuts them by
            engine.extend(crate::kernels::schedule::cut_working_bytes(
                &shape,
                (pass, crate::kernels::schedule::stream_rows(pass, row_seats)),
                positions,
                crate::kernels::schedule::CutLoad {
                    every_layer: stage.is_none(),
                    group: group.is_some(),
                    grid: match ranks {
                        Some(ranks) => {
                            crate::kernels::schedule::group_is_grid(&shape, precision.cache, ranks)
                                .map_err(|error| unanswered(error.to_string()))?
                        }
                        None => false,
                    },
                    fp8_cache: fp8_cache_selected(&shape, precision.cache),
                    disk_tier,
                },
            ));
            // **A grid card's records and gate rows** (ADR-0049 S24-8), cut once by the engine's
            // `finish` at these figures, where the group's size is known: the busiest rank's
            if let Some(ranks) = ranks {
                engine.extend(
                    crate::kernels::schedule::grid_working_bytes(
                        &shape,
                        &recurrence,
                        row_seats,
                        pass,
                        precision.cache,
                        ranks,
                    )
                    .map_err(|error| unanswered(error.to_string()))?,
                );
            }
            // **The FP8 cache prototype's attention partials** (TF-P02-095 S14, default off), cut
            // once by the engine's `finish` at these figures.
            if fp8_cache_selected(&shape, precision.cache) {
                // the query heads the busiest card attends: the group's own share where its size
                // is known, the pair's under the placement words
                let heads = match ranks {
                    Some(ranks) => {
                        let split = crate::kernels::schedule::tensor_cache_split(
                            &shape,
                            crate::kernels::schedule::AttentionForm::CAUSAL,
                            precision.cache,
                            ranks,
                        )
                        .map_err(|error| unanswered(error.to_string()))?;
                        let held = (0..ranks)
                            .map(|rank| {
                                crate::kernels::group::TensorRank::new(rank, ranks).and_then(
                                    |group| {
                                        crate::kernels::schedule::cached_key_heads(
                                            &shape,
                                            Some(group),
                                            split,
                                        )
                                    },
                                )
                            })
                            .collect::<std::io::Result<Vec<usize>>>()
                            .map_err(|error| unanswered(error.to_string()))?;
                        held.into_iter().max().unwrap_or(shape.kv_heads)
                            * (shape.query_heads / shape.kv_heads.max(1))
                    }
                    None => shape.query_heads,
                };
                engine.extend(
                    crate::kernels::schedule::fp8_partials_bytes_of_heads(
                        &shape,
                        &recurrence,
                        row_seats,
                        crate::kernels::schedule::cache_positions_of(positions, chunk),
                        pass,
                        heads,
                        // an FP8 prompt attends through the flash program and reads none (S23)
                        crate::kernels::schedule::fp8_flash_prompts(&shape, precision.w4a8()),
                    )
                    .device(),
                );
            }
            // **The W4A8 activations' buffers** (TF-P02-104): the FP8 prompt mode's and the
            // `decode-activation` FP8 option's E4M3 tiles, scales and plane references, cut with the
            // engine where its plan names them
            engine.extend(crate::kernels::schedule::w4a8_working_bytes(
                &shape,
                pass,
                precision.w4a8(),
                precision.decode_fp8(),
                ranks,
            ));
            // the mixed engine's runner holds a second argument lane, for a chained greedy step
            // behind the one in flight (ABI 44 group 41)
            let mut runner = DispatchRunner::device_allocations(DispatchRunner::kernarg_kind());
            runner.extend(DispatchRunner::chain_lane_allocations(
                DispatchRunner::kernarg_kind(),
            ));
            (runner, engine, tables)
        }
        ShapeEngine::Routed(moe) => {
            // a rank of a tensor group holds the whole engine's working set over its share of the
            // experts (ADR-0049 amendment of 2026-12-07); a stage of a span by layers none
            if stage.is_some() {
                return Err(unanswered(ROUTED_SPAN_REFUSAL));
            }
            let pass = pass_tokens(&shape, positions, card_total, chunk);
            let mut engine = ScheduleEngine::working_allocations(
                &shape,
                &NO_RECURRENCE,
                row_seats,
                shape.vocabulary,
                routed_vector_elements(&shape, &moe),
                pass,
                chunk,
                None,
                None,
            );
            engine.extend(routed_working_bytes(
                &moe,
                shape.hidden,
                routed_rows(pass, row_seats, shape.stream.is_some()),
            ));
            let tables = ScheduleEngine::working_tables(
                &shape,
                &NO_RECURRENCE,
                row_seats,
                shape.vocabulary,
                routed_vector_elements(&shape, &moe),
                pass,
                chunk,
                None,
                None,
            );
            // the routed engine's runner holds a second argument lane too, for a chained greedy
            // step behind the one in flight (ABI 44 group 41), its decode records one area a lane
            let mut runner = DispatchRunner::device_allocations(DispatchRunner::kernarg_kind());
            runner.extend(DispatchRunner::chain_lane_allocations(
                DispatchRunner::kernarg_kind(),
            ));
            (runner, engine, tables)
        }
        ShapeEngine::Dense => {
            let geometry =
                dense_geometry(seats, positions).map_err(|error| unanswered(error.to_string()))?;
            // a model whole on its card holds a second argument lane, for a chained greedy step
            // behind the one in flight (ABI 44 group 41)
            let mut runner = DispatchRunner::device_allocations(DispatchRunner::kernarg_kind());
            if stage.is_none() && ranks.is_none() {
                runner.extend(DispatchRunner::chain_lane_allocations(
                    DispatchRunner::kernarg_kind(),
                ));
            }
            (
                runner,
                DenseWorkingBytes::of(shape.feed_forward, shape.query_heads, &geometry, seats)
                    .map_err(|error| unanswered(error.to_string()))?
                    .device(),
                Vec::new(),
            )
        }
    };
    let mut parts = parts_of(&runner, &engine, &tables)?;
    if transfers {
        parts.host_held = crate::kernels::transfer::TRANSFER_STAGING_BYTES;
    }
    // **A stage's seam** (ABI 56): every stage's port holds one slot of the stages' rows in host
    // memory (`StagePort::open`, its `host_held_bytes`), and a receiving stage's card the link's
    // `LINK_SLOTS` slots of it (`LinkLease::open`, one allocation, in its `exchange_bytes`). A link
    // is pooled across models (`IDLE_LINKS`): a load may take an idle one larger than this prices,
    // and then holds that link's bytes, not these.
    if let Some(ask) = stage {
        let slot = match kind {
            // the residual of one pass and a part for each drafter capture a stage may hand over
            ShapeEngine::Mixed(_) => {
                let pass = pass_tokens(&shape, positions, card_total, chunk);
                (1 + crate::kernels::stage::SHIPPED_CAPTURES)
                    * crate::kernels::stage::grains(pass * shape.hidden * 4)
            }
            // the residual of a whole chunk
            ShapeEngine::Dense => {
                crate::kernels::stage::grains(crate::kernels::working::CHUNK_TOKENS * HIDDEN * 4)
            }
            ShapeEngine::Routed(_) => return Err(unanswered(ROUTED_SPAN_REFUSAL)),
        };
        parts.host_held += (slot as u64).next_multiple_of(CHARGE.page());
        if ask.receives_seam {
            // one allocation of the link's slots, priced as exchange
            parts.exchange.push(
                (crate::kernels::stage::grains(slot) * crate::plugin::pipeline::LINK_SLOTS) as u64,
            );
        }
    }
    Ok(parts)
}

/// **Whether a model of this engine moves prefix transfer images** (ABI 28 group 30, as
/// `LoadedModel::transfer_layout` answers one): the dense engine of a model whose seats rewind that
/// is no rank of a tensor group, and the mixed engine of a recurrent model. The rest hold no banks.
fn transfers_images(kind: &ShapeEngine, rewinds: bool, rank: bool) -> bool {
    match kind {
        ShapeEngine::Dense => rewinds && !rank,
        ShapeEngine::Mixed(_) => !rewinds,
        ShapeEngine::Routed(_) => false,
    }
}

#[cfg(test)]
mod transfer_banks_tests {
    use super::*;

    /// **The banks are charged only where a model moves images** (A0's review L5): a dense model
    /// that rewinds on one card and a recurrent mixed model (one card or a rank) hold them; a dense
    /// rank, a dense model that cannot rewind, a mixed model whose seats rewind (an encoder) and the
    /// routed engine hold none.
    ///
    /// **Mutation.** Answer `true` for the mixed engine whatever it rewinds: an encoder is charged
    /// 128 MiB it never holds, and this fails.
    #[test]
    fn the_banks_are_charged_only_where_a_model_moves_images() {
        let mixed = ShapeEngine::Mixed(NO_RECURRENCE);
        assert!(transfers_images(&ShapeEngine::Dense, true, false));
        assert!(!transfers_images(&ShapeEngine::Dense, true, true));
        assert!(!transfers_images(&ShapeEngine::Dense, false, false));
        assert!(transfers_images(&mixed, false, false));
        assert!(transfers_images(&mixed, false, true));
        assert!(!transfers_images(&mixed, true, false));
    }
}

/// **Whether a model of `shape` holding `cache` holds the hybrid engine's FP8 cache prototype**:
/// its plan (or a developer variable) names it, as the engine reads it, and its programs are
/// written for the shape.
pub(crate) fn fp8_cache_selected(
    shape: &ModelShape,
    cache: crate::kernels::catalogue::CacheStreams,
) -> bool {
    shape.recurrence.is_some()
        && crate::kernels::schedule::fp8_cache_admits(shape)
        && cache.fp8_keys
}

/// **The largest streaming unit a model of this shape can have on this backend** (ADR-0040): one
/// layer, every one of its matrices at the widest resident encoding the engine that runs the shape
/// admits, with the row padding and the alignment gap the mixed recipe adds.
///
/// The shape carries no encodings — the same shape is a `Q4_K_M` file and an NVFP4 one — so the
/// answer is a bound over every file the engine runs: the dense engine's matrices are row-major
/// `Q4_K` or `Q6_K` (ADR-0016's codes 3 and 4) and are bounded at `Q6_K`, 210 bytes a 256-element
/// block, with a 256-byte gap a plane; the mixed engine's are codes 5 to 8 and are bounded at code 6, the resident `Q8_0` step
/// of 272 bytes, with rows padded to 256 and a 256-byte gap after each plane. A full-attention
/// layer's query carries its output gate (twice the heads' rows); a recurrent layer's projections
/// are the recurrence's own. The largest of a layer of either kind, plus its feed-forward.
///
/// A layer larger than this is refused where the load cuts its slots, by name; nothing is
/// truncated.
pub(crate) fn streaming_unit_bound(shape: &ModelShape) -> AmdPluginResult<u64> {
    let overflow = || unanswered("a streaming unit past sixty-four bits");
    let bytes = |rows: usize, columns: usize, block: u64, pad_rows: usize| -> Option<u64> {
        let rows = rows.div_ceil(pad_rows).checked_mul(pad_rows)?;
        let elements = u64::try_from(rows.checked_mul(columns)?).ok()?;
        elements.div_ceil(256).checked_mul(block)
    };
    let (h, ff) = (shape.hidden, shape.feed_forward);
    match engine_of(shape)? {
        ShapeEngine::Dense => {
            let q6 = GEMM_Q6_BLOCK_BYTES as u64;
            let kv = shape.kv_elements;
            // A 256-byte gap a plane is allowed for, as the mixed recipe's: the dense recipe packs
            // its planes exactly (ADR-0016), and the bound need not rely on it.
            let plane = |rows: usize, columns: usize| {
                bytes(rows, columns, q6, 1).and_then(|bytes| bytes.checked_add(256))
            };
            [
                plane(h, h),
                plane(kv, h),
                plane(kv, h),
                plane(h, h),
                plane(ff, h),
                plane(ff, h),
                plane(h, ff),
            ]
            .into_iter()
            .try_fold(0_u64, |sum, plane| sum.checked_add(plane?))
            .ok_or_else(overflow)
        }
        // **A routed layer** (ADR-0016 amendment of 2026-11-05, kind 11): its four attention
        // planes and its three expert tensors of `expert_count` planes laid end to end, every
        // matrix `Q4_K` (144 bytes a block, rows padded to 256) or `Q6_K` (210, rows padded to
        // 128), so bounded at 210 bytes over rows padded to 256, with a 256-byte gap a tensor (the
        // constructor's cursor; an expert tensor's planes have none between them). The router and
        // the norms are constants and are not streamed.
        ShapeEngine::Routed(moe) => {
            let q6 = GEMM_Q6_BLOCK_BYTES as u64;
            let tensor = |planes: usize, rows: usize, columns: usize| {
                bytes(rows, columns, q6, 256)
                    .and_then(|plane| plane.checked_mul(planes as u64))
                    .and_then(|bytes| bytes.checked_add(256))
            };
            let attention = shape.query_heads * shape.head_dim;
            let width = moe.expert_width;
            [
                tensor(1, attention, h),
                tensor(1, shape.kv_elements, h),
                tensor(1, shape.kv_elements, h),
                tensor(1, h, attention),
                tensor(moe.expert_count, width, h),
                tensor(moe.expert_count, width, h),
                tensor(moe.expert_count, h, width),
            ]
            .into_iter()
            .try_fold(0_u64, |sum, tensor| sum.checked_add(tensor?))
            .ok_or_else(overflow)
        }
        // The attention-only schedule's matrices are `Q5_K` and `Q6_K` (176 and 210 bytes a
        // block), inside the same `Q8_0` bound, and its recurrent planes are empty.
        ShapeEngine::Mixed(recurrence) => {
            let q8 = (Q8_BLOCK * Q8_BLOCKS_PER_STEP) as u64;
            let plane = |rows: usize, columns: usize| {
                bytes(rows, columns, q8, 256).and_then(|bytes| bytes.checked_add(256))
            };
            let attention = shape.query_heads * shape.head_dim;
            let kv = shape.kv_heads * shape.head_dim;
            let value = recurrence.value_heads * recurrence.state;
            let key = recurrence.key_heads * recurrence.state;
            let sum = |planes: &[Option<u64>]| {
                planes
                    .iter()
                    .try_fold(0_u64, |sum, plane| sum.checked_add((*plane)?))
            };
            let full = sum(&[
                plane(2 * attention, h),
                plane(kv, h),
                plane(kv, h),
                plane(h, attention),
            ]);
            let recurrent = sum(&[
                plane(2 * key + value, h),
                plane(value, h),
                plane(recurrence.value_heads, h),
                plane(recurrence.value_heads, h),
                plane(h, value),
            ]);
            let feed = sum(&[plane(ff, h), plane(ff, h), plane(h, ff)]);
            match (full, recurrent, feed) {
                (Some(full), Some(recurrent), Some(feed)) => {
                    full.max(recurrent).checked_add(feed).ok_or_else(overflow)
                }
                _ => Err(overflow()),
            }
        }
    }
}

/// **One slot's bytes and the window's charge, for a model shape** (ADR-0040): the one arithmetic
/// the group-19 report and a load's own decision both read, so the window a host charged and the
/// window a load subtracts from its host ceiling are one figure.
///
/// **The charge is the slots and the buffer a unit is read into**: a streamed layer is read from
/// the spill file into one bounce buffer as wide as the widest streamed layer, and verified and
/// copied from there into its slot. That buffer is host memory as much as the slots are, and a
/// layer is never wider than a slot, so the window charges it as one more slot.
pub(crate) fn window_of(shape: &ModelShape) -> AmdPluginResult<(u64, u64)> {
    let unit_bytes = streaming_unit_bound(shape)?;
    let granule = CHARGE.granule();
    let window_bytes = unit_bytes
        .div_ceil(granule)
        .checked_mul(granule)
        .and_then(|slot| slot.checked_mul(STAGING_SLOTS as u64 + 1))
        .ok_or_else(|| unanswered("a streaming window past sixty-four bits"))?;
    Ok((unit_bytes, window_bytes))
}

/// **What a window of `slots` staging slots costs for a model shape** (ADR-0040): the unit bound
/// [`streaming_unit_bound`] answers, each slot charged at [`CHARGE`]'s granule, and `resident_bytes`
/// — the manifest's tail, which the caller read with
/// [`crate::plugin::resident::resident_bytes_of_manifest`]. This backend stages through
/// [`STAGING_SLOTS`] slots and answers for no other count, as it answers the working set for the
/// chunk it cuts and no other.
pub(crate) fn streaming_window(
    repr: &ModelShapeRepr,
    slots: u64,
    resident_bytes: u64,
) -> AmdPluginResult<StreamingWindowRepr> {
    if slots != STAGING_SLOTS as u64 {
        return Err(unanswered(format!(
            "this backend stages streamed layers through {STAGING_SLOTS} slots and answers for no \
             other window; {slots} was asked for"
        )));
    }
    let (unit_bytes, window_bytes) = window_of(&shape_of(repr)?)?;
    Ok(StreamingWindowRepr {
        struct_size: std::mem::size_of::<StreamingWindowRepr>(),
        slots,
        unit_bytes,
        window_bytes,
        units: repr.layers,
        resident_bytes,
    })
}

/// **A runner's and an engine's device allocations, by the part ABI 51 names each under** (the memory contract's C6,
/// priced by the shared model, ADR-0069 step 7: [`tenta_pool_runtime::price`] under [`amd_charge`]).
///
/// **`budgeted` charges the runner's code, argument arenas and queue buffers in every pool kind**,
/// each in whole granules as the driver charges them: the runner is allocated at the load, after
/// every reading the host plans by, on one card and on every card of a span or a group. A rank's
/// charge missed the runner's 40,599,552 bytes a card until 2026-11-16, and a dense span's count road
/// its 30,674,944 bytes on every stage's card until 2026-11-17 (Bielik 7B on `--devices 0,1` refused
/// once loaded, its second card 14,260,634 bytes over its ceiling).
///
/// The parts: `code` is the runner's, `tables` the engine's vector table, counters and row tables
/// ([`ScheduleEngine::working_tables`]), priced as code; every other engine buffer is `pass_scratch`; the
/// engine records no graph and a rank's exchange is answered beside the working set (group 25's
/// `exchange_bytes`). **Every table is its own allocation among the engine's** (the coordinator's condition of
/// 2026-11-22): the engine's list less its tables, entry by entry ([`tenta_pool_runtime::without`]), so the
/// scratch is the engine's own buffers and the answer the one the charged difference gave.
fn parts_of(
    runner: &[u64],
    engine: &[u64],
    tables: &[u64],
) -> AmdPluginResult<tenta_pool_runtime::WorkingParts> {
    Ok(tenta_pool_runtime::WorkingParts {
        code: runner.to_vec(),
        tables: tables.to_vec(),
        pass_scratch: tenta_pool_runtime::without(engine, tables)
            .ok_or_else(|| unanswered("tables that are not the engine's buffers"))?,
        ..tenta_pool_runtime::WorkingParts::default()
    })
}

/// **How the card counts and charges one allocation** ([`CHARGE`]): to the page as the ledger records it, then to
/// the granule as the driver charges it.
pub(crate) const fn amd_charge() -> tenta_pool_runtime::AllocationCharge {
    tenta_pool_runtime::AllocationCharge {
        page: CHARGE.page(),
        granule: CHARGE.granule(),
    }
}

/// [`parts_of`] priced under [`amd_charge`] (the tests' road to one list's answer).
#[cfg(test)]
fn counted(runner: &[u64], engine: &[u64], tables: &[u64]) -> AmdPluginResult<WorkingSetRepr> {
    Ok(tenta_pool_runtime::price(
        &parts_of(runner, engine, tables)?,
        amd_charge(),
    )?)
}

impl From<tenta_pool_runtime::PricedPastSixtyFourBits> for AmdPluginRefusal {
    fn from(past: tenta_pool_runtime::PricedPastSixtyFourBits) -> Self {
        unanswered(past.to_string())
    }
}

/// **AMD's pricing through the shared model** (ADR-0069 step 7): its card's charge, its schedules' allocation lists
/// by part ([`card_working_parts`]) and the records of `P` a seat takes
/// ([`crate::kernels::schedule::one_budget_seat_record_bytes`]: its state record and its verify shadow).
#[derive(Clone, Copy, Debug)]
pub struct AmdPricing;

impl AmdPricing {
    /// **A seat's records of `P` as the host charges them** (`tenta_pool_runtime::Pricing::seat_records`): the state
    /// record, and with `verifies` its verify shadow; `None` for a model without a recurrence.
    #[must_use]
    pub fn seat_record_bytes(&self, shape: &ModelShapeRepr, verifies: bool) -> Option<u64> {
        tenta_pool_runtime::Pricing::seat_records(self, shape).map(|records| records.of(verifies))
    }
}

/// **What else one card's working set depends on** ([`card_working_set`]'s arguments past the shape).
#[derive(Clone, Debug)]
pub struct CardQuery {
    pub(crate) mode: PoolMode,
    pub(crate) seats: u64,
    pub(crate) positions: u64,
    pub(crate) precision: crate::kernels::precision::ModelPrecision,
    pub(crate) card_total: Option<u64>,
    pub(crate) group: Option<(usize, Option<usize>)>,
    pub(crate) stage: Option<StageAsk>,
    /// The plan names a key/value disk tier (role 21).
    pub(crate) disk_tier: bool,
}

impl tenta_pool_runtime::Pricing for AmdPricing {
    type Shape = ModelShapeRepr;
    type Query = CardQuery;
    type Error = AmdPluginRefusal;

    fn charge(&self) -> tenta_pool_runtime::AllocationCharge {
        amd_charge()
    }

    fn parts(
        &self,
        shape: &ModelShapeRepr,
        query: &CardQuery,
    ) -> AmdPluginResult<tenta_pool_runtime::WorkingParts> {
        card_working_parts(
            query.mode,
            shape,
            query.seats,
            query.positions,
            &query.precision,
            query.card_total,
            query.group,
            query.stage.as_ref(),
            query.disk_tier,
        )
    }

    fn seat_records(&self, shape: &ModelShapeRepr) -> Option<tenta_pool_runtime::SeatRecords> {
        let state = crate::kernels::schedule::one_budget_seat_record_bytes(shape, false)?;
        let with_verify = crate::kernels::schedule::one_budget_seat_record_bytes(shape, true)?;
        Some(tenta_pool_runtime::SeatRecords {
            state,
            verify: with_verify.saturating_sub(state),
        })
    }
}

/// **The weights this backend uploads to the card for a model, read from its resident metadata
/// before the load** (ABI 57 `device_weight_bytes`, asked beside the metadata by ABI 58), as the
/// placement ledger counts them once loaded (`weights_on_card`, the whole model on one card):
///
/// - a text model (the dense, mixed and routed engines, every text encoder among them): the one
///   weight arena the plan cuts (`tenta_schedule::manifest::arena_of`, the end of the last weights
///   record), placed as one split arena. Its bytes are the arena's, not the allocation's rounding
///   (TF-P02-139: the page `memory::Seam::of` rounds the span up to holds no weight, and the ledger
///   counts it in the working residue, at most 4,095 bytes); its constants are the engine's vector
///   table, priced in the working set's tables;
/// - a routed-stream model (schedule class 5, Qwen4-35B-A3B): the arena its tensors are re-laid into as they land
///   ([`crate::kernels::plan::stream_plan`]'s `arena_bytes`), which is not the file's: it was answered as the manifest's
///   arena until 2026-12-11, and Qwen4-35B-A3B `Q4_K_M`'s served `vram_parts` line held 57,368,576 bytes no part named,
///   the re-laid arena's 56,451,072 and its rounding;
/// - a Whisper model: the weights span, the constants span and the reordered convolutions
///   ([`crate::kernels::whisper::whisper_weight_bytes`]);
/// - a vision tower: its half planes' arena and its constants
///   ([`crate::kernels::vision_tower::tower_weight_bytes`]);
/// - a post-norm cross-encoder (profile kind 15): its F32 weights arena and its constants
///   ([`crate::kernels::post_norm::post_norm_weight_bytes`]).
///
/// Zero, the manifest's arena, for a schedule class this backend has no engine for, and for a
/// class-2 model that is neither (Qwen3-ASR, whose metadata carries the audio block).
///
/// # Errors
///
/// A metadata whose weights or geometry its engine would refuse at the seal.
pub(crate) fn weights_uploaded(
    metadata: &tenta_execution_artifact::ResidentMetadata,
) -> AmdPluginResult<u64> {
    match metadata.schedule_class {
        tenta_execution_artifact::POST_NORM_SCHEDULE_CLASS if metadata.post_norm.is_some() => {
            crate::kernels::post_norm::post_norm_weight_bytes(metadata)
                .map_err(|error| unanswered(error.to_string()))
        }
        0 | 1 | tenta_execution_artifact::MOE_SCHEDULE_CLASS => {
            let (_, arena) = tenta_schedule::manifest::arena_of(metadata)
                .map_err(|error| unanswered(error.to_string()))?;
            Ok(arena)
        }
        tenta_device::plugin::repr::stream_profile::SCHEDULE_CLASS => {
            crate::kernels::plan::stream_plan(metadata)
                .map(|plan| plan.arena_bytes)
                .map_err(|error| unanswered(error.to_string()))
        }
        tenta_execution_artifact::ENCODER_DECODER_SCHEDULE_CLASS
            if priced_from_metadata(metadata) =>
        {
            Ok(encoder_decoder_pricing(metadata, 1)?.1)
        }
        _ => Ok(0),
    }
}

/// **Whether a schedule-class-2 model is priced from its resident metadata**: a Whisper model (its
/// speech block) or a vision tower (its vision block). Qwen3-ASR shares the class with neither
/// block (its audio block names another geometry, which no engine of this backend cuts) and keeps
/// its shape's answer, as before ABI 58 was read.
pub(crate) const fn priced_from_metadata(
    metadata: &tenta_execution_artifact::ResidentMetadata,
) -> bool {
    metadata.schedule_class == tenta_execution_artifact::ENCODER_DECODER_SCHEDULE_CLASS
        && (metadata.speech.is_some() || metadata.vision.is_some())
}

/// **A schedule-class-2 model's working set and weights, from its resident metadata** (ABI 58): a
/// vision tower's ([`crate::kernels::vision_model::tower_pricing`]) where the metadata carries the
/// vision block, a Whisper model's ([`crate::kernels::whisper::whisper_working_set`]) where it
/// carries the speech block ([`priced_from_metadata`]),
/// for `seats` seats. The shape the pricing word is
/// asked with cannot tell either from a decoder; the metadata names the geometry the seal cuts.
///
/// # Errors
///
/// A geometry the engine does not compute.
pub(crate) fn encoder_decoder_pricing(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    seats: u64,
) -> AmdPluginResult<(WorkingSetRepr, u64)> {
    if metadata.vision.is_some() {
        return crate::kernels::vision_model::tower_pricing(metadata)
            .map_err(|error| unanswered(error.to_string()));
    }
    let seats =
        usize::try_from(seats).map_err(|_| unanswered("seats past this platform's word"))?;
    let working = crate::kernels::whisper::whisper_working_set(metadata, seats)
        .map_err(|error| unanswered(error.to_string()))?;
    let weights = crate::kernels::whisper::whisper_weight_bytes(metadata)
        .map_err(|error| unanswered(error.to_string()))?;
    Ok((working, weights))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    #[test]
    fn periodic_placement_refuses_gdp_even_with_a_forged_interval() {
        let mut shape = ModelShapeRepr::nemochonk_nano();
        assert!(shape_of(&shape).is_err());
        shape.recurrence_full_attention_interval = 4;
        assert!(shape_of(&shape).is_err());
        assert_eq!(
            crate::kernels::schedule::one_budget_seat_record_bytes(&shape, true),
            None
        );
    }

    use crate::kernels::chunk::layer_kv_bytes;
    use crate::kernels::working::CHUNK_TOKENS;
    use tenta_cache::CacheGeometry;

    /// The R9700's memory as its sysfs reports it (`mem_info_vram_total`), which a bidirectional
    /// encoder's pass is held to an eighth of.
    const R9700_VRAM_TOTAL: Option<u64> = Some(34_208_743_424);

    /// **A text model file's produced manifest and resident metadata**, as the host produces them
    /// (`decode-v1`), or `None` with a line when the file is absent.
    fn produced(file: &str) -> Option<tenta_serving::producer::ProducedManifest> {
        let path = std::path::Path::new(file);
        if !path.exists() {
            println!("pricing skipped={file} (absent)");
            return None;
        }
        let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
        assert!(tenta_serving::model::AdmittedModel::admit(
            &mut original,
            path
        ));
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").expect("a schema id"),
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("a sealed schema");
        Some(
            tenta_serving::producer::ManifestProducer::produce(
                original.model().expect("the admitted model"),
                &schema,
            )
            .expect("a manifest"),
        )
    }

    /// **A text model's weights on the card are its arena, priced from its resident metadata**
    /// (ABI 57 `device_weight_bytes` beside the metadata, ABI 58): the end of the last weights
    /// record, not the page the split arena's span is rounded to, which is what the card's ledger
    /// read for each file loaded on one R9700 (`plugin::encoder_pricing_card_tests`, 2026-11-18).
    ///
    /// **Mutation.** Round the arena up to the page (Jina's 438,201,344 bytes are no whole page),
    /// or answer the manifest's spans (its constants too): the figure is not the card's.
    #[test]
    fn a_text_models_weights_are_its_arena_from_the_metadata() {
        for (file, on_the_card) in [
            (
                tenta_test_models::path("bench/embeddinggemma-2-Q8_0-canonical.gguf"),
                287_440_896,
            ),
            (
                tenta_test_models::path("bench/jina-v5-small-retrieval-Q5_K_M.gguf"),
                438_201_344,
            ),
        ] {
            let Some(produced) = produced(file) else {
                continue;
            };
            assert_eq!(
                weights_uploaded(produced.resident_metadata()).expect("priced"),
                on_the_card,
                "{file}"
            );
            assert_eq!(produced.weight_arena_bytes(), on_the_card, "{file}");
        }
    }

    /// **A routed-stream model's weights on the card are the arena its tensors are re-laid into** (schedule class 5):
    /// Qwen4-35B-A3B `Q4_K_M`'s 21,423,587,328 bytes, what the card's ledger placed at a served start (2026-12-11), not the
    /// manifest's 21,367,136,256, which left the start's `vram_parts` line 57,368,576 bytes short. A file that is absent is
    /// skipped.
    ///
    /// **Mutation.** Answer zero (the manifest's arena) for the class: the figure is not the card's.
    #[test]
    fn a_routed_stream_models_weights_are_its_re_laid_arena() {
        let file = tenta_test_models::path("qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M.gguf");
        let Some(produced) = produced(file) else {
            return;
        };
        assert_eq!(produced.weight_arena_bytes(), 21_367_136_256);
        assert_eq!(
            weights_uploaded(produced.resident_metadata()).expect("priced"),
            21_423_587_328
        );
    }

    /// **A routed stream's pair is placed from the arena its plan re-lays** (ABI 83): Qwen4-35B-A3B `Q4_K_M`'s ranks hold
    /// 11,795,693,568 bytes each beside its resident metadata, the figure a rank's ledger held at a served pair's start
    /// (2026-12-12), where the manifest's cut answered 12,140,322,816 and the host refused the start; its exchange is the
    /// buffers its rank allocates, no logits rows; asked without the metadata, the group is refused by name. A file that is
    /// absent is skipped.
    ///
    /// **Mutation.** Price the ranks from the manifest whatever the metadata, or the logits rows whatever the head: the
    /// figure is not the rank's.
    #[test]
    fn a_routed_streams_pair_is_placed_from_its_re_laid_arena() {
        let file = tenta_test_models::path("qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M.gguf");
        let Some(produced) = produced(file) else {
            return;
        };
        let metadata = produced.resident_metadata();
        let wire = repr(&metadata.shape);
        let bytes = produced.manifest().encode().expect("the manifest's bytes");
        let hash = tenta_device::plugin::repr::ContentHashRepr::of(
            &produced.manifest().content_address().expect("an address"),
        )
        .expect("a hash");
        let query = tenta_device::plugin::repr::TensorPlacementQueryRepr::new(
            2,
            (
                KvBlockBytesRepr::ENCODING_FP16,
                KvBlockBytesRepr::ENCODING_FP16,
            ),
            4,
            4096,
            0,
        );
        let place = |metadata| {
            tensor_placement(
                &wire,
                (&bytes, hash),
                metadata,
                &query,
                (&[], &crate::kernels::precision::ModelPrecision::EXACT),
                None,
            )
        };
        let answer = place(Some(metadata)).expect("the pair's placement");
        assert_eq!(
            answer
                .iter()
                .map(|rank| rank.weight_bytes)
                .collect::<Vec<_>>(),
            [11_795_693_568, 11_795_693_568]
        );
        // **its exchange**: the partial, a peer's two receive slots and the routed combine's slot of zeros, each as wide as
        // the rank's widest pass (`schedule::group_width`: the stream's 2,048-row pass, its joined and packed prompts) of
        // 2,048 `f32` (64 MiB), and the split `Q8_0` head's buffer of 64 whole logits rows (63,569,920 bytes in 31 granules)
        assert_eq!(
            answer
                .iter()
                .map(|rank| rank.exchange_bytes)
                .collect::<Vec<_>>(),
            [132_120_576, 132_120_576]
        );
        assert!(
            matches!(place(None), Err(AmdPluginRefusal::SpanRefused(why)) if why == STREAM_GROUP_WITHOUT_METADATA)
        );
    }

    /// **Whisper and the vision tower are priced from their resident metadata as the card holds
    /// them** (ABI 58): the working set (the runner's code and queue, the engine's scratch) and the
    /// weights (planes, constants and, for Whisper, the reordered convolutions) are the figures the
    /// card's ledger read for whisper.cpp's `ggml-base.bin` over four seats and the Qwen 3.8 mmproj
    /// on one R9700 (`plugin::encoder_pricing_card_tests`, 2026-11-18), where the shape alone was
    /// refused. A file that is absent is skipped.
    ///
    /// The seal's seat limit (the cross regions' 32-bit offsets) is the price's too, and a class-2
    /// model with neither a speech nor a vision block (Qwen3-ASR) is not priced from its metadata.
    ///
    /// **Mutation.** Drop the queue's buffers from the runner, the convolutions or the constants
    /// from the weights, a scratch buffer from either list, or read Whisper's logits rows as the
    /// card's: a figure moves off the ledger's. Drop the seat check from the price, or take every
    /// class-2 model to the Whisper road: the refusals fail.
    #[test]
    fn whisper_and_the_vision_tower_are_priced_from_their_metadata() {
        let whisper = std::path::Path::new(tenta_test_models::path(
            "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
        ));
        if whisper.exists() {
            let (speech, _) =
                tenta_serving::whisper_artifact::artifact_from_path(whisper).expect("Whisper");
            let (working, weights) = encoder_decoder_pricing(&speech.metadata, 4).expect("priced");
            println!("whisper priced: {working:?} weights={weights}");
            // Of both files 30,765,056 bytes less than read there: the queue's context-save area is host memory since 2026-12-24.
            assert_eq!((working.bytes, weights), (29_323_264, 149_254_144));
            assert_eq!(working.attributed_bytes(), working.budgeted);
            assert_eq!(working.admit(), Ok(()));
            // the seal's limit: base's cross region is 18,432,000 bytes a seat, so 233 seats are
            // addressed by 32-bit offsets and 234 are not, nor is no seat
            assert!(encoder_decoder_pricing(&speech.metadata, 233).is_ok());
            for seats in [0, 234] {
                assert!(
                    encoder_decoder_pricing(&speech.metadata, seats).is_err(),
                    "{seats} seats priced where the seal refuses them"
                );
            }
            // a class-2 model with neither block (Qwen3-ASR's shape) keeps the shape's answer and
            // the manifest's arena
            let mut neither = speech.metadata.clone();
            neither.speech = None;
            assert!(!priced_from_metadata(&neither));
            assert_eq!(weights_uploaded(&neither).expect("priced"), 0);
        } else {
            println!("pricing skipped={} (absent)", whisper.display());
        }
        let mmproj = std::path::Path::new(tenta_test_models::path(
            "mmproj-qwen38/mmproj-Qwen3.8-27B-BF16.gguf",
        ));
        if mmproj.exists() {
            let (tower, _) =
                tenta_serving::vision_artifact::vision_artifact_from_path(mmproj).expect("tower");
            let (working, weights) = encoder_decoder_pricing(&tower.metadata, 4).expect("priced");
            println!("tower priced: {working:?} weights={weights}");
            assert_eq!((working.bytes, weights), (503_164_928, 947_101_696));
            assert_eq!(working.attributed_bytes(), working.budgeted);
            // one seat or four: the tower's window buffers are the block's largest image's
            assert_eq!(
                encoder_decoder_pricing(&tower.metadata, 1)
                    .expect("priced")
                    .0,
                working
            );
        } else {
            println!("pricing skipped={} (absent)", mmproj.display());
        }
    }

    pub(crate) fn repr(shape: &ModelShape) -> ModelShapeRepr {
        let recurrence = shape.recurrence;
        ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: u32::from(recurrence.is_some()),
            recurrence_reserved: 0,
            gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
            recurrence_state: recurrence.map_or(0, |it| it.state as u64),
            recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
            recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
            recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |it| it.full_attention_interval as u64),
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        }
    }

    /// **A packed call is cut with the records the engine's pass walks** (ABI 82, `capability::packed_cut_runs`):
    /// Qwen4-35B-A3B on an R9700 packs eight 256-row chunks a 2,048-row pass, so eight runs, under the plan's word or
    /// none; on a card whose eighth does not hold the packed pass's working set the pass is halved, and the runs with
    /// it; a word of 1,024 rows packs two; a shape with no routed stream none.
    ///
    /// **Mutation caught:** the runs taken from `PACKED_PROMPT_ROWS` whatever the card (the small card's row), or past
    /// what the word packs.
    #[test]
    fn a_packed_calls_runs_follow_the_engines_pass() {
        let qwen4 = repr(&crate::kernels::schedule::stream_layer::tests::qwen4_35b());
        let runs = |word, card| super::super::capability::packed_cut_runs(&qwen4, word, card);
        assert_eq!(runs((256, 256), R9700_VRAM_TOTAL), Some(8));
        assert_eq!(runs((256, 0), R9700_VRAM_TOTAL), Some(8));
        assert_eq!(runs((256, 1_024), R9700_VRAM_TOTAL), Some(2));
        let small = Some(1 << 30);
        let pass = pass_tokens(
            &crate::kernels::schedule::stream_layer::tests::qwen4_35b(),
            0,
            small,
            256,
        );
        assert!(pass < 8 * 256, "the small card's pass is halved: {pass}");
        assert_eq!(
            runs((256, 256), small),
            (pass / 256 > 1).then_some(pass / 256)
        );
        assert_eq!(
            super::super::capability::packed_cut_runs(
                &repr(&qwen38_27b()),
                (256, 256),
                R9700_VRAM_TOTAL
            ),
            None
        );
    }

    /// **A group's FP8 partials are its busiest card's heads** (ADR-0049 S24-7 review L1): a rank
    /// of a Qwen 3.8 group whose size the load knows is predicted with the partials its cut cuts —
    /// twelve query heads over a pair and three cards (`1, 1, 2`), six over four, all twenty-four
    /// past the key heads, where the attention stays whole — so five to eight cards are not
    /// predicted at the pair's figure.
    ///
    /// **Mutation caught:** the group's size ignored (every group predicted as a pair), or the
    /// least loaded card's share taken.
    #[test]
    fn a_groups_fp8_partials_are_its_busiest_cards_heads() {
        let shape = qwen38_27b();
        let mut precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        precision.cache = crate::kernels::catalogue::CacheStreams::FP8;
        let at = |ranks: Option<usize>| {
            working_set_in_group(
                &repr(&shape),
                8,
                65_536,
                &precision,
                R9700_VRAM_TOTAL,
                // the state held whole: this test reads the partials alone
                ranks.map(|ranks| (ranks, None)),
            )
            .expect("a working set")
            .bytes
        };
        let recurrence = shape.recurrence.expect("a hybrid shape");
        let positions = crate::kernels::schedule::cache_positions_of(65_536, precision.pass);
        let pass = pass_tokens(&shape, 65_536, R9700_VRAM_TOTAL, precision.pass);
        let flash = crate::kernels::schedule::fp8_flash_prompts(&shape, precision.w4a8());
        let partials = |heads| -> u64 {
            crate::kernels::schedule::fp8_partials_bytes_of_heads(
                &shape,
                &recurrence,
                8,
                positions,
                pass,
                heads,
                flash,
            )
            .device()
            .iter()
            .sum()
        };
        // the same figure where the busiest card attends the same heads
        let whole = at(Some(5));
        assert_eq!(at(Some(8)), whole);
        assert_eq!(
            at(None),
            whole,
            "the words answer one card's whole figure (ABI 23)"
        );
        assert_eq!(at(Some(2)), at(Some(3)));
        // and smaller by the partials the busiest card does not cut, to within the allocator's
        // rounding of the two buffers (a page each)
        for (ranks, heads) in [(2, 12), (3, 12), (4, 6)] {
            let saved = whole - at(Some(ranks));
            let expected = partials(24) - partials(heads);
            assert!(
                saved.abs_diff(expected) <= 2 * 4_096,
                "{ranks} cards: {saved} {expected}"
            );
        }
        assert!(at(Some(4)) < at(Some(3)) && at(Some(3)) < whole);
    }

    /// **The small hybrid's working set at 1,024 ids is the table bytes beyond its pool**: the Qwen
    /// 3.5 0.8B over 1,024 ids and over 256 holds the same step scratch, state pool and shadows once the pool is full; the id
    /// range adds no working-set byte (its tables are host memory of a few bytes an id).
    ///
    /// **Mutation.** Size the state buffer by the seats: the difference is gigabytes.
    #[test]
    fn the_small_hybrids_working_set_is_the_same_at_a_thousand_ids_beyond_its_pool() {
        let shape = ModelShape {
            layers: 24,
            hidden: 1_024,
            feed_forward: 3_584,
            query_heads: 8,
            kv_heads: 2,
            kv_elements: 512,
            context: 262_144,
            recurrence: Some(RecurrenceShape {
                gdp: None,
                state: 128,
                key_heads: 16,
                value_heads: 16,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
            ..qwen38_27b()
        };
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        let at = |seats: u64| {
            working_set_in_group(
                &repr(&shape),
                seats,
                256,
                &precision,
                R9700_VRAM_TOTAL,
                None,
            )
            .expect("a working set")
            .bytes
        };
        let (a, b, c) = (at(256), at(512), at(1_024));
        println!("0.8B working set: 256 ids {a}, 512 ids {b}, 1,024 ids {c}");
        // the pool is full at 512 ids (425 pages of 19 MB): the next 512 ids add no byte of working set
        assert_eq!(c, b, "{} bytes for 512 more ids", c.abs_diff(b));
        assert!(
            a < b,
            "below the pool the working set still grows with the seats"
        );
    }

    /// **The working set stops growing with the id range once the state pool is full** (ADR-0067
    /// step 2, group 38): Qwen 3.8 27B at 56 seats (the pages one budget holds) and at 1,024 seats
    /// differ by the per-id tables alone, a few bytes an id (the step-wide scratch is a pass of 256 rows, the shadows are one verify round, the pages one memory budget), and not by one state slot.
    ///
    /// **Mutation.** Size the state buffer by the seats again (`seats + shadows`): the difference
    /// is hundreds of gigabytes and this fails.
    #[test]
    fn the_working_set_does_not_grow_with_the_id_range_past_the_state_pool() {
        let shape = qwen38_27b();
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        let at = |seats: u64| {
            working_set_in_group(
                &repr(&shape),
                seats,
                2_048,
                &precision,
                R9700_VRAM_TOTAL,
                None,
            )
            .expect("a working set")
            .bytes
        };
        // 512 ids already saturate every pool: the state pages (a memory budget), the verify
        // shadows (one round) and the step-wide scratch (one pass of 256 rows)
        let pool = crate::kernels::schedule::state_pool_for(
            512,
            48,
            48 * 128 * 128,
            3 * 10_240,
            crate::kernels::schedule::verify_rows_for(512, true),
        );
        assert!(
            pool.pages < 512,
            "the pool is smaller than the id range: {pool:?}"
        );
        let growth = at(1_024) - at(512);
        assert!(
            growth < 64 * 1_024,
            "{growth} bytes for 512 more ids: a few bytes of table an id, no per-id buffer"
        );
    }
    /// **A plan naming the `pool-accounting` role prices the one byte budget** (ABI 50, the memory
    /// plan's S2): the plan is admitted and answered honoured, its working set is the fixed part
    /// (equal at one and at 1,024 ids), and a plan without the role answers today's seats figure
    /// byte for byte.
    ///
    /// **Mutation caught:** a role the plan resolver refuses, a role read but priced as seats, or
    /// one that changes a plan without it.
    #[test]
    fn a_plan_naming_pool_accounting_prices_the_fixed_part() {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role};
        let shape = qwen38_27b();
        let entry = Role {
            struct_size: std::mem::size_of::<Role>(),
            role: precision_role::POOL_ACCOUNTING,
            requirement: Role::REQUIRED,
            encoding: Role::NATIVE,
            reason: 0,
            parameters: [1, 0, 0, 0],
        };
        let (_, answered) =
            super::super::precision::resolve_plan(&[entry], Some(&shape)).expect("admitted");
        assert!(
            answered
                .iter()
                .any(|row| row.role == precision_role::POOL_ACCOUNTING
                    && row.reason == Role::REASON_HONOURED),
            "{answered:?}"
        );
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        let ask = |plan: &[Role], seats: u64| {
            working_set_in_mode(
                super::super::precision::pool_mode_of(plan),
                &repr(&shape),
                seats,
                2_048,
                &precision,
                R9700_VRAM_TOTAL,
                None,
            )
            .expect("a working set")
        };
        assert_eq!(ask(&[entry], 1), ask(&[entry], 1_024));
        for seats in [1, 64, 1_024] {
            let wire = working_set_in_group(
                &repr(&shape),
                seats,
                2_048,
                &precision,
                R9700_VRAM_TOTAL,
                None,
            )
            .expect("the wire answer");
            assert_eq!(ask(&[], seats), wire, "{seats} ids without the role");
        }
        assert!(ask(&[entry], 1_024).bytes < ask(&[], 1_024).bytes);
        // any other parameter is not the one budget
        let two = Role {
            parameters: [2, 0, 0, 0],
            ..entry
        };
        assert_eq!(ask(&[two], 1_024), ask(&[], 1_024));
    }

    /// **Under one byte budget the working set is the fixed part and no id bound moves it**
    /// (memory plan A8, ABI 50: only the id-bound tables may grow with the ids): the same figure at
    /// one id and at 1,024, holding neither the state pool nor a shadow (the 27B's pool is
    /// gibibytes), every step buffer at the widest step a host makes
    /// ([`crate::kernels::schedule::ONE_BUDGET_STEP_SEATS`]), which the cut cuts whatever its id
    /// bound; every wire pool kind keeps today's answer that does grow with the ids below the pool.
    ///
    /// **Mutation.** Leave `states` in the pooled figures, or cut a step buffer by the asked seats
    /// under `OneBudget` (in the price or the cut): the asks differ, the figure keeps the state pool,
    /// or the cut's source test fails.
    #[test]
    fn under_one_budget_the_working_set_is_constant_in_the_id_bound() {
        let shape = qwen38_27b();
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        let ask = |mode: PoolMode, seats: u64| {
            working_set_in_mode(
                mode,
                &repr(&shape),
                seats,
                2_048,
                &precision,
                R9700_VRAM_TOTAL,
                None,
            )
            .expect("a working set")
        };
        let (one, many) = (ask(PoolMode::OneBudget, 1), ask(PoolMode::OneBudget, 1_024));
        assert_eq!(one, many, "a working set that moves with the id bound");
        assert_eq!(
            one,
            ask(
                PoolMode::OneBudget,
                crate::kernels::schedule::ONE_BUDGET_STEP_SEATS as u64
            )
        );
        let seats_one = ask(PoolMode::Seats, 1);
        let seats_many = ask(PoolMode::Seats, 1_024);
        assert!(
            seats_many.bytes > seats_one.bytes,
            "today's answer grows below the pool"
        );
        // today's wire answer is untouched by the new mode existing
        let wire = working_set_in_group(
            &repr(&shape),
            1_024,
            2_048,
            &precision,
            R9700_VRAM_TOTAL,
            None,
        )
        .expect("the wire answer");
        assert_eq!(wire, seats_many);
        let state_pool = 8_u64 << 30;
        assert!(
            seats_many.bytes > many.bytes + state_pool / 2,
            "the pooled figure still holds the state arena: {} against {}",
            many.bytes,
            seats_many.bytes
        );
        // the parts add up to the charge, the runner's code beside the tables under one budget
        assert_eq!(one.attributed_bytes(), one.budgeted);
        assert_eq!(one.admit(), Ok(()));
        println!(
            "27B working set: one budget {} bytes at any id bound; today {} at 1 id, {} at 1,024",
            many.bytes, seats_one.bytes, seats_many.bytes
        );
    }

    /// **Qwen 3.8 27B leaves its weights on a 32 GB card at any id range** (ADR-0067 step 2, the
    /// 2026-11-05 start-up regression): the host cuts the workspace with an id range of 128 (or
    /// its soft cap) and memory alone limits the requests, so the working set at 128 and at 1,024
    /// ids must leave the 19 GB frozen weight arena and a pool that holds a 4,096-position request
    /// on an R9700. With the verify shadows outside the state budget it was 19.2 GB at 128 ids, the
    /// weights went 4.7 GB to host memory and the pool to 63 blocks (a 752-position window).
    ///
    /// **Mutation.** Cut the shadows outside the state budget again: this fails.
    #[test]
    fn the_27b_keeps_its_weights_on_the_card_at_any_id_range() {
        let shape = qwen38_27b();
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        let at = |seats: u64| {
            working_set_in_group(
                &repr(&shape),
                seats,
                4_096,
                &precision,
                R9700_VRAM_TOTAL,
                None,
            )
            .expect("a working set")
            .bytes
        };
        // the frozen Q4_K_M arena of `qwen38-27b-Q4_K_M.gguf` (`tenta weight_tiers weights=`)
        let weights: u64 = 18_994_073_600;
        let card = R9700_VRAM_TOTAL.expect("the card");
        // 4,096 positions of the sixteen attention layers' fp16 keys and values, padded by a chunk
        let request = 16 * 2 * 4 * 256 * 2 * (4_096 + 256);
        for seats in [1, 8, 44, 128, 1_024] {
            let working = at(seats);
            println!("27B working set at {seats} ids: {working}");
            assert!(
                weights + working + request < card,
                "{seats} ids: {working} bytes of working set beside {weights} of weights and a \
                 {request}-byte request pass {card}"
            );
        }
    }

    /// **The W4A8 activations' buffers are in the working set where the plan names them** (TF-P02-104):
    /// Qwen 3.8 27B under the `decode-activation` FP8 option holds, beside the native working set, its
    /// planes' references (every plane's rows once whole and once a shard, 7,979,008 bytes) and the E4M3
    /// tiles and scales of the normalized and the gated row, and on a pair the gather's; the FP8 prompt
    /// mode's buffers likewise; neither moves the native figure. **Mutation caught:** the placement
    /// extension dropped (no difference), or the gather counted on one card.
    #[test]
    fn the_w4a8_activations_buffers_are_in_the_working_set_their_plan_names() {
        use crate::kernels::precision::{DecodeActivation, PromptPrecision};
        let shape = qwen38_27b();
        let native = crate::kernels::precision::ModelPrecision::native().expect("native");
        let mut decode = native;
        decode.decode_activation = DecodeActivation::Fp8;
        let mut prompt = native;
        prompt.prompt = PromptPrecision::Fp8;
        let at = |precision: &crate::kernels::precision::ModelPrecision, ranks: Option<usize>| {
            working_set_in_group(
                &repr(&shape),
                8,
                8_192,
                precision,
                R9700_VRAM_TOTAL,
                ranks.map(|ranks| (ranks, None)),
            )
            .expect("a working set")
        };
        assert_eq!(
            crate::kernels::schedule::mxfp4_plane_rows_bound(&shape),
            3_923_968
        );
        let pass = native.pass;
        for ranks in [None, Some(2)] {
            let base = at(&native, ranks);
            for (precision, prompt_mode) in [(&decode, false), (&prompt, true)] {
                let wanted = crate::kernels::schedule::w4a8_working_bytes(
                    &shape,
                    pass,
                    prompt_mode,
                    !prompt_mode,
                    ranks,
                );
                assert_eq!(
                    wanted[0], 7_979_008,
                    "the references of every plane, whole and a shard"
                );
                // the prompt mode: the arena, two rows, four buffers an activation; the option: the
                // arena and two an activation
                let (one_card, pair) = if prompt_mode { (11, 15) } else { (5, 7) };
                assert_eq!(
                    wanted.len(),
                    if ranks.is_some() { pair } else { one_card },
                    "{ranks:?}: a gather's buffers on a pair alone"
                );
                let with = at(precision, ranks);
                let raw: u64 = wanted.iter().sum();
                assert_eq!(with.allocations, base.allocations + wanted.len() as u64);
                assert!(
                    with.bytes >= base.bytes + raw
                        && with.bytes < base.bytes + raw + wanted.len() as u64 * 65_536,
                    "{ranks:?} prompt {prompt_mode}: {} beside {} and {raw}",
                    with.bytes,
                    base.bytes
                );
            }
        }
    }

    /// **A rank's working set holds the recurrent state of the heads it holds, and nothing else
    /// moves** (TF-P02-099): Qwen 3.8 27B at 20 seats over 2,048 positions (a state pool the
    /// budget holds whole, so every rank holds every seat's page and shadow), its state and verify
    /// shadow cut for the busiest rank's heads — 24 of a pair, 16 of three, 6 of eight — is smaller
    /// than the whole state's by exactly the state buffer's allocation difference, and equal to it
    /// where the busiest rank holds every head. One slot of a pair's rank is about 144 MiB smaller.
    ///
    /// **Mutation caught:** the prediction keeps every head where the cut holds a share (the host
    /// would charge 144 MiB a slot a rank the card never allocates), or cuts the shadow or the
    /// window too.
    #[test]
    fn a_ranks_working_set_holds_the_state_of_its_own_heads() {
        let shape = qwen38_27b();
        let recurrence = shape.recurrence.expect("a hybrid shape");
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        let at = |seats: u64, heads: Option<usize>| {
            working_set_in_group(
                &repr(&shape),
                seats,
                2_048,
                &precision,
                R9700_VRAM_TOTAL,
                Some((2, heads)),
            )
            .expect("a working set")
            .bytes
        };
        let states = |seats: usize, heads: usize| -> u64 {
            let verify = crate::kernels::schedule::verify_rows_for(seats, true);
            let shadows = if verify > 0 { seats } else { 0 };
            crate::kernels::qwen::allocation_bytes(
                ((seats + shadows) * 48 * heads * 128 * 128 * 4 + 4_096) as u64,
            )
        };
        let whole = at(20, None);
        assert_eq!(at(20, Some(recurrence.value_heads)), whole);
        for heads in [24, 16, 6] {
            assert_eq!(
                whole - at(20, Some(heads)),
                states(20, 48) - states(20, heads),
                "{heads} heads"
            );
        }
        // a slot of a pair's rank: its state and its shadow, half of each
        let slot = (at(21, Some(24)) - at(20, Some(24))) as i64;
        let whole_slot = (at(21, None) - at(20, None)) as i64;
        assert_eq!(whole_slot - slot, 2 * 24 * 48 * 128 * 128 * 4);
    }

    /// `qwen38-27b-Q4_K_M.gguf`'s shape, as its header declares it.
    /// **The FP8 cache is planned only where an engine holds it** (review M3): for the hybrid
    /// model and for the dense engine's shape of key heads of 128 it is honoured (ADR-0050
    /// amendment of 2026-11-27); for a shape neither holds it for, a preferred FP8 cache falls
    /// back to half precision, `NOT_IN_MODEL`, and a required one refuses the plan before any
    /// load.
    ///
    /// **Mutation.** `dense_fp8_cache_runs` without its head width: the wide-headed shape is
    /// planned an FP8 cache its programs do not read, and its lines fail.
    #[test]
    fn a_plan_holds_the_fp8_cache_to_the_shape() {
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let cache = |requirement| {
            [
                Role::request(role::KV_CACHE_KEY, requirement, 72, [0; 4]),
                Role::request(role::KV_CACHE_VALUE, requirement, 72, [0; 4]),
            ]
        };
        let hybrid = qwen38_27b();
        assert!(crate::kernels::schedule::fp8_cache_runs(&hybrid));
        let (planned, answers) =
            crate::plugin::precision::resolve_plan(&cache(Role::REQUIRED), Some(&hybrid))
                .expect("the hybrid engine's FP8 cache");
        assert_eq!(planned.cache, crate::kernels::catalogue::CacheStreams::FP8);
        assert!(
            answers
                .iter()
                .all(|answer| answer.reason == Role::REASON_HONOURED)
        );
        // the dense engine's own FP8 cache, preferred or required
        let dense = bielik_7b();
        assert!(!crate::kernels::schedule::fp8_cache_runs(&dense));
        assert!(dense_fp8_cache_runs(&dense));
        for requirement in [Role::PREFERRED, Role::REQUIRED] {
            let (planned, answers) =
                crate::plugin::precision::resolve_plan(&cache(requirement), Some(&dense))
                    .expect("the dense engine's FP8 cache");
            assert_eq!(planned.cache, crate::kernels::catalogue::CacheStreams::FP8);
            assert!(
                answers
                    .iter()
                    .all(|answer| answer.reason == Role::REASON_HONOURED)
            );
        }
        // the dense engine's shape with four key heads of 256: no program of either engine reads
        // its FP8 cache
        let wide = ModelShape {
            kv_heads: 4,
            head_dim: 256,
            ..bielik_7b()
        };
        assert!(!dense_fp8_cache_runs(&wide));
        let (planned, answers) =
            crate::plugin::precision::resolve_plan(&cache(Role::PREFERRED), Some(&wide))
                .expect("a preferred cache falls back");
        assert_eq!(planned.cache, crate::kernels::catalogue::CacheStreams::HALF);
        assert!(
            answers.iter().all(|answer| (answer.encoding, answer.reason)
                == (Role::NATIVE, Role::REASON_NOT_IN_MODEL))
        );
        assert!(
            crate::plugin::precision::resolve_plan(&cache(Role::REQUIRED), Some(&wide)).is_err()
        );
        // the working set under the plan is the one the load would cut: no FP8 partials for it
        let plan = cache(Role::PREFERRED);
        let (planned, _) =
            crate::plugin::precision::resolve_plan(&plan, Some(&dense)).expect("plan");
        let precision = crate::kernels::precision::ModelPrecision::resolve(planned).expect("p");
        let under = working_set_under(&repr(&dense), 2, 4_096, &precision, R9700_VRAM_TOTAL)
            .expect("the dense working set");
        let exact =
            working_set(&repr(&dense), 2, 4_096, 256, R9700_VRAM_TOTAL).expect("the exact one");
        assert_eq!(under, exact);
    }

    /// **The effective plan answers the cache the cut holds, with the reason the plan's answer gave**
    /// (ABI 22 `get_precision_plan`'s roles 7 and 8, 2026-11-19): the host prices a pool block from
    /// them at the seal (`effective_cache_pair`), and it keeps the declared pair's tag for `NATIVE`, so
    /// a preferred FP8 cache a dense model runs in half precision must answer FP16, not `NATIVE`.
    /// Every case is resolved as `set_precision_plan` resolves it over the model's shape, the engine's
    /// cut holding the plan's cache (the mixed engine cuts it or refuses the load,
    /// `narrow_cache_requested`; the dense engine cuts it for a model whole on its card); the answers at plan time
    /// stay what they were, and every named role's effective reason is its plan-time reason.
    ///
    /// **Mutation.** Answer `NATIVE` for a half cache in `effective_plan`: the dense, the unnamed and
    /// the half-and-FP8 cases fail. Answer `NOT_IN_MODEL` for every downgrade: the half-and-FP8 case's
    /// reason departs from its plan-time one.
    #[test]
    fn the_effective_plan_answers_the_cache_the_cut_holds() {
        use crate::kernels::catalogue::CacheStreams;
        use crate::plugin::precision::{ModelReport, effective_plan, resolve_plan};
        use tenta_core_types::encoding_code::{PLAN_FP8_E4M3 as FP8, PLAN_FP16 as FP16};
        use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let is_cache =
            |entry: &Role| matches!(entry.role, role::KV_CACHE_KEY | role::KV_CACHE_VALUE);
        let pair = |requirement, keys, values| {
            vec![
                Role::request(role::KV_CACHE_KEY, requirement, keys, [0; 4]),
                Role::request(role::KV_CACHE_VALUE, requirement, values, [0; 4]),
            ]
        };
        // (the cut's cache, the plan-time answers' cache roles, the effective plan's)
        let resolved = |plan: &[Role], shape: &ModelShape| {
            let (planned, answers) = resolve_plan(plan, Some(shape)).expect("resolved");
            let precision =
                crate::kernels::precision::ModelPrecision::resolve(planned).expect("precision");
            let report = ModelReport::of(precision, &[(None, None)], planned.cache, precision.pass);
            let effective = effective_plan(&report, plan);
            tenta_device::plugin::repr::admit_effective_plan(
                &effective,
                tenta_device::plugin::groups::GroupFunction::GetPrecisionPlan,
            )
            .expect("admitted");
            let answers: Vec<Role> = answers.into_iter().filter(is_cache).collect();
            let effective: Vec<Role> = effective.into_iter().filter(is_cache).collect();
            // the effective reason of a named role is the one the plan's answer gave
            for answer in &answers {
                let entry = effective
                    .iter()
                    .find(|entry| entry.role == answer.role)
                    .expect("the role");
                assert_eq!(
                    (entry.requirement, entry.reason),
                    (answer.requirement, answer.reason),
                    "role {}",
                    answer.role
                );
            }
            let codes = |rows: &[Role]| -> Vec<(u32, u32)> {
                rows.iter().map(|row| (row.encoding, row.reason)).collect()
            };
            (planned.cache, codes(&answers), codes(&effective))
        };
        let (hybrid, dense) = (qwen38_27b(), bielik_7b());
        // (the dense engine's shape with key heads no FP8 program reads)
        let wide = ModelShape {
            kv_heads: 4,
            head_dim: 256,
            ..bielik_7b()
        };
        // **a preferred FP8 cache a model runs in half precision**: native, not in the model,
        // at plan time as before; FP16, not in the model, in the effective plan
        let (cut, planned, effective) = resolved(&pair(Role::PREFERRED, FP8, FP8), &wide);
        assert_eq!(cut, CacheStreams::HALF);
        assert_eq!(planned, [(Role::NATIVE, Role::REASON_NOT_IN_MODEL); 2]);
        assert_eq!(effective, [(FP16, Role::REASON_NOT_IN_MODEL); 2]);
        // the FP8 cache the hybrid holds and the one the dense engine holds, preferred or required
        for requirement in [Role::PREFERRED, Role::REQUIRED] {
            for shape in [&hybrid, &dense] {
                let (cut, planned, effective) = resolved(&pair(requirement, FP8, FP8), shape);
                assert_eq!(cut, CacheStreams::FP8);
                assert_eq!(planned, [(FP8, Role::REASON_HONOURED); 2]);
                assert_eq!(effective, planned);
            }
        }
        // nothing asked: half precision by its code, honoured
        let (cut, _, effective) = resolved(&[], &dense);
        assert_eq!(cut, CacheStreams::HALF);
        assert_eq!(effective, [(FP16, Role::REASON_HONOURED); 2]);
        // FP16 asked, and `NATIVE` asked (the half cache is the native one): honoured both ways
        let (_, planned, effective) = resolved(&pair(Role::PREFERRED, FP16, FP16), &hybrid);
        assert_eq!((planned.clone(), effective), (planned.clone(), planned));
        let (_, planned, effective) =
            resolved(&pair(Role::PREFERRED, Role::NATIVE, Role::NATIVE), &hybrid);
        assert_eq!(planned, [(Role::NATIVE, Role::REASON_HONOURED); 2]);
        assert_eq!(effective, [(FP16, Role::REASON_HONOURED); 2]);
        // FP8 keys beside FP16 values: a pair the catalogue does not run, so half precision and, for
        // the FP8 half, not computed (not "not in the model": the shape holds the FP8 pair)
        let (cut, planned, effective) = resolved(&pair(Role::PREFERRED, FP8, FP16), &hybrid);
        assert_eq!(cut, CacheStreams::HALF);
        assert_eq!(
            planned,
            [
                (Role::NATIVE, Role::REASON_NOT_COMPUTED),
                (FP16, Role::REASON_HONOURED)
            ]
        );
        assert_eq!(
            effective,
            [
                (FP16, Role::REASON_NOT_COMPUTED),
                (FP16, Role::REASON_HONOURED)
            ]
        );
        // a required FP8 cache of a shape no engine holds it for is refused at plan time (no load
        // reaches a cut that would hold another pair)
        assert!(resolve_plan(&pair(Role::REQUIRED, FP8, FP8), Some(&wide)).is_err());
        // `NATIVE` only for a pair no plan names (the int4 pairs, which no plan resolves to)
        let int4 = CacheStreams {
            int4_keys: true,
            fp8_values: true,
            fp8_keys: false,
            fixed_key_scale: false,
        };
        let report = ModelReport::of(
            crate::kernels::precision::ModelPrecision::EXACT,
            &[(None, None)],
            int4,
            crate::kernels::working::CHUNK_TOKENS,
        );
        assert!(
            effective_plan(&report, &[])
                .iter()
                .filter(|entry| is_cache(entry))
                .all(|entry| entry.encoding == Role::NATIVE)
        );
    }

    /// **The 27B's working set at the server's defaults, part by part, is what the card allocated**
    /// (the memory contract's C6, 2026-11-16): the Quark MXFP4 file served at its defaults (FP8 prompt
    /// mode and cache, a 2,048-row pass, 128 ids, the whole 262,144-position window) under the one
    /// byte budget, on one card and on a rank of the pair. The figures are the device allocations
    /// `--diagnostics memory-trace` listed on the R9700 (`evidence/TF-P02-104/raw/
    /// amd-c6-parts-20261116/`), page-rounded: 1,881,448,448 bytes on one card (the ledger's
    /// `working` read 1,881,391,104, 14 pages less), 1,894,113,280 on a rank beside its exchange of
    /// 189,399,040 (two 40 MiB receive slots, its 40 MiB partial and the split head's 60.6 MB of
    /// logits rows). Before the fix the plan priced 2,316,324,864 and 2,328,989,696 (a pass's 256
    /// step rows where the cut cuts the ids' 128) and 268,435,456 of exchange.
    ///
    /// **Mutation.** Price the step buffers at a pass's rows under one budget, drop the zero seed,
    /// or answer the pair's 256 MiB exchange figure: a figure moves.
    #[test]
    fn the_27b_at_the_servers_defaults_is_priced_as_the_card_allocated_it() {
        let shape = qwen38_27b();
        let mut precision = crate::kernels::precision::ModelPrecision::EXACT;
        precision.prompt = crate::kernels::precision::PromptPrecision::Fp8;
        precision.cache = crate::kernels::catalogue::CacheStreams::FP8;
        precision.pass = 2_048;
        let ask_at = |ids: u64, group| {
            working_set_in_mode(
                PoolMode::OneBudget,
                &repr(&shape),
                ids,
                262_144,
                &precision,
                R9700_VRAM_TOTAL,
                group,
            )
            .expect("a working set")
        };
        let ask = |group| ask_at(128, group);
        let (card, rank) = (ask(None), ask(Some((2, None))));
        // no id bound moves it (ABI 50): the cut cuts the same step buffers at any
        for ids in [1, 4, 1_024] {
            assert_eq!(ask_at(ids, None), card, "{ids} ids");
            assert_eq!(ask_at(ids, Some((2, None))), rank, "{ids} ids");
        }
        // (256 KiB more each since the code buffer holds Gemma 4's `Q4_0` and `F16` products, and 64 KiB more for the
        // lone decode row's two `Q4_K` products, and 64 KiB more for Gemma 4's DFlash drafter attentions, and 256 KiB more
        // for the qwen4exp programs, ADR-0068, and 128 KiB more for its sigmoid output gate's three, and 64 KiB more for
        // the prompt's delta rule over split bfloat16 halves, ADR-0050 amendment of 2026-12-10, and 64 KiB more for the
        // qwen4exp prompt attention's head-rows program, 2026-12-11, and 64 KiB more for the MLX affine column forms,
        // 2026-12-11, and 256 KiB more for the routed engine's share programs and the column copy, OLMoE's split cache)
        // and 192 KiB more for Qwen4's tensor group's share programs, ADR-0049 amendment of 2026-12-11, and 64 KiB more
        // for a pair rank's share of Gemma 4's DFlash drafter attentions (the drafter split by key heads), and 64 KiB
        // more for the reranker's two share prompt attentions (its split cache), and 64 KiB more for a small hybrid's
        // key-head share prompt attention, and 64 KiB more for a pair rank's share of Qwen4's DFlash 2 drafter attention,
        // and 64 KiB more for the `Q4_0` product's 128-token tile (2026-12-16)
        // (128 KiB more since the drafter's mask of the words it never proposes and Gemma 4 12B's DFlash drafter attentions,
        // 2026-12-16)
        // (64 KiB more since the persistent kernel's stage 0 probe, 2026-12-17)
        // (768 KiB more since the persistent routed block, 2026-12-17: six programs' code and the runners' phase tables)
        // (128 KiB more since VoxCPM2's element operations and its two attentions, 2026-12-18)
        // (128 KiB more since VoxCPM2's element operations and its two attentions, 2026-12-18)
        // (64 KiB more since Qwen4's router partials for a prompt pass's rows, 2026-12-18, and 64 KiB more since its
        // experts' tile gate and up with their activation, 2026-12-19)
        // (192 KiB more since the persistent program's stage 2: the bodies of the stream's norm, the BF16 one-row
        // product, the convolution and the element operations, and the load-only prefetch with its body, 2026-12-19)
        // (64 KiB more since VoxCPM2's three `Q4_K` step tiles, 2026-12-19)
        // (192 KiB more since Muse Glimmer's `Q4_K` x INT8 quantizer and its four tiles, 2026-12-19)
        // (64 KiB more since Muse Glimmer's two DFlash2 drafter attentions, one card's and a rank's, 2026-12-19)
        // Nano GDP, products, the experts' tiles, the wide tiles and sparse attention add four 64 KiB pages and take code past 12 MiB.
        // (320 KiB more since NemoChonk Nano's prompt block on the matrix units: ten programs, 2026-12-23)
        // (128 KiB more since its sparse attention's seven programs in place of three, 2026-12-23)
        // (192 KiB more since its prompt products of `Q6_K`, `IQ3_S` and `IQ3_XXS`, four programs, 2026-12-23)
        // (64 KiB more since a lone row's `IQ3` products and the join of its attention's runs, two programs, 2026-12-23)
        // (448 KiB more since the products of Nano's `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ2` and `IQ1` types, thirteen programs,
        // 2026-12-23)
        // (192 KiB more since a Nano step decides on the cards: the route, the decays' exponents, the position's codes,
        // the visit of the streams and the experts' reduction, five programs, 2026-12-23)
        // (1,088 KiB more since a Nano step takes 32 rows over 16-bit codes: twenty-one products over the codes and fourteen
        // programs of a step in place of five, 2026-12-24)
        // (30,765,056 bytes and one allocation less since the queue's context-save area is host memory, 2026-12-24)
        // (384 KiB more since NemoChonk Nano drafts with its own prediction head: the head's rows, its ring's attention, the
        // coarse pick of its token and the rows of a verify that may go, ten programs, 2026-12-24)
        // (256 KiB more since Nano's experts lie by their columns, its index is asked on the matrix unit and its head's
        // token is sought by coarse codes, 2026-12-25)
        // (128 KiB more since a step of 33 to 48 rows has its own products of `Q4_0`, `Q4_K`, `Q5_K` and `Q6_K`, four
        // programs, 2026-12-25)
        // (64 KiB more since Nano's prompt router reads halves on the matrix unit, one program, 2026-12-25)
        // (64 KiB more since Nano's attention over picked positions runs on the matrix unit, two programs, 2026-12-26)
        // (128 KiB less since Nano's prediction head is one more sparse layer of the target's programs, 2026-12-27)
        // (64 KiB more since the head finds the rows a check kept on the card, one program, 2026-12-27)
        // (64 KiB more since the up product of a step has a program of its own, 2026-12-27)
        // (192 KiB more for Nano's four programs for local draws and point judgments, 2026-12-28)
        // (64 KiB more since Nano's BF16 products by 128 token rows, two programs in the buffer of all programs, 2027-01-01)
        // (64 KiB more since the BF16 products of Nano's experts, two programs in the same buffer, 2027-01-01)
        assert_eq!(
            (card.bytes, card.allocations),
            (1_855_860_736 + 4_194_304, 49)
        );
        assert_eq!(
            (rank.bytes, rank.allocations),
            (1_868_525_568 + 4_194_304, 53)
        );
        for answer in [card, rank] {
            assert_eq!(answer.attributed_bytes(), answer.budgeted);
            // within a granule an allocation of the ledger's bytes
            assert!(answer.budgeted >= answer.bytes);
            assert!(answer.budgeted - answer.bytes < answer.allocations * CHARGE.granule());
        }
        // the runner (code, two argument arenas, the queue's end-of-pipe) and the
        // tables, each in whole granules
        // (a granule more since the code buffer passed 10 MiB with the routed engine's share programs, and one more since
        // NemoChonk Nano's steps of 32 rows over 16-bit codes, 2026-12-24)
        assert_eq!(card.code_bytes, 46_137_344);
        assert_eq!(
            crate::kernels::schedule::exchange_device_bytes(
                precision.pass,
                shape.hidden,
                shape.vocabulary,
                2,
                CHARGE.granule(),
                true
            ),
            3 * 41_943_040 + 65_011_712,
            "189,399,040 bytes allocated, the logits rows charged in 31 granules"
        );
    }

    fn qwen38_27b() -> ModelShape {
        ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 64,
            hidden: 5_120,
            feed_forward: 17_408,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1_024,
            rotary_dim: 64,
            rope_base: 10_000_000.0,
            epsilon: 1e-6,
            context: 262_144,
            vocabulary: 248_320,
            recurrence: Some(RecurrenceShape {
                gdp: None,
                state: 128,
                key_heads: 16,
                value_heads: 48,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
        }
    }

    /// **OLMoE-1B-7B-0924-Instruct's shape** (ADR-0016 amendment of 2026-11-05 §3, the closed
    /// tuple): 16 layers of 2,048, 16 query heads over 16 key heads of 128, 64 experts of 1,024,
    /// eight a token, every layer routed, no shared expert.
    fn olmoe() -> ModelShape {
        ModelShape {
            kv_layout: None,
            moe: Some(MoeShape {
                expert_count: 64,
                top_k: 8,
                expert_width: 1_024,
                shared_experts: 0,
                shared_width: 0,
                moe_layers: 16,
                shared_gate: false,
            }),
            layers: 16,
            hidden: 2_048,
            feed_forward: 1_024,
            query_heads: 16,
            kv_heads: 16,
            head_dim: 128,
            kv_elements: 2_048,
            rotary_dim: 128,
            rope_base: 10_000.0,
            epsilon: 1e-5,
            context: 4_096,
            vocabulary: 50_304,
            recurrence: None,
            stream: None,
        }
    }

    /// **The placement words answer for OLMoE, with the design note's figures** (ADR-0066 design
    /// note §3.4 and §5, slice S4), each recomputed here from the model's facts and not read from
    /// the code under test:
    ///
    /// - a pool block: 16 positions of a 2,048-element half-precision row, keys and values, in
    ///   each of the 16 layers (2 MiB a block over the layers); every narrow pair refused;
    /// - the streaming unit: four 2,048 x 2,048 attention planes and 3 x 64 expert planes of
    ///   1,024 x 2,048 at `Q6_K`'s 210 bytes a 256-element block, a 256-byte gap a tensor — and the
    ///   frozen file's widest layer (attention `Q6_K` `attn_v`, expert down `Q6_K`) inside it;
    /// - the working set: the attention-only schedule's beside the routed block's ten buffers (S7:
    ///   the S6 chain's, a sub-pass's pairs sorted into tiles of sixteen rows, the table a power of
    ///   two, so 88 MiB of rows at 256 rows), at 256 rows for a prompt, a step and a verify pass;
    /// - the vector table: four norms and the router a layer, then `output_norm`.
    ///
    /// **Mutation caught:** the routed shape refused or placed as the dense or attention-only
    /// engine (no routed buffers, or the dense cache's slack), the cache counted over a quarter of
    /// the layers, a narrow pair admitted, the expert planes left out of the unit, or the routed
    /// rows cut at the pass instead of its 256-row sub-pass.
    #[test]
    fn the_routed_shape_is_placed_with_the_design_notes_figures() {
        use KvBlockBytesRepr as Kv;
        let shape = olmoe();
        let moe = shape.moe.expect("a routed shape");
        assert_eq!(
            engine_of(&shape).expect("the routed engine places it"),
            ShapeEngine::Routed(moe)
        );
        // the pool block
        let block = kv_block_bytes(&repr(&shape), Kv::ENCODING_FP16, Kv::ENCODING_FP16)
            .expect("a half-precision block");
        assert_eq!(block.cache_layers, 16);
        assert_eq!(block.block_positions, 16);
        assert_eq!(block.key_bytes_per_block, 16 * 2_048 * 2);
        assert_eq!(block.value_bytes_per_block, 16 * 2_048 * 2);
        assert_eq!(
            block.cache_layers * (block.key_bytes_per_block + block.value_bytes_per_block),
            2 << 20,
            "128 KiB a position over every layer"
        );
        assert_eq!(block.key_slack_bytes, 16 * 2_048 * 2);
        for (key, value) in [
            (Kv::ENCODING_INT4, Kv::ENCODING_FP16),
            (Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3),
            (Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3),
        ] {
            assert!(
                kv_block_bytes(&repr(&shape), key, value).is_err(),
                "{key}/{value} has no reader at a row of 2,048"
            );
        }
        // the streaming unit
        let q6_plane = |rows: u64, columns: u64| rows * (columns / 256) * 210;
        assert_eq!(q6_plane(2_048, 2_048), 3_440_640);
        assert_eq!(q6_plane(1_024, 2_048), 1_720_320);
        let bound = 4 * (q6_plane(2_048, 2_048) + 256) + 3 * (64 * q6_plane(1_024, 2_048) + 256);
        assert_eq!(streaming_unit_bound(&shape).expect("a unit"), bound);
        let q4_plane = |rows: u64, columns: u64| rows * (columns / 256) * 144;
        let widest_layer = 3 * q4_plane(2_048, 2_048)
            + q6_plane(2_048, 2_048)
            + 2 * 64 * q4_plane(1_024, 2_048)
            + 64 * q6_plane(2_048, 1_024);
        assert_eq!(
            widest_layer - 3 * q4_plane(2_048, 2_048) - q6_plane(2_048, 2_048),
            261_095_424,
            "the design note's expert planes of a layer whose down tensor is Q6_K"
        );
        assert!(widest_layer + 7 * 256 <= bound);
        // the vector table
        assert_eq!(
            routed_vector_elements(&shape, &moe),
            16 * (2 * 2_048 + 2_048 + 2_048 + 64 * 2_048) + 2_048
        );
        // the routed block's buffers, the S6 chain's: a sub-pass's pairs sorted into tiles of
        // sixteen rows, every expert's last tile partly filled, the table a power of two
        let page = CHARGE.page();
        let granule = CHARGE.granule();
        let routed = |rows: u64| -> Vec<u64> {
            let tiles = ((8 * rows).div_ceil(16) + 64).next_power_of_two();
            let sorted = 16 * tiles;
            [
                rows * 16 * 4,
                tiles * 4,
                sorted * 4,
                rows * 8 * 4,
                64 * 4,
                sorted * 2_048 * 2,
                sorted * 1_024 * 2,
                // the expert outputs, the gate's and up's `f32` rows inside them (2026-12-19)
                sorted * 2_048 * 4,
            ]
            .map(|bytes| bytes.max(4_096))
            .to_vec()
        };
        assert_eq!(
            routed(256).iter().sum::<u64>(),
            16_384 + 4_096 + 16_384 + 8_192 + 4_096 + (56 << 20)
        );
        for (seats, rows) in [(1, 256), (8, 256), (256, 256), (1_024, 256)] {
            assert_eq!(routed_rows(CHUNK_TOKENS, seats, false), rows);
            assert_eq!(
                routed_rows(8_192, seats, false),
                rows,
                "a long pass runs in sub-passes"
            );
            let buffers = routed_working_bytes(&moe, shape.hidden, rows);
            assert_eq!(buffers.to_vec(), routed(rows as u64));
            let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
            let answer = working_set_under(
                &repr(&shape),
                seats as u64,
                4_096,
                &precision,
                R9700_VRAM_TOTAL,
            )
            .expect("a working set");
            // the runner's second argument lane, for a chained greedy step (ABI 44 group 41)
            let mut runner = DispatchRunner::device_allocations(DispatchRunner::kernarg_kind());
            runner.extend(DispatchRunner::chain_lane_allocations(
                DispatchRunner::kernarg_kind(),
            ));
            let attention_only = counted(
                &runner,
                &ScheduleEngine::working_allocations(
                    &shape,
                    &NO_RECURRENCE,
                    seats,
                    shape.vocabulary,
                    16 * (2 * 2_048 + 2_048 + 2_048 + 64 * 2_048) + 2_048,
                    precision.pass,
                    precision.pass,
                    None,
                    None,
                ),
                &[],
            )
            .expect("the schedule's working set");
            assert_eq!(answer.allocations, attention_only.allocations + 8);
            let ledger: u64 = buffers.iter().map(|b| b.next_multiple_of(page)).sum();
            let budget: u64 = buffers
                .iter()
                .map(|b| b.next_multiple_of(page).next_multiple_of(granule))
                .sum();
            assert_eq!(answer.bytes, attention_only.bytes + ledger, "{seats} seats");
            assert_eq!(answer.budgeted, attention_only.budgeted + budget);
        }
    }

    /// **A Gemma 4 text shape's pool block is its rows'** (ADR-0016 amendment of 2026-12-02, slice 5): the block word
    /// answers E2B's 9 rows of 512 half-precision elements (`KvRows`; E4B's 14 rows of 1,024, the 12B's 42 of 2,048 and the
    /// 31B's 55 of 4,096), never the wire shape's
    /// 35 layers of 512, and
    /// refuses a narrow pair by name; every other placement word (`shape_of`, their one door) refuses the shape by the
    /// sentence that names the roads it has, and Bielik's shape still answers.
    ///
    /// **Mutation caught:** the block word reading the wire shape's figures, a narrow pair answered, `shape_of`
    /// answering the widest figures, or the reach priced at a block of every row (ABI 74).
    #[test]
    fn a_gemma4_text_shapes_block_is_its_rows() {
        use KvBlockBytesRepr as Kv;
        // E2B: 9 rows of 512; E4B: 14 rows of 1,024; the 12B: 42 rows of 2,048; the 31B: 55 rows of 4,096 (each layer
        // in the first row with room)
        let expected = [(9, 512), (14, 1024), (42, 2048), (55, 4096)];
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        assert_eq!(closed.len(), expected.len());
        for ((shape, _), (count, width)) in closed.into_iter().zip(expected) {
            let block = kv_block_bytes(&repr(&shape), Kv::ENCODING_FP16, Kv::ENCODING_FP16)
                .expect("the block");
            let rows = tenta_pool_runtime::KvRows::of(&shape).expect("the rows");
            assert_eq!((rows.rows(), rows.row_elements()), (count, width));
            assert_eq!(block.cache_layers as usize, count);
            assert_eq!(block.key_bytes_per_block, 16 * width as u64 * 2);
            assert_eq!(block.value_bytes_per_block, 16 * width as u64 * 2);
            assert_eq!(
                block.key_slack_bytes,
                crate::kernels::chunk::CACHE_SLACK_ROWS as u64 * width as u64 * 2
            );
            // **the reach is the table's blocks at one lane's block** (ABI 74): a lane holds `rows / lanes` of the rows
            let lanes = crate::kernels::gemma4::gemma4_lanes(&rows).lanes().len() as u64;
            assert_eq!(
                block.most_pool_bytes,
                tenta_cache::BlockTable::MOST_ADDRESSABLE_BLOCKS as u64
                    * (block.key_bytes_per_block + block.value_bytes_per_block)
                    * count as u64
                    / lanes
            );
            assert!(lanes > 1, "the rings lay a Gemma 4 pool out by its lanes");
            // **the FP8 cache is the 31B's alone** (ADR-0050 amendment of 2026-12-07): a byte an element, no scale
            let fp8 = kv_block_bytes(&repr(&shape), Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP8_E4M3);
            assert_eq!(
                crate::kernels::gemma4::gemma4_fp8_cache_runs(&shape),
                width == 4096,
                "{count} rows of {width}"
            );
            if width == 4096 {
                let fp8 = fp8.expect("the 31B's FP8 block");
                assert_eq!(fp8.key_bytes_per_block, 16 * width as u64);
                assert_eq!(fp8.value_bytes_per_block, 16 * width as u64);
                assert_eq!(fp8.most_pool_bytes, block.most_pool_bytes / 2);
            } else {
                assert!(matches!(fp8, Err(AmdPluginRefusal::PlacementUnanswered(_))));
            }
            assert!(matches!(
                kv_block_bytes(&repr(&shape), Kv::ENCODING_INT4, Kv::ENCODING_FP16),
                Err(AmdPluginRefusal::PlacementUnanswered(_))
            ));
            match shape_of(&repr(&shape)) {
                Err(AmdPluginRefusal::PlacementUnanswered(why)) => {
                    assert_eq!(why, GEMMA4_PRICED_BY_ITS_ROWS);
                }
                other => panic!("{other:?}"),
            }
            assert_eq!(plan_shape(&repr(&shape)).expect("the plan's shape"), shape);
        }
        let bielik = tenta_execution_artifact::dense_native_shapes()[0];
        shape_of(&repr(&bielik)).expect("Bielik's shape answers");
    }

    /// **One card's per-layer cut caches what the pool block prices** (ADR-0049 amendment of 2026-12-06, the a2
    /// review's Low): over every layer of each closed Gemma 4 shape, the key heads
    /// `tenta_tensor_parallel::residency::layer_cache_key_heads` gives one card, times the layer's own head width, sum to
    /// `tenta_pool_runtime::KvRows`' elements a position and to the half-precision bytes a position of this backend's
    /// block word (`cache_layers` rows of `key_bytes_per_block` over its positions). A pair's cut caches no less: each
    /// layer's key heads at least once over the cards.
    ///
    /// **Mutation caught:** a shared layer charged its producer's heads (E2B and E4B over the rows), a layer read at the
    /// widest kind's width or heads (the 12B's and the 31B's full layers), or the block word pricing a row that is not
    /// the rows' widest.
    #[test]
    fn one_cards_layer_cut_caches_what_the_gemma4_block_prices() {
        use KvBlockBytesRepr as Kv;
        use tenta_tensor_parallel::residency::{
            AttentionInputs, ShapeFacts, ShardEngine, layer_cache_key_heads,
        };
        let inputs = AttentionInputs::default();
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        for (shape, _) in closed {
            let wire = repr(&shape);
            let facts = ShapeFacts::of_abi(&wire, ShardEngine::Dense).expect("the facts");
            let cached = |ranks: usize| -> Vec<usize> {
                (0..shape.layers)
                    .map(|layer| {
                        let width = facts.of_layer(layer).head_dim;
                        layer_cache_key_heads(&facts, layer, ranks, inputs)
                            .iter()
                            .sum::<usize>()
                            * width
                    })
                    .collect()
            };
            let one_card: usize = cached(1).iter().sum();
            let rows = tenta_pool_runtime::KvRows::of(&shape).expect("the rows");
            assert_eq!(one_card, rows.elements_per_position(), "{}", shape.layers);
            let block =
                kv_block_bytes(&wire, Kv::ENCODING_FP16, Kv::ENCODING_FP16).expect("the block");
            assert_eq!(
                one_card as u64 * 2,
                block.cache_layers * block.key_bytes_per_block / block.block_positions,
                "{}",
                shape.layers
            );
            for (layer, (pair, one)) in cached(2).iter().zip(cached(1)).enumerate() {
                assert!(pair >= &one, "{} layer {layer}", shape.layers);
            }
        }
    }

    /// **The group placement refuses the Gemma 4 shares a rank's cut refuses, by the engine's sentence** (the review of
    /// `463f0f7d7`; ADR-0049 amendment of 2026-12-12): every pair is admitted (E4B's and the 31B's split by key heads,
    /// E2B's and the 12B's in two sequence slices); every three-card group is cut in three slices, no power of two, and
    /// refused by name.
    ///
    /// **Mutation caught:** the placement admitting a group its engine refuses at the load, a sliced layer's key head
    /// replicated, or a pair that splits by key heads refused.
    #[test]
    fn the_group_placement_refuses_the_gemma4_shares_a_rank_refuses() {
        use tenta_tensor_parallel::residency::{RankCutRefusal, ShapeFacts, ShardEngine};
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        let sliced = RankCutRefusal::SequenceSlices.reason();
        let admitted: Vec<(bool, bool)> = closed
            .iter()
            .map(|(shape, _)| {
                // the facts the placement reads off the wire are the engine's own (the review of `18e2da1fa`, L2)
                let facts = ShapeFacts::of_abi(
                    &repr(shape),
                    ShardEngine::of_schedule_class(tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS)
                        .expect("the class's engine"),
                )
                .expect("the facts");
                assert_eq!(facts, crate::kernels::gemma4::gemma4_facts(shape));
                let admit = |ranks: usize| match admit_gemma4_shares(&facts, ranks) {
                    Ok(()) => true,
                    Err(error) => {
                        assert_eq!(error.to_string(), sliced, "{ranks}");
                        false
                    }
                };
                (admit(2), admit(3))
            })
            .collect();
        assert_eq!(
            admitted,
            [(true, false), (true, false), (true, false), (true, false)]
        );
    }

    /// **A Gemma 4 group's placement is what its ranks' cut holds** (the review of `18e2da1fa`, L2): over every closed
    /// shape's pair (E4B's and the 31B's split by key heads, E2B's and the 12B's a grid of two slices), each rank's weight bytes are its window's (`gemma4_rank_window` over the same image's manifest, the
    /// bytes `cut_gemma4_ranks` places), its exchange its group state's, its block its own shape's rows stated over the
    /// model's, and its working set the whole program's.
    ///
    /// **Mutation caught:** a rank priced at the model's weights, at the dense engine's exchange bound or at the whole
    /// model's block, or a window cut by another reading of the model.
    #[test]
    fn a_gemma4_groups_placement_is_what_its_ranks_hold() {
        use crate::kernels::gemma4::rank_tests::{manifest_of, metadata_of};
        use tenta_tensor_parallel::residency::{ShapeFacts, ShardEngine, ShardModel};
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        for (shape, block) in &closed {
            let metadata = metadata_of(block);
            let manifest = manifest_of(&metadata);
            let facts = crate::kernels::gemma4::gemma4_facts(shape);
            let model = ShardModel::of_manifest(&manifest, &facts).expect("the model");
            let query = tenta_device::plugin::repr::TensorPlacementQueryRepr::new(
                2,
                (
                    KvBlockBytesRepr::ENCODING_FP16,
                    KvBlockBytesRepr::ENCODING_FP16,
                ),
                4,
                4096,
                0,
            );
            let wire = repr(shape);
            // the wire's facts are the engine's reading (the placement reads the former, the cut the latter)
            assert_eq!(
                ShapeFacts::of_abi(
                    &wire,
                    ShardEngine::of_schedule_class(tenta_execution_artifact::GEMMA4_SCHEDULE_CLASS)
                        .expect("the engine")
                )
                .expect("the wire's facts"),
                facts
            );
            let hash = tenta_device::plugin::repr::ContentHashRepr::of(
                &manifest.content_address().expect("an address"),
            )
            .expect("a hash");
            let answered = tensor_placement(
                &wire,
                (&manifest.encode().expect("the manifest's bytes"), hash),
                None,
                &query,
                (&[], &crate::kernels::precision::ModelPrecision::EXACT),
                None,
            );
            // a pair cut in sequence slices (E2B's, the 12B's) answers the grid of its slices
            let slices = tenta_tensor_parallel::residency::layered_slices(&facts, 2);
            let answer = answered.expect("the pair's placement");
            // **an FP8 cache asked of a group is priced as its ranks cut it**: the 31B's pair reads the FP8 cache, a
            // byte an element, half the half-precision block (ADR-0049 amendment of 2026-12-07)
            let fp8 = tenta_device::plugin::repr::TensorPlacementQueryRepr::new(
                2,
                (
                    KvBlockBytesRepr::ENCODING_FP8_E4M3,
                    KvBlockBytesRepr::ENCODING_FP8_E4M3,
                ),
                4,
                4096,
                0,
            );
            if crate::kernels::gemma4::gemma4_fp8_cache_runs(shape) {
                let asked_fp8 = tensor_placement(
                    &wire,
                    (&manifest.encode().expect("the manifest's bytes"), hash),
                    None,
                    &fp8,
                    (&[], &crate::kernels::precision::ModelPrecision::EXACT),
                    None,
                )
                .expect("the pair's placement under an FP8 cache");
                let halved: Vec<_> = answer
                    .iter()
                    .map(|placed| {
                        let mut placed = *placed;
                        placed.cache_bytes_per_block /= 2;
                        placed
                    })
                    .collect();
                assert_eq!(asked_fp8, halved, "{} layers", shape.layers);
            }
            // the host admits the answer: the widest kind's key heads in shares
            tenta_device::plugin::repr::admit_tensor_placement(&query, wire.kv_heads, &answer)
                .expect("the host admits the pair's placement");
            // (the widest kind's cut is the rank's layout: each kind by its own rule, ADR-0049 amendment of 2026-12-12)
            let widest =
                crate::kernels::gemma4::gemma4_widest_place(shape, 0, 2).expect("the place");
            assert_eq!(
                (answer[0].layout, answer[0].slices),
                if widest.sliced() {
                    (
                        tenta_device::plugin::repr::TensorPlacementRepr::LAYOUT_GRID,
                        2,
                    )
                } else {
                    (
                        tenta_device::plugin::repr::TensorPlacementRepr::LAYOUT_KEY_HEADS,
                        1,
                    )
                },
                "{} layers",
                shape.layers
            );
            let whole =
                kv_block_bytes(&wire, query.key_encoding, query.value_encoding).expect("the block");
            assert_eq!(answer.len(), 2);
            for (rank, placed) in answer.iter().enumerate() {
                let window = crate::kernels::gemma4::gemma4_rank_window(&model, rank, 2)
                    .expect("the window");
                assert_eq!(
                    placed.weight_bytes,
                    window.bytes(),
                    "{} rank {rank}",
                    shape.layers
                );
                // (the group state and, where the group splits the head, its buffer of whole logits rows)
                let head_tile = crate::kernels::gemma4::gemma4_manifest_head_tile(&wire, &manifest);
                assert_eq!(
                    placed.exchange_bytes,
                    crate::kernels::gemma4::gemma4_group_state_bytes(block.hidden as usize, 2)
                        + crate::kernels::gemma4::gemma4_head_rows_bytes(
                            block.vocabulary as usize,
                            head_tile,
                            2
                        )
                );
                // the rank's pool shape: a sliced pair's is the model's, so its pool's bytes are the uniform cut's
                // (ADR-0049 amendment of 2026-12-12)
                let pooled =
                    crate::kernels::gemma4::gemma4_pool_shape(shape, rank, 2).expect("pooled");
                let own = crate::kernels::gemma4::gemma4_rank_shape(shape, rank, 2).expect("own");
                if slices > 1 {
                    assert_eq!(pooled, *shape, "{} rank {rank}", shape.layers);
                } else {
                    assert_eq!(pooled, own, "{} rank {rank}", shape.layers);
                }
                let rows = tenta_pool_runtime::KvRows::of(&pooled).expect("the rows");
                // the rank's own block: its pool rows' keys and values in half precision a block's positions, stated a
                // row of the model's word (rounded up), over the slices it holds one of
                assert_eq!(
                    placed.cache_bytes_per_block,
                    (rows
                        .block_bytes(KV_BLOCK_POSITIONS as u64, 2)
                        .expect("a row's block")
                        * 2
                        * rows.rows() as u64)
                        .div_ceil(whole.cache_layers)
                        .div_ceil(slices as u64),
                    "{} rank {rank}",
                    shape.layers
                );
                let constants = metadata
                    .sources
                    .iter()
                    .filter(|source| source.destination_span == 1)
                    .map(|source| source.destination_offset + source.destination_length)
                    .max()
                    .unwrap_or(0);
                let working = crate::kernels::gemma4::gemma4_working_set_of(
                    block,
                    &crate::kernels::gemma4::gemma4_pool_shape(shape, rank, 2).expect("pooled"),
                    constants,
                    (4, 4096),
                    // (a pair rank holds its widest wave whole: a wide one where the group is cut in no sequence
                    // slices, on every road its products take, 2026-12-16)
                    crate::kernels::gemma4::Gemma4Waves::of(shape, 2, false),
                    &[],
                    (
                        crate::kernels::gemma4::gemma4_rank_spread_bytes(block, shape, rank, 2)
                            .expect("the spread region"),
                        crate::kernels::gemma4::gemma4_rank_table(shape, rank, 2)
                            .expect("the table"),
                    ),
                )
                .expect("the working set");
                assert_eq!(
                    (
                        placed.working_allocations,
                        placed.working_bytes,
                        placed.working_budgeted
                    ),
                    (working.allocations, working.bytes, working.budgeted)
                );
            }
        }
    }

    /// **A fine-tune of a closed Gemma 4 shape is priced as the closed shape** (ABI 75, the review of 07c963e22): a file
    /// with another vocabulary, context, rotary base and epsilon (the file's own, ADR-0070; `tenta_pool_runtime::layered_of`
    /// recognises its size by its layout) carries its layout through `plan_shape`, its block word answers the closed
    /// shape's block, and `shape_of` refuses it by the same sentence. A layout beside figures of no size is refused by
    /// the shared sentence on every word.
    ///
    /// **Mutation caught:** the block word or `plan_shape` keyed on the closed shapes (a fine-tune refused or priced by
    /// its widest figures), the layout dropped on the way, a fine-tune's rotary base held to its size's, or a layout of
    /// no size priced or refused as a size.
    #[test]
    fn a_gemma4_fine_tune_is_priced_as_its_closed_shape() {
        use KvBlockBytesRepr as Kv;
        let closed = tenta_execution_artifact::gemma4_text_shapes().expect("the closed shapes");
        for (shape, _) in closed {
            let mut tuned = shape;
            tuned.vocabulary += 256;
            tuned.context /= 2;
            // the rotary base and the epsilon are the file's own (ADR-0070 section 1.6)
            tuned.rope_base *= 2.0;
            tuned.epsilon *= 10.0;
            let wire = repr(&tuned);
            assert!(!wire.is_exactly(&shape));
            let read = plan_shape(&wire).expect("the fine-tune's shape");
            assert_eq!(read.kv_layout, shape.kv_layout);
            assert!(read.kv_layout.is_some());
            assert_eq!(read, tuned);
            let fp16 = |wire: &ModelShapeRepr| {
                kv_block_bytes(wire, Kv::ENCODING_FP16, Kv::ENCODING_FP16).expect("the block")
            };
            assert_eq!(fp16(&wire), fp16(&repr(&shape)));
            match shape_of(&wire) {
                Err(AmdPluginRefusal::PlacementUnanswered(why)) => {
                    assert_eq!(why, GEMMA4_PRICED_BY_ITS_ROWS);
                }
                other => panic!("{other:?}"),
            }
            let mut no_size_shape = wire;
            no_size_shape.hidden += 256;
            for answer in [
                shape_of(&no_size_shape).map(|_| ()),
                plan_shape(&no_size_shape).map(|_| ()),
                kv_block_bytes(&no_size_shape, Kv::ENCODING_FP16, Kv::ENCODING_FP16).map(|_| ()),
            ] {
                match answer {
                    Err(AmdPluginRefusal::PlacementUnanswered(why)) => {
                        assert_eq!(why, tenta_pool_runtime::LAYOUT_OF_NO_SIZE);
                    }
                    other => panic!("{other:?}"),
                }
            }
        }
    }

    /// **A routed shape loads under schedule class 4 alone, and a span or a shape the routed engine
    /// is not written for is refused by name** (slice S7): `admit_shape` — which every load's first
    /// weights write asks (`plugin::resident`) — admits OLMoE under class 4 and refuses it under
    /// classes 0 and 1 as a manifest the backend does not run (`INVALID`, never a lost device, the
    /// device's `RefusalReason` record coded `OTHER`), and refuses a class-4 manifest of a shape
    /// with no routed block. A tensor group's working set and a routed shape with a shared expert,
    /// a recurrence or grouped heads are refused by name.
    ///
    /// **Mutation caught:** a routed shape let through to the dense or the mixed engine (which
    /// would read its expert tensors as one dense feed-forward), class 4 refused for OLMoE, the
    /// refusal crossed as a device error, a span answered, or an odd routed shape placed.
    /// **The routed-stream profile goes with its class alone** (ADR-0068 section 13.4): a load naming
    /// schedule class 5 of a shape without a stream block, and a load of another class whose shape
    /// carries one, each answer a refusal that names the profile, its kind and its class, `INVALID`
    /// as a load's manifest refusal is; a placement word reads the stream block back.
    ///
    /// **Mutation caught:** the class let through to the `other` arm's generic refusal, a stream
    /// shape run by the routed or the plain mixed engine, or the stream block lost by a placement word.
    #[test]
    fn the_routed_stream_profile_goes_with_its_class_alone() {
        use tenta_device::plugin::repr::StreamShapeRepr;
        let named = |detail: &str| {
            detail.contains("qwen4-exp")
                && detail.contains("kind 14")
                && detail.contains("schedule class 5")
        };
        let stream = tenta_core_types::StreamShape {
            branches: 4,
            branch_rank: 320,
            index_heads: 4,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_budget: 2048,
            index_block: 4,
            table_layer: 1,
            table_rows: 320_001_536,
            table_width: 160,
            table_heads: 16,
            table_conv_kernel: 4,
            table_conv_dilation: 3,
            draft_layers: 1,
        };
        let streamed = ModelShape {
            stream: Some(stream),
            ..olmoe()
        };
        for (class, model) in [(5, &olmoe()), (4, &streamed), (1, &streamed)] {
            match admit_shape(class, model) {
                Err(refusal @ AmdPluginRefusal::ModelManifest(_)) => {
                    assert_eq!(refusal.status(), tenta_device::plugin::Status::INVALID);
                    assert!(named(&refusal.to_string()), "class {class}: {refusal}");
                }
                other => panic!("class {class}: {other:?}"),
            }
        }
        assert_eq!(
            repr(&streamed).stream,
            StreamShapeRepr::of(Some(&stream)),
            "the shape crosses with its stream block"
        );
        // the placement words read the stream block back: the mixed engine prices it
        assert_eq!(
            shape_of(&repr(&streamed))
                .expect("a stream shape is read")
                .stream,
            Some(stream)
        );
    }

    #[test]
    fn a_routed_load_is_admitted_under_class_four_alone_and_only_there() {
        let shape = olmoe();
        admit_shape(tenta_execution_artifact::MOE_SCHEDULE_CLASS, &shape)
            .expect("the routed engine runs OLMoE under class 4");
        let plain = ModelShape { moe: None, ..shape };
        for (class, model) in [(0, &shape), (1, &shape), (4, &plain)] {
            match admit_shape(class, model) {
                Err(refusal @ AmdPluginRefusal::ModelManifest(_)) => {
                    assert_eq!(refusal.status(), tenta_device::plugin::Status::INVALID);
                    let record = crate::plugin::reason::record_of(&refusal)
                        .expect("a load's refusal is the device's reason");
                    assert_eq!(
                        record.code,
                        tenta_device::plugin::repr::RefusalReasonRepr::OTHER
                    );
                    let detail = std::str::from_utf8(
                        record
                            .detail
                            .get(..record.detail_len as usize)
                            .expect("within the buffer"),
                    )
                    .expect("UTF-8");
                    assert!(
                        detail.contains("schedule class 4's"),
                        "class {class}: {detail}"
                    );
                }
                other => panic!("class {class}: {other:?}"),
            }
        }
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        // a rank of a routed tensor group holds the whole engine's working set (ADR-0049
        // amendment of 2026-12-07: its buffers are cut for the whole expert width)
        let working = |group| {
            working_set_in_group(&repr(&shape), 1, 4_096, &precision, R9700_VRAM_TOTAL, group)
                .expect("a routed working set")
        };
        let (card, rank) = (working(None), working(Some((2, None))));
        assert_eq!(
            (rank.bytes, rank.allocations),
            (card.bytes, card.allocations)
        );
        let moe = shape.moe.expect("routed");
        for (name, odd) in [
            (
                "a shared expert",
                ModelShape {
                    moe: Some(MoeShape {
                        shared_experts: 1,
                        shared_width: 1_024,
                        ..moe
                    }),
                    ..shape
                },
            ),
            (
                "a leading dense layer",
                ModelShape {
                    moe: Some(MoeShape {
                        moe_layers: 15,
                        ..moe
                    }),
                    ..shape
                },
            ),
            (
                "grouped heads",
                ModelShape {
                    kv_heads: 4,
                    kv_elements: 512,
                    ..shape
                },
            ),
            (
                "a recurrence",
                ModelShape {
                    recurrence: Some(NO_RECURRENCE),
                    ..shape
                },
            ),
        ] {
            match engine_of(&odd) {
                Err(AmdPluginRefusal::PlacementUnanswered(why)) => {
                    assert!(why.starts_with("the routed engine"), "{name}: {why}");
                }
                other => panic!("{name}: {other:?}"),
            }
        }
    }

    /// `bielik-7b-Q4_K_M.gguf`'s shape, as its header declares it.
    fn bielik_7b() -> ModelShape {
        ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 40,
            hidden: 4_096,
            feed_forward: 11_264,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            kv_elements: 1_024,
            rotary_dim: 128,
            rope_base: 1_000_000.0,
            epsilon: 1e-5,
            context: 32_768,
            vocabulary: 32_128,
            recurrence: None,
        }
    }

    /// **An encoder no decoder engine runs is answered the nominal block only in the post-norm block's geometry**:
    /// RoBERTa-large's shape (no rotary, as many key heads as query heads, the heads filling the width) is answered the
    /// half-precision rows of its width, and a rotary-less decoder with grouped heads, which neither engine runs, is
    /// still refused, as is any pair but the half-precision one.
    ///
    /// **Mutation caught:** dropping the grouped-heads condition answers the grouped shape.
    #[test]
    fn only_the_post_norm_geometry_is_answered_a_nominal_block() {
        use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
        let roberta = ModelShape {
            layers: 24,
            hidden: 1_024,
            feed_forward: 4_096,
            query_heads: 16,
            kv_heads: 16,
            head_dim: 64,
            kv_elements: 1_024,
            rotary_dim: 0,
            rope_base: 0.0,
            context: 8_192,
            vocabulary: 128_064,
            ..bielik_7b()
        };
        let block = kv_block_bytes(&repr(&roberta), Kv::ENCODING_FP16, Kv::ENCODING_FP16)
            .expect("the post-norm geometry's block");
        assert_eq!(
            block.key_bytes_per_block,
            KV_BLOCK_POSITIONS as u64 * 2 * 1_024
        );
        assert!(kv_block_bytes(&repr(&roberta), Kv::ENCODING_INT4, Kv::ENCODING_FP16).is_err());
        let grouped = ModelShape {
            kv_heads: 4,
            kv_elements: 256,
            ..roberta
        };
        assert!(
            kv_block_bytes(&repr(&grouped), Kv::ENCODING_FP16, Kv::ENCODING_FP16).is_err(),
            "a rotary-less grouped decoder no engine runs is refused"
        );
    }

    /// **The placement words answer one card's whole block, and a pair's rank caches half of it
    /// where its cut splits the attention** (ABI 23): group 18's block is every key head's — no
    /// environment variable halves it any more — and the dense engine's cut caches four of Bielik
    /// 7B's eight key heads a card over a half-precision cache, the residency rule group 25's
    /// placement answers each rank by.
    ///
    /// **Mutation caught:** the words' block halved for a group (the host would halve it again from
    /// the rank's answer), or the dense engine's cut left out of the residency rule.
    #[test]
    fn the_words_answer_one_cards_block_and_a_pair_caches_half_of_it() {
        use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
        let bielik = bielik_7b();
        let block =
            kv_block_bytes(&repr(&bielik), Kv::ENCODING_FP16, Kv::ENCODING_FP16).expect("a block");
        assert_eq!(
            block.key_bytes_per_block,
            KV_BLOCK_POSITIONS as u64 * 2 * bielik.kv_elements as u64
        );
        let inputs = tenta_tensor_parallel::residency::AttentionInputs::default();
        let facts = crate::kernels::chunk::dense_facts(bielik.layers, bielik.query_heads, None);
        assert!(crate::kernels::chunk::dense_cache_split(&facts, 2, false));
        assert_eq!(
            tenta_tensor_parallel::residency::cache_key_heads(&facts, 2, inputs),
            [4, 4]
        );
    }

    /// `jina-v5-small-retrieval-Q5_K_M.gguf`'s shape, as its header declares it: dense `qwen3`.
    fn jina_v5_small() -> ModelShape {
        ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 28,
            hidden: 1_024,
            feed_forward: 3_072,
            query_heads: 16,
            kv_heads: 8,
            head_dim: 128,
            kv_elements: 1_024,
            rotary_dim: 128,
            rope_base: 3_500_000.0,
            epsilon: 1e-6,
            context: 40_960,
            vocabulary: 151_936,
            recurrence: None,
        }
    }

    /// **The Qwen3.5 0.8B and 4B run** (TF-P02-104; they were refused by name here, TF-P02-077 review
    /// M-6): their attention heads (8 of 256 over 2, 16 over 4, four query heads to a key head) have
    /// a prompt program each, and the placement reports answer for them. A width no program is
    /// written for (12 heads of 256 over 2, six to a key head, as a whole model) is still refused
    /// `INVALID` by name before any load, and a load that reaches the cut is refused as a manifest
    /// the backend does not run — never as a lost device. The 27B hybrid, Bielik and dense `qwen3`
    /// still run.
    ///
    /// **Mutation.** Drop the attention check from `mixed_runs`: the reports answer for the
    /// unwritten width and a load reaches the cut, which crossed as `DEVICE_LOST`.
    #[test]
    fn the_small_qwen35_hybrids_run_and_an_unwritten_width_is_refused_by_name_before_any_load() {
        use KvBlockBytesRepr as Kv;
        let qwen35_08b = ModelShape {
            layers: 24,
            hidden: 1_024,
            feed_forward: 3_584,
            query_heads: 8,
            kv_heads: 2,
            kv_elements: 512,
            context: 262_144,
            recurrence: Some(RecurrenceShape {
                gdp: None,
                state: 128,
                key_heads: 16,
                value_heads: 16,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
            ..qwen38_27b()
        };
        let qwen35_4b = ModelShape {
            layers: 32,
            hidden: 2_560,
            feed_forward: 9_216,
            query_heads: 16,
            kv_heads: 4,
            kv_elements: 1_024,
            recurrence: Some(RecurrenceShape {
                gdp: None,
                state: 128,
                key_heads: 16,
                value_heads: 32,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
            ..qwen35_08b
        };
        for (name, shape) in [("0.8B", qwen35_08b), ("4B", qwen35_4b)] {
            kv_block_bytes(&repr(&shape), Kv::ENCODING_FP16, Kv::ENCODING_FP16)
                .unwrap_or_else(|refusal| panic!("{name}: a pool block: {refusal}"));
            working_set(&repr(&shape), 1, 4_096, CHUNK_TOKENS as u64, None)
                .unwrap_or_else(|refusal| panic!("{name}: a working set: {refusal}"));
            admit_shape(1, &shape).unwrap_or_else(|refusal| panic!("{name}: the load: {refusal}"));
        }
        // six query heads to a key head over two key heads, as a whole model, has no program
        let unwritten = ModelShape {
            query_heads: 12,
            ..qwen35_08b
        };
        let refusal = kv_block_bytes(&repr(&unwritten), Kv::ENCODING_FP16, Kv::ENCODING_FP16)
            .expect_err("no pool for a hybrid no program runs");
        assert_eq!(refusal.status(), tenta_device::plugin::Status::INVALID);
        assert!(
            refusal
                .to_string()
                .contains("runs no hybrid of these widths"),
            "{refusal}"
        );
        assert!(working_set(&repr(&unwritten), 1, 4_096, CHUNK_TOKENS as u64, None).is_err());
        match admit_shape(1, &unwritten) {
            Err(refusal @ AmdPluginRefusal::ModelManifest(_)) => {
                assert_eq!(refusal.status(), tenta_device::plugin::Status::INVALID);
                assert!(
                    refusal
                        .to_string()
                        .contains("does not run this model's shape"),
                    "{refusal}"
                );
            }
            other => panic!("the load's refusal: {other:?}"),
        }
        for (name, class, shape) in [
            ("27B", 1, qwen38_27b()),
            ("Bielik 7B", 0, bielik_7b()),
            ("jina v5", 1, jina_v5_small()),
        ] {
            admit_shape(class, &shape).unwrap_or_else(|refusal| panic!("{name}: {refusal}"));
        }
    }

    /// **The load's shape check asks the engine of the manifest's class, not any engine**
    /// (TF-P02-077 second review, LOW 2): the 27B's shape and jina v5's run on the mixed engine
    /// only, so a class-0 manifest of either is refused by the dense engine's rules — by name, as
    /// the load's refusal (`INVALID`), never as a lost device — although "does any engine run it"
    /// answers yes for both. An epsilon of zero and an unknown class are refused the same way.
    ///
    /// **Mutation.** Ask whether any engine runs the shape, or drop the epsilon check: a row fails.
    #[test]
    fn the_load_admits_a_shape_for_its_own_class_only() {
        let refused = |class: u32, shape: &ModelShape, needle: &str| match admit_shape(class, shape)
        {
            Err(refusal @ AmdPluginRefusal::ModelManifest(_)) => {
                assert_eq!(refusal.status(), tenta_device::plugin::Status::INVALID);
                assert!(refusal.to_string().contains(needle), "{refusal}");
            }
            other => panic!("class {class}: {other:?}"),
        };
        refused(0, &qwen38_27b(), "dense engine (schedule class 0)");
        refused(0, &jina_v5_small(), "dense engine (schedule class 0)");
        assert!(engine_of(&qwen38_27b()).is_ok() && engine_of(&jina_v5_small()).is_ok());
        refused(
            0,
            &ModelShape {
                epsilon: 0.0,
                ..bielik_7b()
            },
            "an RMS epsilon of 0",
        );
        refused(2, &bielik_7b(), "schedule class 2 has no engine");
    }

    /// **A dense `qwen3` shape is placed as the mixed engine's attention-only schedule**
    /// (TF-P02-079): the dense engine is cut for one width this shape is not, so the reports answer
    /// for the engine that loads it — a cache of every layer with the schedule's slack, the
    /// schedule's working set, and the half-precision reader only.
    ///
    /// **Mutation.** Send a shape with no recurrence to the dense engine unconditionally: every
    /// report refuses and this fails; admit the narrow pair for it: the refusal assertion fails.
    #[test]
    fn a_dense_qwen3_shape_is_placed_on_the_attention_only_schedule() {
        use KvBlockBytesRepr as Kv;
        let shape = jina_v5_small();
        assert_eq!(
            engine_of(&shape).expect("an engine runs it"),
            ShapeEngine::Mixed(NO_RECURRENCE)
        );
        assert_eq!(
            engine_of(&bielik_7b()).expect("the dense engine"),
            ShapeEngine::Dense
        );
        let blocks = kv_block_bytes(&repr(&shape), Kv::ENCODING_FP16, Kv::ENCODING_FP16)
            .expect("a half-precision pool");
        assert_eq!(blocks.cache_layers, 28);
        assert_eq!(
            blocks.key_slack_bytes,
            crate::kernels::schedule::CACHE_SLACK_ROWS as u64 * 2 * 1_024
        );
        assert!(
            kv_block_bytes(&repr(&shape), Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3).is_err(),
            "the attention-only schedule reads a half-precision cache only"
        );
        working_set(
            &repr(&shape),
            4,
            4_096,
            CHUNK_TOKENS as u64,
            R9700_VRAM_TOTAL,
        )
        .expect("the schedule's working set");
        window_of(&shape).expect("a streaming window");
        let mut odd = shape;
        odd.query_heads = 12;
        assert!(
            engine_of(&odd).is_err(),
            "no program has twelve heads of 128"
        );
        // Qwen3-Reranker 4B (TF-P02-079 slice 4): thirty-two heads of 128 at width 2560.
        let reranker_4b = ModelShape {
            layers: 36,
            hidden: 2_560,
            feed_forward: 9_728,
            query_heads: 32,
            vocabulary: 151_669,
            ..shape
        };
        assert_eq!(
            engine_of(&reranker_4b).expect("an engine runs it"),
            ShapeEngine::Mixed(NO_RECURRENCE)
        );
        working_set(
            &repr(&reranker_4b),
            4,
            4_096,
            CHUNK_TOKENS as u64,
            R9700_VRAM_TOTAL,
        )
        .expect("the 4B's working set");
        let mut unaligned = reranker_4b;
        unaligned.feed_forward = 9_700;
        assert!(
            engine_of(&unaligned).is_err(),
            "a width the products cannot step through"
        );
    }

    /// **The streaming window is the slots and the bounce buffer, each a slot at the granule, over
    /// a unit bound that is every matrix of a layer at the widest encoding** (ADR-0040).
    ///
    /// `bielik-7b`'s bound by hand: seven planes at `Q6_K` (210 bytes a 256-element block) plus a
    /// 256-byte gap each — `2 × 4096² + 2 × 1024 × 4096 + 3 × 11264 × 4096` elements — which is
    /// 147 949 312 bytes; its real `Q4_K_M` layers are smaller, and a real layer past the bound is
    /// refused where the load cuts its slots.
    ///
    /// **Mutation.** Charge the window as the slots alone (the bounce buffer uncharged), answer
    /// another slot count, or drop a plane's gap: a row fails.
    #[test]
    fn the_streaming_window_charges_its_slots_and_its_bounce_buffer() {
        assert_eq!(
            streaming_unit_bound(&bielik_7b()).expect("a dense bound"),
            147_949_312
        );
        let granule = CHARGE.granule();
        for shape in [bielik_7b(), qwen38_27b()] {
            let (unit, window) = window_of(&shape).expect("a window");
            assert_eq!(
                window,
                unit.div_ceil(granule) * granule * (STAGING_SLOTS as u64 + 1)
            );
            let report = streaming_window(&repr(&shape), STAGING_SLOTS as u64, 1_758_105_600)
                .expect("answered");
            assert_eq!(
                (report.slots, report.unit_bytes, report.window_bytes),
                (STAGING_SLOTS as u64, unit, window)
            );
            // The manifest's tail, read by the caller, is echoed as the resident bytes.
            assert_eq!(report.resident_bytes, 1_758_105_600);
            assert_eq!(report.units, shape.layers as u64);
            report
                .admit(STAGING_SLOTS as u64, shape.layers as u64)
                .expect("the host admits the backend's own report");
            for slots in [1, STAGING_SLOTS as u64 + 1] {
                assert!(
                    streaming_window(&repr(&shape), slots, 0).is_err(),
                    "{slots}"
                );
            }
        }
    }

    /// **The working set predicted from the shape is the one the engine opened on the card**, for
    /// both engines (ADR-0039).
    ///
    /// The two figures are `PlacementLedgerRepr::working` as the reference binary at `8267c88f`
    /// printed it for `serve --positions 4096 --seats 2` on `0000:07:00.0` — `working=512950272`
    /// for `qwen38-27b` and `working=143921152` for `bielik-7b` (TF-P02-068 S4, `raw/c4/serve`) —
    /// so this holds the arithmetic to a measurement rather than to a second copy of itself. The
    /// mixed engine's row-table buffer grew by 86 016 bytes to hold a packed pass's two rotary
    /// tables (TF-P02-079 review MEDIUM-3), and the same command printed `working=513036288` for
    /// `qwen38-27b` after it (`raw/review-fix-m3-qwen38-working-server.log`). The
    /// on-card witness of the same equality, taken through the ABI before and after a real load,
    /// is `examples/working-set-prediction.rs`.
    ///
    /// **Mutation.** Change any byte list an engine allocates from, drop the runner, the page
    /// rounding or a buffer, or count a host buffer: one of the two figures moves, and this fails.
    #[test]
    fn the_predicted_working_set_is_the_ledgers_for_both_engines() {
        let qwen = working_set(&repr(&qwen38_27b()), 2, 4_096, 256, R9700_VRAM_TOTAL)
            .expect("the mixed engine is sized");
        // **Speculation phase 2 grows the mixed engine's figure by its verify pass**: a shadow of
        // each seat's recurrent state and window (2 x 151 MiB here), the recurrence inputs the commit
        // replays (`verify_saved`: two passes' worth, 64 rows over 48 layers, so a seat waiting for
        // its commit keeps its own while another pass runs) and row-wide buffers cut for 32 verify
        // rows rather than 16 batched ones. 985 149 440 against the 513 495 040 the reference binary
        // printed; the on-card equality of prediction and ledger is retaken in
        // `evidence/TF-P02-021/speculation-phase2-20261013/`.
        // One mebibyte more since the code buffer grew to five MiB for the Quark MXFP4 profile's ten
        // programs (TF-P02-095), 64 KiB more for the FP8 cache's two prompt attentions (S23), and
        // 192 KiB more for the five one-key-head share programs (ADR-0049 S24-7), and 576 KiB more
        // for the dense engine's fifteen share programs (ADR-0049 S24-7b), and 192 KiB more for the
        // grid's five slice programs (ADR-0049 S24-8), and 64 KiB more for the decode batch's 48-
        // and 64-token MXFP4 products (TF-P02-101), and 64 KiB more for the streamed gated product
        // of 64 tokens (TF-P02-131), and 64 KiB more for the IMROPE rotary (ADR-0065 S4a-2) and the
        // one page of its position table, a prompt chunk's sixteen bytes a row, and 64 KiB more for
        // the code buffer's hundred-and-second granule (the routed engine's prompt attention and
        // append, ADR-0066) and 64 KiB more for its hundred-and-third (its decode and verify-row
        // readers), and 256 KiB more for its hundred-and-fourth to hundred-and-seventh (its routed
        // feed-forward's six programs), and 64 KiB more for the hundred-and-eighth (lever B's two
        // shared verify attentions, TF-P02-104), and 128 KiB more for the hundred-and-ninth and
        // hundred-and-tenth (the dispatch levers' gate and head preparation, TF-P02-104), and, for the chained
        // greedy step (ABI 44 group 41), 768 KiB more for its runner's second argument arena and
        // 48 KiB more for its two pages of row tables (its `ChainIds` fits the hundred-and-tenth),
        // and 128 KiB more for the hundred-and-eleventh and hundred-and-twelfth (the DSpine
        // drafter's block attention and code bridge, TF-P02-104 S3), and 192 KiB more for the
        // hundred-and-thirteenth to fifteenth (its head's candidate resolve, its rows' rotary and its all-seats attention, S4, one granule each), and 64 KiB more for the
        // hundred-and-sixteenth (that attention over a rank's 16 and 8 heads and the split drafter's exchange sum, S4), and 64 KiB
        // more for the hundred-and-seventeenth (the W4A8 decode and verify product prototypes, S2-3), and 64 KiB more for the
        // hundred-and-eighteenth (the decode-activation FP8 option's per-token quantization, TF-P02-104), and 64 KiB more
        // for the hundred-and-nineteenth (its gated activation's E4M3 form, S2-2), and 64 KiB more for the
        // hundred-and-twentieth (the speculative pick of ABI 46), and 64 KiB more for the hundred-and-twenty-first
        // (lever B's shared verify attentions of five and six waves, TF-P02-104), and 64 KiB more for the
        // hundred-and-twenty-second (the rerank over a `Q6_K` head, DSpine over a quantized head), and 192 KiB more for the
        // hundred-and-twenty-third to fifth (the FP8 W8A8 quantizer and products, TF-P02-139), and 64 KiB more for
        // the hundred-and-twenty-sixth (the NVFP4 prompt product with the shared unpack, TF-P02-139), and 64 KiB
        // more for the hundred-and-twenty-seventh and 64 KiB for the hundred-and-twenty-eighth (the dense
        // engine's FP8 prompt and decode attentions, ADR-0050 amendment of 2026-11-27).
        // A run may carry the ABI's thirty-two tokens since S27; the pass's rows and its sixteen
        // banks of row tables (one a distinct run length) are unchanged at two seats.
        // The state and window buffers are one record a slot since the state layout (TF-P02-104,
        // 2026-11-14): one allocation fewer and a tail page a slot.
        // The zero seed a record's clearing reads is cut with the working set since 2026-11-16 (it
        // was cut at the first sequence's clearing and priced nowhere): 64 KiB and one allocation.
        // The code buffer is a hundred and forty-one modules since Gemma 4's `Q4_0` and `F16` products, a hundred and
        // forty-two since the lone decode row's two `Q4_K` products, a hundred and forty-three since Gemma 4's DFlash
        // drafter attentions, a hundred and forty-eight since the qwen4exp programs (ADR-0068), a hundred and fifty since its sigmoid
        // output gate's three, a hundred and fifty-five since the delta rule over split bfloat16 halves (2026-12-10), a
        // hundred and fifty-six since the qwen4exp prompt attention's head-rows program (2026-12-11), a hundred and
        // fifty-seven since the MLX affine column forms (2026-12-11), a hundred and sixty-one since the routed engine's
        // share programs and the column copy (OLMoE's split cache).
        // And a hundred and sixty-four since Qwen4's tensor group's share programs (ADR-0049 amendment of 2026-12-11),
        // a hundred and sixty-five since a pair rank's share of Gemma 4's DFlash drafter attentions, a hundred and
        // sixty-six since the reranker's two share prompt attentions (its split cache), a hundred and sixty-seven
        // since a small hybrid's key-head share prompt attention, a hundred and sixty-eight since a pair rank's share of
        // Qwen4's DFlash 2 drafter attention (2026-12-15), a hundred and sixty-nine since the `Q4_0` product's 128-token
        // tile (2026-12-16).
        // (128 KiB more since the drafter's mask of the words it never proposes and Gemma 4 12B's DFlash drafter attentions,
        // 2026-12-16)
        // (64 KiB more since the persistent kernel's stage 0 probe, 2026-12-17)
        // (768 KiB more since the persistent routed block, 2026-12-17: six programs' code and the runners' phase tables)
        // (128 KiB more since VoxCPM2's element operations and its two attentions, 2026-12-18)
        // (64 KiB more since Qwen4's router partials for a prompt pass's rows, 2026-12-18, and 64 KiB more since its
        // experts' tile gate and up with their activation, 2026-12-19)
        // (192 KiB more since the persistent program's stage 2: the bodies of the stream's norm, the BF16 one-row
        // product, the convolution and the element operations, and the load-only prefetch with its body, 2026-12-19)
        // (64 KiB more since VoxCPM2's three `Q4_K` step tiles, 2026-12-19)
        // (192 KiB more since Muse Glimmer's `Q4_K` x INT8 quantizer and its four tiles, 2026-12-19)
        // (64 KiB more since Muse Glimmer's two DFlash2 drafter attentions, one card's and a rank's, 2026-12-19)
        // (320 KiB more since NemoChonk Nano's prompt block on the matrix units: ten programs, 2026-12-23)
        // (128 KiB more since its sparse attention's seven programs in place of three, 2026-12-23)
        // (192 KiB more since its prompt products of `Q6_K`, `IQ3_S` and `IQ3_XXS`, four programs, 2026-12-23)
        // (64 KiB more since a lone row's `IQ3` products and the join of its attention's runs, two programs, 2026-12-23)
        // (448 KiB more since the products of Nano's `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ2` and `IQ1` types, thirteen programs,
        // 2026-12-23)
        // (192 KiB more since a Nano step decides on the cards: the route, the decays' exponents, the position's codes,
        // the visit of the streams and the experts' reduction, five programs, 2026-12-23)
        // (1,088 KiB more since a Nano step takes 32 rows over 16-bit codes: twenty-one products over the codes and fourteen
        // programs of a step in place of five, 2026-12-24)
        // (30,765,056 bytes and one allocation less since the queue's context-save area is host memory, 2026-12-24)
        // (384 KiB more since NemoChonk Nano drafts with its own prediction head: the head's rows, its ring's attention, the
        // coarse pick of its token and the rows of a verify that may go, ten programs, 2026-12-24)
        // (256 KiB more since Nano's experts lie by their columns, its index is asked on the matrix unit and its head's
        // token is sought by coarse codes, 2026-12-25)
        // (128 KiB more since a step of 33 to 48 rows has its own products of `Q4_0`, `Q4_K`, `Q5_K` and `Q6_K`, four
        // programs, 2026-12-25)
        // (64 KiB more since Nano's prompt router reads halves on the matrix unit, one program, 2026-12-25)
        // (64 KiB more since Nano's attention over picked positions runs on the matrix unit, two programs, 2026-12-26)
        // (128 KiB less since Nano's prediction head is one more sparse layer of the target's programs, 2026-12-27)
        // (64 KiB more since the head finds the rows a check kept on the card, one program, 2026-12-27)
        // (64 KiB more since the up product of a step has a program of its own, 2026-12-27)
        // (192 KiB more for Nano's four programs for local draws and point judgments, 2026-12-28)
        // (64 KiB more since Nano's BF16 products by 128 token rows, two programs in the buffer of all programs, 2027-01-01)
        // (64 KiB more since the BF16 products of Nano's experts, two programs in the same buffer, 2027-01-01)
        // (167,383,040 bytes and one allocation more since a prompt pass of this shape stops at a layer's end: two passes'
        // residual rows of 5,242,880 bytes, the pass's own and its drafter's, and a copy of the seat's record of
        // 156,893,184, 2026-12-25)
        let cut = 167_383_040;
        assert_eq!(qwen.bytes, 964_308_992 + 4_194_304 + cut);
        assert_eq!(qwen.allocations, 38);
        // **One seat** (S27): its verify pass is cut for one whole 32-token run, as two seats'
        // is, rather than one sixteen-token block: 579 207 168 before, 93 270 016 more.
        let one = working_set(&repr(&qwen38_27b()), 1, 4_096, 256, R9700_VRAM_TOTAL)
            .expect("the mixed engine is sized at one seat");
        // (256 KiB more since the code buffer holds Gemma 4's `Q4_0` and `F16` products)
        // (and 64 KiB more for the lone decode row's two `Q4_K` products, and 64 KiB more for the qwen4exp prompt
        // attention's head-rows program, and 64 KiB more for the MLX affine column forms)
        // (and 192 KiB more for Qwen4's tensor group's share programs, and 64 KiB more for a pair rank's share of Gemma 4's
        // DFlash drafter attentions, and 64 KiB more for the reranker's two share prompt attentions, and 64 KiB more
        // for a small hybrid's key-head share prompt attention, and 64 KiB more for the `Q4_0` product's 128-token tile)
        // (128 KiB more since the drafter's mask of the words it never proposes and Gemma 4 12B's DFlash drafter attentions,
        // 2026-12-16)
        // (64 KiB more since the persistent kernel's stage 0 probe, 2026-12-17)
        // (768 KiB more since the persistent routed block, 2026-12-17: six programs' code and the runners' phase tables)
        // (128 KiB more since VoxCPM2's element operations and its two attentions, 2026-12-18)
        // (64 KiB more since Qwen4's router partials for a prompt pass's rows, 2026-12-18, and 64 KiB more since its
        // experts' tile gate and up with their activation, 2026-12-19)
        // (192 KiB more since the persistent program's stage 2: the bodies of the stream's norm, the BF16 one-row
        // product, the convolution and the element operations, and the load-only prefetch with its body, 2026-12-19)
        // (30,765,056 bytes and one allocation less since the queue's context-save area is host memory, 2026-12-24)
        assert_eq!(one.bytes, 650_514_432 + 4_194_304 + cut);
        // The thirty-two after the budget's baseline, each rounded up to two mebibytes: what a
        // budget loses to it. Before speculation phase 2 this was 513 802 240, and the card agreed:
        // `qwen38-27b` at `@8GiB` placed `weights_on_card=7472152576` out of 8 589 934 592, which
        // left exactly that, the 512 MiB headroom and a 64 MiB cache (TF-P02-029 S7 §7). The verify
        // buffers above add 473 956 352, and the IMROPE position table (ADR-0065 S4a-2) one more
        // allocation of 2 MiB; the state records (one buffer where the state and the window were
        // two, 2026-11-14) one allocation of 2 MiB fewer.
        // The zero seed (2026-11-16) one granule more. Since 2026-11-17 every pool kind charges the
        // runner too (its 48,234,496 bytes in whole granules, a granule more since the code buffer
        // passed 8 MiB with the FP8 share programs, and one more since it passed 10 MiB with the routed engine's share
        // programs: it is allocated at the load, after every reading the host plans by), so the engine's part is the
        // budget less it.
        // The Nano sparse attention programs took the code past 12 MiB, and its steps of 32 rows past the next granule.
        // The queue's context-save area, fifteen granules, is host memory since 2026-12-24.
        // What a cut keeps takes eighty granules, 2026-12-25.
        let (runner, cut) = (23_068_672, 80 * (2 << 20));
        assert_eq!(qwen.budgeted, 989_855_744 + runner + cut);
        assert_eq!(
            qwen.budgeted - runner - cut - 513_802_240 - (2 << 20),
            473_956_352
        );
        let bielik = working_set(&repr(&bielik_7b()), 2, 4_096, 256, R9700_VRAM_TOTAL)
            .expect("the dense engine is sized");
        // Speculation phase 2: the scalar single step's four buffers are gone, and the slicing
        // scratch and the host rows are cut for every row a pass carries (64 verify rows), so a
        // single step attends with its own slicing inside a batched pass. 144 379 904 before.
        // 576 KiB more for the dense engine's fifteen share programs in the code buffer (S24-7b),
        // and 64 KiB more for its ninety-ninth granule (the IMROPE rotary, ADR-0065 S4a-2), and
        // 128 KiB more for its hundred-and-second and hundred-and-third (the routed engine's
        // attention programs, ADR-0066), and 256 KiB more for its hundred-and-fourth to
        // hundred-and-seventh (the routed feed-forward's six programs), and 64 KiB more for its
        // hundred-and-eighth (lever B's two shared verify attentions, TF-P02-104), and 128 KiB more
        // for its hundred-and-ninth and hundred-and-tenth (the dispatch levers' gate and head
        // preparation, TF-P02-104), and 64 KiB more for its hundred-and-twenty-first (lever B's shared
        // verify attentions of five and six waves, TF-P02-104), and 64 KiB more for its
        // hundred-and-twenty-second (the rerank over a `Q6_K` head), and 192 KiB more for its
        // hundred-and-twenty-third to fifth (the FP8 W8A8 quantizer and products, TF-P02-139), and 64 KiB more
        // for its hundred-and-twenty-sixth (the NVFP4 prompt product with the shared unpack, TF-P02-139), and
        // 128 KiB more for its hundred-and-twenty-seventh and eighth (its own FP8 prompt and decode
        // attentions, ADR-0050 amendment of 2026-11-27), and 576 KiB more for the nine after them
        // (the sixteen FP8 programs of a tensor group's shares), and 256 KiB more for the four after them
        // (Gemma 4's `Q4_0` and `F16` products), and 64 KiB more for the lone decode row's two `Q4_K` products, and
        // 768 KiB more in an allocation of its own for the second argument lane a chained step publishes into (ABI 44
        // group 41), and 64 KiB more for the qwen4exp prompt attention's head-rows program (2026-12-11), and 64 KiB
        // more for the MLX affine column forms (2026-12-11).
        // and 192 KiB more for Qwen4's tensor group's share programs (ADR-0049 amendment of 2026-12-11), and 64 KiB more
        // for a pair rank's share of Gemma 4's DFlash drafter attentions, and 64 KiB more for the reranker's two share
        // prompt attentions, and 64 KiB more for a small hybrid's key-head share prompt attention, and 64 KiB more for
        // the `Q4_0` product's 128-token tile, and 128 KiB more for the drafter's mask and Gemma 4 12B's DFlash drafter
        // attentions (2026-12-16)
        // (64 KiB more since the persistent kernel's stage 0 probe, 2026-12-17)
        // (768 KiB more since the persistent routed block, 2026-12-17: six programs' code and the runners' phase tables)
        // (128 KiB more since VoxCPM2's element operations and its two attentions, 2026-12-18)
        // (64 KiB more since Qwen4's router partials for a prompt pass's rows, 2026-12-18, and 64 KiB more since its
        // experts' tile gate and up with their activation, 2026-12-19)
        // (192 KiB more since the persistent program's stage 2: the bodies of the stream's norm, the BF16 one-row
        // product, the convolution and the element operations, and the load-only prefetch with its body, 2026-12-19)
        // (30,765,056 bytes and one allocation less since the queue's context-save area is host memory, 2026-12-24)
        assert_eq!(bielik.bytes, 127_287_296 + 4_194_304);
        assert_eq!(bielik.allocations, 24);
        assert_eq!(bielik.admit(), Ok(()));
        assert_eq!(qwen.admit(), Ok(()));
        // The dense working set does not move with the seats, and the mixed one does.
        assert_eq!(
            working_set(&repr(&bielik_7b()), 8, 4_096, 256, R9700_VRAM_TOTAL)
                .expect("sized")
                .bytes,
            bielik.bytes
        );
        assert!(
            working_set(&repr(&qwen38_27b()), 1, 4_096, 256, R9700_VRAM_TOTAL)
                .expect("sized")
                .bytes
                < qwen.bytes
        );
        // And the rotary table follows the window: a longer one is a larger dense working set.
        assert!(
            working_set(&repr(&bielik_7b()), 2, 32_768, 256, R9700_VRAM_TOTAL)
                .expect("sized")
                .bytes
                > bielik.bytes
        );
    }

    /// **A bidirectional encoder's working set is predicted at the pass its cut reads, at every
    /// width, and a causal model's does not move with its window** (TF-P02-079, Nemotron long
    /// inputs; ADR-0039).
    ///
    /// The Llama 3.2 1B encoders on one seat: at a window of 256 the pass is one chunk and the
    /// prediction is `working=77971456`, the ledger `tenta serve --positions 4096 --seats 1` printed
    /// for `llama-nemotron-embed-1b-v2` at `1adcb089` on `0000:07:00.0`, when every pass was one
    /// chunk (`raw/eval-nemotron-embed-q8-server.log`). Every wider pass adds exactly its rows at
    /// 128 KiB a row — the working buffers, all a whole number of pages — and the prediction is the
    /// runner's list and the engine's at that pass, the lists `ScheduleEngine::cut` allocates from
    /// (`every_allocation_the_prediction_counts_reads_its_figure_off_the_list` pins them to it).
    /// The card's eighth bounds it as the cut's does; the causal shapes keep one chunk.
    ///
    /// **Mutation caught:** the prediction read at one chunk again, at the window unrounded, or
    /// without the card's total; a causal shape widened: a row fails.
    #[test]
    fn a_bidirectional_encoders_working_set_follows_its_pass() {
        use crate::kernels::working::{Widths, Working};
        let encoder = ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 16,
            hidden: 2_048,
            feed_forward: 8_192,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 64,
            kv_elements: 512,
            rotary_dim: 64,
            rope_base: 500_000.0,
            epsilon: 1e-5,
            context: 131_072,
            vocabulary: 128_256,
            recurrence: None,
        };
        let at = |positions: u64, card: Option<u64>| {
            working_set(&repr(&encoder), 1, positions, CHUNK_TOKENS as u64, card)
                .expect("the encoder's working set")
                .bytes
        };
        let one_chunk = at(256, R9700_VRAM_TOTAL);
        // One page more than before speculation phase 2: the verify inputs' buffer, cut at the
        // allocator's floor for a model with no recurrent block.
        // and one mebibyte more for the five-MiB code buffer (TF-P02-095), 64 KiB more for its
        // eighty-first granule (S23), 192 KiB more for the eighty-second to eighty-fourth (S24-7)
        // and 576 KiB more for the eighty-fifth to ninety-third (S24-7b), 192 KiB more for the
        // ninety-fourth to ninety-sixth (S24-8), 64 KiB more for the ninety-seventh (TF-P02-101)
        // and the ninety-eighth (TF-P02-131), and 64 KiB more for the ninety-ninth and one page for
        // the IMROPE position table (ADR-0065 S4a-2), and 128 KiB more for the hundredth and
        // hundred-and-first (Qwen3.5's small hybrids, TF-P02-104), and 64 KiB more for the
        // hundred-and-second (the routed engine's prompt attention and append, ADR-0066), and
        // 64 KiB more for the hundred-and-third (its decode and verify-row readers), and 256 KiB
        // more for the hundred-and-fourth to hundred-and-seventh (its routed feed-forward's six
        // programs), and 64 KiB more for the hundred-and-eighth (lever B's two shared verify
        // attentions, TF-P02-104), and 128 KiB more for the hundred-and-ninth and hundred-and-tenth
        // (the dispatch levers' gate and head preparation, TF-P02-104), and for the chained greedy step
        // (ABI 44 group 41) 768 KiB more for the runner's second argument arena and 24 KiB more for
        // its two pages of row tables, and 128 KiB more for the hundred-and-eleventh and
        // hundred-and-twelfth (the DSpine drafter's programs, TF-P02-104 S3) and 192 KiB more for the
        // hundred-and-thirteenth to fifteenth (its head's candidate resolve, its rows' rotary and its all-seats attention, S4, one granule each), and 64 KiB more
        // for the hundred-and-sixteenth (that attention over a rank's heads and the split drafter's exchange sum, S4), and 64 KiB
        // more for the hundred-and-seventeenth (the W4A8 decode and verify product prototypes, S2-3), and 64 KiB more for the
        // hundred-and-eighteenth (the decode-activation FP8 option's per-token quantization, TF-P02-104), and 64 KiB
        // more for the hundred-and-nineteenth (its gated activation's E4M3 form, S2-2), and 64 KiB more for the
        // hundred-and-twentieth (the speculative pick of ABI 46), and 64 KiB more for the hundred-and-twenty-first
        // (lever B's shared verify attentions of five and six waves, TF-P02-104), and 64 KiB more for the
        // hundred-and-twenty-second (the rerank over a `Q6_K` head, DSpine over a quantized head), and 192 KiB more
        // for the hundred-and-twenty-third to fifth (the FP8 W8A8 quantizer and products, TF-P02-139), and 64 KiB
        // more for the hundred-and-twenty-sixth (the NVFP4 prompt product with the shared unpack, TF-P02-139)
        // , and 128 KiB more for the hundred-and-twenty-seventh and eighth (the dense engine's FP8 prompt
        // and decode attentions)
        // , and 576 KiB more for the nine modules after them (the sixteen FP8 programs of a tensor
        // group's shares)
        // , and 64 KiB more for the zero seed a record's clearing reads, cut with the working set
        // since 2026-11-16 (it was cut at the first sequence and priced nowhere)
        // , and 256 KiB more for Gemma 4's `Q4_0` and `F16` products (2026-12-03)
        // , and 64 KiB more for the lone decode row's two `Q4_K` products (plan role 23, 2026-12-06)
        // , and 64 KiB more for Gemma 4 31B's DFlash drafter attentions (2026-12-07)
        // , and 256 KiB more for the qwen4exp programs (ADR-0068, 2026-12-09), and 128 KiB for its sigmoid output gate
        // , and 64 KiB more for the prompt's delta rule over split bfloat16 halves (2026-12-10)
        // , and 64 KiB more for the qwen4exp prompt attention's head-rows program (2026-12-11)
        // , and 64 KiB more for the MLX affine column forms (2026-12-11)
        // , and 256 KiB more for the routed engine's share programs and the column copy (OLMoE's split cache)
        // , and 192 KiB more for Qwen4's tensor group's share programs (ADR-0049 amendment of 2026-12-11)
        // , and 64 KiB more for a pair rank's share of Gemma 4's DFlash drafter attentions (the drafter split)
        // , and 64 KiB more for the reranker's two share prompt attentions (its split cache), and 64 KiB more for a
        // small hybrid's key-head share prompt attention, and 64 KiB more for a pair rank's share of Qwen4's DFlash 2
        // drafter attention (2026-12-15), and 64 KiB more for the `Q4_0` product's 128-token tile (2026-12-16)
        // (128 KiB more since the drafter's mask of the words it never proposes and Gemma 4 12B's DFlash drafter attentions,
        // 2026-12-16)
        // (64 KiB more since the persistent kernel's stage 0 probe, 2026-12-17)
        // (768 KiB more since the persistent routed block, 2026-12-17: six programs' code and the runners' phase tables)
        // (128 KiB more since VoxCPM2's element operations and its two attentions, 2026-12-18)
        // (64 KiB more since Qwen4's router partials for a prompt pass's rows, 2026-12-18, and 64 KiB more since its
        // experts' tile gate and up with their activation, 2026-12-19)
        // (192 KiB more since the persistent program's stage 2: the bodies of the stream's norm, the BF16 one-row
        // product, the convolution and the element operations, and the load-only prefetch with its body, 2026-12-19)
        // (64 KiB more since VoxCPM2's three `Q4_K` step tiles, 2026-12-19)
        // (192 KiB more since Muse Glimmer's `Q4_K` x INT8 quantizer and its four tiles, 2026-12-19)
        // (64 KiB more since Muse Glimmer's two DFlash2 drafter attentions, one card's and a rank's, 2026-12-19)
        // (320 KiB more since NemoChonk Nano's prompt block on the matrix units: ten programs, 2026-12-23)
        // (128 KiB more since its sparse attention's seven programs in place of three, 2026-12-23)
        // (192 KiB more since its prompt products of `Q6_K`, `IQ3_S` and `IQ3_XXS`, four programs, 2026-12-23)
        // (64 KiB more since a lone row's `IQ3` products and the join of its attention's runs, two programs, 2026-12-23)
        // (448 KiB more since the products of Nano's `Q5_K`, `Q4_K`, `IQ4_XS`, `IQ2` and `IQ1` types, thirteen programs,
        // 2026-12-23)
        // (192 KiB more since a Nano step decides on the cards: the route, the decays' exponents, the position's codes,
        // the visit of the streams and the experts' reduction, five programs, 2026-12-23)
        // (1,088 KiB more since a Nano step takes 32 rows over 16-bit codes: twenty-one products over the codes and fourteen
        // programs of a step in place of five, 2026-12-24)
        // (30,765,056 bytes and one allocation less since the queue's context-save area is host memory, 2026-12-24)
        // (384 KiB more since NemoChonk Nano drafts with its own prediction head: the head's rows, its ring's attention, the
        // coarse pick of its token and the rows of a verify that may go, ten programs, 2026-12-24)
        // (256 KiB more since Nano's experts lie by their columns, its index is asked on the matrix unit and its head's
        // token is sought by coarse codes, 2026-12-25)
        // (128 KiB more since a step of 33 to 48 rows has its own products of `Q4_0`, `Q4_K`, `Q5_K` and `Q6_K`, four
        // programs, 2026-12-25)
        // (64 KiB more since Nano's prompt router reads halves on the matrix unit, one program, 2026-12-25)
        // (64 KiB more since Nano's attention over picked positions runs on the matrix unit, two programs, 2026-12-26)
        // (128 KiB less since Nano's prediction head is one more sparse layer of the target's programs, 2026-12-27)
        // (64 KiB more since the head finds the rows a check kept on the card, one program, 2026-12-27)
        // (64 KiB more since the up product of a step has a program of its own, 2026-12-27)
        // (192 KiB more for Nano's four programs for local draws and point judgments, 2026-12-28)
        // (64 KiB more since Nano's BF16 products by 128 token rows, two programs in the buffer of all programs, 2027-01-01)
        // (64 KiB more since the BF16 products of Nano's experts, two programs in the same buffer, 2027-01-01)
        assert_eq!(one_chunk, 57_565_184 + 4_194_304);
        // 128 KiB of working buffers a row, and a packed pass's three row tables (TF-P02-079
        // review MEDIUM-3), one entry a row each
        let per_row = (128_u64 << 10) + 3 * crate::kernels::qwen::ROW_ENTRY_BYTES as u64;
        for (positions, pass) in [
            (64, 256),
            (255, 256),
            (257, 512),
            (300, 512),
            (1_000, 1_024),
            (4_096, 4_096),
            (8_192, 8_192),
            (131_072, 8_192),
        ] {
            let predicted = at(positions, R9700_VRAM_TOTAL);
            assert_eq!(
                predicted,
                one_chunk + (pass - 256) * per_row,
                "{positions} positions"
            );
            // The runner's list beside the engine's at that pass, page-rounded as the ledger
            // counts them: what the cut allocates, buffer by buffer.
            let engine = ScheduleEngine::working_allocations(
                &encoder,
                &NO_RECURRENCE,
                1,
                encoder.vocabulary,
                mixed_vector_elements(&encoder, &NO_RECURRENCE),
                pass as usize,
                crate::kernels::working::CHUNK_TOKENS,
                None,
                None,
            );
            assert!(
                engine[..engine.len() - 1]
                    .ends_with(&Working::device_bytes(Widths::of(&encoder, pass as usize))),
                "{positions} positions"
            );
            assert_eq!(
                engine.last(),
                Some(&crate::kernels::schedule::ZERO_SEED_ALLOCATION)
            );
            let mut runner = DispatchRunner::device_allocations(DispatchRunner::kernarg_kind());
            runner.extend(DispatchRunner::chain_lane_allocations(
                DispatchRunner::kernarg_kind(),
            ));
            assert_eq!(
                counted(&runner, &engine, &[]).expect("counted").bytes,
                predicted,
                "{positions} positions"
            );
        }
        // The window the eval server is started at: a pass of 4096, about 481 MiB more than one
        // chunk (64 KiB more since the qwen4exp prompt attention's head-rows program, and 64 KiB more since the MLX
        // affine column forms).
        // (and 192 KiB more since Qwen4's tensor group's share programs, and 64 KiB more since a pair rank's share of
        // Gemma 4's DFlash drafter attentions, and 64 KiB more since the reranker's two share prompt attentions, and
        // 64 KiB more since a small hybrid's key-head share prompt attention, and 64 KiB more since a pair rank's share
        // of Qwen4's DFlash 2 drafter attention)
        // (128 KiB more since the drafter's mask of the words it never proposes and Gemma 4 12B's DFlash drafter attentions,
        // 2026-12-16)
        // (64 KiB more since the persistent kernel's stage 0 probe, 2026-12-17)
        // (768 KiB more since the persistent routed block, 2026-12-17: six programs' code and the runners' phase tables)
        // (128 KiB more since VoxCPM2's element operations and its two attentions, 2026-12-18)
        // (64 KiB more since Qwen4's router partials for a prompt pass's rows, 2026-12-18, and 64 KiB more since its
        // experts' tile gate and up with their activation, 2026-12-19)
        // (192 KiB more since the persistent program's stage 2: the bodies of the stream's norm, the BF16 one-row
        // product, the convolution and the element operations, and the load-only prefetch with its body, 2026-12-19)
        // (30,765,056 bytes and one allocation less since the queue's context-save area is host memory, 2026-12-24)
        assert_eq!(at(4_096, R9700_VRAM_TOTAL), 562_356_224 + 4_194_304);
        // A card's eighth: a 2 GiB card cuts 2048 rows whatever the window past them.
        assert_eq!(
            at(8_192, Some(2 << 30)),
            one_chunk + (2_048 - 256) * per_row
        );
        assert_eq!(at(8_192, None), at(8_192, R9700_VRAM_TOTAL));
        // A causal model's working set does not move with its window.
        for shape in [qwen38_27b(), jina_v5_small()] {
            let figures: Vec<u64> = [256, 4_096, 262_144]
                .into_iter()
                .map(|positions| {
                    working_set(
                        &repr(&shape),
                        2,
                        positions,
                        CHUNK_TOKENS as u64,
                        R9700_VRAM_TOTAL,
                    )
                    .expect("sized")
                    .bytes
                })
                .collect();
            assert!(
                figures.windows(2).all(|pair| pair[0] == pair[1]),
                "{figures:?}"
            );
        }
    }

    /// **An encoder's working set under one byte budget has no slope in the ids** (ABI 50, an
    /// encoder-only server under `POOL_ONE_BUDGET`): the Llama 3.2 1B bidirectional encoders
    /// (Nemotron embed and rerank) at their 8,192-row pass and the causal Jina v5 small answer the
    /// same figure at one id and at 1,024 under `OneBudget`, the step buffers at the widest step a
    /// host makes whatever the id bound, and the parts add up to the charge; under a pool of seats
    /// the same ask grows with the ids, as it always did.
    ///
    /// **Mutation.** Cut the step buffers by the asked ids under `OneBudget`: the two asks differ.
    #[test]
    fn under_one_budget_an_encoders_working_set_is_constant_in_the_id_bound() {
        let llama_encoder = ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 16,
            hidden: 2_048,
            feed_forward: 8_192,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 64,
            kv_elements: 512,
            rotary_dim: 64,
            rope_base: 500_000.0,
            epsilon: 1e-5,
            context: 131_072,
            vocabulary: 128_256,
            recurrence: None,
        };
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        for (shape, window) in [(llama_encoder, 8_192), (jina_v5_small(), 8_192)] {
            let ask = |mode: PoolMode, seats: u64| {
                working_set_in_mode(
                    mode,
                    &repr(&shape),
                    seats,
                    window,
                    &precision,
                    R9700_VRAM_TOTAL,
                    None,
                )
                .expect("an encoder's working set")
            };
            let (one, many) = (ask(PoolMode::OneBudget, 1), ask(PoolMode::OneBudget, 1_024));
            assert_eq!(
                one, many,
                "an encoder's one-budget figure moves with the ids"
            );
            assert_eq!(one.attributed_bytes(), one.budgeted);
            assert_eq!(one.admit(), Ok(()));
            assert!(ask(PoolMode::Seats, 1_024).bytes > ask(PoolMode::Seats, 1).bytes);
            println!(
                "encoder working set under one budget: {} bytes ({} charged) at any id bound",
                one.bytes, one.budgeted
            );
        }
    }

    /// The first argument of every call of `call` in `body`, in order, whitespace flattened.
    fn first_arguments(body: &str, call: &str) -> Vec<String> {
        let flat = body.split_whitespace().collect::<Vec<_>>().join(" ");
        flat.match_indices(call)
            .map(|(at, _)| {
                let rest = &flat[at + call.len()..];
                let end = rest.find([',', ')']).expect("an argument ends");
                rest[..end].trim().to_owned()
            })
            .collect()
    }

    fn body_between(source: &str, start: &str, end: &str) -> String {
        let source = crate::kernels::schedule::tests::code_without_comments(source);
        let from = source.find(start).expect("the constructor");
        let to = from + source[from..].find(end).expect("the constructor's end");
        source[from..to].to_owned()
    }

    /// **Every allocation the two engines make beside their weights and cache is read off the byte
    /// lists the prediction sums, with nothing done to it on the way** (ADR-0039).
    ///
    /// The on-card witness (`examples/working-set-prediction.rs`) holds the prediction to the
    /// ledger; without a card, what can drift is an allocation site that stops reading its figure
    /// from the list — `bytes.activated * 2`, or `bytes.mixed + (64 << 20)`, both of which slice
    /// S5's review wrote with every suite green. So the arguments are pinned: in the mixed engine's
    /// `cut`, every `allocate_device` and `allocate` takes a field of `ScratchBytes` and nothing
    /// else; in the dense constructor every `MemoryBuffer::allocate` takes a field of
    /// `DenseWorkingBytes` or the block table's own bytes, and each cache half is cut by the one
    /// cache-half decision at its own bytes (a `SplitArena` since TF-P02-068 phase C item 2, slice
    /// D2, so it left the `MemoryBuffer::allocate` list).
    ///
    /// **Mutation.** Allocate any buffer of either working set at a figure other than its field:
    /// this fails.
    #[test]
    fn every_allocation_the_prediction_counts_reads_its_figure_off_the_list() {
        let cut = body_between(
            include_str!("../kernels/schedule.rs"),
            "    pub fn cut(",
            "    pub fn finish(",
        );
        // **And `bytes` is the list, once.** Round 2 of the review shadowed it one line below —
        // `let bytes = ScratchBytes { mixed: bytes.mixed + (64 << 20), ..bytes };` — and every
        // pinned argument still read `bytes.mixed`.
        let flat_cut = cut.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            flat_cut.matches("let bytes").count(),
            1,
            "`bytes` is rebound in `cut`"
        );
        // The vector table is cut at the shape's figure, which the prediction reads, whatever
        // length a form without per-head norms fills of it (TF-P02-079 Nemotron).
        assert!(flat_cut.contains("let row_seats = step_seats(pool_mode, seats);"));
        assert!(flat_cut.contains(
            "let bytes = ScratchBytes::of_stage( &shape, &recurrence, row_seats, vocabulary, mixed_vector_elements(&shape, &recurrence), pass, chunk, stage .as_ref() .map(|cut| cut.layers.len() - staged_attention), state_heads.map(|(_, count)| count), ) .for_pool(pool_mode, seats);"
        ));
        // **And the pass is the prediction's rule, over the window the cut was given and the
        // card's total, bound once** (TF-P02-079, Nemotron long inputs): `working_set` reads
        // `pass_tokens(&shape, positions, card_total, chunk)` — `chunk` the model's plan's prompt
        // pass (ABI 22) — and a cut that widened or narrowed its own
        // pass — `pass_tokens(..) * 2`, or a second `let pass` — would allocate a figure no host was
        // told.
        assert_eq!(
            flat_cut.matches("let pass").count(),
            1,
            "`pass` is rebound in `cut`"
        );
        assert!(flat_cut.contains(
            "let pass = pass_tokens( &shape, context, runner.context().memory_totals().device_total, chunk, );"
        ));
        assert!(
            !flat_cut.contains("ScratchBytes {"),
            "a scratch list is written by hand in `cut`"
        );
        let device = first_arguments(&cut, "runner.allocate_device(");
        assert_eq!(
            device,
            [
                "bytes.vectors",
                "bytes.ones",
                "bytes.slice_counters",
                "bytes.mixed",
                "bytes.qkv",
                "bytes.convolved",
                "bytes.gate_stream",
                "bytes.recurrent_out",
                "bytes.coefficients",
                "bytes.coefficients_b",
                "bytes.decay",
                "bytes.strength",
                "bytes.recurrent_projections",
                "bytes.head_logits",
                "bytes.slice_rows",
                "bytes.slice_pairs",
                "bytes.state_records",
                "bytes.counters",
                "bytes.row_tables",
                "bytes.verify_saved",
                "bytes.rope_positions",
                "ZERO_SEED_ALLOCATION",
            ],
            "the mixed engine allocates a device buffer at a figure other than its field"
        );
        assert_eq!(
            first_arguments(&cut, "runner.allocate("),
            ["bytes.decode_logits", "bytes.token_ids"]
        );
        assert_eq!(cut.matches("Working::allocate(").count(), 1);
        assert!(cut.contains("Working::allocate(runner.context(), Widths::of(&shape, pass))"));
        assert!(!cut.contains("MemoryBuffer::allocate("));
        // (the constructor's buffers, then the one pool cut it asks, `cut_dense_pool`: the block table's)
        let dense = body_between(
            include_str!("../kernels/chunk.rs"),
            "    pub fn with_pooled_cache(",
            "        let engine = Self {",
        ) + &body_between(
            include_str!("../kernels/chunk.rs"),
            "pub(crate) fn cut_dense_pool(",
            "\n}\n",
        );
        assert_eq!(
            first_arguments(&dense, "MemoryBuffer::allocate("),
            [
                "context", "context", "context", "context", "context", "context", "context",
                "context",
            ]
        );
        let flat = dense.split_whitespace().collect::<Vec<_>>().join(" ");
        assert_eq!(
            flat.matches("let bytes").count(),
            1,
            "`bytes` is rebound in the dense engine"
        );
        assert!(flat.contains(
            "let bytes = DenseWorkingBytes::of(feed_forward, query_heads, &geometry, sequences)?;"
        ));
        assert!(
            !flat.contains("DenseWorkingBytes {"),
            "a dense list is written by hand"
        );
        let sizes: Vec<String> = flat
            .match_indices("MemoryBuffer::allocate( context, ")
            .chain(flat.match_indices("MemoryBuffer::allocate(context, "))
            .map(|(at, needle)| {
                let rest = &flat[at + needle.len()..];
                rest[..rest.find(',').expect("a size")].trim().to_owned()
            })
            .collect();
        let mut sizes = sizes;
        sizes.sort();
        assert_eq!(
            sizes,
            [
                "bytes.activated",
                "bytes.attention_scratch",
                "bytes.batch_logits",
                "bytes.logits",
                "bytes.normed_attention",
                "bytes.step_positions",
                "bytes.token_ids",
                "raw.len() as u64",
            ],
            "the dense engine allocates a buffer at a figure other than its field"
        );
        assert!(
            flat.contains("Working::allocate(context, DenseWorkingBytes::widths(feed_forward))")
        );
        assert!(flat.contains("RotaryTable::allocate(context, &geometry)"));
        assert!(flat.contains("NormWeights::allocate(context)"));
        // **The cache halves, at the bytes the table's pool costs**, through the cache-half
        // decision and nothing else.
        assert_eq!(flat.matches("cache_arena(").count(), 1);
        assert!(
            flat.contains("cache_arena(context, row, geometry, &map, blocks_on_the_card, bytes)")
        );
    }

    /// **A runner's device allocations are its code, its argument arena where that is on the card,
    /// and its queue's end-of-pipe buffer** — and the arena leaves the list when a probe moves it to
    /// host memory, where the ledger counts it on the other side.
    ///
    /// **Mutation.** Count the arena wherever it lives, or drop the queue's buffer: this fails.
    #[test]
    fn a_runner_counts_its_argument_arena_only_where_the_card_holds_it() {
        use crate::memory::MemoryKind;
        let on_card = DispatchRunner::device_allocations(MemoryKind::DeviceData);
        let in_host = DispatchRunner::device_allocations(MemoryKind::HostData);
        assert_eq!(
            on_card,
            [
                crate::kernels::program::CODE_BYTES,
                crate::kernels::qwen::KERNARG_ARENA_BYTES,
                4096,
            ]
        );
        assert_eq!(in_host, [crate::kernels::program::CODE_BYTES, 4096,]);
        assert_eq!(DispatchRunner::kernarg_kind(), MemoryKind::DeviceData);
    }

    /// **ABI 19: the cache row is the catalogue's four runnable pairs, and a longer prompt pass
    /// than this backend's is refused, never clamped.** fp16/fp16 is bit 0, int4/fp16 bit 3,
    /// int4/fp8-e4m3 bit 5 and the hybrid engine's fp8-e4m3/fp8-e4m3 prototype (TF-P02-095 S14)
    /// bit 8 (`(key - 1) * 3 + (value - 1)`); the report answers a pass of
    /// `CHUNK_TOKENS` over its 16-position block.
    ///
    /// **Mutation.** List a pair the catalogue does not run (fp16/fp8), drop one it does, or clamp
    /// a 257-position policy to 256: this fails.
    #[test]
    fn the_cache_row_is_the_catalogue_and_a_longer_pass_is_refused() {
        let row = super::cache_encodings();
        assert_eq!(row.pairs, (1 << 0) | (1 << 3) | (1 << 5) | (1 << 8));
        assert!(row.admit().is_ok());
        assert!(
            !row.names(1, 3),
            "fp16 keys beside fp8 values have no reader here"
        );
        let chunk = crate::kernels::working::CHUNK_TOKENS as u64;
        assert_eq!(chunk, 256);
        let policy = |prefill_chunk_tokens: u64| tenta_device::plugin::repr::WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::WorkspacePolicyRepr>(),
            pool_kind: tenta_device::plugin::repr::WorkspacePolicyRepr::POOL_WHOLE,
            pool_reserved: 0,
            pool_value: 0,
            weights_on_card_kind: tenta_device::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
            weights_on_card_value: 0,
            kv_in_host: 0,
            seats: 1,
            seats_reserved: 0,
            selected_context: 4096,
            prefill_chunk_tokens,
        };
        // ABI 22: the longest pass any model's plan cuts is the FP8 prompt mode's 2,048 rows
        let longest = crate::kernels::working::longest_pass() as u64;
        assert_eq!(longest, 2_048);
        for admitted in [1, 32, chunk, longest] {
            assert!(
                crate::plugin::executor::admit_prefill_chunk(&policy(admitted)).is_ok(),
                "{admitted}"
            );
        }
        for refused in [0, longest + 1, 4096] {
            let refusal = crate::plugin::executor::admit_prefill_chunk(&policy(refused))
                .expect_err("a pass longer than this backend's, or none");
            assert_eq!(
                refusal.status(),
                tenta_device::plugin::Status::INVALID,
                "{refused}"
            );
        }
    }

    /// **A working set is answered for this backend's chunk and for shapes its engines run, and
    /// refused otherwise** — never an estimate for a chunk it does not cut.
    #[test]
    fn a_working_set_is_refused_for_a_chunk_or_a_shape_this_backend_does_not_cut() {
        for refused in [
            working_set(&repr(&qwen38_27b()), 2, 4_096, 128, R9700_VRAM_TOTAL),
            working_set(&repr(&qwen38_27b()), 2, 4_096, 384, R9700_VRAM_TOTAL),
            // ABI 22: past the longest pass any plan may name
            working_set(&repr(&qwen38_27b()), 2, 4_096, 16_384, R9700_VRAM_TOTAL),
            // Forty query heads of 128: neither engine has an attention program for them (the
            // mixed engine's dense `qwen3` readers are sixteen and thirty-two heads over eight).
            working_set(
                &repr(&ModelShape {
                    hidden: 5_120,
                    query_heads: 40,
                    ..bielik_7b()
                }),
                2,
                4_096,
                256,
                R9700_VRAM_TOTAL,
            ),
            working_set(
                &repr(&ModelShape {
                    feed_forward: 11_000,
                    ..bielik_7b()
                }),
                2,
                4_096,
                256,
                R9700_VRAM_TOTAL,
            ),
        ] {
            let refusal = refused.expect_err("refused");
            assert!(
                matches!(refusal, AmdPluginRefusal::PlacementUnanswered(_)),
                "{refusal:?}"
            );
            assert_eq!(
                refusal.status(),
                tenta_device::plugin::status::Status::INVALID
            );
        }
    }

    /// **A pool block's cost, as reported, is the cost the pool is cut at**: for every pair each
    /// engine reads and a spread of pool sizes, `blocks * per_block + slack` is what
    /// `layer_kv_bytes` — the function the fit and the allocation read — answers, with the engine's
    /// own slack.
    ///
    /// **Mutation.** Report the other engine's slack, a block of other than sixteen positions, the
    /// half-precision row for a narrow half, or every layer of a mixed model: this fails.
    #[test]
    fn a_block_cost_is_the_cost_the_pool_is_cut_at() {
        use crate::kernels::catalogue::CacheStreams;
        use KvBlockBytesRepr as Kv;
        let int4 = |fp8_values: bool| CacheStreams {
            int4_keys: true,
            fp8_values,
            fp8_keys: false,
            fixed_key_scale: false,
        };
        for (shape, slack, pairs) in [
            (
                qwen38_27b(),
                crate::kernels::schedule::CACHE_SLACK_ROWS,
                &[
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16, CacheStreams::HALF),
                    (Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3, int4(true)),
                ][..],
            ),
            (
                bielik_7b(),
                crate::kernels::chunk::CACHE_SLACK_ROWS,
                &[
                    (Kv::ENCODING_FP16, Kv::ENCODING_FP16, CacheStreams::HALF),
                    (Kv::ENCODING_INT4, Kv::ENCODING_FP16, int4(false)),
                    (Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3, int4(true)),
                    // the dense engine's FP8 cache: scaled keys beside plain value codes
                    (
                        Kv::ENCODING_FP8_E4M3,
                        Kv::ENCODING_FP8_E4M3,
                        CacheStreams::FP8,
                    ),
                ][..],
            ),
        ] {
            let geometry = CacheGeometry::new(4_096, 2, shape.kv_elements, KV_BLOCK_POSITIONS)
                .expect("a geometry");
            for (key, value, streams) in pairs {
                let report = kv_block_bytes(&repr(&shape), *key, *value).expect("a block cost");
                assert_eq!(report.admit(*key, *value, shape.layers as u64), Ok(()));
                let layers = shape
                    .recurrence
                    .map_or(shape.layers, |it| shape.layers / it.full_attention_interval);
                assert_eq!(report.cache_layers, layers as u64);
                for blocks in [1_usize, 16, 63, 64, 512] {
                    let (keys, values) =
                        layer_kv_bytes(geometry, blocks, *streams, slack).expect("a pool's bytes");
                    assert_eq!(
                        (
                            report.key_bytes_per_block * blocks as u64 + report.key_slack_bytes,
                            report.value_bytes_per_block * blocks as u64 + report.value_slack_bytes
                        ),
                        (keys, values),
                        "{key}/{value} over {blocks} blocks"
                    );
                }
            }
        }
    }

    /// **A pair no reader of this backend reads is refused**, as the catalogue refuses it: eight-bit
    /// keys, four-bit values, eight-bit values beside sixteen-bit keys, and four-bit keys beside
    /// sixteen-bit values on the mixed engine, whose narrow readers come as a pair.
    #[test]
    fn a_pair_no_reader_reads_is_refused() {
        use KvBlockBytesRepr as Kv;
        for (shape, key, value) in [
            (qwen38_27b(), Kv::ENCODING_INT4, Kv::ENCODING_FP16),
            (qwen38_27b(), Kv::ENCODING_FP16, Kv::ENCODING_FP8_E4M3),
            (bielik_7b(), Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP16),
            (bielik_7b(), Kv::ENCODING_FP16, Kv::ENCODING_INT4),
            (bielik_7b(), Kv::ENCODING_FP16, Kv::ENCODING_FP8_E4M3),
        ] {
            assert!(
                matches!(
                    kv_block_bytes(&repr(&shape), key, value),
                    Err(AmdPluginRefusal::PlacementUnanswered(_))
                ),
                "{key}/{value}"
            );
        }
    }

    /// **The figures this backend reports are the ones its fits read** (ADR-0039; the
    /// disposition's point 3): the granule, the page and the headroom are `CHARGE`'s, and none is
    /// zero.
    ///
    /// **Mutation.** Report a granule, page or headroom other than the charge rule's: this fails.
    #[test]
    fn the_reported_charge_is_the_charge_the_fits_read() {
        assert_eq!(
            CHARGE.granule(),
            crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES
        );
        assert_eq!(CHARGE.page(), crate::memory::PAGE_BYTES);
        assert_eq!(
            CHARGE.headroom(),
            crate::kernels::chunk::DRIVER_HEADROOM_BYTES
        );
        let counted = counted(&[3 << 20], &[1, 4_096, 4_097, 2 << 20], &[4_097]).expect("counted");
        assert_eq!(counted.allocations, 5);
        assert_eq!(counted.bytes, (3 << 20) + 4_096 + 4_096 + 8_192 + (2 << 20));
        // every pool kind charges the runner, as code, beside the engine's four at the granule
        assert_eq!(counted.budgeted, 4 * (2 << 20) + (4 << 20));
        assert_eq!(
            (counted.code_bytes, counted.pass_scratch_bytes),
            ((4 << 20) + (2 << 20), 3 * (2 << 20)),
            "the runner and the table code, the rest the pass's scratch"
        );
        assert_eq!(counted.attributed_bytes(), counted.budgeted);
        let source = include_str!("placement.rs");
        let production = source.split_once("#[cfg(test)]").expect("a test module").0;
        for field in [
            "allocation_granule: CHARGE.granule(),",
            "alignment: CHARGE.page(),",
            "driver_headroom: CHARGE.headroom(),",
        ] {
            assert_eq!(production.matches(field).count(), 1, "{field}");
        }
    }

    /// **Every table of AMD's real schedules is its own allocation among the engine's** (the coordinator's condition
    /// of 2026-11-22 on the shared pricing, ADR-0069 step 7): the scratch the shared model prices is the engine's
    /// buffers less its tables entry by entry, which equals the charged difference the backend answered before only
    /// where each table is one of the engine's allocations. The 27B and the 0.8B hybrid, under seats and under one
    /// budget, over a chunk, a window and a long window, price (a table that is not its own allocation refuses
    /// `tables that are not the engine's buffers`), and their parts add up to the budget exactly. Whisper and the
    /// vision tower list no tables, so their answer is the runner's and the scratch's lists priced as before.
    ///
    /// **Mutation (by reading).** Cut a table out of the engine's list (or list one twice): the schedule refuses.
    #[test]
    fn every_table_of_the_real_schedules_is_its_own_allocation() {
        let qwen35_08b = ModelShape {
            layers: 24,
            hidden: 1_024,
            feed_forward: 3_584,
            query_heads: 8,
            kv_heads: 2,
            kv_elements: 512,
            context: 262_144,
            recurrence: Some(RecurrenceShape {
                gdp: None,
                state: 128,
                key_heads: 16,
                value_heads: 16,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
            ..qwen38_27b()
        };
        let precision = crate::kernels::precision::ModelPrecision::native().expect("native");
        for (name, shape) in [("27B", qwen38_27b()), ("0.8B", qwen35_08b)] {
            for mode in [PoolMode::Seats, PoolMode::OneBudget] {
                for (seats, positions) in [(1, 2_048), (4, 32_768), (16, 131_072)] {
                    let working = working_set_in_mode(
                        mode,
                        &repr(&shape),
                        seats,
                        positions,
                        &precision,
                        R9700_VRAM_TOTAL,
                        None,
                    )
                    .unwrap_or_else(|refusal| {
                        panic!("{name} {mode:?} {seats}x{positions}: {refusal}")
                    });
                    assert_eq!(
                        working.attributed_bytes(),
                        working.budgeted,
                        "{name} {mode:?} {seats}x{positions}"
                    );
                    assert!(working.code_bytes > 0 && working.pass_scratch_bytes > 0);
                }
            }
            // and the records of `P` through the trait are the schedule's own
            use tenta_pool_runtime::Pricing as _;
            let records = AmdPricing
                .seat_records(&repr(&shape))
                .expect("a hybrid's records");
            assert_eq!(
                Some(records.of(true)),
                crate::kernels::schedule::one_budget_seat_record_bytes(&repr(&shape), true)
            );
            assert_eq!(
                Some(records.of(false)),
                crate::kernels::schedule::one_budget_seat_record_bytes(&repr(&shape), false)
            );
        }
    }
}
