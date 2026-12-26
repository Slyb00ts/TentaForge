// =============================================================================
// File: plan.rs
// Description: The one plan builder: an ADR-0016 resident manifest turned into the planes, norms and arena either engine is cut from.
// Example: let plan = plan::dense_plan(&metadata, constants)?;
// =============================================================================

//! **Why this is in the backend and not beside the producer.**
//!
//! A plan is a description of the *engine's* own layout — `Plane`, `LayerPlan`, `ResidentLayout`,
//! `schedule::Layer` — and every one of those types is this crate's. The manifest is portable and
//! says where each tensor landed and how it is encoded; turning that into the engine's structs is
//! the engine's reading of its own arena.
//!
//! **What it deliberately does not take.** No `AdmittedModel`, no path, no tokenizer, nothing from
//! `tenta-serving` or `tenta-model-formats`. This backend may not depend on either, and the
//! measured-path reachability walk follows `[dependencies]`; the whole point of taking a manifest
//! is that the caller owns the file and this crate owns the card.

use super::chunk::{CacheExtent, KvPoolSize, NativePrefillEngine, ResidentLayout, WeightsOnCard};
use super::qwen::{
    GEMM_NVFP4_BLOCK_BYTES, GEMM_Q4_BLOCK_BYTES, GEMM_Q6_BLOCK_BYTES, GEMM_Q8_ROWS_PER_GROUP,
};
use super::resident::{Plane, Q8_BLOCK, Q8_BLOCKS_PER_STEP, kernel_block_bytes};
use super::schedule::{ScheduleCut, ScheduleEngine};
use std::io;
use tenta_execution_artifact::ResidentMetadata;
// **The manifest's reading lives in `tenta-schedule`** (TF-P02-077, B1 slice S4): the spans, the
// arena's records, the norms and the resident tail are read the same way by every backend.
pub use tenta_schedule::manifest::{ArenaSource, resident_tail};
// **The dense plan lives in `tenta-schedule`** (TF-P02-077, B1 slice S6); this backend admits its
// planes at its own strides (`dense_plan` below).
use tenta_schedule::dense;
pub use tenta_schedule::dense::{DensePlan, dense_layer_planes};
// **And the mixed plan** (TF-P02-077, B5 slice M1).
use tenta_schedule::mixed;
pub use tenta_schedule::mixed::{MixedPlan, mixed_layer_planes};

/// **The dense plan a manifest describes, at this backend's kernel strides** — the neutral
/// [`tenta_schedule::dense::dense_plan`] (TF-P02-077, B1 slice S6), with every plane admitted
/// against the stride this backend's products read.
///
/// # Errors
///
/// What the neutral builder refuses: a schedule class that is not dense, a layer without seven
/// planes, a destination encoding outside {0, 3, 4}, a stride the kernels do not read.
pub fn dense_plan(metadata: &ResidentMetadata, constants: &[u8]) -> io::Result<DensePlan> {
    dense::dense_plan(metadata, constants, kernel_block_bytes)
}

/// **The mixed plan a manifest describes, at this backend's kernel strides** — the neutral
/// [`tenta_schedule::mixed::mixed_plan`] (TF-P02-077, B5 slice M1).
///
/// # Errors
///
/// What the neutral builder refuses, or `InvalidData` for an affine embedding table beyond the
/// gather's 32-bit address space.
pub fn mixed_plan(metadata: &ResidentMetadata, constants: &[u8]) -> io::Result<MixedPlan> {
    let embedding = tenta_schedule::manifest::source_at(metadata, metadata.embedding_source_index)?;
    if embedding.destination_encoding == tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT
        && embedding.destination_length > super::affine::AFFINE_GATHER_MAX_TABLE_BYTES
    {
        return Err(invalid(format!(
            "an affine gather table of {} bytes exceeds its {}-byte address space",
            embedding.destination_length,
            super::affine::AFFINE_GATHER_MAX_TABLE_BYTES
        )));
    }
    // The pipelined MXFP4 products walk a row four steps a round and skip the steps of the last
    // round past the row (TF-P02-095 S9), so any whole number of 256-element steps is admitted:
    // a tensor-parallel shard of `ffn_down` has 34.
    let mut plan = mixed::mixed_plan(metadata, constants, kernel_block_bytes)?;
    coefficient_planes_at_engine_rows(&mut plan)?;
    Ok(plan)
}

/// **The routed plan a routed-experts manifest describes, at this backend's kernel strides** — the
/// neutral [`tenta_schedule::mixed::routed_plan`] (schedule class 4, ADR-0066).
///
/// # Errors
///
/// What the neutral builder refuses.
pub fn routed_plan(metadata: &ResidentMetadata, constants: &[u8]) -> io::Result<MixedPlan> {
    mixed::routed_plan(metadata, constants, kernel_block_bytes)
}

/// **The mixed plan of a `qwen4exp` GGUF** (schedule class 5): the file's row-major tensors re-laid into the
/// interleaved step the mixed engine's products read, as they land (`tenta_schedule::stream`).
pub fn stream_plan(metadata: &ResidentMetadata) -> io::Result<MixedPlan> {
    tenta_schedule::stream::stream_plan(
        metadata,
        &tenta_execution_artifact::interleaved_format_recipes(),
        kernel_block_bytes,
        &[tenta_execution_artifact::StreamForm::LlamaCpp],
        // the mixed engine's affine products read `f32` pairs
        tenta_schedule::stream::StreamAffineHeaders::Widened,
        // the route programs read an `f32` router
        tenta_schedule::stream::StreamRouter::Widened,
    )
}

/// **The recurrence's `ssm_alpha` and `ssm_beta` planes are read at the engine's coefficient row
/// width** ([`GEMM_Q8_ROWS_PER_GROUP`], 128): every buffer, offset and stride the mixed engine
/// keeps for the two coefficient products (`coefficients`, `coefficients_b`, the merged
/// projection's beta offset, the saved rows of a verify pass) counts 128 rows a token.
///
/// A plane stored with more rows than that would be computed over all of them and written at its
/// own stride: a `Q4_K` plane of the hybrid profile is padded to 256 rows (ADR-0016's resident
/// rule for code 7), so the stock Qwen 3.8 27B `Q4_K_M` file, whose 48-row `ssm_alpha` and
/// `ssm_beta` are `Q4_K`, had its prompt product write 256 rows a token into a buffer of 128 and
/// faulted the card on the first prompt. The rows past the value heads are padding, and the
/// resident layout keeps rows in groups of 32 one after another (`resident::interleaved`; a
/// row-major plane is row after row), so the first 128 rows are a prefix of the plane's bytes and
/// the plane is cut to them here. A plane of 128 rows or fewer (every `Q8_0`, `Q6_K`, NVFP4 and
/// MXFP4 one) is left as it is.
///
/// # Errors
///
/// `InvalidData` for a recurrence with more value heads than the coefficient rows hold.
fn coefficient_planes_at_engine_rows(plan: &mut MixedPlan) -> io::Result<()> {
    let width = GEMM_Q8_ROWS_PER_GROUP;
    let value_heads = plan.recurrence.value_heads;
    for layer in &mut plan.layers {
        for plane in [&mut layer.alpha, &mut layer.beta].into_iter().flatten() {
            if plane.rows <= width {
                continue;
            }
            if value_heads > width {
                return Err(invalid(format!(
                    "a recurrence of {value_heads} value heads has more coefficient rows than the \
                     engine's {width}"
                )));
            }
            let steps = plane.columns / plane.kind.block_columns();
            plane.rows = width;
            plane.groups = plane.groups.min(width / super::resident::INTERLEAVE);
            plane.bytes = width * steps * plane.block_bytes;
        }
    }
    Ok(())
}

/// **Every product the mixed engine launches writes no more rows a token than the buffer it
/// writes holds** — the load's named refusal, before anything is cut on the card.
///
/// The rule: a matrix product writes `plane.rows` values for each of a pass's tokens, a token's
/// rows at a stride of `plane.rows` (`product::build_product`, the tiled programs' row count), so
/// for every product `plane.rows x tokens` must fit the buffer it writes, whose bytes the engine
/// cuts as `tokens x` a width taken from the shape (`ScratchBytes::of_stage`,
/// `working::Working::device_bytes`). The pass's tokens are already held to the buffers' tokens
/// (`product::pass_width_admitted`), so the question left is the width a token: a plane stored
/// with more rows than the width of its destination would write past the buffer, which faults the
/// card and fences every model on it, where a refusal fences nothing. Read off the buffers the
/// products are planned into (`schedule.rs`: the prompt pass, the continuation and the Gemma
/// encode):
///
/// | plane | buffer | rows a token |
/// |---|---|---|
/// | `query` | `mixed` (head norms) or `query` | query heads x head width, twice that for a gated query of a non-Gemma model with head norms |
/// | `key`, `value` | `key_stage`, `value_stage` | the cache row |
/// | `output`, `ssm_out`, `ffn_down`, Gemma `projection` | `projected` | the model width |
/// | `ffn_gate`, `ffn_up`, Gemma `input` and `gate` | `feed_a`, `feed_b` | the feed-forward width |
/// | recurrence `qkv` | `qkv` | the convolution channels |
/// | recurrence `gate` | `gate_stream` | value heads x state |
/// | `ssm_alpha`, `ssm_beta` | `coefficients`, `coefficients_b` | [`GEMM_Q8_ROWS_PER_GROUP`] |
///
/// The head is not here: its products answer the deciding rows through the selection and logits
/// paths, which are held to the vocabulary by their own admission.
///
/// # Errors
///
/// `InvalidData` naming the layer, the plane, its rows and the rows its buffer holds a token.
pub fn admit_mixed_plan_buffers(plan: &MixedPlan) -> io::Result<()> {
    let shape = &plan.shape;
    let recurrence = &plan.recurrence;
    let query = shape.query_heads * shape.head_dim;
    for (index, layer) in plan.layers.iter().enumerate() {
        let gemma = layer.gemma.as_ref();
        let query_rows = if plan.head_norms && gemma.is_none() {
            2 * query
        } else {
            query
        };
        let mut products = vec![
            ("query", layer.query, query_rows),
            ("key", layer.key, shape.kv_elements),
            ("value", layer.value, shape.kv_elements),
            ("output", layer.output, shape.hidden),
            ("recurrence qkv", layer.qkv, recurrence.conv_channels()),
            (
                "recurrence gate",
                layer.gate,
                recurrence.value_heads * recurrence.state,
            ),
            ("ssm_alpha", layer.alpha, GEMM_Q8_ROWS_PER_GROUP),
            ("ssm_beta", layer.beta, GEMM_Q8_ROWS_PER_GROUP),
            ("ssm_out", layer.ssm_out, shape.hidden),
            ("ffn_gate", Some(layer.ffn_gate), shape.feed_forward),
            ("ffn_up", Some(layer.ffn_up), shape.feed_forward),
            ("ffn_down", Some(layer.ffn_down), shape.hidden),
        ];
        if let Some(gemma) = gemma {
            products.extend([
                ("per-layer input", Some(gemma.input), shape.feed_forward),
                ("per-layer gate", Some(gemma.gate), shape.feed_forward),
                ("per-layer projection", Some(gemma.projection), shape.hidden),
            ]);
        }
        for (name, plane, capacity) in products {
            let Some(plane) = plane else { continue };
            if plane.rows > capacity {
                return Err(invalid(format!(
                    "layer {index}'s {name} plane is stored as {} rows ({:?}), and the buffer its \
                     product writes holds {capacity} a token: the product would write past it",
                    plane.rows, plane.kind
                )));
            }
        }
    }
    Ok(())
}

fn other(message: String) -> io::Error {
    io::Error::other(message)
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// A destination fill: the bytes of one source record, written into the arena.
///
/// It answers **how many bytes it wrote**, and the two constructors below refuse unless that is
/// exactly the slice's length. A fill that writes fewer bytes leaves the arena holding whatever was
/// there, and under ADR-0016 an all-zero span is a legal encoding — code 0 is the F32 identity copy
/// and `0.0f32` is four zero bytes, a Q4 block of zeros is well formed, and the padding of codes 7
/// and 8 is zero by specification. So a zero tail is indistinguishable from a real tensor's tail
/// and the check has to be the count.
pub type ArenaFill<'a> = &'a mut dyn FnMut(u32, u64, &mut [u8]) -> io::Result<usize>;

/// One record's destination bytes, filled and checked.
fn filled(source: ArenaSource, fill: ArenaFill<'_>, buffer: &mut Vec<u8>) -> io::Result<()> {
    let length = usize::try_from(source.length)
        .map_err(|_| invalid("a record is longer than a usize can name".to_owned()))?;
    buffer.clear();
    buffer
        .try_reserve(length)
        .map_err(|_| other("the host cannot hold one destination tensor".to_owned()))?;
    buffer.resize(length, 0);
    let written = fill(source.index, source.offset, buffer.as_mut_slice())?;
    if written != length {
        return Err(invalid(format!(
            "source {} filled {written} of {length} destination bytes at arena offset {}: a short \
             fill leaves the arena holding whatever was there, which ADR-0016 cannot tell from a \
             tensor",
            source.index, source.offset
        )));
    }
    Ok(())
}

/// Cuts a dense engine for `plan` over `extent`, uploads the arena `fill` supplies, builds the
/// rotary table and makes the layout resident — the four calls the CLI's own construction makes,
/// in one place, with no admitted model anywhere in the signature.
///
/// `fill` is called once per weights-span record in manifest order, with that record's index, its
/// arena offset and a mutable destination slice of exactly its `destination_length` bytes.
pub fn resident_dense_engine(
    plan: &DensePlan,
    extent: CacheExtent,
    weights_on_card: WeightsOnCard,
    // Host memory the pool may spend on top of the card's: the mixed cut's `kv_in_host`, taken by
    // the dense engine since TF-P02-068 phase C item 2 (slice D2).
    kv_in_host: u64,
    fill: ArenaFill<'_>,
) -> io::Result<NativePrefillEngine> {
    let mut engine = NativePrefillEngine::with_pooled_cache(
        plan.arena_bytes,
        plan.layer_count,
        extent,
        weights_on_card,
        kv_in_host,
        plan.rms_epsilon,
        plan.feed_forward,
        plan.shape,
        // The probes' road: no disk tier.
        None,
    )?;
    let mut buffer: Vec<u8> = Vec::new();
    for source in &plan.arena_sources {
        filled(*source, fill, &mut buffer)?;
        engine.load_weights(source.offset, &buffer)?;
    }
    drop(buffer);
    engine.build_rotary_table(plan.rope_frequency_base)?;
    engine.make_resident(ResidentLayout {
        layers: plan.layers.clone(),
        head: plan.head,
        output_norm: plan.output_norm.clone(),
        embedding_offset: plan.embedding_offset,
        embedding_row_bytes: plan.embedding_row_bytes,
        vocabulary: plan.vocabulary,
    })?;
    Ok(engine)
}

/// **One rank of a dense tensor-parallel group, cut on `card` and filled** (ADR-0049 slice S24-5):
/// its arena is the rank's window of the model — every replicated tensor and its shares of each
/// feed-forward, by `tenta_tensor_parallel::residency` — filled from `fill` with the records it
/// touches, its rotary table built and its layout made resident. The engine is ready for
/// `tensor_prepare`. The development road (`examples/tp-dense-decode.rs`); the plugin cuts the same
/// ranks in `PendingLoad`, held to the manifest.
///
/// # Errors
///
/// A rank outside a group of two to thirty-two (`group::MAX_GROUP_CARDS`), a plan whose layers the window cannot cut, a
/// feed-forward the group cannot split, or what the engine's cut and fill refuse.
#[allow(clippy::too_many_arguments)]
pub fn resident_dense_rank_engine(
    plan: &DensePlan,
    extent: CacheExtent,
    weights_on_card: WeightsOnCard,
    card: crate::submit::NativeContext,
    rank: usize,
    ranks: usize,
    fill: ArenaFill<'_>,
) -> io::Result<NativePrefillEngine> {
    let group = super::group::TensorRank::new(rank, ranks)?;
    let starts = streaming_unit_starts(&dense_layer_planes(plan), &plan.arena_sources)?;
    let stage = super::tiers::StageWindow::of(&starts, 0..plan.layer_count, plan.arena_bytes)?;
    let facts = super::chunk::dense_facts(
        plan.layer_count,
        plan.shape.query_heads,
        // a dense plan's program shape is the one-kind geometry the engine admits
        None,
    );
    // the attention's shards where the group's cut splits it by key heads (ADR-0049 S24-7b)
    let attention = super::chunk::dense_cache_split(&facts, ranks, false);
    let window = super::chunk::tensor_shard_window(&stage, &plan.layers, facts, group, attention)?;
    let mut engine = NativePrefillEngine::with_pooled_cache_staged(
        plan.arena_bytes,
        plan.layer_count,
        extent,
        weights_on_card,
        0,
        plan.rms_epsilon,
        plan.feed_forward,
        plan.shape,
        None,
        Some(super::stage::StageCut {
            context: card,
            layers: 0..plan.layer_count,
            total_layers: plan.layer_count,
            window: window.clone(),
            tensor: Some(group),
        }),
        None,
        None,
        crate::kernels::catalogue::CacheStreams::HALF,
    )?;
    let mut buffer: Vec<u8> = Vec::new();
    for source in &plan.arena_sources {
        if window.touches(source.offset, source.length) {
            filled(*source, fill, &mut buffer)?;
            engine.load_weights(source.offset, &buffer)?;
        }
    }
    drop(buffer);
    engine.build_rotary_table(plan.rope_frequency_base)?;
    engine.make_resident(ResidentLayout {
        layers: plan.layers.clone(),
        head: plan.head,
        output_norm: plan.output_norm.clone(),
        embedding_offset: plan.embedding_offset,
        embedding_row_bytes: plan.embedding_row_bytes,
        vocabulary: plan.vocabulary,
    })?;
    Ok(engine)
}

/// Cuts a mixed engine for `plan` without filling it: the runner, the working set and the weights
/// arena, placed across the card and host memory by `weights_on_card` (S2d).
///
/// `plugin::resident` calls this when a load's first weights write arrives and writes every
/// verified write straight into the answer; [`resident_mixed_engine`] is this, the fill and
/// [`ScheduleEngine::finish`] in one call.
#[allow(clippy::too_many_arguments)]
pub fn mixed_cut(
    plan: &MixedPlan,
    seats: usize,
    context: usize,
    pool: KvPoolSize,
    weights_on_card: WeightsOnCard,
    kv_in_host: u64,
    // The disk tier a host set on the load (ADR-0040), or `None`.
    streaming: Option<crate::kernels::tiers::StreamSetup>,
    // What the model computes in (ABI 22): its plan with the developer variables applied.
    precision: crate::kernels::precision::ModelPrecision,
    // The card the load was begun on (ADR-0061 prerequisite P1), or `None` for the selected card's.
    card: Option<crate::submit::NativeContext>,
    // How the pool is accounted: records backed at the cut, or mapped from the one byte budget.
    pool_mode: tenta_cache::one_budget::PoolMode,
) -> io::Result<ScheduleCut> {
    ScheduleEngine::cut(
        plan.shape,
        plan.recurrence,
        seats,
        context,
        plan.layers.clone(),
        plan.head,
        plan.output_norm,
        plan.embedding_offset,
        plan.embedding_row_bytes,
        plan.embedding_kind,
        plan.embedding_group_shift,
        plan.vocabulary,
        plan.arena_bytes,
        weights_on_card,
        kv_in_host,
        plan.vector_values.clone(),
        crate::kernels::schedule::AttentionForm {
            bidirectional: plan.bidirectional,
            head_norms: plan.head_norms,
            rope_table: plan.rope_table,
        },
        pool,
        streaming,
        None,
        precision,
        card,
        pool_mode,
        plan.stream.clone(),
    )
}

/// [`mixed_cut`] as one pipeline stage of a model spanned across cards (ADR-0034 group 23).
#[allow(clippy::too_many_arguments)]
pub fn mixed_cut_staged(
    plan: &MixedPlan,
    seats: usize,
    context: usize,
    pool: KvPoolSize,
    weights_on_card: WeightsOnCard,
    kv_in_host: u64,
    stage: super::stage::StageCut,
    precision: crate::kernels::precision::ModelPrecision,
    pool_mode: tenta_cache::one_budget::PoolMode,
) -> io::Result<ScheduleCut> {
    ScheduleEngine::cut(
        plan.shape,
        plan.recurrence,
        seats,
        context,
        plan.layers.clone(),
        plan.head,
        plan.output_norm,
        plan.embedding_offset,
        plan.embedding_row_bytes,
        plan.embedding_kind,
        plan.embedding_group_shift,
        plan.vocabulary,
        plan.arena_bytes,
        weights_on_card,
        kv_in_host,
        plan.vector_values.clone(),
        crate::kernels::schedule::AttentionForm {
            bidirectional: plan.bidirectional,
            head_norms: plan.head_norms,
            rope_table: plan.rope_table,
        },
        pool,
        None,
        Some(stage),
        precision,
        None,
        pool_mode,
        plan.stream.clone(),
    )
}

/// The same for the mixed engine: [`mixed_cut`], then every record `fill` supplies written into
/// the cut arena, then [`ScheduleEngine::finish`].
///
/// The host peak is one tensor and not one model: `fill` is handed one record at a time, and the
/// buffer it writes into is reused.
#[allow(clippy::too_many_arguments)]
pub fn resident_mixed_engine(
    plan: &MixedPlan,
    seats: usize,
    context: usize,
    pool: KvPoolSize,
    weights_on_card: WeightsOnCard,
    kv_in_host: u64,
    fill: ArenaFill<'_>,
) -> io::Result<ScheduleEngine> {
    let mut cut = mixed_cut(
        plan,
        seats,
        context,
        pool,
        weights_on_card,
        kv_in_host,
        None,
        // a probe's engine: the native path, which its developer variables may beat
        crate::kernels::precision::ModelPrecision::native()?,
        None,
        tenta_cache::one_budget::PoolMode::Seats,
    )?;
    let mut buffer: Vec<u8> = Vec::new();
    for source in &plan.arena_sources {
        filled(*source, fill, &mut buffer)?;
        cut.write_weights(source.offset, &buffer)?;
    }
    drop(buffer);
    ScheduleEngine::finish(cut)
}

/// **[`resident_mixed_engine`] as rank `rank` of a tensor-parallel group of `ranks`** (ADR-0048;
/// TF-P02-095 S13; ADR-0049 slices S24-4 and S24-6): cut as the plugin cuts a group's card — a
/// stage of every layer on `card` holding its rank's shards alone, which on a pair may split its
/// attention by key heads and then caches its key heads alone — for the development examples that
/// price and compare a group's passes.
#[allow(clippy::too_many_arguments)]
pub fn resident_mixed_rank_engine(
    plan: &MixedPlan,
    seats: usize,
    context: usize,
    pool: KvPoolSize,
    weights_on_card: WeightsOnCard,
    kv_in_host: u64,
    card: crate::submit::NativeContext,
    rank: usize,
    ranks: usize,
    fill: ArenaFill<'_>,
) -> io::Result<ScheduleEngine> {
    let layers = plan.shape.layers;
    let starts = streaming_unit_starts(&mixed_layer_planes(plan), &plan.arena_sources)?;
    let window = super::tiers::StageWindow::of(&starts, 0..layers, plan.arena_bytes)?;
    let mut cut = mixed_cut_staged(
        plan,
        seats,
        context,
        pool,
        weights_on_card,
        kv_in_host,
        super::stage::StageCut {
            context: card,
            layers: 0..layers,
            total_layers: layers,
            window,
            tensor: Some(super::group::TensorRank::new(rank, ranks)?),
        },
        crate::kernels::precision::ModelPrecision::native()?,
        tenta_cache::one_budget::PoolMode::Seats,
    )?;
    let mut buffer: Vec<u8> = Vec::new();
    for source in &plan.arena_sources {
        // a card of a group holds its shards alone (ADR-0049 slice S24-4): a record it keeps none
        // of is not written to it
        if cut
            .window()
            .is_some_and(|window| !window.touches(source.offset, source.length))
        {
            continue;
        }
        filled(*source, fill, &mut buffer)?;
        cut.write_weights(source.offset, &buffer)?;
    }
    drop(buffer);
    ScheduleEngine::finish(cut)
}

/// **Where each layer's streaming unit begins, and where the tail begins** (ADR-0040): one entry a
/// layer — the lowest offset of any of its planes — and then the start of everything past the
/// last layer (the output head, the embedding), which never streams.
///
/// A unit is the arena from its layer's first byte to the next layer's, so the alignment gap after
/// a layer travels with it. Refused, naming the layer, unless the arena is laid out the way a
/// disk tier needs it: layers in order, each layer's planes inside its own unit, and every other
/// weights record at or past the tail's start — which is what makes one base per layer true of
/// every plane of it.
pub fn streaming_unit_starts(
    layers: &[Vec<Plane>],
    sources: &[ArenaSource],
) -> io::Result<Vec<u64>> {
    let mut starts = Vec::with_capacity(layers.len() + 1);
    let mut ends = Vec::with_capacity(layers.len());
    for (index, planes) in layers.iter().enumerate() {
        let start = planes.iter().map(|plane| plane.offset).min();
        let end = planes
            .iter()
            .map(|plane| plane.offset.checked_add(plane.bytes as u64))
            .try_fold(0_u64, |end, plane_end| {
                plane_end.map(|plane_end| end.max(plane_end))
            });
        let (Some(start), Some(end)) = (start, end) else {
            return Err(invalid(format!(
                "layer {index} has no planes to stream, or one that ends past a word"
            )));
        };
        if let Some(previous) = ends.last()
            && start < *previous
        {
            return Err(invalid(format!(
                "layer {index} begins at {start}, inside the layer before it, which ends at \
                 {previous}: the arena's layers are not runs a disk tier can stream"
            )));
        }
        starts.push(start);
        ends.push(end);
    }
    let last_end = ends.last().copied().unwrap_or(0);
    let in_a_layer = |offset: u64| {
        starts
            .iter()
            .zip(&ends)
            .any(|(start, end)| *start <= offset && offset < *end)
    };
    let tail = sources
        .iter()
        .filter(|source| !in_a_layer(source.offset))
        .map(|source| source.offset)
        .min()
        .unwrap_or(last_end);
    if tail < last_end {
        return Err(invalid(format!(
            "a weights record at {tail} lies between the layers, which end at {last_end}: the \
             arena's layers are not runs a disk tier can stream"
        )));
    }
    starts.push(tail);
    Ok(starts)
}

/// The block width one destination encoding gives a two-hundred-and-fifty-six element step, as the
/// plan reads it. Written here so a plan's own arithmetic has a name a test can hold.
#[must_use]
pub const fn destination_block_bytes(encoding: u32) -> Option<usize> {
    match encoding {
        3 | 7 => Some(GEMM_Q4_BLOCK_BYTES),
        4 | 8 => Some(GEMM_Q6_BLOCK_BYTES),
        5 => Some(GEMM_NVFP4_BLOCK_BYTES),
        6 => Some(Q8_BLOCK * Q8_BLOCKS_PER_STEP),
        tenta_core_types::encoding_code::Q5_K_RESIDENT => Some(super::qwen::GEMM_Q5_BLOCK_BYTES),
        tenta_core_types::encoding_code::MXFP4_RESIDENT => {
            Some(super::qwen::GEMM_MXFP4_BLOCK_BYTES)
        }
        tenta_core_types::encoding_code::BF16_RESIDENT => Some(super::qwen::GEMM_BF16_BLOCK_BYTES),
        tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT => {
            Some(super::fp8_channel::RECORD_STEP_BYTES)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::resident::{Kind, row_major};
    use tenta_core_types::{ContentHash, ModelShape, RecurrenceShape, SchemaId};
    use tenta_execution_artifact::{
        ResidentLayerMetadata, ResidentMetadataSource, ResidentNormReference,
        ResidentPlaneReference, ResidentRegionMetadata,
    };

    /// The `Plane` one source record describes, admitted at this backend's kernel strides.
    fn plane_of(source: &ResidentMetadataSource) -> io::Result<Plane> {
        tenta_schedule::dense::plane_of(source, kernel_block_bytes)
    }

    fn hash(value: u8) -> ContentHash {
        ContentHash::new(
            SchemaId::of_source("tentaforge-model-source").expect("schema"),
            [value; 32],
        )
    }

    /// One record, laid out the way `ManifestProducer` lays it out.
    #[allow(clippy::too_many_arguments)]
    fn record(
        name: &str,
        source_encoding: u32,
        destination_encoding: u32,
        columns: u64,
        rows: u64,
        stored_rows: u64,
        block_bytes: u32,
        span: u32,
        offset: u64,
    ) -> ResidentMetadataSource {
        let steps = if destination_encoding == 0 {
            1
        } else {
            columns / 256
        };
        let length = if destination_encoding == 0 {
            rows * 4
        } else {
            stored_rows * steps * u64::from(block_bytes)
        };
        let source_block = match source_encoding {
            0 => 4_u64,
            3 => 144,
            4 => 210,
            9 => 34,
            _ => unreachable!("fixture encoding"),
        };
        let source_length = match source_encoding {
            0 => rows * 4,
            9 => rows * steps * 8 * source_block,
            _ => rows * steps * source_block,
        };
        let interleaved = destination_encoding >= 6;
        ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: hash(1),
            source_byte_offset: 0,
            source_byte_length: source_length,
            source_dimensions: if destination_encoding == 0 {
                vec![rows]
            } else {
                vec![columns, rows]
            },
            source_encoding,
            source_content_hash: hash(2),
            destination_span: span,
            destination_offset: offset,
            destination_length: length,
            destination_rows: u32::try_from(if destination_encoding == 0 {
                rows
            } else {
                stored_rows
            })
            .expect("rows"),
            destination_columns: u32::try_from(if destination_encoding == 0 {
                1
            } else {
                columns
            })
            .expect("columns"),
            destination_groups: u32::try_from(rows.div_ceil(32)).expect("groups"),
            destination_encoding,
            destination_group_shift: if interleaved { 5 } else { 0 },
            destination_row_padding: u32::try_from(if destination_encoding == 0 {
                0
            } else {
                stored_rows - rows
            })
            .expect("padding"),
            destination_block_bytes: block_bytes,
            destination_alignment: if destination_encoding == 0 { 4 } else { 256 },
        }
    }

    fn shape() -> ModelShape {
        ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 1,
            hidden: 256,
            feed_forward: 512,
            query_heads: 4,
            kv_heads: 2,
            head_dim: 64,
            kv_elements: 128,
            rotary_dim: 64,
            rope_base: 10_000.0,
            epsilon: 1e-5,
            context: 512,
            vocabulary: 8,
            recurrence: None,
        }
    }

    /// The sources a dense one-layer model produces, sorted by name exactly as the producer sorts
    /// them, with the weights span in role order and the constants span in norm order.
    fn dense_sources() -> Vec<ResidentMetadataSource> {
        vec![
            record("blk.0.attn_k.weight", 3, 3, 256, 128, 128, 144, 0, 36_864),
            record("blk.0.attn_norm.weight", 0, 0, 1, 256, 256, 4, 1, 0),
            record(
                "blk.0.attn_output.weight",
                3,
                3,
                256,
                256,
                256,
                144,
                0,
                82_176,
            ),
            record("blk.0.attn_q.weight", 3, 3, 256, 256, 256, 144, 0, 0),
            record("blk.0.attn_v.weight", 4, 4, 256, 128, 128, 210, 0, 55_296),
            record(
                "blk.0.ffn_down.weight",
                3,
                3,
                512,
                256,
                256,
                144,
                0,
                266_496,
            ),
            record(
                "blk.0.ffn_gate.weight",
                3,
                3,
                256,
                512,
                512,
                144,
                0,
                119_040,
            ),
            record("blk.0.ffn_norm.weight", 0, 0, 1, 256, 256, 4, 1, 1_024),
            record("blk.0.ffn_up.weight", 3, 3, 256, 512, 512, 144, 0, 192_768),
            record("output.weight", 4, 4, 256, 8, 8, 210, 0, 340_224),
            record("output_norm.weight", 0, 0, 1, 256, 256, 4, 1, 2_048),
            record("token_embd.weight", 3, 3, 256, 8, 8, 144, 0, 341_904),
        ]
    }

    fn index_of(sources: &[ResidentMetadataSource], name: &str) -> u32 {
        u32::try_from(
            sources
                .iter()
                .position(|source| source.name == name)
                .expect("named source"),
        )
        .expect("index")
    }

    fn dense_metadata() -> ResidentMetadata {
        let sources = dense_sources();
        let planes = [
            (0_u32, "blk.0.attn_q.weight"),
            (1, "blk.0.attn_k.weight"),
            (2, "blk.0.attn_v.weight"),
            (3, "blk.0.attn_output.weight"),
            (9, "blk.0.ffn_gate.weight"),
            (10, "blk.0.ffn_up.weight"),
            (11, "blk.0.ffn_down.weight"),
        ]
        .into_iter()
        .map(|(field_role, name)| ResidentPlaneReference {
            field_role,
            source_index: index_of(&sources, name),
        })
        .collect();
        let norms = [
            (12_u32, "blk.0.attn_norm.weight"),
            (13, "blk.0.ffn_norm.weight"),
        ]
        .into_iter()
        .map(|(field_role, name)| {
            let index = index_of(&sources, name);
            let source = sources.get(index as usize).expect("norm source");
            ResidentNormReference {
                field_role,
                source_index: index,
                destination_offset: source.destination_offset,
                destination_length: source.destination_length,
            }
        })
        .collect();
        ResidentMetadata {
            metadata_version: 1,
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1.0_f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            model_snapshot_hash: hash(3),
            architecture_name: "llama".to_owned(),
            shape: shape(),
            head_source_index: index_of(&sources, "output.weight"),
            output_norm_source_index: index_of(&sources, "output_norm.weight"),
            embedding_source_index: index_of(&sources, "token_embd.weight"),
            schedule_class: 0,
            regions: vec![ResidentRegionMetadata {
                region_ordinal: 0,
                region_kind: 0,
                state_role: 1,
                layer_start: 0,
                layer_count: 1,
            }],
            layers: vec![ResidentLayerMetadata {
                layer_ordinal: 0,
                layer_kind: 0,
                planes,
                norms,
            }],
            sources,
        }
    }

    fn gemma_metadata() -> (ResidentMetadata, Vec<u8>) {
        let mut metadata = dense_metadata();
        metadata.metadata_version = 2;
        metadata.architecture_name = "gemma-embedding2".to_owned();
        metadata.attention_kinds =
            tenta_execution_artifact::GEMMA_EMBEDDING2_ATTENTION_KINDS.to_vec();
        metadata.embedding_scale_bits = 512.0_f32.sqrt().to_bits();
        metadata.per_layer_input = 512;
        metadata.schedule_class = 1;
        metadata.shape = ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 24,
            hidden: 512,
            feed_forward: 2048,
            query_heads: 4,
            kv_heads: 1,
            head_dim: 512,
            kv_elements: 512,
            rotary_dim: 512,
            rope_base: 1_000_000.0,
            epsilon: 1e-6,
            context: 8192,
            vocabulary: 262_144,
            recurrence: None,
        };
        metadata.layers.clear();
        metadata.sources.clear();
        let mut constants = Vec::new();
        let mut offset = 0_u64;
        for ordinal in 0..24_u32 {
            let head = if ordinal % 6 == 5 { 512 } else { 256 };
            let mut planes = Vec::new();
            let mut norms = Vec::new();
            for (role, suffix, columns, rows) in [
                (0, "attn_q.weight", 512, 4 * head),
                (1, "attn_k.weight", 512, 512),
                (2, "attn_v.weight", 512, 512),
                (3, "attn_output.weight", 4 * head, 512),
                (9, "ffn_gate.weight", 512, 2048),
                (10, "ffn_up.weight", 512, 2048),
                (11, "ffn_down.weight", 2048, 512),
                (34, "inp_gate.weight", 512, 512),
                (35, "proj.weight", 512, 512),
            ] {
                let source = record(
                    &format!("blk.{ordinal}.{suffix}"),
                    9,
                    6,
                    columns,
                    rows,
                    rows,
                    272,
                    0,
                    offset,
                );
                planes.push(ResidentPlaneReference {
                    field_role: role,
                    source_index: metadata.sources.len() as u32,
                });
                offset += source.destination_length;
                metadata.sources.push(source);
            }
            for (role, suffix, width) in [
                (12, "attn_norm.weight", 512),
                (13, "ffn_norm.weight", 512),
                (14, "attn_q_norm.weight", head),
                (15, "attn_k_norm.weight", head),
                (32, "post_attention_norm.weight", 512),
                (33, "post_ffw_norm.weight", 512),
                (36, "post_norm.weight", 512),
                (37, "layer_output_scale.weight", 1),
            ] {
                let source = record(
                    &format!("blk.{ordinal}.{suffix}"),
                    0,
                    0,
                    1,
                    width,
                    width,
                    4,
                    1,
                    constants.len() as u64,
                );
                norms.push(ResidentNormReference {
                    field_role: role,
                    source_index: metadata.sources.len() as u32,
                    destination_offset: source.destination_offset,
                    destination_length: source.destination_length,
                });
                let value = 1.0 + ordinal as f32 / 100.0 + role as f32 / 1000.0;
                for _ in 0..width {
                    constants.extend_from_slice(&value.to_le_bytes());
                }
                metadata.sources.push(source);
            }
            metadata.layers.push(ResidentLayerMetadata {
                layer_ordinal: ordinal,
                layer_kind: if ordinal % 6 == 5 { 2 } else { 3 },
                planes,
                norms,
            });
        }
        for (name, rows) in [
            ("token_embd.weight", 262_144),
            ("per_layer_model_proj.weight", 12_288),
        ] {
            let source = record(name, 9, 6, 512, rows, rows, 272, 0, offset);
            offset += source.destination_length;
            metadata.sources.push(source);
        }
        for name in ["output_norm.weight", "per_layer_proj_norm.weight"] {
            metadata.sources.push(record(
                name,
                0,
                0,
                1,
                512,
                512,
                4,
                1,
                constants.len() as u64,
            ));
            for _ in 0..512 {
                constants.extend_from_slice(&1.25_f32.to_le_bytes());
            }
        }
        metadata.embedding_source_index = index_of(&metadata.sources, "token_embd.weight");
        metadata.head_source_index = metadata.embedding_source_index;
        metadata.output_norm_source_index = index_of(&metadata.sources, "output_norm.weight");
        metadata.regions[0].layer_count = 24;
        (metadata, constants)
    }

    #[test]
    fn gemma_plan_reads_its_norms_without_interpreting_them_as_tensor_scales() {
        let (metadata, constants) = gemma_metadata();
        assert_eq!(metadata.sources.len(), 412);
        let plan = mixed_plan(&metadata, &constants).expect("the complete Gemma plan");
        assert!(plan.bidirectional && plan.head_norms);
        assert_eq!(plan.vector_values.len(), 77_593);
        assert_eq!(plan.layers.len(), 24);
        for (ordinal, layer) in plan.layers.iter().enumerate() {
            let gemma = layer.gemma.as_ref().expect("Gemma layer");
            for (role, offset, width) in [
                (32, gemma.post_attention_norm, 512),
                (33, gemma.post_feed_norm, 512),
                (36, gemma.post_input_norm, 512),
                (37, gemma.scalar, 1),
            ] {
                let expected = 1.0 + ordinal as f32 / 100.0 + role as f32 / 1000.0;
                assert_eq!(
                    &plan.vector_values[offset as usize..offset as usize + width],
                    vec![expected; width]
                );
            }
            assert_eq!(gemma.input.rows, 512);
            assert_eq!(gemma.input.group_shift, 5);
            assert_eq!(gemma.gate.tensor_scale, 1.0);
            assert_eq!(layer.query.unwrap().tensor_scale, 1.0);
        }
        // (a tensor scale of a role with no plane beside the layer's own norms: 38 and 39 are an attention layer's cache
        // scales since 2026-12-16, `CACHE_SCALE_ROLES`, so the stray takes 40, a scale of role 20)
        let mut foreign = metadata.clone();
        let mut stray = foreign.layers[0].norms.last().unwrap().clone();
        stray.field_role = 40;
        foreign.layers[0].norms.push(stray);
        assert!(
            mixed_plan(&foreign, &constants)
                .unwrap_err()
                .to_string()
                .contains("role 20, which has no plane")
        );
        let mut without_geometry = metadata;
        without_geometry.attention_kinds.clear();
        assert!(mixed_plan(&without_geometry, &constants).is_err());
        let (mut legacy, legacy_constants) = nvfp4_metadata();
        let mut foreign_norm = legacy.layers[0].norms[0].clone();
        foreign_norm.field_role = 32;
        legacy.layers[0].norms.push(foreign_norm);
        assert!(
            mixed_plan(&legacy, &legacy_constants)
                .unwrap_err()
                .to_string()
                .contains("role 12, which has no plane")
        );
    }

    /// Three norms of two hundred and fifty-six values, each a distinct ramp.
    fn dense_constants() -> Vec<u8> {
        let mut bytes = Vec::new();
        for norm in 0..3_u32 {
            for value in 0..256_u32 {
                bytes.extend_from_slice(&(norm as f32 * 1000.0 + value as f32).to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn the_dense_plan_answers_the_plane_fields_the_manifest_declares() {
        let metadata = dense_metadata();
        let plan = dense_plan(&metadata, &dense_constants()).expect("dense plan");
        assert_eq!(plan.layer_count, 1);
        assert_eq!(plan.feed_forward, 512);
        assert_eq!(plan.vocabulary, 8);
        assert_eq!(plan.arena_bytes, 343_056);
        assert_eq!(plan.rms_epsilon, 1e-5);
        assert_eq!(plan.rope_frequency_base, 10_000.0);
        assert_eq!(plan.shape.query_heads, 4);
        assert_eq!(plan.shape.hidden, 256);
        assert_eq!(plan.shape.kv_elements, 128);
        let layer = plan.layers.first().expect("one layer");
        // Field for field, against the values the backend's own `row_major` produces for the
        // same tensor: offset, rows, columns, kind, bytes, groups and a row-major group shift.
        for (name, plane, offset, rows, columns, kind, bytes) in [
            (
                "query",
                layer.query,
                0_u64,
                256_usize,
                256_usize,
                Kind::Q4,
                36_864_usize,
            ),
            ("key", layer.key, 36_864, 128, 256, Kind::Q4, 18_432),
            ("value", layer.value, 55_296, 128, 256, Kind::Q6, 26_880),
            ("output", layer.output, 82_176, 256, 256, Kind::Q4, 36_864),
            ("gate", layer.gate, 119_040, 512, 256, Kind::Q4, 73_728),
            ("up", layer.up, 192_768, 512, 256, Kind::Q4, 73_728),
            ("down", layer.down, 266_496, 256, 512, Kind::Q4, 73_728),
            ("head", plan.head, 340_224, 8, 256, Kind::Q6, 1_680),
        ] {
            assert_eq!(plane.offset, offset, "{name} offset");
            assert_eq!(plane.rows, rows, "{name} rows");
            assert_eq!(plane.columns, columns, "{name} columns");
            assert_eq!(plane.kind, kind, "{name} kind");
            assert_eq!(plane.bytes, bytes, "{name} bytes");
            assert_eq!(plane.groups, rows.div_ceil(32), "{name} groups");
            assert_eq!(plane.group_shift, 0, "{name} is row-major");
            assert_eq!(plane.scales, 0, "{name} carries no separate scale plane");
            // What `row_major` would have answered for the same four arguments.
            let expected = row_major(offset, rows, columns, kind);
            assert_eq!(plane.bytes, expected.bytes, "{name} bytes match row_major");
            assert_eq!(
                plane.groups, expected.groups,
                "{name} groups match row_major"
            );
        }
        assert_eq!(plan.embedding_offset, 341_904);
        assert_eq!(plan.embedding_row_bytes, 144);
        assert_eq!(layer.attention_norm.len(), 256);
        assert_eq!(layer.attention_norm.first(), Some(&0.0));
        assert_eq!(layer.feed_forward_norm.first(), Some(&1000.0));
        assert_eq!(plan.output_norm.first(), Some(&2000.0));
        assert_eq!(plan.output_norm.len(), 256);
    }

    #[test]
    fn the_dense_plan_lists_every_weights_record_in_manifest_order() {
        let metadata = dense_metadata();
        let plan = dense_plan(&metadata, &dense_constants()).expect("dense plan");
        assert_eq!(plan.arena_sources.len(), 9, "nine weights, three constants");
        let mut previous = None;
        for source in &plan.arena_sources {
            let record = metadata
                .sources
                .get(source.index as usize)
                .expect("named record");
            assert_eq!(record.destination_span, 0);
            assert_eq!(source.offset, record.destination_offset);
            assert_eq!(source.length, record.destination_length);
            if let Some(previous) = previous {
                assert!(source.index > previous, "manifest order");
            }
            previous = Some(source.index);
        }
    }

    #[test]
    fn the_dense_plan_admits_code_zero_and_refuses_the_interleaved_codes() {
        let constants = dense_constants();
        assert!(
            dense_metadata()
                .sources
                .iter()
                .any(|source| source.destination_encoding == 0),
            "the fixture carries the F32 constants rule"
        );
        for encoding in [6_u32, 7, 8] {
            let mut metadata = dense_metadata();
            let index = index_of(&metadata.sources, "blk.0.attn_q.weight") as usize;
            metadata
                .sources
                .get_mut(index)
                .expect("query")
                .destination_encoding = encoding;
            let refusal = dense_plan(&metadata, &constants)
                .expect_err("the dense recipe has no interleaved encoding");
            assert!(
                refusal
                    .to_string()
                    .contains(&format!("encoding {encoding}")),
                "{refusal}"
            );
        }
    }

    #[test]
    fn the_dense_plan_refuses_a_mixed_schedule_class_and_a_short_layer() {
        let constants = dense_constants();
        let mut metadata = dense_metadata();
        metadata.schedule_class = 1;
        assert!(dense_plan(&metadata, &constants).is_err(), "schedule class");
        let mut metadata = dense_metadata();
        metadata
            .layers
            .first_mut()
            .expect("layer")
            .planes
            .truncate(6);
        let refusal = dense_plan(&metadata, &constants).expect_err("six planes is not seven");
        assert!(refusal.to_string().contains("seven planes"), "{refusal}");
    }

    #[test]
    fn the_dense_plan_refuses_a_constants_span_that_does_not_hold_its_norms() {
        let metadata = dense_metadata();
        let mut constants = dense_constants();
        constants.truncate(constants.len() - 4);
        let refusal =
            dense_plan(&metadata, &constants).expect_err("a short constants span is refused");
        assert!(refusal.to_string().contains("constants span"), "{refusal}");
    }

    #[test]
    fn a_short_fill_is_refused_by_its_own_count_and_not_by_the_bytes_it_left() {
        let source = ArenaSource {
            index: 4,
            offset: 512,
            length: 64,
        };
        let mut buffer = Vec::new();
        // The destination is pre-zeroed and the fill writes nothing, so the bytes it leaves are a
        // legal ADR-0016 encoding. Only the count catches it.
        let refusal = filled(
            source,
            &mut |_, _, destination| Ok(destination.len() - 1),
            &mut buffer,
        )
        .expect_err("a short fill is refused");
        assert!(refusal.to_string().contains("filled 63 of 64"), "{refusal}");
        assert!(
            buffer.iter().all(|byte| *byte == 0),
            "the destination it refused is all zeros, which is a legal encoding"
        );
        filled(
            source,
            &mut |_, _, destination| Ok(destination.len()),
            &mut buffer,
        )
        .expect("an exact fill is admitted");
    }

    fn mixed_shape() -> ModelShape {
        ModelShape {
            recurrence: Some(RecurrenceShape {
                gdp: None,
                state: 64,
                key_heads: 2,
                value_heads: 2,
                conv_kernel: 4,
                full_attention_interval: 4,
            }),
            layers: 2,
            ..shape()
        }
    }

    /// A two-layer mixed model: layer zero is the recurrence, layer one is full attention.
    fn mixed_metadata() -> ResidentMetadata {
        let mut sources = vec![
            // Layer 0, the recurrence.
            record("blk.0.attn_beta.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.0.attn_gate.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.0.attn_qkv.weight", 9, 6, 256, 48, 128, 272, 0, 0),
            record("blk.0.ffn_down.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.0.ffn_gate.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.0.ffn_up.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.0.ssm_alpha.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.0.ssm_out.weight", 4, 8, 256, 48, 128, 210, 0, 0),
            // Layer 1, full attention.
            record("blk.1.attn_k.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.1.attn_output.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.1.attn_q.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.1.attn_v.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.1.ffn_down.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.1.ffn_gate.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("blk.1.ffn_up.weight", 3, 7, 256, 48, 256, 144, 0, 0),
            record("output.weight", 4, 8, 256, 8, 128, 210, 0, 0),
            record("token_embd.weight", 3, 3, 256, 8, 8, 144, 0, 0),
        ];
        sources.sort_by(|left, right| left.name.cmp(&right.name));
        let mut offset = 0_u64;
        for source in &mut sources {
            source.destination_offset = offset;
            offset = (offset + source.destination_length).next_multiple_of(256);
        }
        // The constants span, in the producer's own order.
        let mut constants_offset = 0_u64;
        let mut constants = Vec::new();
        for (layer, role, name, values) in [
            (0_u32, 12_u32, "blk.0.attn_norm.weight", 8_u64),
            (0, 13, "blk.0.post_attention_norm.weight", 8),
            (0, 16, "blk.0.ssm_norm.weight", 8),
            (0, 17, "blk.0.ssm_conv1d.weight", 8),
            (0, 18, "blk.0.ssm_a", 8),
            (0, 19, "blk.0.ssm_dt.bias", 8),
            (1, 12, "blk.1.attn_norm.weight", 8),
            (1, 13, "blk.1.post_attention_norm.weight", 8),
            (1, 14, "blk.1.attn_q_norm.weight", 8),
            (1, 15, "blk.1.attn_k_norm.weight", 8),
            (0, 0, "output_norm.weight", 8),
        ] {
            let _ = (layer, role);
            let mut source = record(name, 0, 0, 1, values, values, 4, 1, constants_offset);
            constants_offset += source.destination_length;
            source.destination_offset = constants_offset - source.destination_length;
            constants.push(source);
        }
        sources.extend(constants);
        sources.sort_by(|left, right| left.name.cmp(&right.name));
        let layer_of = |ordinal: u32, kind: u32, planes: &[(u32, &str)], norms: &[(u32, &str)]| {
            ResidentLayerMetadata {
                layer_ordinal: ordinal,
                layer_kind: kind,
                planes: planes
                    .iter()
                    .map(|(field_role, name)| ResidentPlaneReference {
                        field_role: *field_role,
                        source_index: index_of(&sources, name),
                    })
                    .collect(),
                norms: norms
                    .iter()
                    .map(|(field_role, name)| {
                        let index = index_of(&sources, name);
                        let source = sources.get(index as usize).expect("norm source");
                        ResidentNormReference {
                            field_role: *field_role,
                            source_index: index,
                            destination_offset: source.destination_offset,
                            destination_length: source.destination_length,
                        }
                    })
                    .collect(),
            }
        };
        let layers = vec![
            layer_of(
                0,
                1,
                &[
                    (4, "blk.0.attn_qkv.weight"),
                    (5, "blk.0.attn_gate.weight"),
                    (6, "blk.0.ssm_alpha.weight"),
                    (7, "blk.0.attn_beta.weight"),
                    (8, "blk.0.ssm_out.weight"),
                    (9, "blk.0.ffn_gate.weight"),
                    (10, "blk.0.ffn_up.weight"),
                    (11, "blk.0.ffn_down.weight"),
                ],
                &[
                    (12, "blk.0.attn_norm.weight"),
                    (13, "blk.0.post_attention_norm.weight"),
                    (16, "blk.0.ssm_norm.weight"),
                    (17, "blk.0.ssm_conv1d.weight"),
                    (18, "blk.0.ssm_a"),
                    (19, "blk.0.ssm_dt.bias"),
                ],
            ),
            layer_of(
                1,
                0,
                &[
                    (0, "blk.1.attn_q.weight"),
                    (1, "blk.1.attn_k.weight"),
                    (2, "blk.1.attn_v.weight"),
                    (3, "blk.1.attn_output.weight"),
                    (9, "blk.1.ffn_gate.weight"),
                    (10, "blk.1.ffn_up.weight"),
                    (11, "blk.1.ffn_down.weight"),
                ],
                &[
                    (12, "blk.1.attn_norm.weight"),
                    (13, "blk.1.post_attention_norm.weight"),
                    (14, "blk.1.attn_q_norm.weight"),
                    (15, "blk.1.attn_k_norm.weight"),
                ],
            ),
        ];
        ResidentMetadata {
            metadata_version: 1,
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1.0_f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            model_snapshot_hash: hash(3),
            architecture_name: "qwen35".to_owned(),
            shape: mixed_shape(),
            head_source_index: index_of(&sources, "output.weight"),
            output_norm_source_index: index_of(&sources, "output_norm.weight"),
            embedding_source_index: index_of(&sources, "token_embd.weight"),
            schedule_class: 1,
            regions: Vec::new(),
            layers,
            sources,
        }
    }

    #[test]
    fn affine_gather_tables_are_bounded_before_building_the_plan() {
        let mut metadata = mixed_metadata();
        let embedding = metadata.embedding_source_index as usize;
        metadata.head_source_index = metadata.embedding_source_index;
        let row_bytes = 128_u64;
        let limit = 4_294_967_296_u64;
        assert_eq!(super::super::affine::AFFINE_GATHER_MAX_TABLE_BYTES, limit);
        for length in [limit, limit + row_bytes, limit + 128 * row_bytes] {
            let rows = length / row_bytes;
            metadata.shape.vocabulary = rows as usize;
            let source = &mut metadata.sources[embedding];
            source.source_encoding = tenta_core_types::encoding_code::MLX_AFFINE_SOURCE;
            source.source_dimensions = vec![24, rows];
            source.source_byte_length = rows * 96;
            source.destination_encoding = tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT;
            source.destination_rows = u32::try_from(rows).expect("table rows");
            source.destination_columns = 128;
            source.destination_groups = u32::try_from(rows.div_ceil(32)).expect("table groups");
            source.destination_group_shift = 5;
            source.destination_row_padding = 0;
            source.destination_block_bytes = 128;
            source.destination_length = length;
            let result = mixed_plan(&metadata, &mixed_constants());
            if length == limit {
                assert!(result.is_ok(), "the exact address-space limit fits");
            } else {
                let refusal = result.expect_err("one row past the address-space limit");
                assert_eq!(refusal.kind(), std::io::ErrorKind::InvalidData);
                assert!(refusal.to_string().contains("affine gather"));
                let before_norms = mixed_plan(&metadata, &[]).expect_err("before reading norms");
                assert!(before_norms.to_string().contains("affine gather"));
            }
        }
    }

    fn mixed_constants() -> Vec<u8> {
        (0..11 * 8)
            .map(|value| value as f32)
            .fold(Vec::new(), |mut bytes: Vec<u8>, value: f32| {
                bytes.extend_from_slice(&value.to_le_bytes());
                bytes
            })
    }

    #[test]
    fn the_mixed_plan_reads_each_layer_kind_from_the_manifest() {
        let metadata = mixed_metadata();
        let plan = mixed_plan(&metadata, &mixed_constants()).expect("mixed plan");
        let recurrent = plan.layers.first().expect("layer zero");
        assert!(recurrent.query.is_none(), "a recurrence has no query plane");
        assert!(recurrent.qkv.is_some());
        assert!(recurrent.alpha.is_some());
        assert_eq!(
            recurrent.qkv.expect("qkv").kind,
            Kind::Q8,
            "encoding 6 is the interleaved Q8 plane"
        );
        assert_eq!(recurrent.qkv.expect("qkv").group_shift, 5);
        assert_eq!(recurrent.qkv.expect("qkv").rows, 128, "padded to its tile");
        assert_eq!(
            recurrent.qkv.expect("qkv").groups,
            2,
            "48 rows in two groups"
        );
        assert_eq!(recurrent.ffn_gate.kind, Kind::Q4);
        assert_eq!(recurrent.ffn_gate.rows, 256);
        let full = plan.layers.get(1).expect("layer one");
        assert!(full.qkv.is_none(), "full attention has no fused projection");
        assert!(full.query.is_some());
        assert_eq!(full.ssm_norm, 0, "an absent norm takes offset zero");
        assert_eq!(full.conv, 0);
        assert_eq!(plan.head.kind, Kind::Q6);
        assert_eq!(plan.embedding_row_bytes, 144);
        assert_eq!(plan.vocabulary, 8);
    }

    /// **A `Q4_K` `ssm_alpha` or `ssm_beta`, stored at 256 rows, is read as the engine's 128
    /// coefficient rows** (the stock Qwen 3.8 27B `Q4_K_M` file, whose prompt product wrote 256
    /// rows a token into the 128-row coefficient buffer and faulted the card). The cut plane starts
    /// where the record does, covers the first 128 rows' bytes and no longer joins the plane after
    /// it, so the merged decode projection keeps its 128-row beta offset. **Mutation caught:**
    /// dropping the cut leaves 256 rows and the record's whole length.
    #[test]
    fn a_q4_coefficient_plane_is_cut_to_the_engines_coefficient_rows() {
        let metadata = mixed_metadata();
        let record = |name: &str| {
            metadata
                .sources
                .get(index_of(&metadata.sources, name) as usize)
                .expect("record")
                .clone()
        };
        let plan = mixed_plan(&metadata, &mixed_constants()).expect("mixed plan");
        let recurrent = plan.layers.first().expect("layer zero");
        for (plane, name) in [
            (recurrent.alpha, "blk.0.ssm_alpha.weight"),
            (recurrent.beta, "blk.0.attn_beta.weight"),
        ] {
            let plane = plane.expect("a recurrence has both coefficient planes");
            let source = record(name);
            assert_eq!(
                source.destination_encoding, 7,
                "the fixture's plane is Q4_K"
            );
            assert_eq!(source.destination_rows, 256, "stored at the Q4_K padding");
            assert_eq!(plane.kind, Kind::Q4);
            assert_eq!(plane.rows, GEMM_Q8_ROWS_PER_GROUP);
            assert_eq!(plane.groups, 2, "48 rows in two groups");
            assert_eq!(plane.offset, source.destination_offset);
            // one 256-column step of 144 bytes a row
            assert_eq!(plane.bytes, GEMM_Q8_ROWS_PER_GROUP * 144);
            assert_eq!(plane.bytes as u64 * 2, source.destination_length);
        }
        let alpha = recurrent.alpha.expect("alpha");
        let beta = recurrent.beta.expect("beta");
        assert!(
            alpha.joined(beta).is_none(),
            "a cut plane does not end where the next record starts"
        );
        // Every other plane keeps its stored rows.
        assert_eq!(recurrent.ffn_gate.rows, 256);
        assert_eq!(recurrent.gate.expect("gate").rows, 256);
    }

    /// **The fixture's two layers at the stock Qwen 3.8 27B `Q4_K_M` geometry**: the shape's
    /// widths, and every plane at the rows the hybrid profile stores it with (`Q4_K` padded to
    /// 256, so the 48-row `ssm_alpha` and `ssm_beta` are 256 rows before the cut).
    fn stock_27b_plan() -> MixedPlan {
        let mut plan = mixed_plan(&mixed_metadata(), &mixed_constants()).expect("mixed plan");
        let recurrence = RecurrenceShape {
            gdp: None,
            state: 128,
            key_heads: 16,
            value_heads: 48,
            conv_kernel: 4,
            full_attention_interval: 4,
        };
        plan.shape = ModelShape {
            layers: 2,
            hidden: 5_120,
            feed_forward: 17_408,
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            kv_elements: 1_024,
            rotary_dim: 64,
            vocabulary: 248_320,
            recurrence: Some(recurrence),
            ..shape()
        };
        plan.recurrence = recurrence;
        plan.head_norms = true;
        let rows = |plane: &mut Option<Plane>, rows: usize| {
            if let Some(plane) = plane.as_mut() {
                plane.rows = rows;
            }
        };
        let [recurrent, full] = &mut plan.layers[..] else {
            panic!("the fixture has two layers");
        };
        rows(&mut recurrent.qkv, 10_240);
        rows(&mut recurrent.gate, 6_144);
        rows(&mut recurrent.alpha, 256);
        rows(&mut recurrent.beta, 256);
        rows(&mut recurrent.ssm_out, 5_120);
        rows(&mut full.query, 12_288);
        rows(&mut full.key, 1_024);
        rows(&mut full.value, 1_024);
        rows(&mut full.output, 5_120);
        for layer in [recurrent, full] {
            layer.ffn_gate.rows = 17_408;
            layer.ffn_up.rows = 17_408;
            layer.ffn_down.rows = 5_120;
        }
        plan
    }

    /// **A plane whose product would write past its buffer is refused by name, and the cut
    /// coefficient planes are admitted** (the stock Qwen 3.8 27B `Q4_K_M` file, whose 256-row
    /// `Q4_K` `ssm_alpha` faulted the card before the cut). **Mutation caught:** an admission that
    /// skips the coefficient planes, or compares against the stored rows of the plane itself,
    /// admits the uncut plan.
    #[test]
    fn a_plane_wider_than_its_buffer_is_refused_and_the_cut_one_admitted() {
        let uncut = stock_27b_plan();
        let refused = admit_mixed_plan_buffers(&uncut).expect_err("256 rows into 128");
        assert_eq!(refused.kind(), io::ErrorKind::InvalidData);
        let text = refused.to_string();
        assert!(text.contains("layer 0's ssm_alpha plane"), "{text}");
        assert!(text.contains("256 rows"), "{text}");
        assert!(text.contains("holds 128 a token"), "{text}");
        let mut cut = stock_27b_plan();
        coefficient_planes_at_engine_rows(&mut cut).expect("48 value heads fit the rows");
        admit_mixed_plan_buffers(&cut).expect("every stock plane fits its buffer once cut");
        // one row past its buffer anywhere else is refused as well
        let mut wide_gate = cut.clone();
        wide_gate.layers[0].gate.as_mut().expect("gate").rows = 6_144 + 128;
        let text = admit_mixed_plan_buffers(&wide_gate)
            .expect_err("the gate stream holds 6,144")
            .to_string();
        assert!(text.contains("recurrence gate"), "{text}");
        let mut wide_key = cut;
        wide_key.layers[1].key.as_mut().expect("key").rows = 1_280;
        let text = admit_mixed_plan_buffers(&wide_key)
            .expect_err("the key stage holds the cache row")
            .to_string();
        assert!(text.contains("layer 1's key plane"), "{text}");
    }

    /// **An interleaved `Q4_K` embedding table is admitted and read by its own gather** (the stock
    /// Qwen 3.8 27B `Q4_K_M` file's, destination code 7 at group shift 5): the plan carries the
    /// shift beside the one `Q4` kind, so the engine picks `EmbedGatherQ4` for it and `EmbedGather`
    /// for the row-major code-3 table of the mixed fixture.
    /// **Mutation caught:** dropping the shift from the plan (both tables read as row-major).
    #[test]
    fn an_interleaved_q4_embedding_table_keeps_its_group_shift() {
        let mut metadata = mixed_metadata();
        let index = metadata.embedding_source_index as usize;
        let table = metadata.sources.get_mut(index).expect("embedding");
        assert_eq!(table.name, "token_embd.weight");
        assert_eq!(
            (table.destination_encoding, table.destination_group_shift),
            (3, 0)
        );
        let plan = mixed_plan(&metadata, &mixed_constants()).expect("the row-major table");
        assert_eq!(
            (plan.embedding_kind, plan.embedding_group_shift),
            (Kind::Q4, 0)
        );
        let table = metadata.sources.get_mut(index).expect("embedding");
        table.destination_encoding = 7;
        table.destination_group_shift = 5;
        let plan = mixed_plan(&metadata, &mixed_constants()).expect("the interleaved table");
        assert_eq!(
            (plan.embedding_kind, plan.embedding_group_shift),
            (Kind::Q4, 5)
        );
    }

    /// **A two-layer Llama bidirectional encoder's manifest** (ADR-0016's
    /// `amd-llama-bidirectional`, TF-P02-079 Nemotron): every layer kind 2, the dense planes, two
    /// norms a layer and no per-head norm, a tied head, and `rope_freqs.weight` after the output
    /// norm in the constants span.
    fn bidirectional_metadata() -> (ResidentMetadata, Vec<u8>) {
        let mut sources = vec![record("token_embd.weight", 9, 6, 256, 8, 128, 272, 0, 0)];
        for layer in 0..2 {
            for name in [
                "attn_k",
                "attn_output",
                "attn_q",
                "attn_v",
                "ffn_down",
                "ffn_gate",
                "ffn_up",
            ] {
                sources.push(record(
                    &format!("blk.{layer}.{name}.weight"),
                    9,
                    6,
                    256,
                    48,
                    128,
                    272,
                    0,
                    0,
                ));
            }
        }
        sources.sort_by(|left, right| left.name.cmp(&right.name));
        let mut offset = 0_u64;
        for source in &mut sources {
            source.destination_offset = offset;
            offset = (offset + source.destination_length).next_multiple_of(256);
        }
        let shape = shape();
        let pairs = shape.rotary_dim as u64 / 2;
        let mut constants_offset = 0_u64;
        let mut values: Vec<f32> = Vec::new();
        let hidden = shape.hidden as u64;
        for (name, count) in [
            ("blk.0.attn_norm.weight", hidden),
            ("blk.0.ffn_norm.weight", hidden),
            ("blk.1.attn_norm.weight", hidden),
            ("blk.1.ffn_norm.weight", hidden),
            ("output_norm.weight", hidden),
            ("rope_freqs.weight", pairs),
        ] {
            let source = record(name, 0, 0, 1, count, count, 4, 1, constants_offset);
            constants_offset += source.destination_length;
            for index in 0..count {
                // the divisors are 1 for the first half of the pairs and 4 for the rest
                values.push(if name == "rope_freqs.weight" {
                    if index < pairs / 2 { 1.0 } else { 4.0 }
                } else {
                    values.len() as f32
                });
            }
            sources.push(source);
        }
        sources.sort_by(|left, right| left.name.cmp(&right.name));
        let layer_of = |ordinal: u32| {
            let plane = |role: u32, name: &str| ResidentPlaneReference {
                field_role: role,
                source_index: index_of(&sources, &format!("blk.{ordinal}.{name}.weight")),
            };
            let norm = |role: u32, name: &str| {
                let index = index_of(&sources, &format!("blk.{ordinal}.{name}.weight"));
                let source = sources.get(index as usize).expect("norm source");
                ResidentNormReference {
                    field_role: role,
                    source_index: index,
                    destination_offset: source.destination_offset,
                    destination_length: source.destination_length,
                }
            };
            ResidentLayerMetadata {
                layer_ordinal: ordinal,
                layer_kind: 2,
                planes: vec![
                    plane(0, "attn_q"),
                    plane(1, "attn_k"),
                    plane(2, "attn_v"),
                    plane(3, "attn_output"),
                    plane(9, "ffn_gate"),
                    plane(10, "ffn_up"),
                    plane(11, "ffn_down"),
                ],
                norms: vec![norm(12, "attn_norm"), norm(13, "ffn_norm")],
            }
        };
        let layers = vec![layer_of(0), layer_of(1)];
        let constants = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let embedding = index_of(&sources, "token_embd.weight");
        (
            ResidentMetadata {
                metadata_version: 1,
                attention_kinds: Vec::new(),
                embedding_scale_bits: 1.0_f32.to_bits(),
                per_layer_input: 0,
                speech: None,
                voice: None,
                vision: None,
                audio: None,
                routed_stream: None,
                post_norm: None,
                gemma4: None,
                vox: None,
                nemochonk: None,
                muse_glimmer: None,
                moe: None,
                model_snapshot_hash: hash(3),
                architecture_name: "llama".to_owned(),
                shape: ModelShape { layers: 2, ..shape },
                head_source_index: embedding,
                output_norm_source_index: index_of(&sources, "output_norm.weight"),
                embedding_source_index: embedding,
                schedule_class: 1,
                regions: Vec::new(),
                layers,
                sources,
            },
            constants,
        )
    }

    /// **The mixed plan reads a bidirectional encoder's attention from its manifest** (TF-P02-079
    /// Nemotron): layer kind 2 is full attention and bidirectional, the absent per-head norms are
    /// not looked for, and `rope_freqs.weight` becomes a frequency table at the end of the vector
    /// arena — pair `i`'s `base^(-2i/d)` over its divisor.
    ///
    /// Mutation caught: kind 2 read as a recurrence, a per-head norm demanded of a layer without
    /// one, a divisor multiplied instead of divided, or the table's offset off by the output norm.
    #[test]
    fn the_mixed_plan_reads_a_bidirectional_encoder_from_its_manifest() {
        let (metadata, constants) = bidirectional_metadata();
        let plan = mixed_plan(&metadata, &constants).expect("a bidirectional plan");
        assert!(plan.bidirectional);
        assert!(!plan.head_norms);
        assert!(plan.layers.iter().all(|layer| layer.query.is_some()
            && layer.qkv.is_none()
            && layer.q_norm == 0
            && layer.k_norm == 0));
        // four layer norms and the output norm, then the table
        let table = plan.rope_table.expect("a rotary table") as usize;
        assert_eq!(table, 5 * metadata.shape.hidden);
        let pairs = metadata.shape.rotary_dim / 2;
        // a high and a low part a pair of the rate in turns (review L-3)
        assert_eq!(plan.vector_values.len(), table + 2 * pairs);
        for pair in 0..pairs {
            let divisor = if pair < pairs / 2 { 1.0 } else { 4.0 };
            let turns = f64::from(metadata.shape.rope_base)
                .powf(-2.0 * pair as f64 / metadata.shape.rotary_dim as f64)
                / divisor
                / std::f64::consts::TAU;
            let (high, low) = (
                plan.vector_values[table + 2 * pair],
                plan.vector_values[table + 2 * pair + 1],
            );
            assert_eq!(high, turns as f32, "pair {pair}'s high part");
            assert_eq!(
                low,
                (turns - f64::from(high)) as f32,
                "pair {pair}'s low part"
            );
            assert!(
                (f64::from(high) + f64::from(low) - turns).abs() <= turns * 2.0_f64.powi(-46),
                "pair {pair}: the two parts hold the rate to 46 bits"
            );
        }
        assert_eq!(
            crate::kernels::schedule::form_vector_elements(
                &metadata.shape,
                &crate::kernels::schedule::NO_RECURRENCE,
                crate::kernels::schedule::AttentionForm {
                    bidirectional: true,
                    head_norms: false,
                    rope_table: plan.rope_table,
                },
            ),
            plan.vector_values.len(),
            "the vector table the engine admits for this form is the plan's"
        );
    }

    /// **A manifest whose attention is half bidirectional, or whose divisors are not one positive
    /// number a pair, is refused** before any engine is cut.
    #[test]
    fn a_mixed_or_malformed_bidirectional_manifest_is_refused() {
        let (metadata, constants) = bidirectional_metadata();
        let mut mixed = metadata.clone();
        mixed.layers[1].layer_kind = 0;
        assert!(
            mixed_plan(&mixed, &constants).is_err(),
            "kinds 0 and 2 together"
        );
        let mut zero = constants.clone();
        let table_at = 5 * metadata.shape.hidden * 4;
        zero[table_at..table_at + 4].copy_from_slice(&0.0_f32.to_le_bytes());
        assert!(mixed_plan(&metadata, &zero).is_err(), "a divisor of zero");
        let mut short = metadata.clone();
        let rope = index_of(&short.sources, "rope_freqs.weight") as usize;
        short.sources[rope].destination_length -= 4;
        assert!(mixed_plan(&short, &constants).is_err(), "one divisor short");
    }

    #[test]
    fn the_mixed_vector_arena_holds_every_norm_the_layers_declare_in_order() {
        let metadata = mixed_metadata();
        let plan = mixed_plan(&metadata, &mixed_constants()).expect("mixed plan");
        let recurrent = plan.layers.first().expect("layer zero");
        let full = plan.layers.get(1).expect("layer one");
        assert_eq!(recurrent.attn_norm, 0);
        assert_eq!(recurrent.post_norm, 8);
        assert_eq!(recurrent.q_norm, 0, "a recurrence declares no query norm");
        assert_eq!(recurrent.ssm_norm, 16);
        assert_eq!(recurrent.conv, 24);
        assert_eq!(recurrent.ssm_a, 32);
        assert_eq!(recurrent.dt_bias, 40);
        assert_eq!(full.attn_norm, 48);
        assert_eq!(full.post_norm, 56);
        assert_eq!(full.q_norm, 64);
        assert_eq!(full.k_norm, 72);
        assert_eq!(plan.output_norm, 80);
        assert_eq!(plan.vector_values.len(), 88);
        assert_eq!(plan.vector_values.first(), Some(&0.0));
        assert_eq!(plan.vector_values.get(80), Some(&80.0));
    }

    #[test]
    fn the_mixed_plan_refuses_a_dense_schedule_class_and_a_dense_only_encoding() {
        let constants = mixed_constants();
        let mut metadata = mixed_metadata();
        metadata.schedule_class = 0;
        assert!(mixed_plan(&metadata, &constants).is_err(), "schedule class");
        let mut metadata = mixed_metadata();
        let index = index_of(&metadata.sources, "blk.0.ffn_up.weight") as usize;
        metadata
            .sources
            .get_mut(index)
            .expect("record")
            .destination_encoding = 4;
        let refusal = mixed_plan(&metadata, &constants).expect_err("code 4 is the dense Q6 rule");
        assert!(refusal.to_string().contains("encoding 4"), "{refusal}");
    }

    #[test]
    fn the_mixed_plan_refuses_a_manifest_without_a_recurrence() {
        let mut metadata = mixed_metadata();
        metadata.shape.recurrence = None;
        let refusal = mixed_plan(&metadata, &mixed_constants())
            .expect_err("a mixed schedule declares a recurrence");
        assert!(refusal.to_string().contains("no recurrence"), "{refusal}");
    }

    /// The two-layer mixed model with NVFP4 planes, as the `amd-qwen36-nvfp4` profile lays them:
    /// layer one's query and layer zero's up projection are code 5 with a scale record each (roles
    /// `20` and `30`), layer zero's fused projection is code 5 with none, and the embedding is the
    /// interleaved `Q8_0` table.
    fn nvfp4_metadata() -> (ResidentMetadata, Vec<u8>) {
        let mut metadata = mixed_metadata();
        for name in [
            "blk.1.attn_q.weight",
            "blk.0.ffn_up.weight",
            "blk.0.attn_qkv.weight",
        ] {
            let index = index_of(&metadata.sources, name) as usize;
            let source = metadata.sources.get_mut(index).expect("record");
            source.destination_encoding = 5;
            source.destination_block_bytes = 144;
            source.destination_rows = 128;
            source.destination_row_padding = 128 - 48;
            source.destination_length = 128 * 144;
        }
        let embedding = metadata.embedding_source_index as usize;
        let table = metadata.sources.get_mut(embedding).expect("embedding");
        table.destination_encoding = 6;
        table.destination_group_shift = 5;
        table.destination_block_bytes = 272;
        let mut constants = mixed_constants();
        let mut scales = Vec::new();
        for (layer, role, name, value) in [
            (1_usize, 20_u32, "blk.1.attn_q.scale", 2.5_f32),
            (0, 30, "blk.0.ffn_up.scale", 0.125),
        ] {
            let offset = constants.len() as u64;
            constants.extend_from_slice(&value.to_le_bytes());
            scales.push((layer, role, record(name, 0, 0, 1, 1, 1, 4, 1, offset)));
        }
        for (_, _, source) in &scales {
            metadata.sources.push(source.clone());
        }
        metadata
            .sources
            .sort_by(|left, right| left.name.cmp(&right.name));
        // re-index every reference after the sort
        let reindex = |metadata: &ResidentMetadata, name: &str| index_of(&metadata.sources, name);
        let mut layers = metadata.layers.clone();
        let names_before: Vec<String> = mixed_metadata()
            .sources
            .iter()
            .map(|s| s.name.clone())
            .collect();
        for layer in &mut layers {
            for plane in &mut layer.planes {
                plane.source_index = reindex(&metadata, &names_before[plane.source_index as usize]);
            }
            for norm in &mut layer.norms {
                norm.source_index = reindex(&metadata, &names_before[norm.source_index as usize]);
            }
        }
        for (layer, role, source) in &scales {
            layers[*layer].norms.push(ResidentNormReference {
                field_role: *role,
                source_index: reindex(&metadata, &source.name),
                destination_offset: source.destination_offset,
                destination_length: source.destination_length,
            });
        }
        metadata.layers = layers;
        metadata.head_source_index = reindex(&metadata, "output.weight");
        metadata.output_norm_source_index = reindex(&metadata, "output_norm.weight");
        metadata.embedding_source_index = reindex(&metadata, "token_embd.weight");
        (metadata, constants)
    }

    /// **Each NVFP4 plane carries its own tensor scale, and only NVFP4 planes carry one.**
    #[test]
    fn nvfp4_planes_take_their_tensor_scale_from_their_layers_record() {
        let (metadata, constants) = nvfp4_metadata();
        let plan = mixed_plan(&metadata, &constants).expect("NVFP4 plan");
        let recurrent = plan.layers.first().expect("layer zero");
        let full = plan.layers.get(1).expect("layer one");
        let query = full.query.expect("query");
        assert_eq!(query.kind, Kind::Nvfp4);
        assert_eq!(query.tensor_scale, 2.5);
        assert_eq!(query.block_bytes, 144);
        assert_eq!(recurrent.ffn_up.kind, Kind::Nvfp4);
        assert_eq!(recurrent.ffn_up.tensor_scale, 0.125);
        let qkv = recurrent.qkv.expect("qkv");
        assert_eq!(
            (qkv.kind, qkv.tensor_scale),
            (Kind::Nvfp4, 1.0),
            "unscaled in the file"
        );
        assert_eq!(recurrent.ffn_gate.tensor_scale, 1.0);
        assert_eq!(full.key.expect("key").tensor_scale, 1.0);
        assert_eq!(plan.embedding_kind, Kind::Q8);
        // the scale records are not norms: the vector arena is the mixed model's, unchanged
        assert_eq!(plan.vector_values.len(), 88);
        // the old profile's embedding is still the row-major Q4 table
        let plain = mixed_plan(&mixed_metadata(), &mixed_constants()).expect("mixed plan");
        assert_eq!(plain.embedding_kind, Kind::Q4);
    }

    /// A scale record that has no NVFP4 plane to scale, or no value a scale can have, is refused.
    #[test]
    fn a_tensor_scale_without_its_nvfp4_plane_or_its_value_is_refused() {
        let (metadata, constants) = nvfp4_metadata();
        let scale_of = |metadata: &ResidentMetadata, layer: usize, role: u32| {
            metadata.layers[layer]
                .norms
                .iter()
                .position(|norm| norm.field_role == role)
                .expect("scale record")
        };
        // on a Q4 plane: layer zero's gate projection is role 9
        let mut changed = metadata.clone();
        let at = scale_of(&changed, 0, 30);
        changed.layers[0].norms[at].field_role = 29;
        let refusal = mixed_plan(&changed, &constants).expect_err("a Q4 plane has no tensor scale");
        assert!(
            refusal.to_string().contains("only an NVFP4 plane"),
            "{refusal}"
        );
        // on a plane the layer kind lacks: the fused projection of a full-attention layer
        let mut changed = metadata.clone();
        let at = scale_of(&changed, 1, 20);
        changed.layers[1].norms[at].field_role = 24;
        let refusal = mixed_plan(&changed, &constants).expect_err("no qkv in a full layer");
        assert!(refusal.to_string().contains("lacks"), "{refusal}");
        // on a role that has no plane at all
        let mut changed = metadata.clone();
        changed.layers[1].norms[at].field_role = 20 + 15;
        assert!(
            mixed_plan(&changed, &constants).is_err(),
            "role 15 is a norm"
        );
        // a value no scale can have
        for value in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
            let mut bad = constants.clone();
            let offset = metadata.layers[1].norms[scale_of(&metadata, 1, 20)].destination_offset;
            bad[offset as usize..offset as usize + 4].copy_from_slice(&value.to_le_bytes());
            let refusal = mixed_plan(&metadata, &bad).expect_err("not a positive number");
            assert!(
                refusal.to_string().contains("positive"),
                "{value}: {refusal}"
            );
        }
        // two values
        let mut changed = metadata.clone();
        let at = scale_of(&changed, 1, 20);
        changed.layers[1].norms[at].destination_length = 8;
        let refusal = mixed_plan(&changed, &constants).expect_err("a scale is one value");
        assert!(refusal.to_string().contains("one value"), "{refusal}");
        // an embedding no gather reads
        let mut changed = metadata.clone();
        let embedding = changed.embedding_source_index as usize;
        // Code 7 at the interleaved shift is the stock Q4_K_M embedding's (TF-P02-096); row-major
        // (shift 0) is no table any gather reads.
        changed.sources[embedding].destination_encoding = 7;
        changed.sources[embedding].destination_group_shift = 0;
        let refusal = mixed_plan(&changed, &constants).expect_err("no gather for code 7");
        assert!(
            refusal.to_string().contains("no embedding gather"),
            "{refusal}"
        );
        // a row-major Q8_0 table: the Q8 gather walks interleaved groups, so it is refused too
        let mut changed = metadata.clone();
        changed.sources[embedding].destination_group_shift = 0;
        let refusal = mixed_plan(&changed, &constants).expect_err("no gather for code 6 row-major");
        assert!(
            refusal.to_string().contains("no embedding gather"),
            "{refusal}"
        );
    }

    #[test]
    fn the_block_width_of_each_destination_encoding_is_the_one_adr_0016_fixes() {
        assert_eq!(destination_block_bytes(5), Some(144));
        assert_eq!(destination_block_bytes(3), Some(144));
        assert_eq!(destination_block_bytes(7), Some(144));
        assert_eq!(destination_block_bytes(4), Some(210));
        assert_eq!(destination_block_bytes(8), Some(210));
        assert_eq!(destination_block_bytes(6), Some(272));
        assert_eq!(destination_block_bytes(121), Some(176));
        assert_eq!(
            destination_block_bytes(199),
            Some(256),
            "the FP8 channel record"
        );
        assert_eq!(
            destination_block_bytes(120),
            None,
            "Q5_K is resident only interleaved"
        );
        assert_eq!(destination_block_bytes(0), None);
    }

    /// **A plane whose declared stride is not the kernel's is refused** (TF-P02-077, B1 slice S5).
    /// The plane carries the profile body's super-block bytes, and a product reads every
    /// super-block at that stride: one the kernels do not share would read garbage with nothing
    /// reported. The declared stride is kept on the plane when it matches.
    ///
    /// **Mutation.** Drop the comparison in `plane_of`: the wrong stride is admitted and this fails.
    #[test]
    fn a_plane_whose_stride_is_not_the_kernels_is_refused() {
        let source = dense_sources()[0].clone();
        let plane = plane_of(&source).expect("the profile's own stride");
        assert_eq!(plane.block_bytes, kernel_block_bytes(plane.kind));
        for wrong in [0, 1, 143, 145, 210] {
            let mut other = source.clone();
            other.destination_block_bytes = wrong;
            if usize::try_from(wrong).ok() == Some(kernel_block_bytes(plane.kind)) {
                continue;
            }
            let error = plane_of(&other).expect_err("a stride the kernels do not read");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{wrong}");
        }
    }

    /// **A streaming unit is a layer's run of the arena, and a layout that is not runs is refused**
    /// (ADR-0040): each layer starts at its lowest plane, the tail at the lowest record past every
    /// layer; layers that overlap, or a record between them, cannot be streamed by one base a layer.
    ///
    /// **Mutation.** Drop either refusal, or start a unit at another plane than its lowest: this
    /// fails.
    #[test]
    fn streaming_units_are_the_layers_runs_and_refuse_interleaved_layers() {
        let plane = |offset: u64, bytes: usize| Plane {
            offset,
            bytes,
            ..plane_of(&dense_sources()[0]).expect("a plane")
        };
        let source = |index: u32, offset: u64, length: u64| ArenaSource {
            index,
            offset,
            length,
        };
        let layers = vec![
            vec![plane(256, 100), plane(0, 256)],
            vec![plane(512, 200), plane(1024, 64)],
        ];
        let sources = [
            source(0, 0, 256),
            source(1, 256, 100),
            source(2, 512, 200),
            source(3, 1024, 64),
            source(4, 2048, 500),
            source(5, 1536, 300),
        ];
        assert_eq!(
            streaming_unit_starts(&layers, &sources).expect("runs"),
            vec![0, 512, 1536]
        );
        // The second layer begins inside the first.
        let overlapping = vec![vec![plane(0, 600)], vec![plane(512, 200)]];
        assert!(streaming_unit_starts(&overlapping, &sources[..3]).is_err());
        // A record between the layers.
        let between = [source(0, 0, 256), source(9, 300, 10), source(2, 512, 200)];
        assert!(
            streaming_unit_starts(&[vec![plane(0, 256)], vec![plane(512, 200)]], &between).is_err()
        );
    }

    /// **The tail a manifest keeps in host memory runs from its first weights record that is no
    /// layer's to the end of its last weights record** (ADR-0040): the head and the embedding past
    /// the layers, whatever order the records are listed in, and never a constants record.
    ///
    /// **Mutation.** Count a layer's record as the tail, take the constants span's end, or answer
    /// a manifest with no tail: a row fails.
    #[test]
    fn the_resident_tail_is_the_arena_past_its_layers() {
        let tensor = |name: &str, span: u32, offset: u64, length: u64| {
            tenta_execution_artifact::ManifestTensorDescriptor {
                role: 0,
                name: name.to_owned(),
                dimensions: vec![length],
                encoding: 0,
                span,
                offset,
                length,
                alignment: 256,
                chunks: Vec::new(),
                hash: tenta_core_types::ContentHash::new(
                    tenta_core_types::SchemaId::new("tentaforge-model-tensor", 2)
                        .expect("a schema"),
                    [0; 32],
                ),
                provenance: "gguf".to_owned(),
            }
        };
        let tensors = [
            tensor("blk.1.ffn_down.weight", 0, 1024, 900),
            tensor("output.weight", 0, 2048, 700),
            tensor("blk.0.attn_q.weight", 0, 0, 1000),
            tensor("token_embd.weight", 0, 2816, 600),
            // A constants record past everything: never the arena's.
            tensor("output_norm.weight", 1, 90_000, 64),
        ];
        assert_eq!(resident_tail(&tensors).expect("a tail"), (2048, 3416));
        assert!(
            resident_tail(&tensors[..1]).is_err(),
            "no record past the layers"
        );
        assert!(resident_tail(&[]).is_err());
    }
}
