// =============================================================================
// File: stream_program.rs
// Description: The host half of the Apple GPU's Stream program for schedule class 5 (profile `qwen4-exp`, kind 14,
//              Qwen4-35B-A3B; TF-P02-140 phase 3, slice 1): the shared routed-stream plan read at this backend's
//              strides, every plane held to a product this backend computes, the shape held to its kernels, a seat's
//              recurrent page and a position's pool bytes, and the refusals by name of what the program does not run.
// Example: let program = stream_program_plan(&metadata, &METAL_PRODUCTS)?; let page = program.seat.total();
// =============================================================================

//! **One plan, AMD's** (CLAUDE.md, "One path": a mechanism of this model is written once). The image's tensors are
//! placed by `tenta_schedule::stream::stream_plan` over the shared tensor list (`tenta_execution_artifact::StreamTensors`)
//! with the interleaved recipes AMD's mixed engine lays a `qwen4exp` file out by (`Q8_0` into ADR-0016's step, code 6;
//! `Q4_K` and `Q6_K` interleaved by 32, codes 7 and 8; `BF16` into its resident step, code 71). Every one of those
//! layouts is read by a product this backend already computes for the hybrid engine, so the routed-stream image needs no
//! new product, only the program's own kernels (the routed block, the gated residual, the n-gram layer, the indexer).
//! The file's bytes land through `tenta_schedule::stream::StreamLanding` as they arrive, as AMD's do.
//!
//! **What this slice states and what it does not run.** It admits an image's plan, its figures, the bytes of a seat's
//! recurrent page (each Gated DeltaNet layer's state and convolution window as the hybrid engine keeps them, the n-gram
//! history and each sparse-attention layer's ring of its open block's raw indexer keys) and of a pool position (each
//! sparse-attention layer's `f16` key and value and its share of the indexer's pooled key). The engine itself (the
//! pass, the landing into the device's arena) is the next slices', so the profile stays refused by name
//! ([`STREAM_PROGRAM_NOT_RUN`]) and a cut is refused by name after the plan is admitted ([`STREAM_PASS_NOT_WRITTEN`]).
//!
//! **An MLX release is not placed yet**: profile `qwen4-exp` version 3 keeps a release's MLX affine sources as stored
//! (ADR-0068 amendment of 2026-12-09, version 3), and the Metal Stream program has no affine recipe for class 5 yet, so an
//! affine record is refused by name here ([`STREAM_RELEASE_WAITS`]) before the shared plan would refuse it for want of one.

use crate::placement::{HybridWidths, METAL_BLOCK_POSITIONS, hybrid_seat_state_buffers};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::shape::{BlockFormat, MAX_ATTENTION_WIDTH};
use tenta_execution_artifact::{
    ResidentFormatRecipe, ResidentMetadata, STREAM_SCHEDULE_CLASS, StreamFigures,
    interleaved_format_recipes,
};
use tenta_schedule::mixed::MixedPlan;
use tenta_schedule::plane::{Kind, Plane};

/// The profile is admitted by no capability row until the program has run a real model on Metal (`RUN_PROFILES`).
pub(crate) const STREAM_PROGRAM_NOT_RUN: &str = "profile qwen4-exp runs schedule class 5 on the Metal Stream program, \
     whose plan is admitted but whose pass is not written yet (TF-P02-140 phase 3): no real model of it has run on this \
     backend";
/// A class-5 image whose plan is admitted, cut before the pass exists.
pub(crate) const STREAM_PASS_NOT_WRITTEN: &str = "the Metal Stream program admits this routed-stream image's plan, \
     and its pass (the routed block, the gated residual, the n-gram layer and the indexer's selection) is not written yet";
/// An MLX release's affine record: the program has no class-5 affine recipe yet.
pub(crate) const STREAM_RELEASE_WAITS: &str = "is an MLX affine record; the Metal Stream program has no class-5 \
     affine recipe yet (profile qwen4-exp version 3 keeps the record as stored)";
/// The program holds every layer in memory: no part of its pass reads a staging slot ([`AppleRefusal::StreamedEngine`]).
pub(crate) const STREAMED_STREAM_PROGRAM: &str =
    "the Metal Stream program holds every layer in memory";
/// The pool the program's attention reads is half precision.
pub(crate) const STREAM_FP8_CACHE_REFUSED: &str =
    "the Metal Stream program reads a half-precision key/value cache alone";

/// **The recipes the program's planes are laid out by**: AMD's mixed engine's (`interleaved_format_recipes`), every
/// destination of which a Metal product reads.
#[must_use]
pub(crate) fn stream_recipes() -> Vec<ResidentFormatRecipe> {
    interleaved_format_recipes()
}

/// **A seat's recurrent page**, in bytes: what a seat owns outside the pool, taken at `acquire_seat` as a State record
/// of `P` and snapshotted whole (a seat does not rewind).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamSeatBytes {
    /// Each Gated DeltaNet layer's state and convolution window, in layer order, as the hybrid engine keeps them
    /// (`hybrid_seat_state_buffers`: the state in half at a head width of 128).
    pub(crate) recurrent: Vec<u64>,
    /// The n-gram convolution's history: `history_rows` rows of the stream's width, `f32`.
    pub(crate) history: u64,
    /// Each sparse-attention layer's ring of its open indexer block's raw keys, `f32`.
    pub(crate) rings: u64,
}

impl StreamSeatBytes {
    /// The page's bytes (the State record the engine of slice 2 charges to `P`).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn total(&self) -> u64 {
        self.recurrent.iter().sum::<u64>() + self.history + self.rings
    }
}

/// **An admitted routed-stream image, as the program reads it.** The cut admits it and refuses until the engine reads it
/// (slice 2), so its fields are read by the tests alone until then.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct StreamProgramPlan {
    /// The shared plan at this backend's strides, its stream part included.
    pub(crate) plan: MixedPlan,
    pub(crate) figures: StreamFigures,
    pub(crate) seat: StreamSeatBytes,
    /// The pool's bytes a position: every sparse-attention layer's key and value in `f16` and its share of the
    /// indexer's pooled key (one `f16` key of the indexer's width a block of `index_block` positions).
    pub(crate) position_bytes: u64,
}

/// **The products this backend computes**, as the cut reads them: the stride its kernels read a super-block of each
/// kind at, and the block format of the product that reads a plane of it (a refusal by name where none does). The
/// device's cut passes the dense engine's own (`crate::engine::kernel_block_bytes`, `crate::engine::format_of`).
pub(crate) struct MetalProducts {
    pub(crate) stride: fn(Kind) -> usize,
    pub(crate) format: fn(Kind) -> AppleResult<BlockFormat>,
}

fn refused(reason: impl Into<String>) -> AppleRefusal {
    AppleRefusal::ModelManifest(reason.into())
}

/// **The image's plan**, admitted for the program: a class-5 image, no MLX affine record, the shared plan at this
/// backend's strides, every plane in a layout a Metal product reads, and a shape the program's kernels hold.
///
/// # Errors
///
/// [`AppleRefusal::ModelManifest`] naming the record, plane or figure; [`AppleRefusal::NotComputed`] for a plane no
/// Metal product reads.
pub(crate) fn stream_program_plan(
    metadata: &ResidentMetadata,
    products: &MetalProducts,
) -> AppleResult<StreamProgramPlan> {
    if metadata.schedule_class != STREAM_SCHEDULE_CLASS {
        return Err(refused(format!(
            "the Metal Stream program runs schedule class {STREAM_SCHEDULE_CLASS}, not {}",
            metadata.schedule_class
        )));
    }
    if let Some(source) = metadata.sources.iter().find(|source| {
        source.source_encoding == tenta_core_types::encoding_code::MLX_AFFINE_SOURCE
            || source.destination_encoding == tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT
    }) {
        return Err(refused(format!("{} {STREAM_RELEASE_WAITS}", source.name)));
    }
    let plan = tenta_schedule::stream::stream_plan(
        metadata,
        &stream_recipes(),
        products.stride,
        &[tenta_execution_artifact::StreamForm::LlamaCpp],
    )
    .map_err(|error| refused(error.to_string()))?;
    let parts = plan
        .stream
        .as_deref()
        .ok_or_else(|| refused("the routed-stream plan carries no stream part"))?;
    let figures = parts.figures;
    for (what, plane) in program_planes(&plan) {
        (products.format)(plane.kind).map_err(|refusal| match refusal {
            AppleRefusal::NotComputed(reason) => {
                AppleRefusal::NotComputed(format!("the Stream program's {what}: {reason}"))
            }
            other => other,
        })?;
    }
    (products.format)(plan.embedding_kind).map_err(|refusal| match refusal {
        AppleRefusal::NotComputed(reason) => {
            AppleRefusal::NotComputed(format!("the Stream program's embedding plane: {reason}"))
        }
        other => other,
    })?;
    admit_figures(&figures)?;
    Ok(StreamProgramPlan {
        seat: stream_seat_bytes(&figures)?,
        position_bytes: stream_position_bytes(&figures)?,
        figures,
        plan,
    })
}

/// **Every plane the program's pass reads**, named: each layer's mixer, its experts' three stacks (one expert's plane
/// each) and its shared expert, its two gated residual reads and an attention layer's indexer; the n-gram layer's two
/// products, the final mixer's read, the head and the embedding.
fn program_planes(plan: &MixedPlan) -> Vec<(String, Plane)> {
    let mut planes = Vec::new();
    for (index, layer) in plan.layers.iter().enumerate() {
        let named = [
            ("query", layer.query),
            ("key", layer.key),
            ("value", layer.value),
            ("attention output", layer.output),
            ("recurrence qkv", layer.qkv),
            ("recurrence gate", layer.gate),
            ("recurrence alpha", layer.alpha),
            ("recurrence beta", layer.beta),
            ("recurrence output", layer.ssm_out),
            ("experts' gate", Some(layer.ffn_gate)),
            ("experts' up", Some(layer.ffn_up)),
            ("experts' down", Some(layer.ffn_down)),
        ];
        planes.extend(named.into_iter().filter_map(|(what, plane)| {
            plane.map(|plane| (format!("layer {index}'s {what} plane"), plane))
        }));
    }
    if let Some(parts) = plan.stream.as_deref() {
        for (index, layer) in parts.layers.iter().enumerate() {
            let mut named = vec![
                ("attention read's down and inject", layer.attn.down_inject),
                ("attention read's up", layer.attn.up),
                ("feed-forward read's down and inject", layer.ffn.down_inject),
                ("feed-forward read's up", layer.ffn.up),
                ("shared expert's gate", layer.shared[0]),
                ("shared expert's up", layer.shared[1]),
                ("shared expert's down", layer.shared[2]),
            ];
            if let Some(index) = &layer.index {
                named.extend([
                    ("indexer's query", index.query),
                    ("indexer's key", index.key),
                ]);
            }
            planes.extend(
                named
                    .into_iter()
                    .map(|(what, plane)| (format!("layer {index}'s {what} plane"), plane)),
            );
        }
        planes.extend([
            ("the n-gram layer's key plane".to_owned(), parts.ngram.key),
            (
                "the n-gram layer's value plane".to_owned(),
                parts.ngram.value,
            ),
            (
                "the final mixer's down plane".to_owned(),
                parts.final_mix.down_inject,
            ),
            ("the final mixer's up plane".to_owned(), parts.final_mix.up),
        ]);
    }
    planes.push(("head plane".to_owned(), plan.head));
    planes
}

/// **The shape held to the program's kernels**: an attention head and an indexer head the attention kernels hold,
/// query heads in whole groups of key heads, and an indexer block that divides the pool's block.
fn admit_figures(f: &StreamFigures) -> AppleResult<()> {
    let wide = |value: u64| u32::try_from(value).unwrap_or(u32::MAX);
    if wide(f.head_dim) > MAX_ATTENTION_WIDTH || wide(f.index_width) > MAX_ATTENTION_WIDTH {
        return Err(refused(format!(
            "an attention head of {} or an indexer head of {} is wider than the {MAX_ATTENTION_WIDTH} the Metal \
             attention holds",
            f.head_dim, f.index_width
        )));
    }
    if f.kv_heads == 0 || !f.query_heads.is_multiple_of(f.kv_heads) {
        return Err(refused(format!(
            "{} query heads are not whole groups of {} key heads",
            f.query_heads, f.kv_heads
        )));
    }
    if f.index_block == 0 || !METAL_BLOCK_POSITIONS.is_multiple_of(f.index_block) {
        return Err(refused(format!(
            "an indexer block of {} positions does not divide the pool's block of {METAL_BLOCK_POSITIONS}",
            f.index_block
        )));
    }
    if f.top_k == 0 || f.top_k > f.experts {
        return Err(refused(format!(
            "{} experts a token of {} is no routed block",
            f.top_k, f.experts
        )));
    }
    Ok(())
}

/// **A seat's recurrent page** of a shape of these figures.
///
/// # Errors
///
/// [`AppleRefusal::ModelManifest`] for a figure past this host's addresses.
pub(crate) fn stream_seat_bytes(f: &StreamFigures) -> AppleResult<StreamSeatBytes> {
    let size = |value: u64| {
        usize::try_from(value).map_err(|_| refused("a routed-stream figure exceeds a usize"))
    };
    let widths = HybridWidths {
        hidden: size(f.hidden)?,
        feed_forward: size(f.expert_width)?,
        query_heads: size(f.query_heads)?,
        kv_heads: size(f.kv_heads)?,
        head_dim: size(f.head_dim)?,
        rotary_dim: 0,
        gated: true,
        key_heads: size(f.key_heads)?,
        value_heads: size(f.value_heads)?,
        state: size(f.state)?,
        conv_kernel: size(f.conv_kernel)?,
        vocabulary: size(f.vocabulary)?,
    };
    let recurrent_layers = (f.layers - f.attention_layers()) as u64;
    let overflow = || refused("a seat's recurrent page overflows");
    let recurrent = hybrid_seat_state_buffers(&widths, recurrent_layers).ok_or_else(overflow)?;
    let history = f
        .history_rows()
        .checked_mul(f.stream_width())
        .and_then(|values| values.checked_mul(4))
        .ok_or_else(overflow)?;
    let rings = (f.attention_layers() as u64)
        .checked_mul(f.index_block)
        .and_then(|keys| keys.checked_mul(f.index_width))
        .and_then(|values| values.checked_mul(4))
        .ok_or_else(overflow)?;
    Ok(StreamSeatBytes {
        recurrent,
        history,
        rings,
    })
}

/// **The pool's bytes a position** of a shape of these figures ([`StreamProgramPlan::position_bytes`]).
///
/// # Errors
///
/// [`AppleRefusal::ModelManifest`] for an indexer block that does not divide its key's bytes, or an overflow.
pub(crate) fn stream_position_bytes(f: &StreamFigures) -> AppleResult<u64> {
    let pooled_key = f.index_width * 2;
    if f.index_block == 0 || !pooled_key.is_multiple_of(f.index_block) {
        return Err(refused(format!(
            "an indexer key of {} bytes is not whole bytes over its block of {} positions",
            pooled_key, f.index_block
        )));
    }
    (f.attention_layers() as u64)
        .checked_mul(4 * f.kv_width() + pooled_key / f.index_block)
        .ok_or_else(|| refused("a position's pool bytes overflow"))
}

#[cfg(test)]
#[path = "stream_program_tests.rs"]
mod tests;
